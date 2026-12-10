"""FastAPI application serving the local Studio UI and execution endpoints."""

from __future__ import annotations

from contextlib import asynccontextmanager
from asyncio import CancelledError, sleep as _pause
import json
import hashlib
import logging
from pathlib import Path
import re
import threading
import uuid

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from api import data
from api.engine import Engine, ReplayConflict, VERSION, capabilities
from api.models import RunRequest
from api import planning
from api.intake import router as intake_router, regression_router
from api.limits import IntakeBodyLimit
from api.generation import router as generation_router
from api.robustness import router as robustness_router
from studio_data.generation import allow_generations, stop_generations
from api.experiments import BatchRequest, ExperimentManager, preview as preview_experiment
from api.portability import PortableBundle, export_run_bundle, inspect_bundle, reproduce_bundle, allow_reproductions, stop_reproductions
from integration.tembed.bridge import BenchmarkExportRequest, BenchmarkImportRequest, benchmark_catalog, export_benchmark, import_benchmark
from studio_data import registry as task_registry
from studio_data.errors import InputValidationError


ROOT = Path(__file__).resolve().parents[1]
LOGGER = logging.getLogger(__name__)
PORTABLE_FAILURE_DETAIL = (
    "The portable experiment could not be inspected or reproduced. "
    "Check the Studio server log, restore the required local environment, and inspect the bundle again."
)


def portable_operation(function, *args, **kwargs):
    """Preserve deliberate rejections and keep incidental failures in local logs."""
    try:
        return function(*args, **kwargs)
    except InputValidationError:
        raise
    except Exception as exc:
        LOGGER.exception("Portable experiment operation failed")
        raise HTTPException(status_code=500, detail=PORTABLE_FAILURE_DETAIL) from exc


def unavailable_detail(exc: data.DataUnavailable) -> str:
    """Keep local exception details in server diagnostics, outside HTTP responses."""
    LOGGER.warning("Studio data or execution resources are unavailable", exc_info=exc)
    return ("Required Studio data or execution resources are unavailable. "
            "Check the Studio server log for details and preparation instructions.")


async def wait_for_run(engine, run, response, wait):
    """Waiting HTTP clients do not own the execution thread or job lifetime."""
    try:
        while wait and run["status"] in {"queued", "running"}:
            await _pause(.05)
            run = engine.store.get(run["id"])
    except CancelledError:
        engine.cancel(run["id"])
        return JSONResponse(status_code=503, content={
            "detail": "The waiting request was interrupted during shutdown. Its run has been asked to cancel.",
            "run_id": run["id"], "status": "cancellation_requested"})
    response.status_code = 202 if run["status"] in {"queued", "running"} else 200
    response.headers["Cache-Control"] = "no-store"
    return run


def create_app(engine: Engine | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application):
        task_registry.validate_registry()
        from workers.processes import allow_workers, stop_all_workers
        allow_workers()
        allow_reproductions()
        allow_generations()
        application.state.engine = engine or Engine()
        application.state.experiments = ExperimentManager(application.state.engine)
        application.state.reproduction_slot = threading.BoundedSemaphore(1)
        try:
            yield
        finally:
            application.state.experiments.close(wait=False)
            application.state.engine.close(wait=False)
            stop_reproductions(closing=True)
            stop_generations(closing=True)
            stop_all_workers()
            application.state.engine.close()
            application.state.experiments.close()
            # Embedding hosts and TestClient may start another app or call the
            # standalone worker facade after this lifespan has fully drained.
            allow_workers()
            allow_generations()

    application = FastAPI(title="TEmBed Studio", version=VERSION, lifespan=lifespan,
                          telemetry={"tracing": False, "metrics": False, "logs": False, "operation_spans": False, "auto_configure": False},
                          description="Local, reproducible experiments over tabular representations.")
    application.add_middleware(IntakeBodyLimit)
    application.include_router(intake_router)
    application.include_router(regression_router)
    application.include_router(generation_router)
    application.include_router(robustness_router)

    @application.exception_handler(data.DataUnavailable)
    async def unavailable_handler(request, exc):
        return JSONResponse(status_code=503, content={"detail": unavailable_detail(exc), "status": "unavailable"})

    @application.exception_handler(ReplayConflict)
    async def replay_conflict_handler(request, exc):
        LOGGER.warning("Run source or artifact identity conflict", exc_info=exc)
        return JSONResponse(status_code=409, content={"detail":
            "The current source, configuration, or artifacts do not match this run. "
            "Check the Studio server log; restore the recorded inputs or restart Studio and start a new run."})

    @application.exception_handler(ValueError)
    async def value_error_handler(request, exc):
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @application.exception_handler(InputValidationError)
    async def input_validation_handler(request, exc):
        return JSONResponse(status_code=422, content={"detail": exc.public_detail})

    def current(request: Request) -> Engine:
        return request.app.state.engine

    def load(request: Request, scenario_id: str):
        if scenario_id not in data.SCENARIOS:
            raise HTTPException(404, "Unknown scenario.")
        return current(request).data_loader(scenario_id)

    def run_or_404(request: Request, run_id: str):
        run = current(request).store.get(run_id)
        if not run:
            raise HTTPException(404, "Run not found.")
        return run

    @application.get("/api/health")
    def health(request: Request):
        runtime_status, runtime_reason = "verified", None
        try:
            current(request)._assert_runtime_unchanged()
        except ReplayConflict as exc:
            LOGGER.warning("Studio runtime integrity check failed", exc_info=exc)
            runtime_status, runtime_reason = "restart_required", (
                "Studio source or configuration changed or could not be verified. "
                "Check the Studio server log and restart Studio with the intended checkout.")
        statuses = {}
        for sid in data.SCENARIOS:
            try:
                load(request, sid)
                statuses[sid] = "ready"
            except data.DataUnavailable as exc:
                statuses[sid] = {"status": "unavailable", "reason": unavailable_detail(exc)}
        return {"status": "ok" if runtime_status == "verified" else "restart_required", "version": VERSION, "benchmark": current(request)._benchmark,
                "runtime_integrity": {"status": runtime_status, "reason": runtime_reason},
                "data_status": statuses, "workers": [{"id": r["id"], "available": r["available"], "reason": r.get("reason")} for r in capabilities()]}

    @application.get("/api/capabilities")
    def get_capabilities(scenario_id: str | None = None):
        dataset_id = task_registry.dataset_id(scenario_id) if scenario_id else None
        return {"recipes": capabilities(dataset_id), "operations": ["search", "compare", "predict"], "trace_schema_version": "1.2"}

    @application.get("/api/tasks")
    def tasks():
        return {"schema_version": "1.0", "tasks": [task_registry.get_task(tid) for tid in task_registry.task_ids()]}

    @application.get("/api/datasets")
    def datasets():
        return {"schema_version": "1.0", "datasets": [task_registry.get_dataset(did) for did in task_registry.dataset_ids()]}

    @application.get("/api/use-cases")
    def use_cases():
        return planning.use_cases()

    @application.post("/api/plans/preview")
    def preview_plan(request: Request, body: planning.PlanRequest):
        engine = current(request)
        return planning.preview_plan(body, capabilities, data_loader=engine.data_loader,
                                     evaluation_loader=engine.evaluation_loader)

    @application.get("/api/plans/drafts")
    def plan_drafts():
        return planning.list_drafts()

    @application.post("/api/plans/drafts")
    def save_plan_draft(body: planning.DraftRequest):
        return planning.save_draft(body)

    @application.get("/api/plans/drafts/{draft_id}")
    def get_plan_draft(draft_id: str):
        try:
            return planning.get_draft(draft_id)
        except (FileNotFoundError, KeyError) as exc:
            raise HTTPException(404, "Draft not found.") from exc

    @application.delete("/api/plans/drafts/{draft_id}")
    def delete_plan_draft(draft_id: str):
        try:
            return planning.delete_draft(draft_id)
        except (FileNotFoundError, KeyError) as exc:
            raise HTTPException(404, "Draft not found.") from exc

    @application.post("/api/plans/scenarios")
    def create_plan_scenario(request: Request, body: planning.ScenarioFromPlan):
        engine = current(request)
        return planning.create_scenario(body, capabilities, data_loader=engine.data_loader,
                                       evaluation_loader=engine.evaluation_loader)

    @application.get("/api/scenarios")
    def scenarios(request: Request):
        items = []
        for sid in data.SCENARIOS:
            try:
                items.append(data.summary(sid, load(request, sid)))
            except data.DataUnavailable as exc:
                items.append(data.summary(sid, error=unavailable_detail(exc)))
        return {"scenarios": items}

    @application.get("/api/scenarios/{scenario_id}")
    def scenario_detail(request: Request, scenario_id: str):
        payload = load(request, scenario_id)
        result = data.detail(scenario_id, payload)
        if task_registry.task_for_scenario(scenario_id)["family"] == "regression":
            result["metadata"] = dict(result["metadata"], target_column=result["metadata"].get("target_column", result["metadata"].get("target")))
        return result

    @application.get("/api/scenarios/{scenario_id}/records")
    def records(request: Request, scenario_id: str, table_id: str | None = None,
                offset: int = Query(default=0, ge=0), limit: int = Query(default=100, ge=1, le=500)):
        payload = load(request, scenario_id)
        tables = [data.get_table(payload, table_id)] if table_id else payload["tables"]
        rows = [dict(r, id=str(r["id"]), table_id=t["id"], label=str(r.get("label", next(iter(r["values"].values()), r["id"]))))
                for t in tables for r in t["rows"]]
        return {"records": rows[offset:offset + limit], "total": len(rows), "offset": offset, "limit": limit}

    @application.get("/api/scenarios/{scenario_id}/records/{record_id:path}")
    def record(request: Request, scenario_id: str, record_id: str, table_id: str | None = None):
        table, item = data.get_record(load(request, scenario_id), record_id, table_id)
        return dict(item, table_id=table["id"])

    @application.post("/api/runs")
    async def execute(request: Request, body: RunRequest, response: Response, wait: bool = False):
        engine = current(request)
        run = await run_in_threadpool(engine.submit, body, wait=False)
        return await wait_for_run(engine, run, response, wait)

    @application.get("/api/runs")
    def recent_runs(request: Request, limit: int = Query(default=20, ge=1, le=100)):
        return {"runs": current(request).store.recent(limit)}

    @application.post("/api/experiments/preview")
    def compare_preview(request: Request, body: BatchRequest):
        return preview_experiment(body, current(request))

    @application.post("/api/experiments/inspect")
    def inspect_experiment(body: PortableBundle):
        return portable_operation(inspect_bundle, body)

    @application.post("/api/experiments/reproduce")
    async def reproduce_experiment(request: Request, body: PortableBundle):
        slot = request.app.state.reproduction_slot
        if not slot.acquire(blocking=False):
            raise HTTPException(429, "Another portable reproduction is running. Wait for it to finish.")
        try:
            return await run_in_threadpool(portable_operation, reproduce_bundle, body,
                                          artifact_root=current(request).artifact_root / "reproductions" / uuid.uuid4().hex)
        except CancelledError:
            await run_in_threadpool(stop_reproductions, closing=False)
            raise
        finally:
            slot.release()

    @application.get("/api/benchmark/catalog")
    def upstream_catalog():
        return benchmark_catalog()

    @application.post("/api/benchmark/export")
    def upstream_export(body: BenchmarkExportRequest):
        return export_benchmark(body)

    @application.post("/api/benchmark/import")
    def upstream_import(body: BenchmarkImportRequest):
        return import_benchmark(body)

    @application.post("/api/experiments")
    def create_experiment(request: Request, body: BatchRequest, expected_preview_id: str | None = None):
        job = request.app.state.experiments.submit(body, expected_preview_id)
        return JSONResponse(job, status_code=202, headers={"Cache-Control": "no-store"})

    @application.get("/api/experiments")
    def recent_experiments(request: Request, limit: int = Query(default=20, ge=1, le=100)):
        return {"experiments": request.app.state.experiments.recent(limit)}

    def experiment_or_404(request, experiment_id):
        try:
            return request.app.state.experiments.get(experiment_id)
        except KeyError as exc:
            raise HTTPException(404, "Comparison not found.") from exc

    @application.get("/api/experiments/{experiment_id}")
    def get_experiment(request: Request, experiment_id: str, response: Response):
        response.headers["Cache-Control"] = "no-store"
        return experiment_or_404(request, experiment_id)

    @application.post("/api/experiments/{experiment_id}/cancel")
    def cancel_experiment(request: Request, experiment_id: str):
        experiment_or_404(request, experiment_id)
        return request.app.state.experiments.cancel(experiment_id)

    @application.get("/api/experiments/{experiment_id}/export")
    def export_experiment(request: Request, experiment_id: str):
        report = experiment_or_404(request, experiment_id)
        return JSONResponse(report, headers={"Content-Disposition": f'attachment; filename="tembed-comparison-{experiment_id}.json"', "Cache-Control": "no-store"})

    @application.get("/api/runs/{run_id}")
    def get_run(request: Request, run_id: str, response: Response):
        response.headers["Cache-Control"] = "no-store"
        return run_or_404(request, run_id)

    @application.post("/api/runs/{run_id}/cancel")
    def cancel_run(request: Request, run_id: str):
        run_or_404(request, run_id)
        return current(request).cancel(run_id)

    @application.post("/api/runs/{run_id}/replay")
    async def replay_run(request: Request, run_id: str, response: Response, wait: bool = False):
        run_or_404(request, run_id)
        engine = current(request)
        run = await run_in_threadpool(engine.replay, run_id, wait=False)
        return await wait_for_run(engine, run, response, wait)

    @application.get("/api/runs/{run_id}/export")
    def export_run(request: Request, run_id: str):
        run = run_or_404(request, run_id)
        return Response(content=json.dumps(run, indent=2, ensure_ascii=False, allow_nan=False), media_type="application/json",
                        headers={"Content-Disposition": f'attachment; filename="tembed-run-{run["id"]}.json"', "Cache-Control": "no-store"})

    @application.get("/api/runs/{run_id}/bundle")
    def export_bundle(request: Request, run_id: str, include_data: bool = False):
        engine = current(request)
        bundle = export_run_bundle(run_or_404(request, run_id), include_data=include_data,
                                   data_loader=engine.data_loader, evaluation_loader=engine.evaluation_loader)
        return JSONResponse(bundle, headers={"Content-Disposition": f'attachment; filename="tembed-bundle-{run_id}.json"', "Cache-Control": "no-store"})

    @application.get("/api/runs/{run_id}/recipe")
    def export_recipe(request: Request, run_id: str):
        run = run_or_404(request, run_id)
        recipe = {"schema_version": run["schema_version"], "source_run": run["id"], "request": run["request"],
                  "selection": run["selection"], "provenance": run["provenance"],
                  "replay": {"method": "POST", "path": f'/api/runs/{run["id"]}/replay'},
                  "limitations": "Recipe selection applies only to the declared measured workload; timings are device and cache-state dependent."}
        return JSONResponse(recipe, headers={"Content-Disposition": f'attachment; filename="tembed-recipe-{run["id"]}.json"'})

    @application.get("/api/inputs/{content_hash}")
    def get_input_artifact(request: Request, content_hash: str):
        if not re.fullmatch(r"[a-f0-9]{64}", content_hash):
            raise HTTPException(404, "Input artifact not found.")
        path = current(request).artifact_root / "inputs" / f"{content_hash}.json"
        if not path.is_file():
            raise HTTPException(404, "Input artifact not found.")
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() != content_hash:
            raise data.DataUnavailable("Input evidence failed its content hash check. Recompute the run to regenerate the artifact.")
        return Response(content=content, media_type="application/json", headers={
            "Content-Disposition": f'attachment; filename="tembed-inputs-{content_hash}.json"', "Cache-Control": "no-store"})

    application.mount("/docs/primers", StaticFiles(directory=ROOT / "docs/primers", html=True), name="primers")
    application.mount("/docs", StaticFiles(directory=ROOT / "docs", html=True), name="studio-docs")
    application.mount("/scenarios", StaticFiles(directory=ROOT / "scenarios", html=True), name="scenario-docs")
    application.mount("/assets", StaticFiles(directory=ROOT / "ui/dist/assets", check_dir=False), name="ui-assets")

    @application.get("/{path:path}", include_in_schema=False)
    def frontend(path: str):
        if path.startswith("api/"):
            raise HTTPException(404, "Unknown API route.")
        index = ROOT / "ui/dist/index.html"
        if not index.exists():
            return JSONResponse(status_code=503, content={"detail": "The Studio frontend is not built yet. Run npm run build in ui/. API documentation is at /docs."})
        return FileResponse(index, headers={"Cache-Control": "no-cache"})

    return application


app = create_app()
