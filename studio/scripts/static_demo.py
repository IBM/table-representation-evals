#!/usr/bin/env python3
"""Export and verify a curated, self-contained static Studio publication."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import sqlite3
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
MAX_BYTES = 256 * 1024 * 1024
LOCAL_PATH = re.compile(r"(?:^|[\s\"'])/(?:Users|home|private|tmp|var/folders)/|file://|^[A-Za-z]:[\\/]")
IDENTIFIER = re.compile(r"^[a-zA-Z0-9._-]{1,128}$")


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode()


def sha256(content):
    return hashlib.sha256(content).hexdigest()


def read_json(path):
    if path.stat().st_size > MAX_BYTES:
        raise ValueError("Publication input exceeds the size limit.")
    return json.loads(path.read_text())


def public_copy(value):
    """Redact host locations, never scores, inputs, source revisions or hashes."""
    changes = []

    def visit(item, path=""):
        if isinstance(item, dict):
            result = {}
            for key, child in item.items():
                where = f"{path}/{key}"
                if key in {"worker_pid", "executor_pid"}:
                    changes.append(where)
                    continue
                if isinstance(child, str) and child.startswith("/") and key in {"root", "checkpoint_path", "artifact", "path"}:
                    result[key] = "<local>/" + Path(child).name
                    changes.append(where)
                else:
                    result[key] = visit(child, where)
            return result
        if isinstance(item, list):
            return [visit(child, f"{path}/{i}") for i, child in enumerate(item)]
        if isinstance(item, str) and LOCAL_PATH.search(item):
            raise ValueError(f"Unreviewed local path in publication field {path}.")
        return item

    return visit(value), changes


def safe_file(root, relative):
    name = PurePosixPath(relative)
    if (not relative or "\\" in relative or name.is_absolute() or ".." in name.parts
            or name.as_posix() != relative or name.suffix != ".json"):
        raise ValueError("Publication files must be normalized relative JSON paths.")
    path = root.joinpath(*name.parts)
    if any(p.is_symlink() for p in [path, *path.parents] if p != root.parent):
        raise ValueError("Publication files cannot be symbolic links.")
    return path


def references(value):
    if isinstance(value, dict):
        for child in value.values():
            yield from references(child)
    elif isinstance(value, list):
        for child in value:
            yield from references(child)
    elif isinstance(value, str) and value.startswith("/api/inputs/"):
        yield value


def verify(root):
    root = root.resolve()
    manifest = read_json(root / "manifest.json")
    _, manifest_changes = public_copy(manifest)
    if manifest_changes:
        raise ValueError("Publication metadata contains local host details.")
    if manifest.get("schema_version") != "1.0" or manifest.get("mode") != "precomputed":
        raise ValueError("Unsupported static publication.")
    files, routes = manifest["files"], manifest["routes"]
    if not files or not manifest["runs"] or not manifest["scenarios"]:
        raise ValueError("A publication needs scenarios and real saved runs.")
    contents, total = {}, 0
    for relative, expected in files.items():
        path = safe_file(root, relative)
        content = path.read_bytes()
        total += len(content)
        if len(content) != expected["bytes"] or sha256(content) != expected["sha256"]:
            raise ValueError(f"Publication checksum mismatch: {relative}")
        if total > MAX_BYTES:
            raise ValueError("Publication exceeds 256 MiB.")
        item = json.loads(content)
        _, changes = public_copy(item)
        if changes:
            raise ValueError(f"Publication contains local host details: {relative}")
        contents[relative] = item
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    if actual != set(files) | {"manifest.json"}:
        raise ValueError("Publication contains unlisted or missing files.")
    for route, relative in routes.items():
        if not route.startswith("/api/") or relative not in files:
            raise ValueError("Invalid publication route.")
        if route.startswith("/api/inputs/") and route.removeprefix("/api/inputs/") != files[relative]["sha256"]:
            raise ValueError("A model-input artifact differs from its recorded content address.")
    for item in contents.values():
        if any(ref not in routes for ref in references(item)):
            raise ValueError("A recorded model-input artifact is missing.")
    scenario_ids = {s["id"] for s in manifest["scenarios"]}
    run_ids = {r["id"] for r in manifest["runs"]}
    if len(run_ids) != len(manifest["runs"]):
        raise ValueError("Duplicate published run.")
    for entry in manifest["runs"]:
        run = contents[routes[f"/api/runs/{entry['id']}"]]
        if run["id"] != entry["id"] or run["scenario_id"] not in scenario_ids or run["status"] in {"queued", "running"}:
            raise ValueError("Invalid or unfinished published run.")
        if f"/api/runs/{run['id']}/export" not in routes:
            raise ValueError("A published trace download is missing.")
    for entry in manifest["experiments"]:
        job = contents[routes[f"/api/experiments/{entry['id']}"]]
        if job["id"] != entry["id"] or job["status"] in {"queued", "running", "cancelling"}:
            raise ValueError("Invalid or unfinished comparison.")
        if any(cell.get("run_id") and cell["run_id"] not in run_ids for cell in job["cases"]):
            raise ValueError("A comparison case trace is missing.")
        if len(job["cases"]) != job["coverage"]["planned"]:
            raise ValueError("Comparison coverage differs from its recorded cells.")
    for sid in scenario_ids:
        if f"/api/scenarios/{sid}" not in routes:
            raise ValueError("A published scenario is missing.")
        if not any(r.get("scenario_id") == sid and r.get("featured") for r in manifest["runs"]):
            raise ValueError("Every scenario needs a featured saved experiment.")
    return manifest


def unpack(archive, output):
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose an empty publication directory.")
    with zipfile.ZipFile(archive) as source:
        entries = source.infolist()
        if len(entries) > 10000 or sum(e.file_size for e in entries) > MAX_BYTES:
            raise ValueError("Publication archive exceeds its bounds.")
        if len({e.filename for e in entries}) != len(entries):
            raise ValueError("Duplicate archive entry.")
        for entry in entries:
            path = safe_file(output, entry.filename)
            if entry.is_dir() or (entry.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError("Publication archives contain only JSON files.")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(source.read(entry))
    return verify(output)


def export(collection_path, sources, output):
    # Heavy application dependencies are needed only when exporting prepared data.
    sys.path.insert(0, str(ROOT))
    from api import data, retrieval
    from api.engine import capabilities
    from api.portability import PortableBundle, _content_hash, _evaluation, export_run_bundle, validate_bundle
    from api.models import RunRequest
    from studio_data import store

    collection = read_json(collection_path)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose an empty output directory; published collections are immutable.")
    output.mkdir(parents=True, exist_ok=True)
    manifest = {"schema_version": "1.0", "mode": "precomputed", "published_at": datetime.now(timezone.utc).isoformat(),
                "title": collection["title"], "description": collection["description"], "scenarios": [], "runs": [],
                "experiments": [], "routes": {}, "files": {}, "publication_changes": {},
                "notice": "All experiment results were computed before publication. Viewing, filtering, and revealing evidence do not run models. Timings describe the original machine and cache state.",
                "export_policy": "Public copies redact local filesystem locations and process IDs. Scores, inputs, source revisions, and original recorded content hashes are retained. File checksums identify the published copies. Portable bundles receive new integrity hashes after location redaction."}

    def put(relative, value, routes=(), raw=None):
        public, changes = public_copy(value)
        content = raw if raw is not None else encoded(public)
        if raw is not None and changes:
            raise ValueError("A content-addressed input artifact requires redaction; review it before publication.")
        path = safe_file(output, relative)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        manifest["files"][relative] = {"sha256": sha256(content), "bytes": len(content)}
        if changes:
            manifest["publication_changes"][relative] = {"redacted_fields": changes, "original_json_sha256": sha256(encoded(value))}
        for route in routes:
            manifest["routes"][route] = relative

    def read_run(identifier):
        if not IDENTIFIER.fullmatch(identifier):
            raise ValueError("Invalid selected run ID.")
        for root in sources:
            path = root / "runs.sqlite3"
            if path.exists():
                with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
                    row = db.execute("SELECT payload FROM runs WHERE id=?", (identifier,)).fetchone()
                if row:
                    return json.loads(row[0])
        raise ValueError(f"Selected run is unavailable: {identifier}")

    scenarios, payloads, evaluations = [], {}, {}
    for sid in collection["scenarios"]:
        if not IDENTIFIER.fullmatch(sid):
            raise ValueError("Invalid selected scenario ID.")
        payload = data.load_scenario(sid)
        if any(len(table["rows"]) > 20000 for table in payload["tables"]):
            raise ValueError("The static serving slice is limited to 20,000 rows per table; do not truncate recorded inputs.")
        payloads[sid] = payload
        evaluations[sid] = data.load_evaluation(sid)
        summary = data.summary(sid, payload)
        scenarios.append(summary)
        manifest["scenarios"].append({"id": sid, "title": summary["title"]})
        # Publish the bounded serving slice, including source records outside the UI preview.
        put(f"scenarios/{sid}.json", data.detail(sid, payload, preview_limit=20000), [f"/api/scenarios/{sid}"])
        put(f"annotations/{sid}.json", evaluations[sid], [f"/api/scenarios/{sid}/annotations"])
        put(f"sources/{sid}.json", store.scenario_sources(sid), [f"/api/scenarios/{sid}/sources"])
    put("scenarios.json", {"scenarios": scenarios}, ["/api/scenarios"])
    put("capabilities.json", {"recipes": capabilities()}, ["/api/capabilities"])
    put("use-cases.json", read_json(ROOT / "scenarios/use-cases.json"), ["/api/use-cases"])

    selected = {entry["id"]: dict(entry, featured=True) for entry in collection["runs"]}
    jobs = []
    for entry in collection.get("experiments", []):
        identifier = entry["id"]
        if not IDENTIFIER.fullmatch(identifier):
            raise ValueError("Invalid selected comparison ID.")
        found = next((root / "experiments" / f"{identifier}.json" for root in sources
                      if (root / "experiments" / f"{identifier}.json").is_file()), None)
        if found is None:
            raise ValueError(f"Selected comparison is unavailable: {identifier}")
        job = read_json(found)
        jobs.append(job)
        manifest["experiments"].append({**entry, "scenario_id": job["request"]["scenario_id"], "planned": job["coverage"]["planned"]})
        put(f"experiments/{identifier}.json", job, [f"/api/experiments/{identifier}", f"/api/experiments/{identifier}/export"])
        for cell in job["cases"]:
            if cell.get("run_id"):
                selected.setdefault(cell["run_id"], {"id": cell["run_id"], "title": f"{cell['case_id']} · {cell['recipe_id']}",
                    "description": f"Recorded comparison case · {cell['variant_id']}", "featured": False})
    put("experiments.json", {"experiments": jobs}, ["/api/experiments"])

    for identifier, entry in selected.items():
        run = read_run(identifier)
        if run["scenario_id"] not in collection["scenarios"]:
            raise ValueError("A selected run refers to a scenario outside the reviewed collection.")
        serving = payloads[run["scenario_id"]]
        if retrieval.digest({"tables": serving["tables"], "metadata": serving.get("metadata", {})}) != run["provenance"]["data_hash"]:
            raise ValueError("Prepared serving data differs from a selected run; restore its recorded data.")
        if retrieval.digest(_evaluation(RunRequest(**run["request"]), evaluations.__getitem__)) != run["provenance"]["evaluation_hash"]:
            raise ValueError("Prepared annotations differ from a selected run; restore its recorded annotations.")
        entry.update(scenario_id=run["scenario_id"], operation=run["operation"], created_at=run["created_at"])
        manifest["runs"].append(entry)
        put(f"runs/{identifier}.json", run, [f"/api/runs/{identifier}", f"/api/runs/{identifier}/export"])
        for ref in set(references(run)):
            digest = ref.removeprefix("/api/inputs/")
            if not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError("Invalid input-artifact hash.")
            path = next((root / "inputs" / f"{digest}.json" for root in sources if (root / "inputs" / f"{digest}.json").is_file()), None)
            if path is None or sha256(path.read_bytes()) != digest:
                raise ValueError("A complete, hash-verified input artifact is required.")
            put(f"inputs/{digest}.json", read_json(path), [ref], raw=path.read_bytes())
        if entry["featured"]:
            # Prediction restoration requires its fitted artifacts; do not put
            # machine-bound fitting metadata inside an inline data package.
            original = export_run_bundle(run, include_data=run["operation"] != "predict",
                                         data_loader=payloads.__getitem__, evaluation_loader=evaluations.__getitem__)
            validate_bundle(original)
            bundle, changes = public_copy(original)
            bundle["provenance"]["content_hash"] = _content_hash(PortableBundle.model_validate(bundle))
            bundle["bundle_id"] = retrieval.digest({key: value for key, value in bundle.items() if key != "bundle_id"})
            validate_bundle(bundle)
            relative = f"bundles/{identifier}.json"
            put(relative, bundle, [f"/api/runs/{identifier}/bundle"])
            manifest["publication_changes"][relative] = {"redacted_fields": changes, "original_bundle_id": original["bundle_id"],
                "note": "Host locations redacted; content and bundle integrity hashes recomputed. Expected scientific outputs are unchanged."}
    put("notices.json", {"notice": (ROOT / "THIRD_PARTY_NOTICES.md").read_text(),
                        "license": (ROOT.parent / "LICENSE").read_text()}, ["/api/publication/notices"])
    (output / "manifest.json").write_bytes(encoded(manifest))
    verify(output)
    archive = output.with_suffix(".zip")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as target:
        for path in sorted(output.rglob("*.json")):
            target.write(path, path.relative_to(output).as_posix())
    print(json.dumps({"runs": len(selected), "comparisons": len(jobs), "files": len(manifest["files"]),
                      "archive": str(archive), "sha256": sha256(archive.read_bytes())}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("export")
    create.add_argument("--collection", type=Path, required=True)
    create.add_argument("--source", type=Path, action="append", required=True, help="Studio artifact directory containing runs.sqlite3; repeat for multiple sources.")
    create.add_argument("--output", type=Path, required=True)
    check = commands.add_parser("verify")
    check.add_argument("directory", type=Path)
    extract = commands.add_parser("unpack")
    extract.add_argument("archive", type=Path)
    extract.add_argument("--sha256", required=True)
    extract.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "export":
        export(args.collection, args.source, args.output)
    elif args.command == "verify":
        manifest = verify(args.directory)
        print(f"Verified {len(manifest['files'])} publication files.")
    else:
        if args.archive.stat().st_size > MAX_BYTES or sha256(args.archive.read_bytes()) != args.sha256:
            raise ValueError("Publication archive checksum mismatch or excessive size.")
        unpack(args.archive, args.output)


if __name__ == "__main__":
    main()
