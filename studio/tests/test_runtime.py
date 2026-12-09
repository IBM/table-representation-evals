"""Lifecycle regressions use synthetic inputs and real lightweight processes."""

from concurrent.futures import ThreadPoolExecutor
import asyncio
import copy
import json
import multiprocessing
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest.mock import Mock, patch

from api.data import DataUnavailable
from api import retrieval
from api.engine import Engine, ReplayConflict, runtime_files_identity
from api.main import create_app, wait_for_run
from api.models import RunRequest
from fastapi.testclient import TestClient
from fastapi import Response
from workers.processes import ModelPool, _terminate, allow_workers, stop_all_workers
from workers.structural import _exchange
from test_api import fixture, test_capabilities


def process_identity():
    return {"pid": os.getpid(), "group": os.getpgrp(), "interrupt_ignored": signal.getsignal(signal.SIGINT) == signal.SIG_IGN}


def block_worker():
    time.sleep(30)


def crash_worker():
    os._exit(7)


def leave_nested_worker_and_crash(path):
    heartbeat = str(path) + ".heartbeat"
    child = subprocess.Popen([sys.executable, "-c", "import pathlib,sys,time\np=pathlib.Path(sys.argv[1])\nwhile True:\n p.write_text(str(time.monotonic_ns()))\n time.sleep(.02)", heartbeat])
    Path(path).write_text(str(child.pid))
    deadline = time.monotonic() + 5
    while not Path(heartbeat).exists() and time.monotonic() < deadline:
        time.sleep(.01)
    os._exit(7)


class RunLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        patcher = patch("api.engine.capabilities", test_capabilities)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.engine = Engine(Path(self.temp.name), data_loader=lambda sid: fixture(sid), evaluation_loader=lambda sid: {})
        self.addCleanup(self.engine.close)
        self.request = RunRequest(scenario_id="grounded-analytics", operation="search", recipe_ids=["tfidf"], query="customer lamp", level="table")

    def test_shutdown_cancels_active_and_queued_runs_and_refuses_new_jobs(self):
        entered, release = threading.Event(), threading.Event()
        original = self.engine._search
        def blocked(*args):
            entered.set()
            release.wait(10)
            return original(*args)
        with patch.object(self.engine, "_search", blocked):
            runs = [self.engine.submit(self.request, force=True) for _ in range(6)]
            self.assertTrue(entered.wait(5))
            self.engine.close(wait=False)
            with self.assertRaisesRegex(DataUnavailable, "shutting down"):
                self.engine.submit(self.request)
            release.set()
            self.engine.close()
        self.assertEqual({self.engine.store.get(run["id"])["status"] for run in runs}, {"cancelled"})
        self.assertEqual(self.engine.events, {})

    def test_parallel_admission_never_exceeds_sixteen_runs(self):
        barrier, release = threading.Barrier(20), threading.Event()
        original = self.engine._identities
        def identities(*args):
            value = original(*args)
            barrier.wait(timeout=10)
            return value
        def submit(_):
            try:
                return self.engine.submit(self.request, force=True)
            except DataUnavailable:
                return None
        with patch.object(self.engine, "_assert_runtime_unchanged"), patch.object(self.engine, "_identities", identities), patch.object(self.engine, "_search", side_effect=lambda *args: release.wait(10)):
            try:
                with ThreadPoolExecutor(max_workers=20) as callers:
                    responses = list(callers.map(submit, range(20)))
                self.assertEqual(sum(result is not None for result in responses), 16)
                self.assertEqual(len(self.engine.events), 16)
            finally:
                self.engine.close(wait=False)
                release.set()
                self.engine.close()

    def test_shutdown_waits_for_synchronous_runs_to_persist_cancellation(self):
        entered, release = threading.Event(), threading.Event()
        original = self.engine._search
        def blocked(*args):
            entered.set()
            release.wait(10)
            return original(*args)
        with patch.object(self.engine, "_search", blocked), ThreadPoolExecutor(max_workers=2) as callers:
            running = callers.submit(self.engine.submit, self.request, True)
            self.assertTrue(entered.wait(5))
            closing = callers.submit(self.engine.close)
            self.assertFalse(closing.done())
            release.set()
            closing.result(timeout=10)
            self.assertEqual(running.result(timeout=1)["status"], "cancelled")

    def test_cancel_cannot_revert_a_completed_trace(self):
        run = self.engine.submit(self.request, wait=True)
        # Model the completion/admission cleanup window: event still registered,
        # but terminal results already committed by the worker.
        self.engine.events[run["id"]] = threading.Event()
        response = self.engine.cancel(run["id"])
        self.engine.events.pop(run["id"])
        self.assertEqual(response["status"], "completed")
        self.assertFalse(response["cancellation_requested"])
        self.assertEqual(self.engine.store.get(run["id"]), run)

    def test_ui_only_revision_change_preserves_cache_and_replay(self):
        original = self.engine.submit(self.request, wait=True)
        original_revision = original["provenance"]["benchmark"]["revision"]
        updated = dict(self.engine._benchmark, revision="ui-only-commit")
        with patch("api.engine.benchmark_identity", return_value=updated), patch(
                "api.engine._repository_state", return_value={"revision": "ui-only-commit", "dirty": False}):
            cached = self.engine.submit(self.request, wait=True)
            replayed = self.engine.replay(original["id"], wait=True)
        self.assertEqual(cached["execution"], "cached")
        self.assertEqual(cached["cached_from"], original["id"])
        self.assertEqual(cached["provenance"]["benchmark"]["revision"], "ui-only-commit")
        self.assertEqual(cached["provenance"]["studio"]["revision"], "ui-only-commit")
        self.assertEqual(replayed["status"], "completed")
        self.assertTrue(replayed["evidence"]["replay"]["task_outputs_equal"])
        self.assertEqual(original["provenance"]["benchmark"]["revision"], original_revision)
        self.assertEqual(self.engine.store.get(original["id"])["provenance"], original["provenance"])

    def test_core_content_change_requires_restart_and_invalidates_old_replay(self):
        original = self.engine.submit(self.request, wait=True)
        changed = dict(self.engine._benchmark, source_hash="new-core-content", revision="core-commit")
        with patch("api.engine.benchmark_identity", return_value=changed):
            with self.assertRaisesRegex(ReplayConflict, "Restart Studio"):
                self.engine.submit(self.request, wait=True)
            # Model a newly started engine using the new source and the same run store.
            self.engine._benchmark = changed
            computed = self.engine.submit(self.request, wait=True)
            self.assertEqual(computed["execution"], "computed")
            with self.assertRaisesRegex(ReplayConflict, "source code differs"):
                self.engine.replay(original["id"], wait=True)

    def test_legacy_trace_requires_its_original_checkout(self):
        original = self.engine.submit(self.request, wait=True)
        legacy = copy.deepcopy(original)
        legacy["schema_version"] = "1.0"
        legacy["provenance"]["benchmark"].pop("source_hash")
        self.engine.store.save(legacy, legacy["provenance"]["content_hash"])
        with self.assertRaisesRegex(ReplayConflict, "original archived checkout"):
            self.engine.replay(legacy["id"], wait=True)

    def test_runtime_edits_reject_cached_and_new_requests(self):
        self.engine.submit(self.request, wait=True)
        changed = dict(runtime_files_identity(), source_hash="edited-source")
        with patch("api.engine.runtime_files_identity", return_value=changed):
            with self.assertRaisesRegex(ReplayConflict, "Restart Studio"):
                self.engine.submit(self.request)

    def test_runtime_edit_during_execution_invalidates_evidence(self):
        original = self.engine._search
        actual = runtime_files_identity()
        current = dict(actual)
        def edit_after_search(*args):
            result = original(*args)
            current["specification_hash"] = "changed-manifest"
            return result
        with patch("api.engine.runtime_files_identity", side_effect=lambda: dict(current)), patch.object(self.engine, "_search", edit_after_search):
            run = self.engine.submit(self.request, wait=True)
        self.assertEqual(run["status"], "failed")
        self.assertFalse(run["provenance"]["execution_integrity"]["verified"])
        self.assertIsNone(self.engine.store.cached(run["provenance"]["content_hash"]))

    def test_replay_rejects_changed_calibration_even_when_winner_is_unchanged(self):
        request = self.request.model_copy(update={"policy": "task_aware"})
        payload = fixture(request.scenario_id)
        data_hash = retrieval.digest({"tables": payload["tables"], "metadata": payload.get("metadata", {})})
        calibration = {"grounded-analytics:table": {
            "calibration_identity": self.engine.calibration_identity(request, data_hash),
            "recipes": {"tfidf": {"quality": .5, "latency_ms": 2}}}}
        self.engine.calibration_path.write_text(json.dumps(calibration))
        run = self.engine.submit(request, wait=True)
        calibration["grounded-analytics:table"]["recipes"]["tfidf"]["quality"] = .6
        self.engine.calibration_path.write_text(json.dumps(calibration))
        with self.assertRaisesRegex(ReplayConflict, "calibration"):
            self.engine.replay(run["id"], wait=True)

    def test_corrupt_input_evidence_is_rejected_and_recomputation_repairs_it(self):
        metadata = {"inputs": [{"serialized_text": "customer lamp", "token_count_used": 3}]}
        result = retrieval.input_artifact(metadata, self.engine.artifact_root)
        artifact = result["inputs_artifact"]
        path = self.engine.artifact_root / "inputs" / f'{artifact["sha256"]}.json'
        with TestClient(create_app(self.engine)) as client:
            self.assertEqual(client.get(artifact["url"]).status_code, 200)
            path.write_text('{"inputs": ["changed"]}')
            self.assertEqual(client.get(artifact["url"]).status_code, 503)
            retrieval.input_artifact(metadata, self.engine.artifact_root)
            self.assertEqual(client.get(artifact["url"]).json()["inputs"], metadata["inputs"])

    def test_health_reports_restart_after_runtime_edit(self):
        changed = dict(runtime_files_identity(), source_hash="edited-source")
        with TestClient(create_app(self.engine)) as client, patch("api.engine.runtime_files_identity", return_value=changed), patch("api.main.capabilities", test_capabilities):
            response = client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "restart_required")


class WorkerLifecycleTests(unittest.TestCase):
    def setUp(self):
        allow_workers()
        self.addCleanup(allow_workers)
        self.addCleanup(stop_all_workers)

    def test_spawned_worker_ignores_terminal_interrupt_and_owns_its_group(self):
        pool = ModelPool()
        self.addCleanup(pool.shutdown)
        result = pool.call(process_identity, timeout=10)
        self.assertTrue(result["interrupt_ignored"])
        self.assertEqual(result["pid"], result["group"])
        pool.shutdown()
        with self.assertRaises(ProcessLookupError):
            os.kill(result["pid"], 0)

    def test_shutdown_before_process_group_initialization_stops_owned_process(self):
        process = multiprocessing.get_context("spawn").Process(target=block_worker)
        process.start()
        # The process has started but has not created its own process group.
        # Its declared future group ID must not suppress the terminate fallback.
        pool = types.SimpleNamespace(_processes={process.pid: process}, shutdown=lambda **kwargs: None)
        try:
            _terminate(pool, {process.pid})
            self.assertFalse(process.is_alive())
            self.assertEqual(process.exitcode, -signal.SIGTERM)
        finally:
            if process.is_alive():
                process.kill()
                process.join(timeout=5)

    def test_deadline_stops_worker_and_next_call_recovers(self):
        pool = ModelPool()
        self.addCleanup(pool.shutdown)
        first = pool.call(process_identity, timeout=10)
        with self.assertRaisesRegex(RuntimeError, "deadline"):
            pool.call(block_worker, timeout=.1)
        with self.assertRaises(ProcessLookupError):
            os.kill(first["pid"], 0)
        second = pool.call(process_identity, timeout=10)
        self.assertNotEqual(first["pid"], second["pid"])

    def test_crashed_worker_does_not_poison_later_runs(self):
        pool = ModelPool()
        self.addCleanup(pool.shutdown)
        with self.assertRaisesRegex(RuntimeError, "exited unexpectedly"):
            pool.call(crash_worker, timeout=10)
        self.assertTrue(pool.call(process_identity, timeout=10)["interrupt_ignored"])

    def test_crashed_leader_does_not_orphan_nested_worker(self):
        pool = ModelPool()
        self.addCleanup(pool.shutdown)
        with tempfile.TemporaryDirectory() as directory:
            pid_path = Path(directory) / "child.pid"
            with self.assertRaisesRegex(RuntimeError, "exited unexpectedly"):
                pool.call(leave_nested_worker_and_crash, str(pid_path), timeout=10)
            child_pid = int(pid_path.read_text())
            # Observe the child's own heartbeat, avoiding privileged process
            # inventory calls and OS-dependent orphan/zombie reaping delays.
            heartbeat = Path(str(pid_path) + ".heartbeat")
            first = heartbeat.read_text()
            time.sleep(.15)
            self.assertEqual(first, heartbeat.read_text())

    def test_shutdown_interrupts_active_model_call(self):
        pool = ModelPool()
        first = pool.call(process_identity, timeout=10)
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(pool.call, block_worker)
            stop_all_workers()
            with self.assertRaises(RuntimeError):
                future.result(timeout=5)
        with self.assertRaises(ProcessLookupError):
            os.kill(first["pid"], 0)
        with self.assertRaisesRegex(RuntimeError, "shutting down"):
            ModelPool().call(process_identity)

    def test_structural_deadline_covers_partial_response_and_blocked_write(self):
        # A ready stdout descriptor alone is insufficient: readline would hang
        # forever on a partial JSON response without a newline.
        for code, request in [("import sys,time; sys.stdout.write('{'); sys.stdout.flush(); time.sleep(30)", "{}"),
                              ("import time; time.sleep(30)", "x" * 1000000)]:
            with self.subTest(code=code):
                process = subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
                try:
                    os.set_blocking(process.stdin.fileno(), False)
                    os.set_blocking(process.stdout.fileno(), False)
                    with self.assertRaises(TimeoutError):
                        _exchange(process, request, .2)
                finally:
                    process.kill()
                    process.wait(timeout=5)
                    process.stdin.close()
                    process.stdout.close()


class WaitingRequestTests(unittest.IsolatedAsyncioTestCase):
    async def test_shutdown_cancels_waiting_run_and_returns_identifiable_503(self):
        engine = types.SimpleNamespace(cancel=Mock())
        with patch("api.main._pause", side_effect=asyncio.CancelledError):
            response = await wait_for_run(engine, {"id": "interrupted-run", "status": "running"}, Response(), True)
        self.assertEqual(response.status_code, 503)
        self.assertEqual(json.loads(response.body)["run_id"], "interrupted-run")
        engine.cancel.assert_called_once_with("interrupted-run")


if __name__ == "__main__":
    unittest.main()
