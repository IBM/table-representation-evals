"""SQLite-backed run records with atomic writes and immutable completed traces."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import sqlite3


class RunStore:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, cache_key TEXT, created_at TEXT NOT NULL, status TEXT NOT NULL, payload TEXT NOT NULL)")
            db.execute("CREATE INDEX IF NOT EXISTS runs_cache ON runs(cache_key,status)")

    def connect(self):
        return sqlite3.connect(self.path, timeout=30)

    def save(self, run: dict, cache_key: str | None = None):
        encoded = json.dumps(run, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        with self.connect() as db:
            db.execute("INSERT INTO runs (id,cache_key,created_at,status,payload) VALUES (?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET cache_key=COALESCE(excluded.cache_key,runs.cache_key),status=excluded.status,payload=excluded.payload",
                       (run["id"], cache_key, run["created_at"], run["status"], encoded))

    def get(self, run_id: str) -> dict | None:
        with self.connect() as db:
            row = db.execute("SELECT payload FROM runs WHERE id=?", (run_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def cached(self, cache_key: str) -> dict | None:
        with self.connect() as db:
            row = db.execute("SELECT payload FROM runs WHERE cache_key=? AND status='completed' ORDER BY created_at DESC LIMIT 1", (cache_key,)).fetchone()
        return json.loads(row[0]) if row else None

    def recent(self, limit: int = 20) -> list[dict]:
        with self.connect() as db:
            rows = db.execute("SELECT payload FROM runs ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
        return [json.loads(row[0]) for row in rows]

    def request_cancellation(self, run_id: str, *, active: bool) -> dict:
        # Read/update inside one transaction: a completion written between an
        # earlier API read and cancellation must never be reverted to running.
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT payload FROM runs WHERE id=?", (run_id,)).fetchone()
            if row is None:
                raise KeyError(run_id)
            run = json.loads(row[0])
            pending = active and run["status"] in {"queued", "running"}
            run.update(cancellation_requested=pending, cancellation_note="Cancellation is cooperative between bounded work phases.")
            if pending:
                run["progress"]["phase"] = "cancellation requested"
                db.execute("UPDATE runs SET payload=? WHERE id=?", (json.dumps(run, allow_nan=False), run_id))
        return run

    def recover_interrupted(self):
        """A previous process cannot still be executing these local jobs."""
        with self.connect() as db:
            rows = db.execute("SELECT payload FROM runs WHERE status IN ('queued','running')").fetchall()
        for row in rows:
            run = json.loads(row[0])
            pid = run.get("executor_pid")
            if not pid:
                continue  # Legacy ownership is unknown; do not disrupt another process.
            try:
                os.kill(pid, 0)
                continue
            except PermissionError:
                continue
            except ProcessLookupError:
                pass
            run["status"] = "failed"
            run["errors"].append({"message": "The local server restarted before this run completed."})
            run["progress"]["phase"] = "interrupted"
            self.save(run)
