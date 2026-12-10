"""Resolve and fingerprint the benchmark source enclosing the optional Studio app."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import subprocess


STUDIO_ROOT = Path(__file__).resolve().parents[2]
# Source consumed by the benchmark, including its adapters, configuration and
# checked-in dataset annotations. UI/docs/artifacts are separate components.
BENCHMARK_PATHS = (
    "benchmark_src", "approaches", "configs", "run_experiments.py", "run.sh",
    "reqs_benchmark.txt", "pyproject.toml", ".gitmodules", "ContextAwareJoin",
)
SOURCE_EXCLUDES = (":(exclude,glob)**/*.md", ":(exclude,glob)**/*.rst")


class SourceError(RuntimeError):
    """The checkout cannot satisfy the requested source contract."""


def git(root: Path, *args: str) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(root), *args], text=True, stderr=subprocess.PIPE
        ).rstrip("\n")
    except (OSError, subprocess.CalledProcessError) as exc:
        raise SourceError(f"Cannot inspect Git source at {root}: {exc}") from exc


def source_dirty(root: Path, paths: tuple[str, ...]) -> bool:
    if git(root, "status", "--porcelain", "--untracked-files=all",
           "--ignore-submodules=dirty", "--", *paths, *SOURCE_EXCLUDES):
        return True
    # Apply the same documentation exclusions inside initialized dependencies.
    for entry in git(root, "ls-files", "--stage", "-z", "--", *paths, *SOURCE_EXCLUDES).split("\0"):
        if not entry:
            continue
        meta, name = entry.split("\t", 1)
        child = root / name
        if meta.startswith("160000 ") and (child / ".git").exists() and source_dirty(child, (".",)):
            return True
    return False


def source_fingerprint(root: Path, paths: tuple[str, ...]) -> str:
    """Hash working source bytes and names, independent of commits or location.

    Git supplies the source inventory so ignored caches/weights are excluded.
    An optional uninitialized submodule is identified by its gitlink. Initialized
    clean submodules have the same identity; development modifications are
    fingerprinted recursively rather than hidden behind the recorded gitlink.
    """
    tracked = {}
    for entry in git(root, "ls-files", "--stage", "-z", "--", *paths, *SOURCE_EXCLUDES).split("\0"):
        if not entry:
            continue
        meta, name = entry.split("\t", 1)
        mode, revision, stage = meta.split()
        if stage != "0":
            raise SourceError(f"Resolve the source merge conflict before running Studio: {name}")
        tracked[name] = (mode, revision)
    untracked = git(root, "ls-files", "--others", "--exclude-standard", "-z", "--", *paths, *SOURCE_EXCLUDES).split("\0")
    names = sorted(set(tracked) | {name for name in untracked if name})
    if not names:
        raise SourceError(f"No benchmark source files found at {root}.")
    digest = hashlib.sha256()
    for name in names:
        path = root / name
        mode, revision = tracked.get(name, ("100644", ""))
        if path.is_symlink():
            mode = "120000"
        elif mode != "160000" and path.is_file():
            mode = "100755" if path.stat().st_mode & 0o111 else "100644"
        digest.update(name.encode() + b"\0" + mode.encode() + b"\0")
        if mode == "160000":
            if (path / ".git").exists():
                revision = git(path, "rev-parse", "HEAD")
                if source_dirty(path, (".",)):
                    revision += ":" + source_fingerprint(path, (".",))
            digest.update(revision.encode())
        elif path.is_symlink():
            digest.update(os.readlink(path).encode())
        elif path.is_file():
            # Include a file digest to avoid ambiguous concatenation boundaries.
            with path.open("rb") as stream:
                digest.update(hashlib.file_digest(stream, "sha256").digest())
        elif name in tracked:
            digest.update(b"<deleted>")
        else:
            raise SourceError(f"Source file disappeared while computing identity: {path}")
        digest.update(b"\0")
    return digest.hexdigest()


@dataclass(frozen=True)
class BenchmarkSource:
    root: str
    repository_url: str
    revision: str
    source_hash: str
    dirty: bool
    development_override: bool
    adapter_version: str


def resolve_source(*, studio_root: Path = STUDIO_ROOT, development: bool = False) -> BenchmarkSource:
    studio_root = studio_root.resolve()
    try:
        contract = json.loads((studio_root / "benchmark-source.json").read_text())
    except (OSError, ValueError) as exc:
        raise SourceError(f"Cannot read Studio's benchmark-source.json: {exc}") from exc
    if contract.get("schema_version") != 2 or contract.get("path") != "..":
        raise SourceError("Expected benchmark-source.json schema 2 with path '..'.")
    if not contract.get("url") or not contract.get("adapter_version"):
        raise SourceError("Source contract must declare its repository URL and adapter version.")
    override = os.environ.get("TEMBED_BENCHMARK_ROOT")
    if override and not development:
        raise SourceError("TEMBED_BENCHMARK_ROOT requires explicit development mode.")
    root = Path(override).expanduser().resolve() if override else studio_root.parent
    if not root.is_dir() or not (root / ".git").exists():
        raise SourceError(f"Benchmark source is not a Git checkout at {root}. Clone TEmBed and run its studio/ extension.")
    if Path(git(root, "rev-parse", "--show-toplevel")).resolve() != root:
        raise SourceError(f"Expected the benchmark repository root at {root}.")
    for required in ("benchmark_src", "configs", "approaches", "run_experiments.py"):
        if not (root / required).exists():
            raise SourceError(f"Benchmark source is missing {required}.")
    revision = git(root, "rev-parse", "HEAD")
    dirty = source_dirty(root, BENCHMARK_PATHS)
    if dirty and not development:
        raise SourceError("Benchmark source is modified. Use development mode explicitly or restore a clean benchmark checkout.")
    return BenchmarkSource(
        root=str(root), repository_url=contract["url"], revision=revision,
        source_hash=source_fingerprint(root, BENCHMARK_PATHS), dirty=dirty,
        development_override=bool(override), adapter_version=contract["adapter_version"],
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", action="store_true", help="Allow an explicit source override or modified benchmark checkout.")
    args = parser.parse_args()
    try:
        print(json.dumps(asdict(resolve_source(development=args.development)), indent=2))
    except SourceError as exc:
        parser.exit(1, f"Source check failed: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
