#!/usr/bin/env python3
"""Single entry point for reproducible setup, preparation, checks, and local serving."""

import argparse
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def run(args, *, env=None, serve=False):
    print("Running:", " ".join(map(str, args)), flush=True)
    if not serve:
        subprocess.run(list(map(str, args)), cwd=ROOT, env=env, check=True)
        return
    # Own the terminal interrupt; forward once to Uvicorn, whose lifespan closes
    # queued runs and model process groups. Workers do not receive terminal SIGINT.
    process = subprocess.Popen(list(map(str, args)), cwd=ROOT, env=env, start_new_session=True)
    try:
        returncode = process.wait()
    except KeyboardInterrupt:
        print("\nStopping TEmBed Studio…", flush=True)
        if process.poll() is None:
            process.send_signal(signal.SIGINT)
        try:
            process.wait(timeout=30)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            if process.poll() is None:
                process.terminate()
            try:
                process.wait(timeout=5)
            except (subprocess.TimeoutExpired, KeyboardInterrupt):
                if process.poll() is None:
                    process.kill()
                process.wait()
        return
    if returncode:
        raise subprocess.CalledProcessError(returncode, args)


def python_path():
    # Resolve before subprocesses change cwd to studio/ so a caller-relative
    # override behaves identically from the benchmark root and Studio directory.
    path = Path(os.environ.get("TEMBED_PYTHON", ROOT / ".venv/bin/python")).expanduser().absolute()
    if not path.exists():
        raise RuntimeError("Studio environment is missing. From the TEmBed root, run python3 studio/scripts/studio.py setup first.")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    setup = subs.add_parser("setup", help="Install locked dependencies and build the frontend.")
    setup.add_argument("--python", default=(ROOT / ".python-version").read_text().strip(),
                       help="Python version or interpreter path (defaults to Studio's tested .python-version).")
    setup.add_argument("--structural", action="store_true", help="Also create the isolated TARTE environment.")
    setup.add_argument("--generation", action="store_true", help="Also create the small isolated Mimesis environment for controlled examples.")
    prepare = subs.add_parser("prepare", help="Acquire pinned data/models and fit prediction artifacts.")
    prepare.add_argument("--offline", action="store_true")
    prepare.add_argument("--structural", action="store_true", help="Include TARTE and its 7.24 GB FastText artifact.")
    prepare.add_argument("--skip-training", action="store_true", help="Verify/acquire assets without refitting existing prediction artifacts.")
    prepare.add_argument("--dataset", action="append", help="Prepare only selected data packages, without acquiring model environments; repeat as needed.")
    check = subs.add_parser("check", help="Run source/data/unit checks; no network or model downloads.")
    check.add_argument("--models", action="store_true", help="Also run real encoder/native smoke checks.")
    check.add_argument("--structural", action="store_true", help="Also run a real TARTE smoke check.")
    evaluate = subs.add_parser("evaluate", help="Build development calibrations and held-out evidence for the declared demo slice.")
    evaluate.add_argument("--structural", action="store_true", help="Also evaluate real structural variants across the three BIRD domains.")
    serve = subs.add_parser("run", help="Serve the built Studio UI and API on localhost.")
    serve.add_argument("--port", type=int, default=8000)
    for action in (setup, prepare, check, evaluate, serve):
        action.add_argument("--development", action="store_true", help="Allow explicitly modified or alternate benchmark source; record development provenance.")
    args = parser.parse_args()
    if args.action == "setup" and ("/" in args.python or args.python.startswith(("~", "."))):
        args.python = str(Path(args.python).expanduser().absolute())
    if args.development:
        os.environ["TEMBED_DEVELOPMENT"] = "1"
    for name in ("TEMBED_BENCHMARK_ROOT", "TEMBED_STRUCTURAL_PYTHON", "TEMBED_GENERATION_PYTHON", "TEMBED_DATA_ROOT", "TEMBED_ARTIFACT_ROOT"):
        if os.environ.get(name):
            # Keep interpreter symlinks: resolving .venv/bin/python to its base
            # binary would silently discard the isolated environment.
            os.environ[name] = str(Path(os.environ[name]).expanduser().absolute())
    # Validate once before any setup, downloads, training, checks, or serving.
    # Bootstrap is read-only; the enclosing checkout supplies benchmark code.
    run([sys.executable, "scripts/bootstrap.py", "--check"])
    if args.action == "setup":
        uv = shutil.which("uv")
        if not uv:
            parser.error("Install uv, or create Python 3.12 environments and install the requirements locks manually.")
        environments = [(".venv", "requirements.lock")]
        if args.structural:
            environments.append((".venv-structural", "requirements-structural.lock"))
        if args.generation:
            environments.append((".venv-generation", "requirements-generation.lock"))
        for name, lock in environments:
            target = ROOT / name / "bin/python"
            if not target.exists():
                run([uv, "--cache-dir", "artifacts/cache/uv", "venv", "--python", args.python, name])
            configuration = ROOT / name / "pyvenv.cfg"
            if "include-system-site-packages = true" in configuration.read_text():
                configuration.write_text(configuration.read_text().replace("include-system-site-packages = true", "include-system-site-packages = false"))
            run([uv, "--cache-dir", "artifacts/cache/uv", "pip", "sync", "--python", target, "--require-hashes", lock])
        run(["npm", "ci", "--prefix", "ui"])
        run(["npm", "run", "build", "--prefix", "ui"])
        return
    python = python_path()
    if args.action == "prepare":
        if args.dataset:
            run([python, "scripts/prepare_data.py"] + [part for dataset in args.dataset for part in ("--dataset", dataset)] + (["--offline"] if args.offline else []))
            return
        run([python, "scripts/prepare_models.py", "--model", "all"] + (["--check"] if args.offline else []))
        run([python, "scripts/prepare_specialized_models.py", "--model", "all" if args.structural else "tabdpt"] + (["--offline"] if args.offline else []))
        run([python, "scripts/prepare_data.py"] + (["--offline"] if args.offline else []))
        if not args.skip_training:
            run([python, "scripts/train_prediction.py"])
    elif args.action == "check":
        run([python, "-m", "unittest", "discover", "-s", "tests", "-v"])
        if args.models:
            run([python, "scripts/check_workers.py"])
        if args.structural:
            run([python, "scripts/check_structure.py"])
    elif args.action == "evaluate":
        recipes = "tfidf,minilm,e5,granite"
        for scenario, levels in [("grounded-analytics", ["table", "column", "cell"]), ("catalog-matching", ["row"])]:
            for level in levels:
                base = [python, "-m", "api.evaluate", "--scenario", scenario, "--level", level, "--recipes", recipes]
                run(base + ["--split", "development", "--limit", "16"])
                run(base + ["--split", "evaluation", "--limit", "24"])
                run(base + ["--split", "evaluation", "--limit", "24", "--policy", "--budgets", "10,100"])
        run([python, "scripts/verify_prediction_evidence.py"])
        run([python, "scripts/evaluate_workflow.py"])
        if args.structural:
            run([python, "scripts/evaluate_structure.py"])
    else:
        if not (ROOT / "ui/dist/index.html").exists():
            parser.error("UI build is missing. From the TEmBed root, run npm run build --prefix studio/ui.")
        env = os.environ.copy()
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false", PYTHONFAULTHANDLER="1")
        print(f"TEmBed Studio: http://127.0.0.1:{args.port}", flush=True)
        run([python, "-m", "uvicorn", "api.main:app", "--host", "127.0.0.1", "--port", args.port,
             "--timeout-graceful-shutdown", "5"], env=env, serve=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130)
    except (RuntimeError, subprocess.CalledProcessError) as exc:
        raise SystemExit(str(exc))
