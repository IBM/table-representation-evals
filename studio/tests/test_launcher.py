"""The optional launcher keeps source validation and paths independent of cwd."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts import studio


class LauncherTests(unittest.TestCase):
    def test_commands_execute_from_studio_without_changing_caller_directory(self):
        original = Path.cwd()
        with patch("scripts.studio.subprocess.run") as child:
            studio.run([sys.executable, "scripts/prepare_data.py", "--offline"])
        self.assertEqual(child.call_args.kwargs["cwd"], studio.ROOT)
        self.assertEqual(Path.cwd(), original)

    def test_interpreter_override_preserves_virtual_environment_symlink(self):
        with tempfile.TemporaryDirectory() as folder:
            interpreter = Path(folder) / "venv/bin/python"
            interpreter.parent.mkdir(parents=True)
            interpreter.symlink_to(sys.executable)
            with patch.dict(os.environ, {"TEMBED_PYTHON": str(interpreter)}):
                self.assertEqual(studio.python_path(), interpreter.absolute())

    def test_source_failure_stops_preparation_before_artifact_work(self):
        failure = subprocess.CalledProcessError(1, ["bootstrap"])
        with patch.object(sys, "argv", ["studio.py", "prepare"]), patch.object(studio, "run", side_effect=failure) as run:
            with self.assertRaises(subprocess.CalledProcessError):
                studio.main()
        self.assertEqual(run.call_count, 1)
        self.assertEqual(run.call_args.args[0][1:], ["scripts/bootstrap.py", "--check"])

    def test_setup_resolves_caller_relative_interpreter_before_switching_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / ".python-version").write_text("3.12.12\n")
            (root / ".venv").mkdir()
            (root / ".venv/pyvenv.cfg").write_text("include-system-site-packages = false\n")
            with patch.object(studio, "ROOT", root), patch.object(sys, "argv", ["studio.py", "setup", "--python", "./custom-python"]), patch.object(studio.shutil, "which", return_value="/test/uv"), patch.object(studio, "run") as run:
                studio.main()
            commands = [call.args[0] for call in run.call_args_list]
            self.assertIn(["/test/uv", "--cache-dir", "artifacts/cache/uv", "venv", "--python", str(Path("./custom-python").absolute()), ".venv"], commands)

    def test_development_and_relative_overrides_reach_children(self):
        overrides = {
            "TEMBED_BENCHMARK_ROOT": "../alternate-benchmark",
            "TEMBED_DATA_ROOT": "local-data",
            "TEMBED_ARTIFACT_ROOT": "local-artifacts",
            "TEMBED_STRUCTURAL_PYTHON": "structural-env/bin/python",
        }
        with patch.dict(os.environ, overrides), patch.object(sys, "argv", ["studio.py", "prepare", "--offline", "--skip-training", "--development"]), patch.object(studio, "python_path", return_value=Path(sys.executable)), patch.object(studio, "run") as run:
            studio.main()
            self.assertEqual(os.environ["TEMBED_DEVELOPMENT"], "1")
            for name, value in overrides.items():
                self.assertEqual(os.environ[name], str(Path(value).absolute()))
            commands = [call.args[0] for call in run.call_args_list]
            self.assertIn([Path(sys.executable), "scripts/prepare_data.py", "--offline"], commands)
            self.assertFalse(any("scripts/train_prediction.py" in command for command in commands))


if __name__ == "__main__":
    unittest.main()
