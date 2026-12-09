# Troubleshooting

Run commands below from the `studio/` directory in the TEmBed checkout. Keep the error text and failing command before retrying.

| Symptom | Recovery |
| --- | --- |
| `uv` or `npm` missing | Install the [requirements](requirements.md), ensure they are on `PATH`, and retry `setup`. |
| Missing environment/import | Run `python3 scripts/studio.py setup`; the launcher uses isolated Python 3.12 for the API. |
| XGBoost cannot load `libomp.dylib` on macOS | Install the OpenMP system runtime with `brew install libomp`, then rerun the failed check or fitting command. Python environment installation alone does not supply this system library. |
| Modified or invalid benchmark source | Run `python3 scripts/bootstrap.py --check` and inspect `git -C .. status`. Preserve relevant edits for review; use `--development` explicitly for development runs. Release evidence requires clean relevant source. Studio UI/docs edits and ignored preparation outputs do not make the benchmark dirty. |
| Plain ZIP or standalone Studio folder cannot verify source | Obtain a full TEmBed Git checkout including `studio/`; keep the enclosing benchmark directories and Git metadata. |
| UI build missing | Run `npm ci --prefix ui` and `npm run build --prefix ui`. |
| Download/hash failure | Check the source URL in the manifest and retry when reachable. Do not change the expected hash merely to accept different bytes. |
| Model/scenario unavailable | Run `prepare`, or `prepare --structural` for TARTE. Offline mode only verifies present assets. |
| First request slow | Workers load checkpoints once and reuse them. TARTE additionally loads a 7.24 GB FastText artifact. |
| TARTE cannot start | Check free memory, `.venv-structural/bin/python --version`, and `python3 scripts/studio.py check --structural`. Keep environments separate. |
| No feasible measured budget plan | Run `evaluate` locally. A budget below every measured recipe is infeasible; increase it or inspect an unbudgeted comparison. |
| Replay/prediction identity drift | Preserve old evidence, restore its exact inputs or regenerate preparation/fitting and start a new run. Do not relabel changed inputs as reproduced. |
| Port occupied | Stop the previous process or run `python3 scripts/studio.py run --port 8001`. Vite's development proxy still expects API port 8000. |
| Legacy trace cannot replay | Preserve the original export and replay it in the archived standalone checkout. Schema 1.0 traces cannot acquire the new source identity by editing their metadata. See [migration](migration.md). |
| Artifact tests skipped | Prepare the real data/fitted artifacts and rerun checks. A skip is not a passed model experiment. |

## Report a problem

Report Studio bugs in the [TEmBed issue tracker](https://github.com/IBM/table-representation-evals/issues). Include the command/error, expected and actual behavior, repository commit, source-check output, OS/architecture, runtime versions, available memory, and standard/structural configuration.

Remove usernames, private paths, credentials, and sensitive rows before sharing logs or exported runs. Use [private security reporting](security.md) for vulnerabilities.
