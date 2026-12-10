# Demo runbook

Start with an application question and follow one dataset through a reviewed plan, comparison, explanation, and reusable evidence. The task-family overview below provides a second route for broader exploration. For a first installation, follow [installation](installation.md); for an untimed introduction, see [Getting Started](getting-started.md).

## First two minutes on the public page

Keep one question on screen: find a particular flight’s scheduled and actual departure times. Explain the purpose before introducing model names. The public page shows precomputed results; the local application executes new experiments.

| Time | Show | Explain |
| --- | --- | --- |
| 0:00–0:20 | Three goal cards, then the flight example | Studio helps choose methods for a concrete data task by connecting comparisons to inspectable evidence. |
| 0:20–0:45 | The linked workflow map | Whole-table discovery finds a dataset. Column and value searches both use that dataset. Tasks, representation levels, and methods are separate choices. |
| 0:45–1:10 | Select the table, column, and value nodes | This recorded run uses Granite, E5, and TF-IDF. It finds the table target first, a column target third, and misses the annotated value target in the returned list. |
| 1:10–1:30 | Open N627AE in the value ranking | Inspect the original record to connect the aircraft, route, date, and times. Partial annotations do not certify a full answer. |
| 1:30–1:50 | Open **Next investigation: Challenge the flight relationships** | A separate structural test asks whether moving destinations between flights changes the facts. The recorded count changes from six to four. |
| 1:50–2:00 | Show the comparison and local-installation actions | Compare methods across more cases, inspect inputs, and keep reproducible evidence. Bring your own data to local Studio. |

Call model alternatives **methods** and connected tasks a **workflow**. Explain “recipe” once as the legacy trace name for a method plus its settings. The flight workflow uses three retrieval tasks and representation levels; it does not automatically compose the other task families or generate a verified natural-language answer.

For a video, hold each task map or result long enough to read it. Use a visible fork from the selected table to columns and values. Avoid narrating a sequential column-to-value dependency. Present the structural challenge as a new investigation, with its own question and evidence. Keep installation, source hashes, and reproduction prerequisites in the detailed walkthrough.

## Start the local application

From the TEmBed repository root, verify the prepared assets and start Studio:

```sh
python3 studio/scripts/studio.py prepare --offline --skip-training
python3 studio/scripts/studio.py check --models
python3 studio/scripts/studio.py run
```

Open <http://127.0.0.1:8000/>. Add `--structural` to the first two commands if TARTE is installed. Offline preparation verifies existing files; missing assets require an online preparation run.

Run one example in each desired scenario to load its workers and indexes. TARTE also loads a large FastText file. Keep cold-start and warm timings distinct when comparing performance. Inspect `/api/health` and `/api/capabilities` for unavailable data or models. Run `python3 studio/scripts/studio.py evaluate` beforehand if the tour includes measured-budget selection; add `--structural` for the optional structural study.

## Five-minute application journey

Use a prepared record example or compatible CSV sources whose provenance and judgments you can explain. Prepare the files and warm the intended methods before presenting; these holds are presentation time, not inference measurements. If importing, keep the imported package selected for the comparison and subsequent case inspection.

| Time | Interaction | Practical payoff |
| --- | --- | --- |
| 0:00–0:30 | Open an actual saved ranking with its source record and judgments | Ask whether the application needs the same entity or related content. A source-judged non-match can be a useful neighbor for a different task. |
| 0:30–1:00 | Start from **Find corresponding records** and describe the intended outcome | Review identity, similarity, and substitution before choosing a model. |
| 1:00–1:45 | Map compatible CSV identifiers/features and review labels/splits, or bind a prepared example | See annotation coverage and protocol limits before interpreting quality. Unjudged pairs remain unknown. |
| 1:45–2:20 | Inspect the no-relevant-labels branch, then review the intended task and save a named scenario | Missing evidence permits exploration; supported judgments permit evaluation. The scenario reuses the shared task implementation. |
| 2:20–3:25 | Preview a small shared-case comparison and run two available methods | Inspect every cell status, the scored denominator, paired differences, and measured costs. State the observed outcome, including a tie. |
| 3:25–4:00 | Open one case through the report and inspect its records and model input | Explain a real disagreement or limitation hidden by an aggregate. Do not invent a failure or treat unknown labels as negatives. |
| 4:00–5:00 | Export a report or supported portable run and inspect reproduction; show the TEmBed handoff where supported | Keep the evidence usable beyond this session. Explicitly include data when appropriate and distinguish a reproduced result from a configuration for a future benchmark run. |

The public DBLP–ACM mapping supports the upstream handoff. An arbitrary imported package does not acquire that mapping automatically. If switching to the public mapping, explain the change and the full upstream protocol; do not present its configuration as equivalent to the imported Studio run. See [benchmark transfer](benchmark-bridge.md).

A small comparison can justify the next experiment or show no observed benefit from changing a method. It does not establish a universal winner. For a constructed-data follow-up, use [controlled examples](generated-examples.md) to change one declared assumption while keeping real-data and synthetic evidence separate.

## Task-family overview

| Time | Interaction | What to notice |
| --- | --- | --- |
| 0:00–0:30 | Show the three tasks; briefly open the representation primer | A representation preserves some information for a task. The primer uses clearly marked teaching examples. |
| 0:30–1:35 | **Find the right data**: execute a guided query, inspect table/column/value scope, then enter a fresh phrase | Inspect actual candidates and model inputs. A truncated input can contain less information than the visible table. Labels for a guided query do not automatically apply to an edited query. |
| 1:35–2:35 | Switch to **Challenge**; reorder whole records, then shuffle a varying column; compare available exact, semantic, and TARTE recipes | Reordering records preserves associations. Moving individual values can change them. Exact equality, model similarity, and a read-only count answer different questions. |
| 2:35–3:30 | **Match the same product**: retrieve candidates for a listing, compare attributes, and inspect annotations | Similar descriptions can denote different products. Scores are not identity probabilities, and unannotated pairs remain unknown. |
| 3:30–4:25 | **Predict a value**: compare the three pipelines on a held-out diamond, inspect aggregate RMSE, then edit carat | The target is excluded from model inputs. An edited record has no observed price, so its prediction has no measured error. |
| 4:25–5:00 | Inspect selection and cost evidence, export the recipe and trace, then replay | The saved experiment identifies data, source, checkpoint, preprocessing, candidate scope, and cache state. Results describe the declared workload and machine. |

Use the observed outcome, including ties or failures; no recipe is guaranteed to win every case. The analytics selector includes airline, publishing, and shipping data. Opening explanations or the primer preserves the current experiment.

## Inspect the same experiment more closely

Open **Inspect evidence** to examine serialized text and token coverage, candidate IDs and source coordinates, annotation scope, transformation seeds and changed cells, preprocessing and split identity, development selection, and phase timings. A tiny positive structural triplet margin is a strict triplet pass, not a robust integrity certificate. An unchanged count for one query does not establish whole-table equality.

Change recipes, header/value serialization, candidate source restriction, or the measured warm budget to explore their effect. A budget constrains selection using local measurements; it is not an end-to-end deadline. See the [scenario briefs](../scenarios/README.md) for task-specific interpretation.

## Replay and recovery

- **Replay** recomputes the saved request after checking compatible provenance. Submitting an identical request can instead produce a **Cached** result. Both states are explicit.
- **Cancel** is cooperative: an in-flight native model call may finish before cancellation completes.
- If a worker fails, inspect its trace and error. Restart the server to reset workers. Run history remains in `studio/artifacts/studio/runs.sqlite3`, or the configured artifact location.
- For missing or invalid assets, run the relevant preparation command with network access, then restart. Check the tour with networking disabled before relying on offline operation.
- For source drift, follow the reported preparation or replay guidance. Deliberate source experiments require explicit development mode; bootstrap does not discard changes. See [troubleshooting](troubleshooting.md) and [migration](migration.md).
