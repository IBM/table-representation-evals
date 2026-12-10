# Static public demo

The static edition publishes real, saved Studio experiments as an interactive site. It needs only a static web host, including GitHub Pages: no Python service, database, model weights, credentials, or inference server runs in production. The ordinary local Studio remains available for new experiments.

## What visitors can explore

The site uses Studio's result, evidence, and comparison renderers. A publication can include all prepared task families and multiple recorded examples per task, including structural transformations and prediction feature edits. Visitors can inspect ranked sources, original and transformed tables, exact structural witnesses, prediction distributions and observed targets, measured recipe-selection evidence, and complete comparison reports. Comparison filters, paired outcomes, case drill-down, and trace downloads remain interactive. Every comparison case with a recorded run includes that run's evidence.

Source browsing contains the bounded serving slice used by the selected experiments. Full corpus input artifacts, annotations, source manifests, traces, comparison reports, and featured experiments' portable bundles are downloadable. Query-string links preserve the selected scenario, run, or comparison and work on reload under a repository subpath.

Persistent **Precomputed** labels explain that scores, predictions, timings, and cache states describe earlier executions. Selecting an example or filtering a report never computes a new research result. The learning lab's synthetic browser calculations are identified separately. New questions, imports, plans, transformations, model fitting, and new comparisons require local Studio. Recorded edits retain their original unknown-target semantics.

## Prepare a publication

Export from a prepared Studio checkout with the data and annotations used by the saved runs. Choose the scenarios, featured runs, and complete comparison reports explicitly. Do not publish an entire local run database. Store the collection specification and generated output in ignored local storage, not source Git.

For example, create `studio/artifacts/publication-collection.json` with this shape, substituting actual saved IDs:

```json
{
  "title": "TEmBed Studio public demo",
  "description": "Recorded experiments with inspectable evidence.",
  "scenarios": ["grounded-analytics"],
  "runs": [
    {
      "id": "SAVED_RUN_ID",
      "title": "Find the right flight facts",
      "description": "Inspect the recorded table, column, and value search."
    }
  ],
  "experiments": [
    {
      "id": "SAVED_COMPARISON_ID",
      "title": "Compare the same airline questions"
    }
  ]
}
```

Include at least one featured run for each selected scenario. Run from the repository root:

```sh
studio/.venv/bin/python studio/scripts/static_demo.py export \
  --collection studio/artifacts/publication-collection.json \
  --source studio/artifacts/studio \
  --output studio/artifacts/static-demo
```

`--source` is the artifact directory containing `runs.sqlite3`, `experiments/`, and `inputs/`; repeat it to collect evidence from multiple local histories. The output directory must be empty. The exporter includes every recorded comparison cell automatically, verifies each run's serving-data and evaluation identities, and requires complete hash-verified model-input artifacts. The serving slice is bounded to 20,000 rows per table. Use a new output directory when updating a collection.

The command writes a manifest, allowlisted JSON resources, and a sibling ZIP, then prints the ZIP's SHA-256. The manifest records each file's size and checksum, publication time, routes, and public-copy transformations. It preserves original recorded dates and execution metadata, rather than treating export time as computation time.

Local filesystem locations and process IDs are removed from public copies. Scores, labels, model inputs, source identities, and original recorded scientific content hashes remain unchanged. Portable bundle integrity hashes are recomputed after location redaction, with original bundle identities recorded in the manifest. Prediction bundles omit inline fitting metadata and require their dataset-specific fitted artifacts locally. Fixed-recipe retrieval and structural bundles support the existing [fresh-process reproduction contract](benchmark-bridge.md); task-aware selection also requires its calibration environment.

Review the selected data, free-text fields, provenance, and third-party terms before publishing. The exporter rejects unreviewed host paths and missing evidence; it does not determine redistribution rights or detect every possible private value. Publication includes source records and annotations, so selecting private imported data is not appropriate for a public collection. [Third-party notices](../THIRD_PARTY_NOTICES.md) and the software license ship with the site. Downloaded models, fitted pipelines, caches, and SQLite databases do not.

## Build and preview

Building an already exported collection needs Node/npm and Python's standard library; it does not need the Studio Python environment or model assets.

```sh
python3 studio/scripts/static_demo.py verify studio/artifacts/static-demo
npm ci --prefix studio/ui
npm test --prefix studio/ui
npm run build:static --prefix studio/ui
python3 -m http.server 8080 --directory studio/ui/dist-static
```

Open `http://127.0.0.1:8080/`. Serve over HTTP locally or HTTPS publicly; opening `index.html` directly does not support the browser's fetch and checksum APIs. The static site uses relative asset paths, so the same build works at `/` or `/repository-name/` without a router fallback. Production requests are static GETs; the API adapter refuses mutation requests.

Set `STUDIO_DEMO_DATA` to use a different exported directory. Set `STUDIO_VERIFY_PYTHON` if the standard-library verifier needs a different interpreter. `VITE_STUDIO_SOURCE_URL` sets the GitHub source directory used by documentation links; it defaults to `https://github.com/IBM/table-representation-evals/blob/main/studio`. The deployment workflow pins these links to the built source revision. The interactive learning lab is bundled locally; optional text-documentation links open GitHub.

The output is `studio/ui/dist-static/`, including `.nojekyll`. The usual `npm run build --prefix studio/ui` continues to produce the API-backed application in `studio/ui/dist/`.

## Deploy with GitHub Pages

The repository includes [Publish static Studio demo](../../.github/workflows/studio-pages.yml). It builds from source plus one reviewed evidence archive; it does not run experiments in CI. The project URL for this repository is **https://ibm.github.io/table-representation-evals/** unless a custom domain is configured.

1. Put the ZIP at a stable public HTTPS URL, such as a GitHub release asset. Keep its printed SHA-256 with the publication record.
2. In the repository's **Settings → Pages**, choose **GitHub Actions** as the publishing source. Permit the intended deployment tag or branch in the `github-pages` environment's deployment policy.
3. Update `studio/ui/static-publication.json` with the reviewed archive URL and SHA-256, then commit and push the source changes.
4. Create and push a new `studio-demo-*` tag at that reviewed source commit. The tag starts the build and deployment. For example:

```sh
git tag -a studio-demo-YYYY-MM-DD -m "Publish the precomputed Studio demo"
git push origin refs/tags/studio-demo-YYYY-MM-DD
```

A tag-triggered deployment works while Studio is on a feature branch; it does not merge that branch into `main`. Do not move an existing publication tag. Use a new tag for later editions. The evidence release can use a separate `studio-evidence-*` tag so its archive is available before the deployment tag is pushed. Archive content lives in release assets, not source Git.

Once the workflow also exists on the default branch, **Actions → Publish static Studio demo → Run workflow** provides an alternative: select the reviewed branch and supply `snapshot_url` and `snapshot_sha256`. GitHub requires the workflow to exist on the default branch for manual dispatch; selecting another branch does not remove that requirement.

The workflow verifies the archive checksum, rejects unsafe ZIP paths and excessive sizes, checks all published file hashes and case/input references, runs publication and frontend tests, builds the static site, and uploads the Pages artifact. Documentation links point to the deployed source revision. The deploy job uses the `github-pages` environment and the minimum Pages/OIDC permissions. It has no model-download step. Pushing an ordinary source branch alone does not replace the published evidence.

Publishing the ZIP makes its complete contents public. GitHub Pages configuration and release publication are separate from local export/build. See GitHub's [custom Pages workflow documentation](https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages) and [manual dispatch requirements](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/manually-run-a-workflow).

To verify a downloaded archive locally:

```sh
python3 studio/scripts/static_demo.py unpack static-demo.zip \
  --sha256 REVIEWED_SHA256 --output studio/artifacts/verified-demo
```

## Verify the browser experience

Run the focused standard-library tests without model dependencies:

```sh
python3 -m unittest discover -s studio/tests -p test_static_demo.py
```

With Playwright and Chromium installed, serve the built site and run:

```sh
python studio/ui/tests/browser_static.py \
  --base-url http://127.0.0.1:8080/ \
  --output studio/artifacts/static-browser-check
```

The browser check covers the five prepared scenarios, all featured runs and complete reports in the collection, source inspection, prediction target semantics, downloads, reloadable deep links, the learning lab, narrow layouts, and invalid-link recovery. It verifies all evidence files against the manifest and fails on API requests, runtime requests to external hosts, JavaScript errors, or failed resources. Test a repository subpath as well as the site root before deployment. Keep generated screenshots and reports in ignored storage.
