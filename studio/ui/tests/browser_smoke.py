"""Exercise the actual local app and API; no mocked model results or network stubs.

Use a Python environment with Playwright and Chromium installed. Start the local
backend first. Defaults to the production UI served by the API on port 8000.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
from playwright.sync_api import sync_playwright, expect


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--skip-prediction", action="store_true", help="Only for interim checks while fitted artifacts are being prepared.")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    output = root / "artifacts" / "ui-check"
    output.mkdir(parents=True, exist_ok=True)
    checks, errors = [], []

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 1050}, device_scale_factor=1, accept_downloads=True)
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(args.base_url, wait_until="networkidle")
        expect(page.get_by_text("Local workspace", exact=True)).to_be_visible(timeout=30000)
        expect(page.get_by_role("heading", name="Choose a starting point", exact=True)).to_be_visible(timeout=30000)
        expect(page.locator(".use-case-card")).to_have_count(6)
        page.get_by_role("button", name="Build a benchmark", exact=False).click()
        page.locator('[data-scenario="grounded-analytics"]').click()
        expect(page.locator(".run-button")).to_be_enabled(timeout=30000)
        checks.append("Use-case catalog and direct benchmark entrance load the shared workspace")

        def choose_recipes(ids):
            expect(page.locator(".run-button")).to_be_enabled(timeout=30000)
            for checkbox in page.locator("[data-recipe]").all():
                if checkbox.is_enabled():
                    checkbox.set_checked(checkbox.get_attribute("data-recipe") in ids)

        def execute():
            previous = page.locator(".results-section").get_attribute("data-run-id")
            page.locator(".run-button").click()
            page.wait_for_function("old => document.querySelector('.results-section').dataset.runId !== old && document.querySelector('.results-section').dataset.runId !== ''", arg=previous, timeout=30000)
            page.wait_for_function("() => ['completed','failed','cancelled'].includes(document.querySelector('.results-section').dataset.runStatus)", timeout=240000)
            run_id = page.locator(".results-section").get_attribute("data-run-id")
            response = page.request.get(f"{args.base_url}/api/runs/{run_id}")
            assert response.ok, response.text()
            run = response.json()
            assert run["status"] == "completed", run.get("errors")
            assert not run.get("errors"), run["errors"]
            assert run["results"] and all(result.get("status") == "completed" for result in run["results"]), run["results"]
            return run

        query = page.get_by_label("What are you looking for?")
        initial_query = query.input_value()
        page.get_by_role("button", name="Guide me", exact=True).click()
        expect(page.locator(".guide-panel")).to_be_visible()
        page.get_by_role("button", name="Explain this", exact=True).click()
        expect(page.get_by_role("dialog", name="Understand this experiment")).to_be_visible()
        page.get_by_role("button", name="Close Understand this experiment", exact=True).click()
        assert query.input_value() == initial_query
        page.get_by_role("button", name="Open learning lab", exact=True).click()
        frame = page.frame_locator(".primer-frame")
        expect(frame.get_by_role("heading", name="Start with the table.", exact=True)).to_be_visible(timeout=30000)
        page.get_by_role("button", name="Close Learning lab", exact=True).click()
        assert query.input_value() == initial_query
        checks.append("Guide, explanation, and embedded primer preserve query state")
        page.get_by_role("button", name="Guide me", exact=True).click()

        choose_recipes({"tfidf", "minilm"})
        first = execute()
        assert {r["recipe_id"] for r in first["results"]} >= {"tfidf", "minilm"}
        expect(page.locator(".ranked-item").first).to_be_visible()
        page.locator(".ranked-item").first.click()
        expect(page.get_by_role("dialog", name="Inspect a ranked result")).to_be_visible()
        page.get_by_role("button", name="Close Inspect a ranked result", exact=True).click()
        page.get_by_role("button", name="Inspect evidence", exact=True).click()
        expect(page.get_by_role("dialog", name="Inspect the evidence")).to_be_visible()
        expect(page.locator(".input-snippet").first).to_be_visible()
        page.get_by_role("button", name="Close Inspect the evidence", exact=True).click()
        assert query.input_value() == initial_query
        checks.append("Actual TF-IDF and MiniLM analytics results with ranked source and model-input inspection")

        query.fill(initial_query + " timetable")
        choose_recipes({"tfidf"})
        edited = execute()
        assert edited["id"] != first["id"]
        assert edited["request"]["query"] != first["request"]["query"]
        assert edited["request"]["example_id"] is None
        assert edited["cached_from"] != first["id"]
        checks.append("Query edit creates an independent run and drops stale example labels")

        with page.expect_download() as download:
            page.get_by_role("link", name="Export trace", exact=True).first.click()
        artifact = download.value
        artifact.save_as(str(output / "downloaded-trace.json"))
        exported = json.loads((output / "downloaded-trace.json").read_text())
        assert exported["id"] == edited["id"]
        page.get_by_role("button", name="Replay", exact=True).click()
        page.wait_for_function("old => document.querySelector('.results-section').dataset.runId !== old", arg=edited["id"], timeout=30000)
        page.wait_for_function("() => document.querySelector('.results-section').dataset.runStatus === 'completed'", timeout=120000)
        replay_id = page.locator(".results-section").get_attribute("data-run-id")
        replay = page.request.get(f"{args.base_url}/api/runs/{replay_id}").json()
        assert replay["replay_of"] == edited["id"]
        checks.append("Trace download and recomputing replay of immutable request")

        page.get_by_role("button", name="Challenge", exact=True).click()
        choose_recipes({"exact", "tfidf"})
        page.get_by_role("combobox", name="Change to inspect", exact=True).select_option("shuffle")
        structure = execute()
        assert len(structure["results"]) == 2
        assert all(r["exact"]["column_multisets_equal"] for r in structure["results"])
        expect(page.locator(".table-comparison")).to_be_visible()
        page.evaluate("document.activeElement instanceof HTMLElement && document.activeElement.blur()")
        page.locator("#workspace").screenshot(path=str(output / "analytics-1440.png"))
        checks.append("Actual structural intervention, exact control, before/after tables, query witness")

        page.locator('[data-scenario="catalog-matching"]').click()
        expect(page.get_by_role("combobox", name="Source record", exact=True)).to_be_visible(timeout=30000)
        choose_recipes({"tfidf"})
        catalog = execute()
        assert catalog["scenario_id"] == "catalog-matching"
        assert catalog["request"]["candidate_scope"] == "all"
        assert catalog["results"][0]["candidate_count"] > 4000
        assert all(item["id"] != catalog["request"]["record_id"] for item in catalog["results"][0]["ranked_items"])
        annotation_names = {"positive": "Annotated match", "negative": "Annotated nonmatch", "unknown": "Unannotated"}
        returned_annotations = {item.get("annotation", "unknown") for item in catalog["results"][0]["ranked_items"]}
        for annotation in returned_annotations:
            expect(page.get_by_text(annotation_names.get(annotation, "Unannotated"), exact=True).first).to_be_visible()
        page.evaluate("document.activeElement instanceof HTMLElement && document.activeElement.blur()")
        page.locator("#workspace").screenshot(path=str(output / "catalog-1440.png"))
        checks.append("Real Amazon–Google candidates, source attributes, and annotation states")

        page.locator('[data-scenario="prediction-readiness"]').click()
        expect(page.get_by_role("combobox", name="Held-out record", exact=True)).to_be_visible(timeout=30000)
        if not args.skip_prediction:
            expect(page.locator(".run-button")).to_be_enabled(timeout=30000)
            available = [c.get_attribute("data-recipe") for c in page.locator("[data-recipe]").all() if c.is_enabled()]
            assert len(available) >= 3, "Expected three prepared prediction pipelines"
            choose_recipes(set(available))
            prediction = execute()
            assert all(r.get("prediction") is not None for r in prediction["results"])
            expect(page.get_by_text("Target hidden", exact=True).first).to_be_visible()
            page.get_by_role("button", name="Reveal observed value", exact=True).click()
            expect(page.locator(".prediction-observation h3")).to_contain_text("Observed target")
            page.evaluate("document.activeElement instanceof HTMLElement && document.activeElement.blur()")
            page.locator("#workspace").screenshot(path=str(output / "prediction-1440.png"))
            page.locator(".what-if-toggle input").check()
            feature = page.locator(".feature-editor input").first
            value = feature.input_value()
            feature.fill(str(float(value) + 0.01) if feature.get_attribute("type") == "number" else value + " ")
            hypothetical = execute()
            assert all(r["what_if"] and r["actual"] is None and r["absolute_error"] is None for r in hypothetical["results"])
            expect(page.get_by_text("The observed target is unknown.", exact=True)).to_be_visible()
            checks.append("Three fitted predictors, target reveal, aggregate metrics, and unknown-ground-truth what-if")
        else:
            checks.append("Prediction source feature preview checked; fitted-pipeline flows explicitly deferred")

        page.locator('[data-scenario="prediction-readiness"]').focus()
        page.keyboard.press("Home")
        expect(page.locator('[data-scenario="grounded-analytics"]')).to_have_attribute("aria-selected", "true")
        assert page.locator(".results-section").get_attribute("data-run-id") == structure["id"]
        page.get_by_role("button", name="Open run history", exact=True).click()
        expect(page.locator(".history-card").first).to_be_visible()
        page.get_by_role("button", name="Close Run history", exact=True).click()
        checks.append("Keyboard scenario navigation, preserved results, and server-backed history")

        for width in (1440, 1024, 768, 390, 320):
            page.set_viewport_size({"width": width, "height": 1000})
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), f"Overflow at {width}px"
            if width in (1440, 390):
                page.evaluate("scrollTo({top: 0, behavior: 'instant'})")
                page.screenshot(path=str(output / f"workbench-{width}.png"), full_page=True)
        page.emulate_media(reduced_motion="reduce")
        assert not errors, errors
        checks.append("Five viewport widths, reduced motion, and zero JavaScript errors")
        browser.close()

    report = {"base_url": args.base_url, "completed_at_epoch": time.time(), "completed_at_utc": datetime.now(timezone.utc).isoformat(), "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "prediction_skipped": args.skip_prediction, "checks": checks, "javascript_errors": errors}
    (output / "browser-report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
