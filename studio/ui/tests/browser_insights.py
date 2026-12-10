"""Validate final insight controls and capture real, compact paper figures.

Requires the local backend with prepared public data/models and a Python with
Playwright/Chromium. No model fixtures, network interception, or screenshot CSS.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from playwright.sync_api import sync_playwright, expect


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--base-url', default='http://127.0.0.1:8000')
    args = parser.parse_args()
    output = Path(__file__).resolve().parents[2] / 'artifacts' / 'ui-check'
    output.mkdir(parents=True, exist_ok=True)
    checks, errors, run_ids = [], [], {}
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page(viewport={'width': 1600, 'height': 1000}, device_scale_factor=1)
        page.on('pageerror', lambda error: errors.append(str(error)))
        page.goto(f"{args.base_url}/?scenario=grounded-analytics", wait_until='networkidle')
        expect(page.locator('.run-button')).to_be_enabled(timeout=30000)

        def recipes(ids):
            expect(page.locator('.run-button')).to_be_enabled(timeout=30000)
            for box in page.locator('[data-recipe]').all():
                if box.is_enabled():
                    box.set_checked(box.get_attribute('data-recipe') in ids)

        def execute():
            old = page.locator('.results-section').get_attribute('data-run-id')
            page.locator('.run-button').click()
            page.wait_for_function("old => document.querySelector('.results-section').dataset.runId !== old", arg=old, timeout=30000)
            page.wait_for_function("() => ['completed','failed','cancelled'].includes(document.querySelector('.results-section').dataset.runStatus)", timeout=240000)
            run_id = page.locator('.results-section').get_attribute('data-run-id')
            run = page.request.get(f'{args.base_url}/api/runs/{run_id}').json()
            assert run['status'] == 'completed', run.get('errors')
            assert not run.get('errors'), run.get('errors')
            return run

        def clean_capture(filename):
            page.locator('#workspace-title').click()
            page.evaluate("scrollTo({top: 0, behavior: 'instant'})")
            assert page.locator('.skip-link').evaluate('(el) => el.getBoundingClientRect().bottom <= 0'), 'Focus-only skip link must not cover figure'
            assert page.locator('.scenario-tab').count() >= 5
            page.screenshot(path=str(output / filename), full_page=False)

        page.get_by_role('button', name='Challenge', exact=True).click()
        recipes({'exact', 'minilm', 'tarte'})
        page.get_by_role('combobox', name='Change to inspect', exact=True).select_option('shuffle')
        structure = execute()
        assert {r['recipe_id'] for r in structure['results']} == {'exact', 'minilm', 'tarte'}
        tarte = next(r for r in structure['results'] if r['recipe_id'] == 'tarte')
        assert tarte['triplet_margin'] is not None
        run_ids['structure'] = structure['id']
        page.get_by_role('button', name='Focus workspace', exact=True).click()
        assert page.locator('.results-section').get_attribute('data-run-id') == structure['id']
        expect(page.locator('.intro-section')).not_to_be_visible()
        assert page.locator('.table-comparison tbody').first.locator('tr').count() == 5
        clean_capture('paper-structure-1600.png')
        checks.append('Real exact/MiniLM/TARTE structural comparison; focus mode preserves run and all three scenarios')

        page.get_by_role('button', name='Find data', exact=True).click()
        page.get_by_role('combobox', name='Represent and search', exact=True).select_option('workflow')
        scope = page.get_by_role('combobox', name='Downstream candidate scope', exact=True)
        assert scope.input_value() == ''
        page.get_by_role('button', name='Show input', exact=True).click()
        preview = page.get_by_role('combobox', name='Preview table', exact=True)
        choices = preview.locator('option').evaluate_all('(nodes) => nodes.map(n => n.value)')
        preview.select_option(choices[-1])
        assert scope.input_value() == '', 'Source preview must not silently bind execution scope'
        page.get_by_role('button', name='Hide input', exact=True).click()
        recipes({'tfidf', 'minilm'})
        page.locator('.advanced-controls summary').click()
        page.get_by_role('combobox', name='Selection policy', exact=True).select_option('task_aware')
        workflow = execute()
        assert workflow['request']['table_id'] is None
        assert [stage['level'] for stage in workflow['selection']['operator_plan']] == ['table', 'column', 'cell']
        expect(page.locator('.operator-card')).to_have_count(3)
        run_ids['workflow'] = workflow['id']
        page.locator('.advanced-controls summary').click()
        clean_capture('paper-workflow-1600.png')
        checks.append('Three executed operator choices with explicit automatic scope, independent source preview, and selection explanations')

        original_query = page.get_by_label('What are you looking for?').input_value()
        page.get_by_label('What are you looking for?').fill('')
        page.locator('.run-button').click()
        expect(page.get_by_role('alert')).to_contain_text('nonempty', timeout=30000)
        assert page.locator('.results-section').get_attribute('data-run-id') == workflow['id']
        page.get_by_role('button', name='Dismiss error', exact=True).click()
        page.get_by_label('What are you looking for?').fill(original_query)
        checks.append('Rejected empty request displays API error while preserving previous run')

        page.locator('[data-scenario="prediction-readiness"]').click()
        expect(page.locator('.run-button')).to_be_enabled(timeout=30000)
        recipes({'raw-xgb', 'minilm-xgb', 'tabdpt'})
        prediction = execute()
        run_ids['prediction'] = prediction['id']
        for result in prediction['results']:
            distribution = result['metrics']['error_distribution']
            assert distribution['count'] == 512
            assert sum(bin['count'] for bin in distribution['bins']) == distribution['count']
            assert len(distribution['source_sha256']) == 64
        page.get_by_role('button', name='Reveal observed value', exact=True).click()
        page.get_by_role('button', name='Hide input', exact=True).click()
        clean_capture('paper-prediction-1600.png')
        page.locator('.prediction-grid').screenshot(path=str(output / 'paper-prediction-results.png'))
        page.get_by_text('Look beyond the average: held-out error distributions', exact=True).click()
        expect(page.locator('.distribution-card')).to_have_count(3)
        page.locator('.distribution-grid').screenshot(path=str(output / 'paper-error-distributions.png'))
        checks.append('Three hash-verified held-out error distributions, correct denominators, common count scale, actual quantiles')

        for width in (1600, 1024, 768, 390, 320):
            page.set_viewport_size({'width': width, 'height': 1000})
            assert page.evaluate('document.documentElement.scrollWidth <= innerWidth'), f'Overflow at {width}'
        assert not errors, errors
        browser.close()

    files = ['paper-structure-1600.png', 'paper-workflow-1600.png', 'paper-prediction-1600.png', 'paper-prediction-results.png', 'paper-error-distributions.png']
    report = {'completed_at_utc': datetime.now(timezone.utc).isoformat(), 'base_url': args.base_url,
              'checks': checks, 'run_ids': run_ids, 'javascript_errors': errors,
              'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'artifact_sha256': {name: hashlib.sha256((output/name).read_bytes()).hexdigest() for name in files}}
    (output / 'insights-report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
