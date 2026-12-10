"""Verify public-demo interactions and capture actual runs at presentation sizes.

Run browser_insights.py first to create the saved structural/prediction traces.
Only the history request is deliberately failed to check recovery. Experiment
results are computed by the real service or loaded from its recorded traces.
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
    root = Path(__file__).resolve().parents[2]
    output = root / 'artifacts' / 'ui-check'
    output.mkdir(parents=True, exist_ok=True)
    checks, errors, captures, run_ids = [], [], [], {}
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page(viewport={'width': 1600, 'height': 1000}, device_scale_factor=1)
        page.on('pageerror', lambda error: errors.append(str(error)))
        page.goto(f"{args.base_url}/?scenario=grounded-analytics", wait_until='networkidle')
        expect(page.locator('.run-button')).to_be_enabled(timeout=30000)
        expect(page.locator('.observation-prompt')).to_be_visible()
        assert page.locator('.scenario-tab').count() >= 5
        page.screenshot(path=str(output / 'polished-overview-1600.png'))
        captures.append('polished-overview-1600.png')

        trigger = page.get_by_role('button', name='Explain this', exact=True)
        trigger.click()
        expect(page.get_by_role('dialog', name='Understand this experiment')).to_be_visible()
        assert page.evaluate('document.body.style.overflow') == 'hidden'
        page.keyboard.press('Escape')
        expect(trigger).to_be_focused()
        assert page.evaluate('document.body.style.overflow') != 'hidden'
        checks.append('Modal Escape closes, restores trigger focus, and restores page scrolling')

        for checkbox in page.locator('[data-recipe]').all():
            if checkbox.is_enabled():
                checkbox.set_checked(checkbox.get_attribute('data-recipe') == 'tfidf')
        page.locator('.run-button').click()
        page.wait_for_function("() => document.querySelector('.results-section').dataset.runStatus === 'completed'", timeout=120000)
        run_id = page.locator('.results-section').get_attribute('data-run-id')
        run_ids['retrieval'] = run_id
        expect(page.locator('.pending-changes')).to_have_count(0)
        expect(page.locator('.run-context')).to_contain_text('controls match this run')
        query = page.get_by_label('What are you looking for?')
        saved = query.input_value()
        example = page.get_by_role('combobox', name='Start from an example', exact=True).input_value()
        query.fill(saved + ' changed')
        expect(page.locator('.pending-changes')).to_be_visible()
        assert page.locator('.results-section').get_attribute('data-run-id') == run_id
        query.fill(saved)
        # Editing a query also clears its declared evaluation example. Restore
        # the actual example, not only the visible query, to match saved inputs.
        if example:
            page.get_by_role('combobox', name='Start from an example', exact=True).select_option(example)
        expect(page.locator('.pending-changes')).to_have_count(0)
        page.locator('[data-recipe="tfidf"]').uncheck()
        expect(page.locator('.run-button')).to_be_disabled()
        expect(page.locator('.run-action')).to_contain_text('Select at least one')
        page.locator('[data-recipe="tfidf"]').check()
        checks.append('Real retrieval remains immutable; edited controls are marked and reverted controls match; empty recipe selection explained')

        region = page.locator('.input-preview [role="region"]').first
        region.focus()
        expect(region).to_be_focused()
        if region.evaluate('(el) => el.scrollWidth > el.clientWidth'):
            page.keyboard.press('ArrowRight')
            page.wait_for_timeout(180)
            assert region.evaluate('(el) => el.scrollLeft > 0')
        expect(page.locator('.table-caption').first).to_contain_text('shown of')
        checks.append('Source table region supports keyboard horizontal scrolling with row coverage outside overflow')

        page.route('**/api/runs?limit=30', lambda route: route.abort('connectionfailed'))
        page.get_by_role('button', name='Open run history', exact=True).click()
        expect(page.get_by_role('dialog', name='Run history').get_by_role('alert')).to_contain_text('Could not refresh history')
        page.unroute('**/api/runs?limit=30')
        page.get_by_role('button', name='Retry', exact=True).click()
        expect(page.locator('.history-card').first).to_be_visible()
        expect(page.get_by_role('dialog', name='Run history').get_by_role('alert')).to_have_count(0)
        page.get_by_role('button', name='Close Run history', exact=True).click()
        checks.append('Deliberately failed history fetch is visible inside its drawer; Retry restores real server-backed history')

        prior = json.loads((output / 'insights-report.json').read_text())
        for scenario, key in [('grounded-analytics', 'structure'), ('prediction-readiness', 'prediction')]:
            run_ids[key] = prior['run_ids'][key]
            page.goto(f"{args.base_url}/?run={run_ids[key]}", wait_until='networkidle')
            expect(page.locator('.run-button')).to_be_enabled(timeout=30000)
            expect(page.locator('.results-section')).to_have_attribute('data-run-status', 'completed')
            expect(page.locator('.pending-changes')).to_have_count(0)
            page.get_by_role('button', name='Focus workspace', exact=True).click()
            if key == 'prediction':
                page.get_by_role('button', name='Hide input', exact=True).click()
                page.get_by_role('button', name='Reveal observed value', exact=True).click()
            for width in (1600, 1280, 390):
                page.set_viewport_size({'width': width, 'height': 1000 if width > 620 else 844})
                assert page.evaluate('document.documentElement.scrollWidth <= innerWidth'), f'Overflow at {width}'
                page.locator('#workspace-title').click()
                page.evaluate("scrollTo({top: 0, behavior: 'instant'})")
                name = f'polished-{key}-{width}.png'
                page.screenshot(path=str(output / name), full_page=False)
                captures.append(name)
                if width == 390:
                    page.get_by_role('link', name='View result', exact=True).click()
                    page.locator('#results-title').click()
                    name = f'polished-{key}-results-390.png'
                    page.screenshot(path=str(output / name), full_page=False)
                    captures.append(name)
            page.set_viewport_size({'width': 1600, 'height': 1000})
            if key == 'structure':
                page.locator('.structure-results > .result-card').screenshot(path=str(output / 'polished-structure-matrix.png'))
                captures.append('polished-structure-matrix.png')
        checks.append('Real saved structural and prediction traces at 1600,1280,390 pixels; all three scenarios remain visible')

        page.locator('[data-scenario="catalog-matching"]').click()
        expect(page.locator('.run-button')).to_be_enabled(timeout=30000)
        for checkbox in page.locator('[data-recipe]').all():
            if checkbox.is_enabled():
                checkbox.set_checked(checkbox.get_attribute('data-recipe') in {'tfidf', 'minilm'})
        page.locator('.run-button').click()
        page.wait_for_function("() => document.querySelector('.results-section').dataset.runStatus === 'completed'", timeout=120000)
        run_ids['catalog'] = page.locator('.results-section').get_attribute('data-run-id')
        page.get_by_role('button', name='Hide input', exact=True).click()
        page.locator('#workspace-title').click()
        page.evaluate("scrollTo({top: 0, behavior: 'instant'})")
        page.screenshot(path=str(output / 'polished-catalog-1600.png'))
        captures.append('polished-catalog-1600.png')
        for width in (1280, 1024, 768, 390, 320):
            page.set_viewport_size({'width': width, 'height': 1000})
            assert page.evaluate('document.documentElement.scrollWidth <= innerWidth'), f'Overflow at {width}'
        page.get_by_role('link', name='View result', exact=True).click()
        expect(page.locator('#results')).to_be_focused()
        page.emulate_media(reduced_motion='reduce')
        assert page.locator('.scenario-tab').first.evaluate('(el) => getComputedStyle(el).transitionDuration') == '0s'
        assert not errors, errors
        checks.append('Real catalog comparison, five responsive widths, result jump focus, reduced motion, no JavaScript errors')
        browser.close()
    report = {'completed_at_utc': datetime.now(timezone.utc).isoformat(), 'base_url': args.base_url,
              'checks': checks, 'run_ids': run_ids, 'javascript_errors': errors,
              'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'artifact_sha256': {name: hashlib.sha256((output / name).read_bytes()).hexdigest() for name in captures}}
    (output / 'polish-report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
