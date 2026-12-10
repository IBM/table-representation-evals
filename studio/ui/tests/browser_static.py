"""Verify the real exported site on a static server, including repository subpaths.

Requires Playwright with Chromium. No API server or mocked experiment results.
Pass --output to an ignored validation directory outside the public source tree.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import tempfile
from urllib.parse import urlencode, urljoin, urlparse
from playwright.sync_api import sync_playwright, expect


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    base = args.base_url.rstrip('/') + '/'
    args.output.mkdir(parents=True, exist_ok=True)
    errors, failed, api_requests, external, checks = [], [], [], [], []
    with tempfile.TemporaryDirectory() as profile, sync_playwright() as pw:
        # Permit successive user-initiated downloads during automation. Chromium's
        # ordinary permission prompt otherwise blocks the second file silently.
        preferences = Path(profile) / 'Default/Preferences'
        preferences.parent.mkdir()
        preferences.write_text(json.dumps({'profile': {'default_content_setting_values': {'automatic_downloads': 1}}}))
        context = pw.chromium.launch_persistent_context(profile, headless=True, viewport={'width': 1440, 'height': 1000}, accept_downloads=True)
        page = context.new_page()
        page.on('pageerror', lambda error: errors.append(str(error)))
        page.on('response', lambda response: failed.append([response.status, response.url]) if response.status >= 400 else None)
        def request_seen(request):
            path = urlparse(request.url).path
            if '/api/' in path or request.method != 'GET': api_requests.append([request.method, request.url])
            if urlparse(request.url).netloc != urlparse(base).netloc: external.append(request.url)
        page.on('request', request_seen)
        page.goto(base)
        expect(page.locator('.static-result-toolbar')).to_be_visible(timeout=30000)
        expect(page.get_by_text('Precomputed public demo', exact=True)).to_be_visible()
        manifest = context.request.get(urljoin(base, 'demo/manifest.json')).json()
        assert len(manifest['scenarios']) == 5

        # All downloadable evidence is reachable and byte-identical to its published manifest.
        for name, expected in manifest['files'].items():
            response = context.request.get(urljoin(base, 'demo/' + name))
            assert response.ok, (name, response.status)
            content = response.body()
            assert len(content) == expected['bytes'] and hashlib.sha256(content).hexdigest() == expected['sha256'], name
        checks.append(f"All {len(manifest['files'])} evidence files reachable with matching checksums")
        page.screenshot(path=str(args.output/'desktop.png'), full_page=True)

        for entry in (item for item in manifest['runs'] if item['featured']):
            print(f"Checking experiment: {entry['title']}", flush=True)
            # Chromium separately throttles more than ten downloads per second.
            # Space groups of genuine clicks as a human visitor would.
            page.wait_for_timeout(1100)
            page.goto(base + '?' + urlencode({'scenario': entry['scenario_id'], 'run': entry['id']}))
            expect(page.locator('.static-result-toolbar')).to_be_visible()
            expect(page.locator('.workspace-heading h2')).to_have_text(entry['title'])
            page.get_by_role('button', name='Inspect evidence', exact=True).click()
            dialog = page.get_by_role('dialog', name='Inspect evidence', exact=True)
            expect(dialog).to_be_visible()
            expect(dialog.get_by_text('Precomputed result', exact=True)).to_be_visible()
            with page.expect_download() as event:
                dialog.get_by_role('link', name='Export trace', exact=True).click()
            downloaded = json.loads(Path(event.value.path()).read_text())
            assert downloaded['id'] == entry['id']
            for link in dialog.locator('.input-artifact').all():
                print(f"Downloading {link.get_attribute('href')}", flush=True)
                with page.expect_download() as event: link.click()
                assert json.loads(Path(event.value.path()).read_text())
            page.get_by_role('button', name='Close Inspect evidence', exact=True).click()
            if entry['operation'] == 'predict':
                if 'What if' in entry['title']:
                    expect(page.get_by_text('The observed target is unknown.', exact=True)).to_be_visible()
                    expect(page.get_by_role('button', name='Reveal observed value', exact=True)).to_have_count(0)
                else:
                    page.get_by_role('button', name='Reveal observed value', exact=True).click()
                    expect(page.get_by_role('button', name='Hide observed value', exact=True)).to_be_visible()
            page.get_by_role('button', name='Reproduce locally', exact=True).click()
            with page.expect_download() as event:
                page.get_by_role('link', name='Download portable bundle', exact=True).click()
            bundle = json.loads(Path(event.value.path()).read_text())
            assert bundle['original_run_id'] == entry['id']
            page.get_by_role('button', name='Close Reproduce locally', exact=True).click()
        checks.append('All featured experiments, exact trace downloads, full input downloads, and portable bundles')
        checks.append('Prediction target reveal and unknown truth for recorded feature edits')

        for entry in manifest['experiments']:
            print(f"Checking comparison: {entry['title']}", flush=True)
            page.goto(base + '?' + urlencode({'scenario': entry['scenario_id'], 'report': entry['id']}))
            dialog = page.get_by_role('dialog', name='Compare a suite', exact=True)
            expect(dialog).to_be_visible()
            expect(dialog.locator('[data-experiment-status="completed"]')).to_be_visible()
            expect(dialog.get_by_role('button', name='Configure', exact=True)).to_have_count(0)
            expect(dialog.get_by_text('Precomputed comparison.', exact=True)).to_be_visible()
            cells = dialog.get_by_role('region', name='Comparison case results')
            assert cells.locator('tbody tr').count() == entry['planned']
            with page.expect_download() as event:
                dialog.get_by_role('link', name='Export report', exact=True).click()
            job = json.loads(Path(event.value.path()).read_text())
            assert job['id'] == entry['id']
            if entry['scenario_id'] == 'grounded-analytics': page.screenshot(path=str(args.output/'comparison.png'), full_page=True)
            cells.get_by_role('button', name='Inspect run', exact=True).first.click()
            expect(page).to_have_url(re.compile('run=' + job['cases'][0]['run_id']))
            expect(page.locator('.static-result-toolbar')).to_be_visible()
            expect(page.get_by_role('region', name='Experiment goal', exact=True)).to_have_count(1)
            if job['request']['level'] == 'row':
                page.get_by_text('Inspect the original input record', exact=True).click()
                expect(page.locator('.static-source-record')).to_be_visible()
            page.reload()
            expect(page.locator('.static-result-toolbar')).to_be_visible()
        checks.append('All five complete comparison matrices, downloadable reports, case drill-down, and reloadable deep links')

        page.goto(base + '?' + urlencode({'report': manifest['experiments'][0]['id']}))
        dialog = page.get_by_role('dialog', name='Compare a suite', exact=True)
        dialog.get_by_role('button', name='Saved comparisons', exact=True).click()
        expect(dialog.locator('.suite-recent button')).to_have_count(len(manifest['experiments']))
        dialog.locator('.suite-recent button').last.click()
        expect(page).to_have_url(re.compile('report=' + manifest['experiments'][-1]['id']))
        page.reload()
        expect(page.locator('[data-experiment-id="' + manifest['experiments'][-1]['id'] + '"]')).to_be_visible()
        checks.append('Switching saved comparisons updates the scenario and reloadable report link')

        page.goto(base)
        expect(page.locator('.static-result-toolbar')).to_be_visible()
        page.get_by_role('button', name=re.compile('Find stored values')).click()
        expect(page.get_by_role('region', name='Find stored values results')).to_contain_text('No annotated target in the returned list')
        page.get_by_role('button', name=re.compile('Find a table')).click()
        expect(page.get_by_role('region', name='Find a table results')).to_contain_text('First annotated target: rank 1')
        page.locator('.ranked-item').first.click()
        expect(page.get_by_role('dialog', name='Inspect retrieved source')).to_be_visible()
        page.get_by_role('button', name='Close Inspect retrieved source', exact=True).click()
        page.get_by_text('Inspect the source table', exact=True).click()
        page.get_by_role('button', name='Browse source data', exact=True).click()
        dialog = page.get_by_role('dialog', name='Browse source data', exact=True)
        expect(dialog).to_be_visible()
        assert dialog.get_by_role('combobox', name='Table', exact=True).input_value() == 'airline.Airlines'
        page.get_by_role('button', name='Close Browse source data', exact=True).click()
        lab_trigger = page.get_by_role('button', name='Learning lab', exact=True)
        lab_trigger.focus()
        page.keyboard.press('Enter')
        expect(page.frame_locator('.primer-frame').get_by_role('heading', name='Start with the table.', exact=True)).to_be_visible()
        page.keyboard.press('Escape')
        expect(lab_trigger).to_be_focused()
        page.get_by_role('button', name='About this collection', exact=True).click()
        expect(page.get_by_role('link', name='Download publication manifest and checksums')).to_be_visible()
        page.get_by_role('button', name='Close About this collection', exact=True).click()
        checks.append('Source inspection, discovered-table binding, learning lab, keyboard modal controls, and publication provenance')

        for width in [390, 768, 1440]:
            page.set_viewport_size({'width': width, 'height': 900})
            assert page.evaluate('document.documentElement.scrollWidth <= innerWidth + 1'), width
            page.screenshot(path=str(args.output/f'width-{width}.png'), full_page=True)
        page.keyboard.press('Tab')
        checks.append('Responsive layouts at 390, 768, and 1440 pixels without page overflow')
        page.goto(base + '?run=not-published')
        expect(page.get_by_role('alert')).to_contain_text('not identify an experiment')
        page.locator('.static-scenarios button').first.click()
        expect(page.locator('.static-result-toolbar')).to_be_visible()
        checks.append('Invalid deep-link recovery')

        # An intentionally failed load gets its own page, separate from the
        # successful-session network audit above.
        recovery = context.new_page()
        recovery.route('**/demo/manifest.json', lambda route: route.fulfill(status=503, body='Unavailable'))
        recovery.goto(base)
        expect(recovery.get_by_role('alert')).to_contain_text('could not be loaded')
        recovery.unroute('**/demo/manifest.json')
        recovery.get_by_role('button', name='Retry loading', exact=True).click()
        expect(recovery.locator('.static-result-toolbar')).to_be_visible()
        recovery.close()
        checks.append('Visible failed-load feedback and successful retry against the real published collection')
        assert not errors, errors
        assert not failed, failed
        assert not api_requests, api_requests
        assert not external, external
        checks.append('Zero JavaScript errors, failed resources, API requests, mutations, or external runtime requests')
        context.close()
    result = {'checks': checks, 'javascript_errors': errors, 'failed_resources': failed, 'api_requests': api_requests, 'external_requests': external}
    (args.output/'results.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__': main()
