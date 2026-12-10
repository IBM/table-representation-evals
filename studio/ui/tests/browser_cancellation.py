"""Verify cooperative cancellation against a real uncached structural request."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
from playwright.sync_api import sync_playwright, expect

base = 'http://127.0.0.1:8000'
output = Path(__file__).resolve().parents[2] / 'artifacts' / 'ui-check'
output.mkdir(parents=True, exist_ok=True)
with sync_playwright() as pw:
    browser = pw.chromium.launch(headless=True)
    page = browser.new_page(viewport={'width': 1440, 'height': 1000})
    errors = []
    page.on('pageerror', lambda error: errors.append(str(error)))
    page.goto(f'{base}/?scenario=grounded-analytics', wait_until='networkidle')
    expect(page.locator('.run-button')).to_be_enabled(timeout=30000)
    page.get_by_role('button', name='Challenge', exact=True).click()
    for box in page.locator('[data-recipe]').all():
        if box.is_enabled():
            box.set_checked(box.get_attribute('data-recipe') == 'granite')
    page.locator('.advanced-controls summary').click()
    seed = int(time.time()) % 2147483647
    page.get_by_label('Transformation seed', exact=True).fill(str(seed))
    page.locator('.run-button').click()
    page.wait_for_function("() => document.querySelector('.results-section').dataset.runId !== ''", timeout=30000)
    run_id = page.locator('.results-section').get_attribute('data-run-id')
    page.get_by_role('button', name='Cancel experiment', exact=True).click()
    page.wait_for_function("() => document.querySelector('.results-section').dataset.runStatus === 'cancelled'", timeout=240000)
    expect(page.get_by_role('heading', name='Experiment cancelled', exact=True)).to_be_visible()
    assert page.get_by_label('Transformation seed', exact=True).input_value() == str(seed)
    expect(page.locator('.run-button')).to_be_enabled()
    run = page.request.get(f'{base}/api/runs/{run_id}').json()
    assert run['status'] == 'cancelled'
    assert not errors, errors
    browser.close()
report = {'completed_at_utc': datetime.now(timezone.utc).isoformat(), 'run_id': run_id,
          'check': 'Real worker cancellation reaches terminal state and preserves editable controls',
          'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'javascript_errors': errors}
(output / 'cancellation-report.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2))
