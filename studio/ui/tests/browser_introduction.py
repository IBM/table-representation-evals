"""Exercise the real built introduction, including playback, links, and responsive layouts."""
import argparse
import json
from pathlib import Path
from playwright.sync_api import sync_playwright, expect


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    base = args.base_url.rstrip('/') + '/'
    source = Path(__file__).resolve().parents[1] / 'src/introduction/content.json'
    decks = json.loads(source.read_text())
    errors, checks = [], []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        context = browser.new_context(viewport={'width': 1440, 'height': 1000}, accept_downloads=True)
        page = context.new_page()
        page.on('pageerror', lambda e: errors.append(str(e)))
        page.on('console', lambda m: errors.append(m.text) if m.type == 'error' else None)
        page.goto(base + '?scenario=grounded-analytics')
        opener = page.get_by_role('link', name='Meet TEmBed · 5-minute tour')
        expect(opener).to_be_visible()
        opener.click()
        heading = page.locator('.tour-heading h1')
        expect(heading).to_have_text(decks['essentials'][0]['title'])
        expect(heading).to_be_focused()
        expect(page.get_by_role('button', name='← Previous', exact=True)).to_be_disabled()
        heading.press('ArrowRight')
        page.get_by_role('button', name='Row', exact=True).click()
        expect(page.locator('.tour-focus code')).to_have_text('TAIL_NUM: N627AE; ORIGIN: PHL; DEST: MDT')
        page.get_by_role('button', name='Next →', exact=True).click()
        page.get_by_role('button', name='Connect a model', exact=True).click()
        expect(page.get_by_role('heading', name='Component interfaces')).to_be_visible()
        page.get_by_role('button', name='Full story · 17 min', exact=True).click()
        expect(heading).to_have_text('Build on TEmBed’s evaluation machinery.')
        assert '#introduction/complete/library' in page.url
        page.get_by_role('button', name='Essentials · 5 min', exact=True).click()
        heading.press('End')
        expect(heading).to_have_text('Choose your first step with TEmBed.')
        page.get_by_role('button', name='← Previous', exact=True).click()
        with page.expect_download() as event:
            page.get_by_role('button', name='Download YAML', exact=True).click()
        assert Path(event.value.path()).read_text() == (source.parents[3]/'docs/examples/studio_first_run.yaml').read_text()
        heading.focus()
        heading.press('Escape')
        expect(opener).to_be_focused()
        assert '?scenario=grounded-analytics' in page.url and '#introduction' not in page.url
        checks.append('Home entry, keyboard navigation, diagram choices, mode switch, YAML download, preserved query and restored focus')
        opener.click()
        page.get_by_role('button', name='Next →', exact=True).click()
        page.go_back()
        expect(opener).to_be_visible()
        checks.append('Browser Back exits the tour after slide navigation')
        page.goto(base + '#introduction/essentials/decisions')
        page.clock.install()
        page.get_by_role('button', name='Play tour', exact=True).click()
        page.clock.run_for(30010)
        expect(heading).to_have_text(decks['essentials'][1]['title'])
        page.get_by_role('button', name='Column', exact=True).click()
        expect(page.get_by_role('button', name='Play tour', exact=True)).to_be_visible()
        page.clock.run_for(40000)
        expect(heading).to_have_text(decks['essentials'][1]['title'])
        page.get_by_role('button', name='Hide explanation', exact=True).click()
        expect(page.get_by_label('Slide explanation', exact=True)).to_have_count(0)
        page.get_by_role('button', name='Show explanation', exact=True).click()
        expect(page.get_by_label('Slide explanation', exact=True)).to_be_visible()
        checks.append('Timed advancement, pause on interaction, explanation toggle')
        heading.focus()
        heading.press('Home')
        page.get_by_role('button', name='Play tour', exact=True).click()
        for slide in decks['essentials']:
            expect(heading).to_have_text(slide['title'])
            page.clock.run_for(slide['seconds'] * 1000 + 10)
        expect(page.get_by_role('button', name='Play tour', exact=True)).to_be_visible()
        expect(page.get_by_role('progressbar')).to_have_attribute('aria-valuenow', '300')
        page.get_by_role('button', name='Play tour', exact=True).click()
        expect(heading).to_have_text(decks['essentials'][0]['title'])
        page.get_by_role('button', name='Pause tour', exact=True).click()
        checks.append('Complete five-minute playback stops at the end and can restart')
        for width, height in [(1440, 1000), (768, 1024), (390, 844)]:
            page.set_viewport_size({'width': width, 'height': height})
            for mode, slides in decks.items():
                for i, slide in enumerate(slides):
                    page.goto(base + f'#introduction/{mode}/{slide["id"]}')
                    expect(heading).to_have_text(slide['title'])
                    assert page.evaluate('document.documentElement.scrollWidth <= innerWidth'), (width, mode, slide['id'])
                    expect(page.get_by_label('Slide explanation', exact=True)).to_contain_text(slide['narration'][-1])
                    if width == 1440 or (mode == 'essentials' and slide['id'] in ('library', 'methods', 'integrate', 'adopt')):
                        page.screenshot(path=str(args.output/f'{width}-{mode}-{i+1:02}-{slide["id"]}.png'), full_page=True)
            checks.append(f'All 30 slides at {width}px: content, deep links, no horizontal page overflow')
        page.set_viewport_size({'width':1440, 'height':1000})
        page.goto(base + '#introduction/essentials/methods')
        page.get_by_role('button', name='2. Find relevant fields', exact=False).click()
        expect(page.locator('.tour-observation')).to_contain_text('third')
        page.get_by_role('button', name='3. Retrieve stored values', exact=False).click()
        expect(page.locator('.tour-observation')).to_contain_text('absent')
        page.goto(base + '#introduction/essentials/consequence')
        page.get_by_role('button', name='Move destinations', exact=True).click()
        expect(page.locator('.tour-focus')).to_contain_text('6 → 4')
        page.goto(base + '#introduction/essentials/adopt')
        page.get_by_role('link', name='Follow the flight workflow', exact=False).click()
        expect(page.locator('.static-result-toolbar')).to_be_visible()
        assert 'run=d09f6efb8f3149cbb80f2cccead88ab1' in page.url
        checks.append('Workflow and transformation interactions, adoption link opens the actual published run')
        assert not errors, errors
        (args.output/'report.json').write_text(json.dumps({'checks':checks,'page_errors':errors}, indent=2)+'\n')
        print(json.dumps({'checks':checks,'page_errors':errors}, indent=2))
        browser.close()


if __name__ == '__main__':
    main()
