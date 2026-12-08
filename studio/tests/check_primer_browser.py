"""Optional browser smoke check; requires Playwright and its Chromium runtime."""

from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts" / "primer-check"


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1280, "height": 1000})
        errors, network = [], []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("request", lambda r: network.append(r.url) if r.url.startswith(("https://", "http://")) else None)
        page.goto((ROOT / "docs/primers/lab.html").as_uri())
        for level, selected_count in (("cell", 1), ("row", 3), ("column", 4), ("table", 12)):
            page.locator(f'[data-level="{level}"]').click()
            assert page.locator("#level-table td.selected").count() == selected_count
            assert page.locator(f'[data-level="{level}"]').get_attribute("aria-pressed") == "true"
        page.locator('[data-level="row"]').focus()
        page.keyboard.press("Enter")
        assert page.locator("#level-table td.selected").count() == 3

        for transform in ("original", "rows", "columns", "shuffle"):
            page.locator(f'[data-transform="{transform}"]').click()
            for customer, expected in (("Ben", (0, 1)), ("Asha", (1, 1)), ("Cora", (1, 0))):
                page.locator("#customer").select_option(customer)
                before, changed = expected
                after = changed if transform == "shuffle" else before
                assert page.locator("#count-result").inner_text() == f"{before} → {after}"
                assert page.locator("#marginal-result").inner_text() == "Same collections"
                assert page.locator("#relation-result").inner_text() == ("Different records" if transform == "shuffle" else "Same records")

        for candidate, answer in (("match", "same product variant"), ("variant", "different product variant"), ("unknown", "unresolved")):
            page.locator("#candidate").select_option(candidate)
            assert page.locator("#identity-answer").is_hidden()
            page.locator("#reveal-identity").click()
            assert answer in page.locator("#identity-answer").inner_text()

        assert page.locator("#rmse-a").inner_text() == "$43.30"
        assert page.locator("#rmse-b").inner_text() == "$10.00"
        for i in range(4):
            page.locator("#prediction-row").select_option(str(i))
            assert page.locator("#target-answer").is_hidden()
            assert page.locator("#error-a").inner_text() == "Hidden"
            page.locator("#reveal-target").click()
            assert page.locator("#error-a").inner_text() == ("$0.00" if i == 0 else "$50.00")
            assert page.locator("#error-b").inner_text() == "$10.00"
            assert f"${(i+1)*100}.00" in page.locator("#target-answer").inner_text()

        for details in page.locator("details").all():
            details.locator("summary").click()
            assert details.get_attribute("open") is not None
        page.locator('[data-transform="shuffle"]').click()
        page.locator("#customer").select_option("Ben")
        for width in (1280, 768, 390, 320):
            page.set_viewport_size({"width": width, "height": 1000})
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), f"Page overflow at {width}px"
            if width in (1280, 390):
                page.evaluate("scrollTo({top: 0, behavior: 'instant'})")
                page.screenshot(path=str(OUTPUT / f"primer-{width}.png"))
                page.locator("#relationships").screenshot(path=str(OUTPUT / f"relationships-{width}.png"))
                page.locator("#identity").screenshot(path=str(OUTPUT / f"identity-{width}.png"))
                page.locator("#prediction").screenshot(path=str(OUTPUT / f"prediction-{width}.png"))
        page.emulate_media(reduced_motion="reduce")
        assert page.evaluate("getComputedStyle(document.documentElement).scrollBehavior") == "auto"
        assert not errors, errors
        assert not network, network
        browser.close()
        print("Passed: four representation levels, 12 structure/query cases, three identity cases, four prediction cases, keyboard activation, four viewport widths, reduced motion, zero JS errors or network requests.")


if __name__ == "__main__":
    main()
