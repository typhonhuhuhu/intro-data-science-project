"""Optional end-to-end check of the standalone map using an installed Playwright browser."""

import argparse
from io import BytesIO
import json
from pathlib import Path

from PIL import Image, ImageChops, ImageStat
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "可视化输出" / "空间分析输出"


def verify_svg_rendering(browser, out, screenshots):
    paths = sorted([*(out / "maps").glob("*.svg"), *(out / "figures").glob("*.svg")])
    page = browser.new_page(viewport={"width": 720, "height": 700})
    board = Image.new("RGB", (1440, ((len(paths)+1)//2)*620), "white") if screenshots else None
    errors = {}
    for i, path in enumerate(paths):
        page.goto(path.resolve().as_uri())
        page.evaluate("""() => {
            const svg = document.documentElement;
            const box = svg.viewBox.baseVal;
            svg.setAttribute("width", "720");
            svg.setAttribute("height", String(Math.round(720*box.height/box.width)));
        }""")
        actual = Image.open(BytesIO(page.locator(":root").screenshot())).convert("RGB")
        with Image.open(path.with_suffix(".png")) as png:
            reference = png.convert("RGB").resize(actual.size, Image.Resampling.LANCZOS)
        difference = sum(ImageStat.Stat(ImageChops.difference(actual, reference)).mean)/3
        assert difference < 10, (path.name, difference)
        errors[path.name] = round(difference, 3)
        if board is not None:
            board.paste(actual, (i % 2 * 720, i // 2 * 620))
    if board is not None:
        board.save(screenshots / "spatial_svg_contact.jpg", quality=93)
    return errors


def verify_browser(out, screenshot_dir=None, executable=None):
    url = (out / "maps" / "交互地图.html").resolve().as_uri()
    errors = []
    print("启动本地无头 Chromium", flush=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True, executable_path=executable, timeout=20_000)
        page = browser.new_page(viewport={"width": 1400, "height": 900}, device_scale_factor=2)
        page.set_default_timeout(10_000)
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(url, wait_until="load")
        page.wait_for_function("document.querySelector('#legend-name').textContent.length>0")
        assert page.locator("#state-box").is_visible()
        assert page.locator("#cohort-box").is_visible()
        assert not page.locator("#area-box").is_visible()
        canvas = page.locator("canvas")
        if page.evaluate("Boolean(data.shapes.CA)"):
            x, y = page.evaluate("project(-1930000,1670000)")
            canvas.click(position={"x": x, "y": y})
        else:
            page.select_option("#states", "CA")
        assert "CA" in page.locator("#place").inner_text()
        expected_total = page.evaluate("currentStates().find(row=>row.state==='CA').records_n")
        assert f"{expected_total:,}" in page.locator("#rows").inner_text()
        page.select_option("#cohort", "common_source2")
        page.select_option("#metric", "high_share")
        expected_share = page.evaluate("(()=>{const r=currentStates().find(row=>row.state==='CA');"
                                       "return pct(r.high_n/r.severity_valid_n)})()")
        assert expected_share in page.locator("#rows").inner_text()
        if screenshot_dir:
            screenshot_dir.mkdir(parents=True, exist_ok=True)
            page.screenshot(path=screenshot_dir / "spatial_web_state.png", full_page=True, scale="css")
        page.select_option("#states", "AK")
        assert "无收录" in page.locator("#detail-hint").inner_text()
        page.select_option("#layer", "grid")
        assert page.locator("#area-box").is_visible()
        assert not page.locator("#state-box").is_visible()
        assert not page.locator("#cohort-box").is_visible()
        assert page.evaluate("activeBlock().cell_km") == 20
        page.select_option("#area", "area_1")
        assert page.evaluate("activeBlock().cell_km") == 5
        point, n = page.evaluate("""(() => {
            const r = activeBlock().rows.reduce((a,b)=>a[2]>b[2]?a:b);
            return [project((r[0]+.5)*5000,(r[1]+.5)*5000),r[2]];
        })()""")
        canvas.click(position={"x": point[0], "y": point[1]})
        assert "5k_" in page.locator("#place").inner_text()
        assert f"{n:,}" in page.locator("#rows").inner_text()
        if screenshot_dir:
            page.screenshot(path=screenshot_dir / "spatial_web_grid.png", full_page=True, scale="css")
        old = page.evaluate("zoom")
        page.click("#plus")
        assert page.evaluate("zoom") > old
        old = page.evaluate("centerX")
        canvas.press("ArrowRight")
        assert page.evaluate("centerX") > old
        page.click("#reset")
        assert page.evaluate("zoom") > 0
        mobile = browser.new_page(viewport={"width": 390, "height": 840}, device_scale_factor=1,
                                  has_touch=True, is_mobile=True)
        mobile.on("pageerror", lambda error: errors.append(str(error)))
        mobile.goto(url)
        mobile.wait_for_function("document.querySelector('#legend-name').textContent.length>0")
        assert mobile.evaluate("document.documentElement.scrollWidth") <= 390
        if screenshot_dir:
            mobile.screenshot(path=screenshot_dir / "spatial_web_mobile.png", full_page=True)
        assert not errors, errors
        svg_checks = verify_svg_rendering(browser, out, screenshot_dir)
        version = browser.version
        browser.close()
    result = {"status": "passed", "browser": version, "offline_file_url": True,
              "tested": ["desktop DPR=2", "mobile 390px", "state click and selection", "cohort and metric switching",
                         "no-coverage state", "grid layer and 5km area", "grid click", "zoom", "keyboard pan"],
              "page_errors": errors, "svg_matches_png_mean_rgb_error": svg_checks}
    (out / "tables" / "browser_verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("离线地图的桌面与移动端交互校验通过", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--screenshots", type=Path)
    parser.add_argument("--executable")
    options = parser.parse_args()
    verify_browser(options.output, options.screenshots, options.executable)
