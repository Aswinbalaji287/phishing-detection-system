"""Capture screenshots of the running web app for the report / slides.

    python app.py                       # in one terminal
    python scripts/take_screenshots.py  # in another  (needs: pip install playwright && playwright install chromium)
"""
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "screenshots"
BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:5001"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page(viewport={"width": 1440, "height": 900}, device_scale_factor=1)

        def shot(name, full=False):
            pg.wait_for_load_state("networkidle")
            pg.screenshot(path=str(OUT / f"{name}.png"), full_page=full)
            print("saved", name)

        pg.goto(BASE + "/analyze/example/0"); shot("02_result_phishing_example", True)
        pg.goto(BASE + "/analyze/example/3"); shot("03_result_legitimate_example", True)
        pg.goto(BASE + "/"); pg.fill("input[name=url]", "http://192.168.12.7/paypal.com/webscr/login.php?verify=account")
        pg.click(".urlbox button"); shot("04_result_typed_url", True)
        pg.goto(BASE + "/analyze/test-url?cls=phishing"); shot("05_result_dataset_row", True)
        pg.goto(BASE + "/analyze/sample-csv/holdout"); shot("06_batch_holdout")
        pg.goto(BASE + "/dashboard"); shot("07_dashboard", True)
        pg.goto(BASE + "/about"); shot("08_system_modules", True)
        pg.goto(BASE + "/"); shot("01_home")
        b.close()


if __name__ == "__main__":
    main()
