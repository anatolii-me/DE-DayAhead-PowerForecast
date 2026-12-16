"""Open the simulated dashboard on localhost and save one screenshot per model tab."""
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

root = Path(sys.argv[1]).resolve()
out = root / "screenshots"
out.mkdir(exist_ok=True)
env = {**os.environ, "OFFSHORE_SIMULATION_ROOT": str(root)}
server = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "dashboard.py", "--server.headless", "true",
                           "--server.port", "8599", "--server.address", "127.0.0.1"], env=env)
try:
    for _ in range(90):
        try:
            urllib.request.urlopen("http://127.0.0.1:8599/_stcore/health", timeout=2)
            break
        except OSError:
            time.sleep(1)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 1000}, device_scale_factor=1.5)
        page.goto("http://127.0.0.1:8599", wait_until="networkidle")
        # Load is the first forecast tab, so it is visible right after the page opens.
        page.get_by_text("Electricity load · day-ahead forecast vs actual").wait_for(timeout=120000)
        time.sleep(4)
        page.screenshot(path=str(out / "load.png"), full_page=True)
        page.get_by_role("tab", name="Offshore Wind Generation", exact=True).click()
        page.get_by_text("Offshore wind generation · day-ahead forecast vs actual").wait_for(timeout=120000)
        time.sleep(4)
        page.screenshot(path=str(out / "offshore.png"), full_page=True)
        browser.close()
    print(f"Screenshots saved to {out}")
finally:
    server.terminate()
