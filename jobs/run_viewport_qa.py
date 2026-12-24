import csv
import os
import subprocess
import time
from pathlib import Path

import requests
from selenium import webdriver
from selenium.common.exceptions import TimeoutException, WebDriverException
from selenium.webdriver.common.by import By
from selenium.webdriver.edge.options import Options
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait


ROOT = Path(__file__).resolve().parents[1]
APP_FILE = ROOT / "fpl_dashboard.py"
OUT_DIR = ROOT / "qa_artifacts"
SHOT_DIR = OUT_DIR / "screenshots"
CSV_PATH = OUT_DIR / "viewport_perf.csv"
URL = "http://127.0.0.1:8501"

VIEWPORTS = [
    ("desktop_1366", 1366, 900),
    ("desktop_1440", 1440, 900),
    ("tablet_1024", 1024, 900),
    ("mobile_768", 768, 1300),
    ("mobile_430", 430, 1300),
    ("mobile_390", 390, 1300),
]

PAGES = [
    "Home",
    "My Squad",
    "Fixture Planner",
    "Transfer Planner",
    "Scout",
    "Season Tracker",
    "AI Analyst",
]


def wait_http_ready(url: str, timeout_s: float = 90.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            r = requests.get(url, timeout=2)
            if r.status_code < 500:
                return
        except requests.RequestException:
            pass   # not up yet: try again
        time.sleep(1.0)
    raise TimeoutError(f"Streamlit not reachable at {url} within {timeout_s}s")


def click_nav_page(driver: webdriver.Edge, page_name: str) -> None:
    wait = WebDriverWait(driver, 30)
    sidebar = wait.until(
        EC.presence_of_element_located((By.CSS_SELECTOR, "[data-testid='stSidebar']"))
    )
    candidates = sidebar.find_elements(By.XPATH, ".//label[.//p]")
    target = None
    for c in candidates:
        try:
            txt = c.text.strip()
        except WebDriverException:                  # the label went stale while reading
            txt = ""
        if page_name.lower() in txt.lower():
            target = c
            break
    if target is None:
        target = sidebar.find_element(By.XPATH, f".//p[contains(normalize-space(), '{page_name}')]")
    driver.execute_script("arguments[0].scrollIntoView({block:'center'});", target)
    target.click()


def maybe_pass_entry_gate(driver: webdriver.Edge) -> None:
    # If gate appears, use saved default Team ID.
    time.sleep(1.0)
    gates = driver.find_elements(By.XPATH, "//button[normalize-space()='Enter Dashboard']")
    if not gates:
        return
    input_boxes = driver.find_elements(By.CSS_SELECTOR, "input[aria-label='FPL ID']")
    if input_boxes:
        input_boxes[0].clear()
        input_boxes[0].send_keys("9179961")
    gates[0].click()
    time.sleep(2.0)


def wait_page_render(driver: webdriver.Edge, timeout_s: float = 90.0) -> None:
    wait = WebDriverWait(driver, timeout_s)
    wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, ".fpl-shell-topbar")))
    # Spinner can linger briefly during async updates; poll until hidden/absent.
    deadline = time.time() + min(timeout_s, 20)
    while time.time() < deadline:
        spinners = driver.find_elements(By.CSS_SELECTOR, "[data-testid='stSpinner']")
        if not spinners:
            return
        visible = [s for s in spinners if s.is_displayed()]
        if not visible:
            return
        time.sleep(0.25)


def run() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SHOT_DIR.mkdir(parents=True, exist_ok=True)

    streamlit_cmd = [
        "streamlit",
        "run",
        str(APP_FILE),
        "--server.headless",
        "true",
        "--server.port",
        "8501",
        "--browser.gatherUsageStats",
        "false",
    ]
    server = subprocess.Popen(
        streamlit_cmd,
        cwd=str(ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env={**os.environ, "PYTHONUTF8": "1"},
    )

    rows = []
    driver = None
    try:
        wait_http_ready(URL, timeout_s=120.0)
        opts = Options()
        opts.add_argument("--headless=new")
        opts.add_argument("--disable-gpu")
        opts.add_argument("--disable-dev-shm-usage")
        opts.add_argument("--no-sandbox")
        driver = webdriver.Edge(options=opts)

        for vp_name, width, height in VIEWPORTS:
            driver.set_window_size(width, height)
            t0 = time.perf_counter()
            driver.get(URL)
            maybe_pass_entry_gate(driver)
            wait_page_render(driver, timeout_s=120.0)
            initial_load_s = time.perf_counter() - t0
            rows.append(
                {
                    "viewport": vp_name,
                    "page": "Home",
                    "load_seconds": round(initial_load_s, 3),
                }
            )
            driver.save_screenshot(str(SHOT_DIR / f"{vp_name}__Home.png"))

            for page in PAGES[1:]:
                t1 = time.perf_counter()
                click_nav_page(driver, page)
                try:
                    wait_page_render(driver, timeout_s=120.0)
                except TimeoutException:
                    pass
                dur = time.perf_counter() - t1
                rows.append(
                    {
                        "viewport": vp_name,
                        "page": page,
                        "load_seconds": round(dur, 3),
                    }
                )
                time.sleep(1.0)
                driver.save_screenshot(str(SHOT_DIR / f"{vp_name}__{page.replace(' ', '_')}.png"))

        with CSV_PATH.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["viewport", "page", "load_seconds"])
            writer.writeheader()
            writer.writerows(rows)
    finally:
        if driver is not None:
            driver.quit()
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()


if __name__ == "__main__":
    run()
