"""UI audit capture for the FPL Streamlit app (Playwright, Python).

Re-run after UI changes and compare docs/ui_audit/screenshots/ (local, gitignored) and
docs/ui_audit/results*.json (committed; the audit's baseline is in docs/UI_AUDIT.md).

Setup (once):
    python -m venv tools/ui_audit/.venv            (gitignored)
    tools/ui_audit/.venv/Scripts/python -m pip install -r tools/ui_audit/requirements.txt
    set PLAYWRIGHT_BROWSERS_PATH=tools/ui_audit/.venv/browsers   (the script sets it too)
    tools/ui_audit/.venv/Scripts/python -m playwright install chromium webkit

Run:
    tools/ui_audit/.venv/Scripts/python tools/ui_audit/capture.py                 # everything
    tools/ui_audit/.venv/Scripts/python tools/ui_audit/capture.py --configs phone390,laptop1366
    tools/ui_audit/.venv/Scripts/python tools/ui_audit/capture.py --only edge      # entry/invalid IDs/URL tests
    tools/ui_audit/.venv/Scripts/python tools/ui_audit/capture.py --only layout --base http://localhost:8541 \
        --stub http://localhost:8540 --stub-team 863740                          # the layout checks (layout_checks.py):
                                                                                 # exits 1 when any finds a problem
    options: --others 54837,863740,6624040,11452068 (the layout checks' other teams; 11452068 hadn't started)
             --analyst-base http://localhost:8543 (the app run with GROQ_API_KEY set: the top bar with that tab)
    options: --base URL (default the live app, https://fplanalytics.streamlit.app), --team 5558831, --no-controls,
             --no-axe

What it does, per size (phone 390x844 WebKit and 360x800 Chromium with mobile emulation, laptop
1366x768 and 1920x1080, dark mode at one phone and one laptop size):
  - every page: first-screen and full-page screenshot, load time (click to Streamlit idle), console
    errors, failed requests, sideways overflow, tap targets < 44 px, text < 16 px, truncated text,
    axe-core accessibility violations, the page text (for consistency checks)
  - controls (phone390, laptop1366): every tab, expander, selectbox option, slider end, radio option,
    some inputs with valid/invalid/empty values, each timed, screenshot on error
  - Home again after the Transfer Planner has made the plan
Edge tests: no team_id, invalid team_ids, two other real teams, reload, back/forward, URL reopen.
Navigation (step B, 20 Dec 2026): the top tab bar on laptops, the bottom tab bar on phones, More's items
(Season, Settings, the AI Analyst with its key), the Home and Players view switches (app_nav.py).
News (21 Dec 2026): the Players · News view, and on Home a player's details panel (tap the first player).
Also measured: text under 13 px, text contrast under 4.5:1, boxes that hide content behind a sideways scroll.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(ROOT / "tools" / "ui_audit" / ".venv" / "browsers"))
from playwright.sync_api import sync_playwright, Error as PWError, TimeoutError as PWTimeout  # noqa: E402
import layout_checks  # noqa: E402  (beside this script: the layout check's checks)

OUT = ROOT / "docs" / "ui_audit"
SHOTS = OUT / "screenshots"
BASE = "https://fplanalytics.streamlit.app"   # the live app, deployed from main (there is no staging step)
TEAM = 5558831
OTHER_TEAMS = "54837,863740,6624040,11452068"   # the layout check's other teams (11452068: not started yet)
# The step-B navigation (app_nav.py): page -> (tab in the bar, item under More, view switch label)
NAV = {"Home": ("Home", None, None), "Transfers": ("Transfers", None, None),
       "Chips": ("Chips", None, None), "Players": ("Players", None, "Players"), "Fixtures": ("Players", None, "Fixtures"),
       "News": ("Players", None, "News"),
       "Season": ("More", "Season", None), "Settings": ("More", "Settings", None), "More": ("More", None, None),
       "AI Analyst": ("More", "AI Analyst", None)}
SECTION_PATH = {"Home": "", "Transfers": "transfers", "Chips": "chips", "Players": "players", "More": "more",
                "Season": "season", "Settings": "settings", "AI Analyst": "analyst"}
PAGES = ["Home", "Transfers", "Chips", "Players", "Fixtures", "News", "Season", "Settings", "More", "AI Analyst"]
AXE_URL = "https://cdnjs.cloudflare.com/ajax/libs/axe-core/4.10.2/axe.min.js"

CONFIGS = {
    "phone390": dict(browser="webkit", viewport={"width": 390, "height": 844}, device_scale_factor=3,
                     is_mobile=True, has_touch=True, color_scheme="light",
                     user_agent="Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) AppleWebKit/605.1.15 "
                                "(KHTML, like Gecko) Version/17.0 Mobile/15E148 Safari/604.1"),
    "phone360": dict(browser="chromium", viewport={"width": 360, "height": 800}, device_scale_factor=3,
                     is_mobile=True, has_touch=True, color_scheme="light",
                     user_agent="Mozilla/5.0 (Linux; Android 13; Pixel 7) AppleWebKit/537.36 (KHTML, like Gecko) "
                                "Chrome/131.0.0.0 Mobile Safari/537.36"),
    "laptop1366": dict(browser="chromium", viewport={"width": 1366, "height": 768}, device_scale_factor=1,
                       is_mobile=False, has_touch=False, color_scheme="light"),
    "laptop1920": dict(browser="chromium", viewport={"width": 1920, "height": 1080}, device_scale_factor=1,
                       is_mobile=False, has_touch=False, color_scheme="light"),
    "phone390-dark": dict(browser="webkit", viewport={"width": 390, "height": 844}, device_scale_factor=3,
                          is_mobile=True, has_touch=True, color_scheme="dark",
                          user_agent="Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) AppleWebKit/605.1.15 "
                                     "(KHTML, like Gecko) Version/17.0 Mobile/15E148 Safari/604.1"),
    "laptop1366-dark": dict(browser="chromium", viewport={"width": 1366, "height": 768}, device_scale_factor=1,
                            is_mobile=False, has_touch=False, color_scheme="dark"),
}
CONTROL_CONFIGS = {"phone390", "laptop1366"}
SUFFIX = ""   # added to page screenshot names (e.g. "_deadline1110" for state captures), set from --tag


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def is_cloud(base: str) -> bool:
    """Streamlit Cloud runs the app inside an iframe at /~/+/; a local run serves it at /."""
    return ".streamlit.app" in base


def app_url(base: str, query: str = "") -> str:
    root = f"{base}/~/+/" if is_cloud(base) else f"{base.rstrip('/')}/"
    return root + (f"?{query}" if query else "")


# ── Streamlit helpers ────────────────────────────────────────────────────────────────────────────

IDLE_JS = """() => {
  const app = document.querySelector('.stApp');
  const state = app ? app.getAttribute('data-test-script-state') : null;
  const spin = [...document.querySelectorAll('[data-testid="stSpinner"]')].some(e => e.offsetParent !== null);
  const conn = /connecting|please wait/i.test((document.querySelector('[data-testid="stStatusWidget"]')||{}).innerText||'');
  return {state, busy: state === 'running' || spin || conn, ready: !!app};
}"""


def wait_idle(page, timeout: float = 120.0, quiet: int = 3) -> float | None:
    """Seconds until Streamlit has finished running (script state not 'running', no spinner) for
    `quiet` checks in a row; None on timeout."""
    t0, ok = time.time(), 0
    while time.time() - t0 < timeout:
        try:
            s = page.evaluate(IDLE_JS)
        except Exception:
            s = {"busy": True, "ready": False}
        ok = ok + 1 if (s.get("ready") and not s.get("busy")) else 0
        if ok >= quiet:
            return round(time.time() - t0 - 0.4 * (quiet - 1), 2)
        time.sleep(0.4)
    return None


def wake(page, base: str) -> dict:
    """Open the outer app URL and press the wake-up button if the app is asleep."""
    t0 = time.time()
    page.goto(base, wait_until="domcontentloaded", timeout=120000)
    if not is_cloud(base):      # a local run never sleeps
        page.wait_for_selector(".stApp", timeout=120000)
        return {"was_asleep": False, "seconds": round(time.time() - t0, 1)}
    woke = False
    for _ in range(90):
        btn = page.query_selector("button:has-text('get this app back up')")
        if btn:
            btn.click()
            woke = True
        if any("/~/+/" in f.url for f in page.frames):
            fr = next(f for f in page.frames if "/~/+/" in f.url)
            try:
                if fr.query_selector(".stApp"):
                    break
            except PWError as e:    # the frame navigated while we looked: try again
                print(f"wake: frame not ready ({str(e)[:80]})")
        time.sleep(2)
    return {"was_asleep": woke, "seconds": round(time.time() - t0, 1)}


def main_scroller(page):
    return page.evaluate("""() => {
      const m = document.querySelector('[data-testid="stMain"]') || document.querySelector('section.main');
      return m ? {h: m.scrollHeight, w: m.scrollWidth, cw: m.clientWidth} : {h: document.body.scrollHeight, w: 0, cw: 0};
    }""")


def shot_full(page, path: Path, vp: dict):
    """Full-page screenshot: grow the viewport to the main container's height (Streamlit scrolls an
    inner element, so Playwright's full_page alone misses it)."""
    dpr = float(page.evaluate("() => window.devicePixelRatio") or 1)
    h = min(int(main_scroller(page)["h"]) + 120, 16000, int(32000 / dpr))   # Playwright's limit: 32767 px
    page.set_viewport_size({"width": vp["width"], "height": max(vp["height"], h)})
    time.sleep(0.8)
    page.screenshot(path=str(path), full_page=True)
    page.set_viewport_size(vp)
    time.sleep(0.4)


def current_path(page) -> str:
    """The app's URL path ('' for Home), inside Streamlit Cloud's frame too."""
    url = page.url.split("?")[0].rstrip("/")
    return url.rsplit("/", 1)[-1] if url.count("/") > 2 else ""


def nav_to(page, name: str, mobile: bool) -> dict:
    """Go to a page with the tab bars (phone: the bottom bar, More's page; laptop: the top bar) and the view
    switch; returns taps needed and seconds to idle. ok False when the page has no way in (the AI Analyst
    without its key)."""
    tab, item, view = NAV[name]
    bar = ".st-key-fl_bottombar" if mobile else ".st-key-fl_topbar"
    want = SECTION_PATH[item or tab]
    taps = 0
    t0 = time.time()
    try:
        if current_path(page) != want or name == "More":
            if not mobile:      # laptops: every page is a tab of its own (More's pages too; Settings is the gear
                                # after the team's name, with the same key, so the same selector finds it)
                link = page.locator(f".st-key-fl_topbar .st-key-fl_nav_{SECTION_PATH[item or tab] or 'home'} a")
                if not link.count():
                    return {"ok": False, "taps": taps, "seconds": None}
                link.first.click(timeout=15000)
                taps += 1
            elif item is None:
                page.locator(f"{bar} .st-key-fl_tab_{tab.lower()} a").first.click(timeout=15000)
                taps += 1
            else:               # phones: More, then the page
                page.locator(f"{bar} .st-key-fl_tab_more a").first.click(timeout=15000)
                taps += 1
                time.sleep(0.6)
                wait_idle(page)
                link = page.locator("[class*='st-key-fl_more_'] a").filter(has_text=item)
                if not link.count():
                    return {"ok": False, "taps": taps, "seconds": None}
                link.first.click(timeout=15000)
                taps += 1
            time.sleep(0.6)
            wait_idle(page)
        if view:
            lab = page.locator("[class*='st-key-view_'] label").filter(has_text=view).first
            if not lab.locator("input").is_checked():
                lab.click(timeout=15000)
                taps += 1
                time.sleep(0.6)
    except (PWError, PWTimeout) as e:
        print(f"nav_to {name}: {str(e)[:120]}")
        return {"ok": False, "taps": taps, "seconds": None}
    secs = wait_idle(page)
    return {"ok": True, "taps": taps, "seconds": round(time.time() - t0, 2) if secs is not None else None,
            "url": page.url}


MEASURE_JS = r"""(vw) => {
  const vis = e => { const r=e.getBoundingClientRect(); const s=getComputedStyle(e);
      return r.width>0 && r.height>0 && s.visibility!=='hidden' && s.display!=='none'; };
  const main = document.querySelector('[data-testid="stMain"]') || document.body;
  const out = {};
  // sideways overflow
  const de = document.documentElement;
  out.doc_overflow = de.scrollWidth - de.clientWidth;
  out.main_overflow = main.scrollWidth - main.clientWidth;
  const wide = [];
  for (const e of main.querySelectorAll('*')) {
    const r = e.getBoundingClientRect();
    if (r.width>0 && r.right > vw + 2 && r.left < vw) {
      // only report elements not inside a horizontally scrollable parent
      let p=e.parentElement, scroll=false;
      while (p && p!==main) { const s=getComputedStyle(p); if (/(auto|scroll|hidden)/.test(s.overflowX) && p.scrollWidth>p.clientWidth) {scroll=true;break;} p=p.parentElement; }
      if (!scroll) wide.push((e.getAttribute('data-testid')||e.className||e.tagName).toString().slice(0,60)+' right='+Math.round(r.right));
    }
  }
  out.wide_elements = [...new Set(wide)].slice(0,15);
  // tap targets
  const taps = [];
  for (const e of document.querySelectorAll('button, a[href], input, textarea, [role="tab"], [role="radio"], [role="checkbox"], [role="slider"], [role="switch"], [data-baseweb="select"], summary')) {
    if (!vis(e)) continue;
    let r = e.getBoundingClientRect();
    if (e.matches('input[type="radio"],input[type="checkbox"]')) { const l=e.closest('label'); if (l) r=l.getBoundingClientRect(); }
    if (r.height < 44 || r.width < 44) taps.push({t:(e.innerText||e.getAttribute('aria-label')||e.getAttribute('placeholder')||e.tagName).trim().slice(0,40), w:Math.round(r.width), h:Math.round(r.height)});
  }
  out.small_taps_n = taps.length; out.small_taps = taps.slice(0,25);
  // text sizes
  const sizes = {}; let total=0, small=0, minpx=99;
  const walker = document.createTreeWalker(main, NodeFilter.SHOW_TEXT);
  while (walker.nextNode()) {
    const n = walker.currentNode; const t=(n.textContent||'').trim(); if (t.length<3) continue;
    const el=n.parentElement; if(!el||!vis(el)) continue;
    const px=parseFloat(getComputedStyle(el).fontSize); const k=Math.round(px);
    sizes[k]=(sizes[k]||0)+t.length; total+=t.length; if(px<16) small+=t.length; if(px<minpx) minpx=px;
  }
  out.text_chars=total; out.text_under16_share= total? +(small/total).toFixed(2):0; out.min_font_px=minpx; out.font_hist=sizes;
  // truncated text (ellipsis or line clamp)
  const trunc=[];
  for (const e of main.querySelectorAll('*')) {
    if (!vis(e) || !e.innerText) continue; const s=getComputedStyle(e);
    const clip = (s.textOverflow==='ellipsis' && e.scrollWidth>e.clientWidth+1) || (s.webkitLineClamp && s.webkitLineClamp!=='none' && e.scrollHeight>e.clientHeight+2);
    if (clip) trunc.push(e.innerText.trim().slice(0,160));
  }
  out.truncated=[...new Set(trunc)].slice(0,20);
  // errors on the page
  out.exceptions=[...document.querySelectorAll('[data-testid="stException"]')].map(e=>e.innerText.slice(0,200));
  out.alerts=[...document.querySelectorAll('[data-testid="stAlert"]')].filter(vis).map(e=>e.innerText.trim().slice(0,220));
  // HTML shown as text (Markdown turned part of a card into a code block, audit I-DL-2)
  const txt = main.innerText || ''; const raw = [];
  for (const tag of ['<div', '</div', '<ul', '<span']) {
    let i = txt.indexOf(tag);
    while (i >= 0 && raw.length < 10) { raw.push(txt.slice(Math.max(0, i - 40), i + 80).replace(/\s+/g, ' ')); i = txt.indexOf(tag, i + 1); }
  }
  out.raw_html = raw;
  out.main_height=main.scrollHeight;
  // text under 13 px (none allowed), and the smallest sizes seen
  const tiny = [];
  const w2 = document.createTreeWalker(main, NodeFilter.SHOW_TEXT);
  while (w2.nextNode()) { const n=w2.currentNode; const t=(n.textContent||'').trim(); if (t.length<2) continue;
    const el=n.parentElement; if(!el||!vis(el)) continue; const px=parseFloat(getComputedStyle(el).fontSize);
    if (px < 12.95) tiny.push(Math.round(px*10)/10 + 'px ' + t.slice(0,50)); }
  out.under13 = [...new Set(tiny)].slice(0, 20); out.under13_n = tiny.length;
  // contrast: each visible text's colour against the first solid background behind it
  const rgb = c => { const m = (c||'').match(/rgba?\(([^)]+)\)/); if(!m) return null; const v=m[1].split(',').map(x=>parseFloat(x)); return {r:v[0],g:v[1],b:v[2],a:v.length>3?v[3]:1}; };
  const lum = c => { const f = x => { x/=255; return x<=0.03928 ? x/12.92 : Math.pow((x+0.055)/1.055, 2.4); }; return 0.2126*f(c.r)+0.7152*f(c.g)+0.0722*f(c.b); };
  const bgOf = el => { let acc=null; for (let e=el; e; e=e.parentElement) { const s=getComputedStyle(e); const c=rgb(s.backgroundColor);
      if (s.backgroundImage && s.backgroundImage!=='none' && !/gradient/.test(s.backgroundImage)) return null;
      if (c && c.a>0.85) return c; } return {r:15,g:27,b:51,a:1}; };
  const low = [];
  const w3 = document.createTreeWalker(main, NodeFilter.SHOW_TEXT);
  while (w3.nextNode()) { const n=w3.currentNode; const t=(n.textContent||'').trim(); if (t.length<2) continue;
    const el=n.parentElement; if(!el||!vis(el)) continue; if (el.closest('svg, canvas, .js-plotly-plot, [data-testid="stImage"]')) continue;
    const s=getComputedStyle(el); const fg=rgb(s.color); const bg=bgOf(el); if(!fg||!bg) continue;
    const op = parseFloat(s.opacity||'1');
    const a = fg.a*op; const mix = {r: fg.r*a+bg.r*(1-a), g: fg.g*a+bg.g*(1-a), b: fg.b*a+bg.b*(1-a)};
    const L1=lum(mix), L2=lum(bg); const ratio=(Math.max(L1,L2)+0.05)/(Math.min(L1,L2)+0.05);
    if (ratio < 4.5) low.push(ratio.toFixed(2) + ' ' + t.slice(0,50)); }
  out.low_contrast = [...new Set(low)].slice(0, 20); out.low_contrast_n = low.length;
  // boxes that hide content behind their own sideways scroll (tables included)
  const sb = [];
  for (const e of main.querySelectorAll('*')) { if (!vis(e)) continue; const s=getComputedStyle(e);
    if (/(auto|scroll)/.test(s.overflowX) && e.scrollWidth > e.clientWidth + 2)
      sb.push(((e.getAttribute('data-testid')||e.className||e.tagName)+'').slice(0,50) + ' ' + e.clientWidth + '/' + e.scrollWidth); }
  out.scroll_boxes = [...new Set(sb)].slice(0, 15);
  out.dataframes = main.querySelectorAll('[data-testid="stDataFrame"]').length;
  return out;
}"""

FIRST_SCREEN_JS = r"""(vh) => {
  // Where the key Home items sit: the bottom of each call's card, inside the first screen (above the phone's tab bar)?
  const bar = document.querySelector('.st-key-fl_bottombar'); const barTop = bar && bar.getBoundingClientRect().height ? bar.getBoundingClientRect().top : vh;
  const find = (re) => { for (const e of document.querySelectorAll('.kpi-label, .section-header, .fl-card-title, h1, h2, h3')) {
      if (re.test(e.innerText||'')) { const card = e.closest('.fpl-card, .fl-card, .rec-box') || e; const r=card.getBoundingClientRect();
        return {top:Math.round(r.top), bottom:Math.round(r.bottom), in_first_screen: r.bottom <= Math.min(vh, barTop)}; } } return null; };
  return {transfer: find(/^Transfer/i), captain: find(/^Captain/i), chip: find(/^Chip/i)};
}"""


def page_text(page) -> str:
    try:
        return page.evaluate("() => (document.querySelector('[data-testid=\"stMain\"]')||document.body).innerText")
    except PWError as e:
        print(f"page text unreadable: {str(e)[:80]}")
        return ""


def run_axe(page, axe_src: str | None) -> list:
    if not axe_src:
        return []
    try:
        page.add_script_tag(content=axe_src)
        res = page.evaluate("""async () => { const r = await axe.run(document, {resultTypes:['violations']});
            return r.violations.map(v => ({id:v.id, impact:v.impact, help:v.help, n:v.nodes.length,
              sample:v.nodes.slice(0,3).map(n => (n.target||[]).join(' ').slice(0,90) + ' | ' + (n.failureSummary||'').split('\\n').slice(1,2).join('').slice(0,120))})); }""")
        return res
    except Exception as e:
        return [{"id": "axe-error", "help": str(e)[:200]}]


# ── Controls ─────────────────────────────────────────────────────────────────────────────────────

def errors_now(page) -> list:
    try:
        return page.evaluate("""() => [...document.querySelectorAll('[data-testid="stException"]')].map(e=>e.innerText.slice(0,200))
            .concat([...document.querySelectorAll('[data-testid="stAlert"]')].map(e=>e.innerText).filter(t=>/error|traceback|exception/i.test(t)).map(t=>t.slice(0,200)))""")
    except Exception:
        return ["page evaluate failed"]


def timed(page, fn, label: str, log: list, cfg: str, pg: str, shot_on_error=True):
    t0 = time.time()
    rec = {"control": label}
    try:
        fn()
        time.sleep(0.5)
        w = wait_idle(page, timeout=90)
        rec["seconds"] = round(time.time() - t0, 2) if w is not None else None
        errs = errors_now(page)
        if errs:
            rec["errors"] = errs
    except Exception as e:
        rec["fail"] = str(e).splitlines()[0][:200]
    if shot_on_error and (rec.get("errors") or rec.get("fail") or rec.get("seconds") is None):
        p = SHOTS / f"{slug(pg)}_{cfg}_ctl-{slug(label)[:50]}.png"
        try:
            page.screenshot(path=str(p))
            rec["screenshot"] = p.name
        except PWError as e:
            rec["screenshot_error"] = str(e)[:120]
    log.append(rec)
    return rec


def exercise_controls(page, pg: str, cfg: str, vp: dict) -> list:
    log: list = []
    main = '[data-testid="stMain"]'
    # tabs
    tabs = page.query_selector_all(f'{main} [role="tab"]')
    for i, t in enumerate(tabs):
        name = (t.inner_text() or f"tab{i}").strip()
        timed(page, lambda t=t: t.click(), f"tab {name}", log, cfg, pg)
        try:
            page.screenshot(path=str(SHOTS / f"{slug(pg)}_{cfg}_tab-{slug(name)[:30]}.png"))
        except PWError as e:
            log.append({"control": f"screenshot tab {name}", "fail": str(e)[:120]})
    # expanders (open each, then screenshot the page full)
    for i, s in enumerate(page.query_selector_all(f'{main} [data-testid="stExpander"] summary')):
        if not s.is_visible():      # inside a tab the pass has just left: not on screen
            continue
        name = (s.inner_text() or f"exp{i}").strip()
        timed(page, lambda s=s: s.click(), f"expander {name}", log, cfg, pg)
    # radios in the main area (each option)
    for gi, grp in enumerate(page.query_selector_all(f'{main} [data-testid="stRadio"]')):
        if not grp.is_visible() or grp.evaluate("e => !!e.closest('[class*=\"st-key-view_\"]')"):
            continue        # hidden, or the view switch (it changes the page: the views are captured as pages)
        labels = grp.query_selector_all("label")
        for l in labels[1:] + labels[:1]:
            name = (l.inner_text() or "").strip()
            timed(page, lambda l=l: l.click(), f"radio {name}", log, cfg, pg)
    # selectboxes: open, try every option (max 8), back to the first
    for si in range(len(page.query_selector_all(f'{main} [data-testid="stSelectbox"]'))):
        boxes = page.query_selector_all(f'{main} [data-testid="stSelectbox"]')
        if si >= len(boxes):
            break
        if not boxes[si].is_visible():
            continue
        lbl = (boxes[si].query_selector("label") or boxes[si]).inner_text().strip()[:40]
        try:
            boxes[si].query_selector('[data-baseweb="select"]').click()
            time.sleep(0.6)
            opts = [o.inner_text().strip() for o in page.query_selector_all('[role="option"]')]
            page.keyboard.press("Escape")
        except Exception as e:
            log.append({"control": f"select {lbl}", "fail": str(e)[:150]})
            continue
        log.append({"control": f"select {lbl}", "options": opts[:40], "n_options": len(opts)})
        for oi, on in enumerate(opts[:8]):
            def pick(si=si, on=on):
                b = page.query_selector_all(f'{main} [data-testid="stSelectbox"]')[si]
                b.query_selector('[data-baseweb="select"]').click()
                time.sleep(0.5)
                page.get_by_role("option", name=on, exact=True).first.click()
            timed(page, pick, f"select {lbl} = {on}", log, cfg, pg)
    # sliders: Home and End keys
    for i in range(len(page.query_selector_all(f'{main} [role="slider"]'))):
        for key in ("Home", "End"):
            def press(i=i, key=key):
                sl = page.query_selector_all(f'{main} [role="slider"]')[i]
                sl.focus()
                page.keyboard.press(key)
            timed(page, press, f"slider {i} {key}", log, cfg, pg)
    # multiselects: open and add the first unselected option
    for i in range(len(page.query_selector_all(f'{main} [data-testid="stMultiSelect"]'))):
        def add(i=i):
            ms = page.query_selector_all(f'{main} [data-testid="stMultiSelect"]')[i]
            ms.query_selector('[data-baseweb="select"]').click()
            time.sleep(0.5)
            o = page.query_selector('[role="option"]')
            if o:
                o.click()
            page.keyboard.press("Escape")
        timed(page, add, f"multiselect {i} add first option", log, cfg, pg)
    # text inputs in the main area (e.g. Scout search): valid / no match / empty
    for i, inp in enumerate(page.query_selector_all(f'{main} [data-testid="stTextInput"] input')):
        for val in ("Haaland", "zzzz", ""):
            def typ(inp=inp, val=val):
                inp.fill(val)
                inp.press("Enter")
            timed(page, typ, f"text input {i} = '{val}'", log, cfg, pg)
    # toggles
    for i, tg in enumerate(page.query_selector_all(f'{main} [data-testid="stCheckbox"] label, {main} .stToggle label')):
        timed(page, lambda tg=tg: tg.click(), f"toggle {i}", log, cfg, pg)
    try:
        shot_full(page, SHOTS / f"{slug(pg)}_{cfg}_controls-full.png", vp)
    except PWError as e:
        log.append({"control": "screenshot controls-full", "fail": str(e)[:120]})
    return log


def settings_inputs(page, cfg: str, mobile: bool) -> list:
    """Settings page inputs: free transfers (valid / out of range / empty), bank override, team ID (letters,
    empty, a pasted FPL link), Refresh."""
    log: list = []
    nav_to(page, "Settings", mobile)
    main = '[data-testid="stMain"]'

    def num_input(label):
        return page.locator(f'{main} input[aria-label^="{label}"]').first

    def setnum(label, val):
        def f():
            inp = num_input(label)
            inp.fill(val)
            inp.press("Enter")
        return f
    for v in ("0", "5", "9", "-1", "", "1"):
        timed(page, setnum("Free transfers", v), f"settings free transfers = '{v}'", log, cfg, "Settings")
        try:
            log[-1]["value_after"] = num_input("Free transfers").input_value(timeout=5000)
            log[-1]["alerts"] = page.evaluate("() => [...document.querySelectorAll('[data-testid=\"stMain\"] [data-testid=\"stAlert\"], [data-testid=\"stTooltipContent\"]')].map(e=>e.innerText.slice(0,150))")
        except PWError as e:
            log[-1]["value_after"] = f"unreadable: {str(e)[:80]}"
    for v in ("2.5", "0"):
        timed(page, setnum("Bank override", v), f"settings bank override = '{v}'", log, cfg, "Settings")
    for v in ("abc", "", f"https://fantasy.premierleague.com/entry/{TEAM}/event/16"):
        def team(v=v):
            page.locator(f'{main} .st-key-cfg_team_id_text input').first.fill(v)
            page.locator(f'{main} .st-key-apply_team_id_btn button').first.click()
        timed(page, team, f"settings team id = '{v}' + GO", log, cfg, "Settings")
        log[-1]["alerts"] = [a for a in page.evaluate("() => [...document.querySelectorAll('[data-testid=\"stAlert\"]')].map(e=>e.innerText.slice(0,150))")]
        log[-1]["url"] = page.url
    try:
        page.screenshot(path=str(SHOTS / f"settings_{cfg}_open.png"))
    except PWError as e:
        log.append({"control": "screenshot settings", "fail": str(e)[:120]})
    timed(page, lambda: page.locator(f'{main} .st-key-sidebar_refresh_data button:visible').first.click(),
          "settings Refresh Data", log, cfg, "Settings")
    return log


# ── Runs ─────────────────────────────────────────────────────────────────────────────────────────

def new_context(pw, cfg: dict):
    browser = getattr(pw, cfg["browser"]).launch()
    kw = {k: v for k, v in cfg.items() if k != "browser"}
    return browser, browser.new_context(**kw)


def attach_logs(page, store: dict):
    store.setdefault("console", [])
    store.setdefault("failed", [])
    page.on("console", lambda m: store["console"].append({"type": m.type, "text": m.text[:300]})
            if m.type in ("error", "warning") else None)
    page.on("requestfailed", lambda r: store["failed"].append({"url": r.url[:160], "err": (r.failure or "")[:100]}))
    page.on("response", lambda r: store["failed"].append({"url": r.url[:160], "status": r.status}) if r.status >= 400 else None)


def player_details(page, name: str) -> dict:
    """Home: tap the first player on the pitch, screenshot his details panel (news facts included), close it."""
    btn = page.locator("[class*='st-key-fl_pitch_'] .stButton button").first
    try:
        t0 = time.time()
        btn.click(timeout=15000)
        time.sleep(0.6)
        secs = wait_idle(page)
        panel = page.locator(".fl-details").first
        panel.scroll_into_view_if_needed(timeout=15000)
        page.screenshot(path=str(SHOTS / f"home_{name}_player-details{SUFFIX}.png"))
        text = panel.inner_text(timeout=5000)
        btn.click(timeout=15000)          # close it again
        time.sleep(0.6)
        wait_idle(page)
        page.evaluate("window.scrollTo(0, 0)")
        return {"ok": True, "seconds": round(time.time() - t0, 2) if secs is not None else None,
                "has_news": "Latest news" in text, "text": text[:1500]}
    except (PWError, PWTimeout) as e:
        return {"ok": False, "fail": str(e)[:200]}


def run_config(pw, name: str, args, axe_src) -> dict:
    cfg = CONFIGS[name]
    mobile = cfg.get("is_mobile", False)
    browser, ctx = new_context(pw, cfg)
    page = ctx.new_page()
    res = {"config": name, "pages": {}}
    logs: dict = {}
    attach_logs(page, logs)
    t0 = time.time()
    page.goto(app_url(args.base, f"team_id={args.team}"), wait_until="domcontentloaded", timeout=120000)
    res["first_load_seconds"] = wait_idle(page, timeout=180)
    res["first_load_wall"] = round(time.time() - t0, 1)
    order = PAGES + ["Home"]
    for idx, pg in enumerate(order):
        state = "after-plan" if idx == len(order) - 1 else "default"
        key = pg if state == "default" else f"{pg} ({state})"
        logs["console"], logs["failed"] = [], []
        if idx == 0:
            nav = {"ok": True, "taps": 0, "seconds": res["first_load_seconds"]}
            page.screenshot(path=str(SHOTS / f"home_{name}_arrival{SUFFIX}.png"))
        elif pg == "More" and not mobile:
            continue        # laptops have no More tab: its pages are tabs of their own
        else:
            nav = nav_to(page, pg, mobile)
            if not nav["ok"]:
                res["pages"][key] = {"nav": nav, "skipped": "no way in (the AI Analyst without its key)"}
                print(f"[{name}] {key}: no link", flush=True)
                continue
        time.sleep(0.5)
        base = f"{slug(pg)}_{name}" + ("" if state == "default" else "_after-plan") + SUFFIX
        vp = cfg["viewport"]
        page.screenshot(path=str(SHOTS / f"{base}_first.png"))
        m = page.evaluate(MEASURE_JS, vp["width"])
        if pg == "Home":
            m["first_screen"] = page.evaluate(FIRST_SCREEN_JS, vp["height"])
        m["url"] = page.url
        shot_full(page, SHOTS / f"{base}_full.png", vp)
        entry = {"nav": nav, "measure": m, "text": page_text(page)[:12000]}
        if pg == "Home" and state == "default":
            entry["player_details"] = player_details(page, name)
        if not args.no_axe and state == "default" and name in ("phone390", "laptop1366", "phone390-dark", "laptop1366-dark"):
            entry["axe"] = run_axe(page, axe_src)
        # rerun time: same page again (a click with no change)
        if state == "default" and name in CONTROL_CONFIGS and not args.no_controls:
            entry["controls"] = exercise_controls(page, pg, name, vp)
        entry["console"] = list(logs["console"])[:30]
        entry["failed"] = list(logs["failed"])[:30]
        res["pages"][key] = entry
        print(f"[{name}] {key}: nav {nav} overflow={m['main_overflow']}/{m['doc_overflow']} "
              f"small_taps={m['small_taps_n']} under16={m['text_under16_share']} trunc={len(m['truncated'])}", flush=True)
        if m.get("raw_html"):
            res.setdefault("raw_html_pages", []).append(key)
            print(f"[{name}] {key}: RAW HTML SHOWN AS TEXT: {m['raw_html'][:3]}", flush=True)
    if name in CONTROL_CONFIGS and not args.no_controls:
        try:
            res["settings_controls"] = settings_inputs(page, name, mobile)
        except (PWError, PWTimeout) as e:
            res["settings_controls"] = [{"control": "settings", "fail": str(e)[:200]}]
    res["final_url"] = page.url
    browser.close()
    return res


def edge_tests(pw, args) -> dict:
    out = {}
    for name in ("laptop1366", "phone390"):
        cfg = CONFIGS[name]
        mobile = cfg["is_mobile"]
        browser, ctx = new_context(pw, cfg)
        page = ctx.new_page()
        r: dict = {}
        # no team_id: the entry gate, then letters / empty / zero / a real id
        page.goto(app_url(args.base), wait_until="domcontentloaded", timeout=120000)
        r["no_team_seconds"] = wait_idle(page)
        page.screenshot(path=str(SHOTS / f"entry_{name}_no-team-id.png"))
        shot_full(page, SHOTS / f"entry_{name}_no-team-id_full.png", cfg["viewport"])
        r["entry_measure"] = page.evaluate(MEASURE_JS, cfg["viewport"]["width"])
        r["entry_text"] = page_text(page)[:3000]
        r["entry_inputs"] = []
        for val in ("abc", "", "0", str(args.team)):
            try:
                inp = page.locator('input[aria-label="Your FPL Team ID"]').first
                inp.fill(val)
                inp.press("Tab")
                page.get_by_role("button", name=re.compile("Enter Dashboard")).first.click()
                time.sleep(0.8)
                w = wait_idle(page)
                txt = page_text(page)[:600]
                page.screenshot(path=str(SHOTS / f"entry_{name}_typed-{slug(val) or 'empty'}.png"))
                r["entry_inputs"].append({"value": val, "seconds": w, "text": txt, "url": page.url})
            except Exception as e:
                r["entry_inputs"].append({"value": val, "fail": str(e)[:150]})
                break
        # invalid team ids in the URL
        r["bad_ids"] = {}
        for bad in ("0", "99999999999", "abc"):
            page.goto(app_url(args.base, f"team_id={bad}"), wait_until="domcontentloaded", timeout=120000)
            w = wait_idle(page)
            page.screenshot(path=str(SHOTS / f"home_{name}_team-id-{slug(bad)}.png"))
            r["bad_ids"][bad] = {"seconds": w, "text": page_text(page)[:800]}
        # other real teams
        r["other_teams"] = {}
        for tid in args.other_teams:
            page.goto(app_url(args.base, f"team_id={tid}"), wait_until="domcontentloaded", timeout=120000)
            w = wait_idle(page, timeout=180)
            page.screenshot(path=str(SHOTS / f"home_{name}_team-{tid}.png"))
            t_home = page_text(page)[:3000]
            n = nav_to(page, "Transfers", mobile)
            page.screenshot(path=str(SHOTS / f"transfer-planner_{name}_team-{tid}.png"))
            r["other_teams"][tid] = {"home_seconds": w, "home_text": t_home, "tp_nav": n,
                                     "tp_text": page_text(page)[:3000], "errors": errors_now(page)}
        # URL keeps the page? reload, back/forward, reopen in a new tab
        page.goto(app_url(args.base, f"team_id={args.team}"), wait_until="domcontentloaded", timeout=120000)
        wait_idle(page)
        nav_to(page, "Players", mobile)
        r["url_on_scout"] = page.url
        page.reload(wait_until="domcontentloaded")
        wait_idle(page)
        r["after_reload_page_title"] = page.evaluate("() => (document.querySelector('h1.fl-title')||{}).innerText||''")
        page.screenshot(path=str(SHOTS / f"scout_{name}_after-reload.png"))
        nav_to(page, "Players", mobile)
        nav_to(page, "Chips", mobile)
        try:
            page.go_back(wait_until="domcontentloaded", timeout=30000)
            time.sleep(2)
            r["after_back_url"] = page.url
            r["after_back_title"] = page.evaluate("() => (document.querySelector('h1.fl-title')||{}).innerText||''")
        except Exception as e:
            r["after_back_url"] = f"failed: {e}"[:150]
        p2 = ctx.new_page()
        p2.goto(r["url_on_scout"], wait_until="domcontentloaded", timeout=120000)
        wait_idle(p2)
        r["reopened_url_page_title"] = p2.evaluate("() => (document.querySelector('h1.fl-title')||{}).innerText||''")
        browser.close()
        out[name] = r
        print(f"[edge {name}] done", flush=True)
    return out


def flows(pw, args) -> dict:
    """Paths the generic control pass can't reach (inside tabs or across pages), at phone390 and laptop1366."""
    out = {}
    for name in ("phone390", "laptop1366"):
        cfg = CONFIGS[name]
        mobile = cfg["is_mobile"]
        browser, ctx = new_context(pw, cfg)
        page = ctx.new_page()
        r: dict = {}
        page.goto(app_url(args.base, f"team_id={args.team}"), wait_until="domcontentloaded", timeout=120000)
        wait_idle(page)
        main = '[data-testid="stMain"]'

        def step(label, fn, shot=None):
            t0 = time.time()
            rec = {"step": label}
            try:
                fn()
                time.sleep(0.6)
                rec["seconds"] = wait_idle(page)
                rec["errors"] = errors_now(page)
                rec["alerts"] = page.evaluate("() => [...document.querySelectorAll('[data-testid=stAlert]')].map(e=>e.innerText.trim().slice(0,200))")
            except Exception as e:
                rec["fail"] = str(e).splitlines()[0][:200]
            rec["wall"] = round(time.time() - t0, 2)
            if shot:
                try:
                    page.screenshot(path=str(SHOTS / f"{shot}_{name}.png"))
                    rec["screenshot"] = f"{shot}_{name}.png"
                except PWError as e:
                    rec["screenshot_error"] = str(e)[:120]
            r.setdefault("steps", []).append(rec)
            return rec

        # Home's pitch: tap a player -> his details in place -> Plan a transfer -> Transfers with him in focus
        nav_to(page, "Home", mobile)
        step("Home: tap a player on the pitch", lambda: page.locator("[class*='st-key-fl_pl_'] button").nth(5).click(),
             "home_player-details")
        def details_full():
            shot_full(page, SHOTS / f"home_{name}_player-details_full.png", cfg["viewport"])
        step("Home: player details full page", details_full)
        step("Home: Plan a transfer", lambda: page.get_by_role("button", name="Plan a transfer").first.click(force=True),
             "transfer-planner_focus")
        r["focus_panel_top"] = page.evaluate("""() => { const b=[...document.querySelectorAll('.rec-box')][0];
            return b ? {top: Math.round(b.getBoundingClientRect().top), text: b.innerText.slice(0, 80)} : null; }""")
        r["after_plan_transfer_page"] = page.evaluate("() => (document.querySelector('h1.fl-title')||{}).innerText||''")
        step("Transfer Planner: select first replacement", lambda: page.get_by_role("button", name="Select", exact=True).first.click(force=True),
             "transfer-planner_focus-selected")
        step("Transfer Planner: Clear focus", lambda: page.get_by_role("button", name=re.compile("Clear focus")).first.click(force=True))
        # Transfer Planner expander inside tab 2
        def tab2_expander():
            page.get_by_role("tab", name=re.compile("2 Transfers")).first.click(force=True)
            time.sleep(1.5)
            page.locator(f'{main} [data-testid="stExpander"] summary').filter(has_text="Other 2-move").first.click(force=True)
        step("Transfer Planner: 2 Transfers > Other 2-move options", tab2_expander, "transfer-planner_other-2-moves")
        step("Transfer Planner: week plan radio Roll", lambda: page.locator(f'{main} [data-testid="stRadio"] label').filter(has_text="Roll").first.click(force=True),
             "transfer-planner_plan-roll")
        # Scout compare two players
        nav_to(page, "Players", mobile)
        def compare():
            page.get_by_role("tab", name="Player Comparison").first.click()
            time.sleep(1.2)
            for lab, who in (("Player A", "Haaland"), ("Player B", "Thiago")):
                box = page.locator(f'{main} [data-testid="stSelectbox"]').filter(has_text=lab).first
                box.locator('[data-baseweb="select"]').click()
                time.sleep(0.4)
                page.keyboard.type(who)
                time.sleep(0.6)
                page.get_by_role("option").first.click()
                time.sleep(0.6)
                wait_idle(page)
        step("Scout: compare Haaland vs Thiago", compare)
        def comp_full():
            shot_full(page, SHOTS / f"scout_{name}_compare-haaland-thiago_full.png", cfg["viewport"])
        step("Scout: compare full page", comp_full)
        def shortlist():
            page.get_by_role("tab", name="Pts vs Price").first.click()
            time.sleep(1.2)
            page.locator(f'{main} [data-testid="stExpander"] summary').filter(has_text="shortlist").first.click()
        step("Scout: View shortlist table", shortlist, "scout_shortlist")
        # Season Tracker expanders
        nav_to(page, "Season", mobile)
        step("Season: Your transfers, scored", lambda: page.locator(f'{main} [data-testid="stExpander"] summary').filter(has_text="transfers, scored").first.click(),
             "season-tracker_transfers-scored")
        def market_exp():
            page.get_by_role("tab", name=re.compile("Market")).first.click()
            time.sleep(1.2)
            page.locator(f'{main} [data-testid="stExpander"] summary').filter(has_text="Effective Ownership").first.click()
        step("Season: Market > EO shield", market_exp, "season-tracker_eo-shield")
        # Free transfers out of range: what the pages use
        nav_to(page, "Settings", mobile)
        def ft9():
            inp = page.locator(f'{main} input[aria-label^="Free transfers"]').first
            inp.fill("9")
            inp.press("Enter")
        step("Settings: free transfers 9", ft9, "settings_ft-9")
        r["ft_after_9"] = page.locator(f'{main} input[aria-label^="Free transfers"]').first.input_value()
        r["settings_after_ft9"] = page_text(page)[:900]
        nav_to(page, "Home", mobile)
        time.sleep(1)
        r["home_after_ft9"] = page_text(page)[:900]
        page.screenshot(path=str(SHOTS / f"home_{name}_after-ft-9.png"))
        browser.close()
        out[name] = r
        print(f"[flows {name}] done", flush=True)
    return out


def fpl_api_facts(team: int) -> dict:
    import requests
    s = requests.Session()
    s.headers["User-Agent"] = "ui-audit"
    b = "https://fantasy.premierleague.com/api"
    e = s.get(f"{b}/entry/{team}/", timeout=30).json()
    h = s.get(f"{b}/entry/{team}/history/", timeout=30).json()
    boot = s.get(f"{b}/bootstrap-static/", timeout=60).json()
    cur = next((ev["id"] for ev in boot["events"] if ev.get("is_current")), None)
    picks = s.get(f"{b}/entry/{team}/event/{cur}/picks/", timeout=30).json() if cur else {}
    names = {p["id"]: p["web_name"] for p in boot["elements"]}
    last = (h.get("current") or [{}])[-1]
    return {"team_name": e.get("name"), "manager": f"{e.get('player_first_name','')} {e.get('player_last_name','')}".strip(),
            "overall_points": e.get("summary_overall_points"), "overall_rank": e.get("summary_overall_rank"),
            "gw_points": e.get("summary_event_points"), "current_gw": cur, "bank": last.get("bank", 0) / 10,
            "value": last.get("value", 0) / 10, "squad": [names.get(p["element"]) for p in picks.get("picks", [])],
            "captain": next((names.get(p["element"]) for p in picks.get("picks", []) if p.get("is_captain")), None),
            "chips": h.get("chips")}


def other_team_ids(n: int = 2) -> list:
    import requests
    try:
        js = requests.get("https://fantasy.premierleague.com/api/leagues-classic/314/standings/", timeout=30,
                          headers={"User-Agent": "ui-audit"}).json()
        rows = js["standings"]["results"]
        return [str(rows[0]["entry"]), str(rows[min(len(rows) - 1, 49)]["entry"])][:n]
    except (requests.RequestException, ValueError, KeyError, IndexError) as e:
        print(f"other teams unavailable (overall league standings): {e}")
        return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", "--url", dest="base", default=BASE,
                    help="app address: the live app (the default), or e.g. http://localhost:8501 for a local run")
    ap.add_argument("--team", type=int, default=TEAM)
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--only", choices=["pages", "edge", "flows", "layout", "all"], default="all")
    ap.add_argument("--sizes", default=",".join(layout_checks.SIZES), help="the layout checks' sizes")
    ap.add_argument("--stub", default=None, help="a stub app (week types no real team shows) for the layout checks")
    ap.add_argument("--stub-team", type=int, default=None)
    ap.add_argument("--others", default=OTHER_TEAMS, help="the layout checks' other teams and states, comma-separated")
    ap.add_argument("--analyst-base", default=None,
                    help="the app with the AI Analyst's key set: the layout checks sweep the top bar there too")
    ap.add_argument("--no-controls", action="store_true")
    ap.add_argument("--no-axe", action="store_true")
    ap.add_argument("--tag", default="", help="suffix for the results file (parallel runs)")
    args = ap.parse_args()
    global SUFFIX
    SUFFIX = f"_{args.tag}" if args.tag.startswith(("deadline", "state")) else ""
    SHOTS.mkdir(parents=True, exist_ok=True)
    axe_src = None
    if not args.no_axe:
        try:
            import requests
            axe_src = requests.get(AXE_URL, timeout=30).text
        except Exception as e:
            print("axe-core not loaded:", e)
    results: dict = {"base": args.base, "team": args.team, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    try:
        results["fpl_api"] = fpl_api_facts(args.team)
    except Exception as e:
        results["fpl_api"] = {"error": str(e)[:200]}
    args.other_teams = other_team_ids()
    results["other_teams"] = args.other_teams
    with sync_playwright() as pw:
        # wake the app first (outer URL with the sleep screen)
        b = pw.chromium.launch()
        pg = b.new_page()
        results["wake"] = wake(pg, args.base)
        b.close()
        if args.only in ("pages", "all"):
            results["configs"] = {}
            for name in [c for c in args.configs.split(",") if c in CONFIGS]:
                try:
                    results["configs"][name] = run_config(pw, name, args, axe_src)
                except Exception as e:
                    results["configs"][name] = {"error": str(e)[:300]}
                    print(f"[{name}] failed: {e}", flush=True)
        if args.only in ("flows", "all"):
            try:
                results["flows"] = flows(pw, args)
            except Exception as e:
                results["flows"] = {"error": str(e)[:300]}
        if args.only in ("edge", "all"):
            try:
                results["edge"] = edge_tests(pw, args)
            except Exception as e:
                results["edge"] = {"error": str(e)[:300]}
        if args.only in ("layout", "all"):
            results["layout"] = layout_checks.run(pw, args.base, args.team, [s for s in args.sizes.split(",") if s],
                                                  args.stub, args.stub_team,
                                                  [int(t) for t in args.others.split(",") if t.strip()],
                                                  args.analyst_base)
    results["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    out = OUT / f"results{('_' + args.tag) if args.tag else ''}.json"
    out.write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
    print("wrote", out)
    if "layout" in results:
        found = layout_checks.problems(results["layout"])
        print(f"layout checks: {len(found)} problem(s)")
        for line in found:
            print("  " + line)
        if found:
            sys.exit(1)


if __name__ == "__main__":
    main()
