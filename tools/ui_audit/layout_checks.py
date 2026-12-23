"""Layout checks: every kind of mistake the layout check of 20 Dec 2026 found (its section 4), measured in a real
browser so none can come back. capture.py runs them (--only layout, and in "all") and fails when any finds a
problem. Each check gives a list of problems; an empty list passes. The pure helpers at the top (no browser) are
unit-tested in tests/test_layout_checks.py.

  phone_row_links    F1/P1  a phone row titled with a web address, or showing one
  column_holes       H1/T6/F5  a column ending 100+ px above its neighbour, with more columns under it
  layout_shift       A1     Chromium's layout shift over 0.1 on a first load
  top_bar            A2/A3  the top bar on more than one line, or anything outside it, at any width 640-1920; and
                            scrolled, the bar not at the top on a laptop (or not in line), or still there on a phone
  tab_rows           A4     a tab row on two lines, or its underline not under the selected tab
  card_overflow      H2/A3  text sticking out of its card
  broken_images      T1     an image that didn't load: on the page, or any image request of the page that failed,
                            answered 400+ or was still loading IMAGE_WAIT_S after the page was idle (the tables draw
                            theirs on a canvas, where the page can't see them)
  chart_text         F2/P2/S4/S5  chart labels overlapping each other or cut by the chart's edge
  table_scroll       T2/H12 a laptop table hiding columns behind a sideways scroll
  old_style          T3/F3/S1/C2/E2  Streamlit's metric cards, capitals or spaced-out labels, a coloured edge stripe
  details_close      H3     a player's Close button out of view or under the phone's tab bar
  split_units        A5     a number and its unit on different lines
  off_palette        A6     a colour more than 18 RGB units from the palette (or FPL's difficulty colours)
  off_scale_type     A7     text not 13, 15, 16, 22 or 32 px
  small_taps         A10/G4/G5  a control smaller than 44 px with no 44 px area around it
  status_line        G1/H14 the data status missing or shown twice on a page
  gaps               H5/T5/T7/S3  a 100+ px empty stretch, or a section title closer than 12 px to the block above
  first_screen       H10/H11  Home's three calls not all above the fold (390x844, 1366x768), stub weeks included
  row_opens          (21 Dec)  a Players list row's tap not opening the player's page with the team, or Reload or
                            Back losing the page or the team (390, 1366)
  bad_team_id        E3     a link with a bad team ID that doesn't say so
  safe_area          A9     the phone's tab bar not padded for the iPhone home bar
  other_teams        all    the page checks for other teams and states (not started, the entry screen, a bad ID,
                            the stub weeks) at 390 and 1366, and those teams' layout shift
  analyst_shift      (21 Dec)  with the AI Analyst's tab: layout shift over 0.1 on any of 3 cold loads of Settings
                            and Season for a team that hasn't started (1366)
"""
from __future__ import annotations

import math
import re
import time

# ── what passes (the design brief and the layout check) ─────────────────────────────────────────────
PALETTE = ("#0F1B33", "#17284D", "#2B3D66", "#3A4E7C", "#F3F6FB", "#A9B6CF", "#FFD45C", "#FFE48F", "#FF9F5A", "#FFB98A",
           # FPL's fixture difficulty colours (floodlit.FDR_COLOURS), the fixture grid's cells
           "#375523", "#01FC7A", "#E7E7E7", "#E8003A", "#80072D", "#FFFFFF")   # band 4 darker: batch 4, A11-03
PALETTE_TOLERANCE = 18      # summed RGB difference still counted as the palette colour (anti-aliasing, blends)
TYPE_SCALE_PX = (13, 15, 16, 22, 32)   # labels, card titles, body, big numbers, page title
TYPE_TOLERANCE_PX = 0.2     # a computed size this close to a scale size is it (0.96 rem = 15.36 px is not 15)
TAP_PX = 44                 # every control at least this big, or a target this big around it
TAP_PROBE_PX = 15           # a tap this far from a small control's centre must still land on it
GAP_PX = 100                # an empty stretch longer than this is a hole
HEADING_SPACE_PX = 12       # a section title at least this far below the block above it
CLS_LIMIT = 0.1             # Chromium's layout shift on a first load ("good" by web.dev's line)
LINE_TOLERANCE_PX = 8       # items whose tops differ by less than this are on the same line
UNIT_WORDS = ("pts", "xPts", "GWs", "GW", "owned", "left")
BAR_WIDTHS = range(640, 1921, 40)   # the top bar is checked at every one of these widths
BAR_PHONE_WIDTHS = (360, 390, 430)  # and at the phone sizes, where it holds the team's name and figures
STICKY_WIDTHS = (640, 768, 1366, 1920)   # the top bar stays at the top when the page scrolls (laptops and tablets)
STICKY_SCROLL_PX = 600              # how far the page is scrolled for that check
SIDE_PX = 24                        # the bar reaches this far past the content on each side (floodlit.SIDE_PX)
PHONE_GONE_PX = 30                  # a phone's header has scrolled away once its top is this far above the screen
IMAGE_WAIT_S = 15                   # a page's images must finish loading within this after the page is idle (FPL's
                                    # image server took up to ~5 s on 21 Dec; leaving a page earlier cut them off)
SIZES = {   # name: (width, height, browser, phone)
    "360": (360, 800, "chromium", True), "390": (390, 844, "webkit", True), "430": (430, 932, "webkit", True),
    "768": (768, 1024, "chromium", False), "1024": (1024, 768, "chromium", False), "1366": (1366, 768, "chromium", False),
    "1440": (1440, 900, "chromium", False), "1920": (1920, 1080, "chromium", False)}
PAGES = {"home": "", "transfers": "transfers", "chips": "chips", "players": "players",
         "fixtures": "players?view=fixtures", "player": "players?view=player",     # (the captain's page)
         "season": "season", "settings": "settings", "more": "more"}
FIT_SIZES = ("390", "1366")  # Home's three calls must be on the first screen at these sizes
STUB_WEEKS = ("roll", "close", "hit", "wildcard", "bb", "tc")   # week types no real team may show (a local stub)
STUB_PAGES = ("home", "transfers", "chips")   # the pages a stub week changes
OTHER_SHIFT_SIZES = ("360", "1366")   # the other teams' layout shift: Chromium's phone and laptop (WebKit can't measure it)
NOT_STARTED_TEAM = 11452068         # a team whose first GW is still to come (capture.OTHER_TEAMS): every page stops early
ANALYST_SHIFT_PAGES = ("settings", "season")   # with the AI Analyst's tab, its pages' cold loads shifted by 0.133 once
ANALYST_SHIFT_SIZE = "1366"         # (Settings, 21 Dec: the not-started notice painted before the CSS)
COLD_LOADS = 3                      # cold first loads of each such page, each in a new browser
ROW_TAPPED = 2                      # the Players list's row the row check taps (the third: off the table's first edge)
GRID_ROW_PX = 35                    # Streamlit's table header and row height
GRID_NAME_X_PX = 88                 # into a row's Player cell: past the photo column (fpl_dashboard.PHOTO_COL_PX, 48)


# ── pure helpers (unit-tested) ──────────────────────────────────────────────────────────────────────

def hex_rgb(colour: str) -> tuple[int, int, int]:
    """'#17284D' -> (23, 40, 77)."""
    c = colour.lstrip("#")
    return int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)


def near_palette(rgb: tuple[int, int, int], palette=PALETTE, tolerance: int = PALETTE_TOLERANCE) -> bool:
    """True when a colour is within tolerance (summed RGB difference) of a palette colour."""
    return any(sum(abs(a - b) for a, b in zip(rgb, hex_rgb(p))) < tolerance for p in palette)


def on_type_scale(px: float, scale=TYPE_SCALE_PX) -> bool:
    """True when a font size is one of the scale's (within TYPE_TOLERANCE_PX)."""
    return any(abs(float(px) - s) < TYPE_TOLERANCE_PX for s in scale)


def line_count(tops: list[float], tolerance: float = LINE_TOLERANCE_PX) -> int:
    """How many lines items with these tops sit on (tops closer than tolerance share a line)."""
    ts = sorted(tops)
    return (1 + sum(1 for a, b in zip(ts, ts[1:]) if b - a > tolerance)) if ts else 0


def session_cls(shifts: list[tuple[float, float]], gap_ms: float = 1000, window_ms: float = 5000) -> float:
    """Cumulative layout shift as Chromium scores it: the largest session window of shifts ((time ms, value), at most
    gap_ms apart, window_ms long)."""
    best = cur = 0.0
    start = last = None
    for t, v in sorted(shifts):
        if last is None or t - last > gap_ms or t - start > window_ms:
            cur, start = 0.0, t
        cur += v
        last = t
        best = max(best, cur)
    return round(best, 4)


SPLIT_UNIT = re.compile(r"([+\-\u2212]?\u00a3?\d[\d,.]*%?M?) (" + "|".join(UNIT_WORDS) + r")\b")


def unjoined_units(text: str) -> list[str]:
    """Numbers and units joined by an ordinary space (a line may end between them): '79% owned'."""
    return [m.group(0) for m in SPLIT_UNIT.finditer(text or "")]


def problems(results: dict) -> list[str]:
    """Every problem in a run's results, as 'size page check: detail' lines."""
    out = []
    for size, pages in (results.get("sizes") or {}).items():
        for page, checks in pages.items():
            for check, found in (checks or {}).items():
                out += [f"{size} {page} {check}: {p}" for p in found]
    for check, found in (results.get("global") or {}).items():
        out += [f"{check}: {p}" for p in found]
    return out


# ── the page checks, one script run per page (the browser does the measuring) ───────────────────────

PAGE_JS = r"""(cfg) => {
  const vw = innerWidth, vh = innerHeight, phone = vw < 640;
  const vis = e => { if (!e || !e.getBoundingClientRect) return false; const r = e.getBoundingClientRect(); const s = getComputedStyle(e);
    const shut = e.closest && e.closest('details'); if (shut && !shut.open && !e.closest('summary')) return false;   // in a closed expander
    return r.width > 0 && r.height > 0 && s.visibility !== 'hidden' && s.display !== 'none' && parseFloat(s.opacity || '1') > 0.05; };
  const desc = e => { if (!e) return ''; const key = [...(e.classList || [])].find(c => c.startsWith('st-key-'));
    const tid = e.getAttribute && e.getAttribute('data-testid'); const txt = (e.innerText || '').trim().replace(/\s+/g, ' ').slice(0, 40);
    return `${e.tagName.toLowerCase()}${tid ? '[' + tid + ']' : ''}${key ? '.' + key : ''}${txt ? ' "' + txt + '"' : ''}`; };
  const main = document.querySelector('[data-testid="stMain"]') || document.body;
  const block = document.querySelector('[data-testid="stMainBlockContainer"]') || main;
  const sc = main.scrollTop;
  const bottombar = document.querySelector('.st-key-fl_bottombar'); const topbar = document.querySelector('.st-key-fl_topbar');
  const inBars = e => (bottombar && bottombar.contains(e)) || (topbar && topbar.contains(e));
  const hidden = e => { const ec = e.closest('[data-testid="stElementContainer"]'); return ec && getComputedStyle(ec).display === 'none'; };
  const own = e => [...e.childNodes].some(n => n.nodeType === 3 && n.textContent.trim().length > 0);
  // content: text, controls and pictures; a chart or a table counts as one block (not its insides)
  const leaves = [...block.querySelectorAll('*')].filter(e => vis(e) && !inBars(e) && !hidden(e)
     && (e.matches('.js-plotly-plot, [data-testid="stDataFrame"]') || (!e.closest('.js-plotly-plot, [data-testid="stDataFrame"]')
     && ((own(e) && (e.innerText || '').trim()) || /^(IMG|SVG|CANVAS|INPUT|BUTTON|SELECT|TEXTAREA|IFRAME)$/i.test(e.tagName)))));
  const out = {};
  // F1/P1: phone rows titled with, or showing, a web address
  out.phone_row_links = [...block.querySelectorAll('.fl-row')].filter(vis).map(r => r.innerText).filter(t => /https?:\/\/|data:image/.test(t)).map(t => t.slice(0, 80));
  // H1/T6/F5: a column ending far above its neighbour, with another row of columns under it
  out.column_holes = [];
  for (const hb of block.querySelectorAll('[data-testid="stHorizontalBlock"]')) {
    const cols = [...hb.children].filter(c => vis(c) && c.getAttribute('data-testid') === 'stColumn'); if (cols.length < 2) continue;
    const tops = cols.map(c => c.getBoundingClientRect().top); if (Math.max(...tops) - Math.min(...tops) > 30) continue;   // stacked
    const ends = cols.map(c => Math.max(c.getBoundingClientRect().top, ...[...c.querySelectorAll('*')].filter(e => leaves.includes(e)).map(e => e.getBoundingClientRect().bottom)));
    const wrap = hb.parentElement; let next = wrap && wrap.nextElementSibling; while (next && !vis(next)) next = next.nextElementSibling;
    const moreColumns = next && next.querySelector(':scope > [data-testid="stHorizontalBlock"], :scope [data-testid="stHorizontalBlock"]') &&
      [...next.querySelectorAll('[data-testid="stColumn"]')].filter(vis).length >= 2;
    const mx = Math.max(...ends);
    cols.forEach((c, i) => { if (mx - ends[i] > cfg.gap && moreColumns) out.column_holes.push(`${Math.round(mx - ends[i])} px under column ${i + 1} of ${cols.length}: ${desc(c).slice(0, 50)}`); });
  }
  // H2/A3: text outside its card
  out.card_overflow = [];
  for (const c of block.querySelectorAll('.fpl-card, .fl-card, .rec-box, .fl-row, [class*="st-key-fl_home_"], [class*="st-key-fl_tp_"], .kpi-block, [data-testid="stExpander"] details')) {
    if (!vis(c)) continue; const r = c.getBoundingClientRect();
    for (const e of c.querySelectorAll('*')) { if (!vis(e) || !own(e) || !(e.innerText || '').trim()) continue; const q = e.getBoundingClientRect(); if (q.width < 2) continue;
      if (q.right > r.right + 1 || q.left < r.left - 1) out.card_overflow.push(`${Math.round(Math.max(q.right - r.right, r.left - q.left))} px: ${desc(e)} in ${desc(c).slice(0, 30)}`); } }
  out.card_overflow = [...new Set(out.card_overflow)].slice(0, 20);
  // T1: broken images, and player photos at all
  out.broken_images = [...document.querySelectorAll('img')].filter(i => vis(i) && i.complete && i.naturalWidth === 0).map(i => (i.src || '').slice(0, 80))
    .concat([...document.querySelectorAll('img')].filter(i => /premierleague\.com\/premierleague\/photos/.test(i.src || '')).map(i => 'player photo ' + i.src.slice(-30)));
  // F2/P2/S4/S5: chart labels overlapping, or cut by the chart's edge
  out.chart_text = [];
  for (const plot of document.querySelectorAll('.js-plotly-plot')) { if (!vis(plot)) continue; const pr = plot.getBoundingClientRect();
    const ts = [...plot.querySelectorAll('text')].filter(t => (t.textContent || '').trim() && t.getBoundingClientRect().width > 1);
    const rs = ts.map(t => t.getBoundingClientRect());
    rs.forEach((a, i) => { if (a.left < pr.left - 1 || a.right > pr.right + 1 || a.top < pr.top - 1 || a.bottom > pr.bottom + 1) out.chart_text.push('cut: ' + ts[i].textContent.slice(0, 30)); });
    for (let i = 0; i < rs.length; i++) for (let j = i + 1; j < rs.length; j++) { const a = rs[i], b = rs[j];
      const w = Math.min(a.right, b.right) - Math.max(a.left, b.left), h = Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top);
      if (w > 2 && h > 2 && ts[i].textContent !== ts[j].textContent) out.chart_text.push(`overlap: "${ts[i].textContent.slice(0, 20)}" / "${ts[j].textContent.slice(0, 20)}"`); } }
  out.chart_text = [...new Set(out.chart_text)].slice(0, 20);
  // T2/H12: a laptop table hiding columns behind a sideways scroll
  out.table_scroll = phone ? [] : [...block.querySelectorAll('[data-testid="stDataFrame"]')].filter(vis).map(d => { const s = d.querySelector('.dvn-scroller');
    return s && s.scrollWidth > s.clientWidth + 2 ? `${s.scrollWidth - s.clientWidth} px hidden: ${desc(d.closest('[data-testid="stElementContainer"]') || d).slice(0, 50)}` : null; }).filter(Boolean);
  // T3/F3/S1/C2/E2: Streamlit's metric cards, capitals, spaced-out labels, a coloured edge stripe
  out.old_style = [];
  for (const m of block.querySelectorAll('[data-testid="stMetric"]')) if (vis(m)) out.old_style.push('Streamlit metric: ' + desc(m));
  for (const e of leaves) { if (!own(e)) continue; const s = getComputedStyle(e); const t = (e.innerText || '').trim();
    if (s.textTransform === 'uppercase' && /[a-z]/i.test(t)) out.old_style.push('capitals: ' + desc(e));
    if (parseFloat(s.letterSpacing) > 1) out.old_style.push('spaced out: ' + desc(e)); }
  for (const c of block.querySelectorAll('.rec-box, .fpl-card, .fl-card')) { if (!vis(c)) continue; const b = getComputedStyle(c, '::before');
    if (b.content && b.content !== 'none' && parseFloat(b.width) > 0 && parseFloat(b.width) < 8) out.old_style.push('edge stripe: ' + desc(c)); }
  out.old_style = [...new Set(out.old_style)].slice(0, 20);
  // A5: a number and its unit on different lines
  out.split_units = [];
  const NUM = new RegExp(cfg.unitRe, 'g'); const tw = document.createTreeWalker(block, NodeFilter.SHOW_TEXT);
  while (tw.nextNode()) { const n = tw.currentNode; const t = n.textContent; if (!t || !vis(n.parentElement) || inBars(n.parentElement)) continue; let m; NUM.lastIndex = 0;
    while ((m = NUM.exec(t))) { const rg = document.createRange(); rg.setStart(n, m.index); rg.setEnd(n, m.index + m[0].length);
      const rects = [...rg.getClientRects()].filter(r => r.width > 0); if (rects.length > 1 && Math.abs(rects[0].top - rects[rects.length - 1].top) > 4) out.split_units.push(m[0] + ' in ' + desc(n.parentElement).slice(0, 50)); } }
  out.split_units = [...new Set(out.split_units)].slice(0, 20);
  // A6: colours off the palette (charts, tables' canvas and shirts are pictures: left out)
  const rgb = c => { const m = (c || '').match(/rgba?\(([^)]+)\)/); if (!m) return null; const v = m[1].split(',').map(x => parseFloat(x)); if (v.length > 3 && v[3] < 0.05) return null; return v.slice(0, 3).map(Math.round); };
  const near = v => cfg.palette.some(p => Math.abs(v[0] - p[0]) + Math.abs(v[1] - p[1]) + Math.abs(v[2] - p[2]) < cfg.tolerance);
  const odd = {};
  for (const e of [...block.querySelectorAll('*'), ...(topbar ? [topbar, ...topbar.querySelectorAll('*')] : []), ...(bottombar ? [bottombar, ...bottombar.querySelectorAll('*')] : [])]) {
    if (!vis(e) || e.closest('.js-plotly-plot, canvas, svg, [data-testid="stDataFrame"], [data-testid="stCode"] code span')) continue; const s = getComputedStyle(e);
    for (const [prop, val] of [['text', own(e) ? s.color : null], ['background', s.backgroundColor], ['border', parseFloat(s.borderTopWidth) > 0 ? s.borderTopColor : null]]) {
      const v = rgb(val); if (!v || near(v)) continue; const k = `${prop} rgb(${v})`; if (!odd[k]) odd[k] = desc(e).slice(0, 50); } }
  out.off_palette = Object.entries(odd).map(([k, v]) => `${k}: ${v}`).slice(0, 20);
  // A7: text off the type scale
  const sizes = {};
  for (const e of leaves) { if (!own(e) || e.closest('[data-testid="stIconMaterial"], code, pre, svg')) continue; const px = Math.round(parseFloat(getComputedStyle(e).fontSize) * 10) / 10;
    if (!cfg.scale.some(s => Math.abs(px - s) < cfg.typeTolerance) && !sizes[px]) sizes[px] = desc(e); }
  out.off_scale_type = Object.entries(sizes).map(([px, d]) => `${px} px: ${d}`).slice(0, 20);
  // A10/G4/G5: controls under 44 px with no 44 px area around them
  out.small_taps = [];
  for (const e of document.querySelectorAll('button, a[href], input:not([type="hidden"]), textarea, [role="tab"], [role="radio"], [role="checkbox"], [role="slider"], [role="switch"], summary, [data-testid="stTooltipIcon"]')) {
    if (!vis(e)) continue; if (e.tagName === 'A' && e.closest('p, li') && !e.closest('[data-testid="stPageLink"]')) continue;   // a link in a sentence
    let t = e; if (e.matches('input[type="radio"], input[type="checkbox"]')) t = e.closest('label') || e; if (e.closest('[data-baseweb="select"]')) continue;
    const r = t.getBoundingClientRect(); if (r.width < 4 || r.height < 4 || (r.width >= cfg.tap && r.height >= cfg.tap)) continue;
    const cx = (r.left + r.right) / 2, cy = (r.top + r.bottom) / 2, d = cfg.probe;
    const hits = [[cx + d, cy], [cx - d, cy], [cx, cy + d], [cx, cy - d]].filter(([x, y]) => { const h = document.elementFromPoint(x, y); return h && (t.contains(h) || h.contains(t) || (h.closest && h.closest('label') === t)); }).length;
    if (hits < 3) out.small_taps.push(`${Math.round(r.width)}x${Math.round(r.height)} (${hits}/4 near taps land): ${desc(e)}`); }
  out.small_taps = [...new Set(out.small_taps)].slice(0, 20);
  // G1/H14: the data status once
  const status = [...document.querySelectorAll('*')].filter(e => vis(e) && own(e) && /^(Data as of|Data age unknown)/.test((e.innerText || '').trim()));
  out.status_line = cfg.statusOptional ? [] : status.length === 1 ? [] : [`shown ${status.length} times`];
  // H5/T5/T7/S3: empty stretches, and section titles pressed against the block above
  out.gaps = [];
  const iv = leaves.map(e => { const r = e.getBoundingClientRect(); return [r.top + sc, r.bottom + sc, e]; }).sort((a, b) => a[0] - b[0]);
  let end = iv.length ? iv[0][1] : 0, last = iv.length ? iv[0][2] : null;
  for (const [t, b, e] of iv.slice(1)) { if (t - end > cfg.gap) out.gaps.push(`${Math.round(t - end)} px empty after ${desc(last).slice(0, 40)}`); if (b > end) { end = b; last = e; } }
  for (const h of block.querySelectorAll('.fl-card-title, h2, h3')) { if (!vis(h) || h.closest('.fpl-card, .fl-card, .rec-box, [class*="st-key-fl_home_"], [class*="st-key-fl_tp_"], .fl-plan, .kpi-block')) continue;
    const ec = h.closest('[data-testid="stElementContainer"]'); let prev = ec && ec.previousElementSibling; while (prev && !vis(prev)) prev = prev.previousElementSibling;
    if (!prev) continue; const g = h.getBoundingClientRect().top - prev.getBoundingClientRect().bottom;
    if (g < cfg.headingSpace) out.gaps.push(`${Math.round(g)} px above the title ${desc(h).slice(0, 40)}`); }
  out.gaps = out.gaps.slice(0, 20);
  return out;
}"""

TOP_BAR_JS = r"""() => { const bar = document.querySelector('.st-key-fl_topbar'); if (!bar) return ['no top bar'];
  const br = bar.getBoundingClientRect(); const cs = getComputedStyle(bar);
  const l = br.left + parseFloat(cs.paddingLeft), r = br.right - parseFloat(cs.paddingRight);
  const kids = [...bar.children].filter(k => k.offsetParent !== null && k.getBoundingClientRect().width > 0);
  const tops = kids.map(k => { const q = k.getBoundingClientRect(); return (q.top + q.bottom) / 2; }).sort((a, b) => a - b);
  const lines = tops.length ? 1 + tops.filter((t, i) => i > 0 && t - tops[i - 1] > 8).length : 0;
  const leaves = [...bar.querySelectorAll('*')].filter(e => !e.children.length && e.offsetParent !== null && (e.innerText || '').trim() && e.getBoundingClientRect().width > 2);
  const boxes = leaves.concat([...bar.querySelectorAll('[data-testid="stPageLink"] a')].filter(e => e.offsetParent !== null));
  const out = [...new Set(boxes)].filter(e => { const q = e.getBoundingClientRect();
    return q.right > r + 1 || q.left < l - 1 || q.top < br.top - 1 || q.bottom > br.bottom + 1; })
    .map(e => 'outside: ' + ((e.innerText || '').trim() || e.getAttribute('href') || e.tagName).slice(0, 20));
  const cut = leaves.filter(e => e.scrollWidth > e.clientWidth + 1).map(e => 'cut: ' + e.innerText.trim().slice(0, 20));
  // cut off by a box inside the bar that hides what overflows it (the header's figures, clipped at 700 px once)
  const hidden = [...new Set(boxes)].filter(e => { const q = e.getBoundingClientRect();
    for (let x = e.parentElement; x && x !== bar; x = x.parentElement) { if (getComputedStyle(x).overflowX === 'visible') continue;
      const c = x.getBoundingClientRect(); if (q.right > c.right + 1 || q.left < c.left - 1) return true; }
    return false; }).map(e => 'clipped: ' + ((e.innerText || '').trim() || e.getAttribute('href') || e.tagName).slice(0, 20));
  return (lines !== 1 ? [lines + ' lines'] : []).concat(out, cut, hidden); }"""

# after the page has scrolled: where the bar is, and where the page title is (the bar lines up with the content)
STICKY_JS = r"""() => { const bar = document.querySelector('.st-key-fl_topbar'); const t = document.querySelector('.fl-title');
  const m = document.querySelector('[data-testid="stMain"]'); if (!bar || !m) return null; const r = bar.getBoundingClientRect();
  return {top: r.top, left: r.left, right: r.right, scrolled: m.scrollTop, title: t ? t.getBoundingClientRect().left : null}; }"""


def sticky_problems(w: int, at: dict | None, phone: bool) -> list[str]:
    """What's wrong with the top bar after the page scrolled STICKY_SCROLL_PX: on a laptop it must still be at the top
    and in line with the content (its sides SIDE_PX past the title's left edge); on a phone it scrolls away."""
    if at is None:
        return [f"{w} px: no top bar or no page to scroll"]
    if at["scrolled"] < STICKY_SCROLL_PX / 2:
        return [f"{w} px: the page didn't scroll ({at['scrolled']:.0f} px)"]
    if phone:
        return [] if at["top"] < -PHONE_GONE_PX else [f"{w} px: the phone's header stayed at the top ({at['top']:.0f})"]
    out = [] if abs(at["top"]) <= 1 else [f"{w} px: the top bar scrolled away (top {at['top']:.0f})"]
    if at["title"] is not None and abs(at["left"] + SIDE_PX - at["title"]) > 2:
        out.append(f"{w} px: the top bar isn't in line with the content ({at['left']:.0f} + {SIDE_PX} vs {at['title']:.0f})")
    return out


TABS_JS = r"""() => [...document.querySelectorAll('[data-baseweb="tab-list"]')].filter(l => l.offsetParent).map(l => {
  const tabs = [...l.querySelectorAll('[role="tab"]')]; const ts = tabs.map(t => t.getBoundingClientRect().top).sort((a, b) => a - b);
  const lines = 1 + ts.filter((t, i) => i > 0 && t - ts[i - 1] > 8).length;
  const sel = tabs.find(t => t.getAttribute('aria-selected') === 'true'); const hl = l.querySelector('[data-baseweb="tab-highlight"]');
  const s = sel.getBoundingClientRect(), h = hl ? hl.getBoundingClientRect() : null;
  return {lines, sel: sel.innerText, under: !!h && Math.abs(h.left - s.left) < 3 && Math.abs(h.width - s.width) < 3}; })"""

CLS_INIT = """window.__ls = []; new PerformanceObserver(l => { for (const e of l.getEntries()) if (!e.hadRecentInput)
  window.__ls.push([e.startTime, e.value]); }).observe({type: 'layout-shift', buffered: true});"""

IDLE_JS = """() => { const a = document.querySelector('.stApp'); const s = a && a.getAttribute('data-test-script-state');
  const wait = [...document.querySelectorAll('[data-testid="stSpinner"], .fl-wait-wrap')].some(e => e.offsetParent !== null);
  return !!a && s !== 'running' && !wait; }"""

FIT_JS = """() => { const bar = document.querySelector('.st-key-fl_bottombar');
  const lim = bar && getComputedStyle(bar).display !== 'none' ? bar.getBoundingClientRect().top : innerHeight;
  return ['transfer', 'captain', 'chip'].map(k => { const e = document.querySelector('.st-key-fl_home_' + k);
    return !e ? k + ': missing' : e.getBoundingClientRect().bottom > lim + 1 ? `${k}: ends at ${Math.round(e.getBoundingClientRect().bottom)}, the screen at ${Math.round(lim)}` : null; }).filter(Boolean); }"""

IPHONE_UA = ("Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) "
             "Version/17.0 Mobile/15E148 Safari/604.1")


def page_config() -> dict:
    """The thresholds PAGE_JS works to, from the constants above."""
    return {"palette": [list(hex_rgb(p)) for p in PALETTE], "tolerance": PALETTE_TOLERANCE, "scale": list(TYPE_SCALE_PX),
            "typeTolerance": TYPE_TOLERANCE_PX, "tap": TAP_PX, "probe": TAP_PROBE_PX, "gap": GAP_PX, "headingSpace": HEADING_SPACE_PX,
            "unitRe": SPLIT_UNIT.pattern.replace("\\u00a3", "£").replace("\\u2212", "−"), "statusOptional": False}


# ── running them (Playwright) ────────────────────────────────────────────────────────────────────

def _url(base: str, path: str, team: int | str | None, extra: str = "") -> str:
    q = [f"team_id={team}"] if team is not None else []
    q += [extra] if extra else []
    return f"{base.rstrip('/')}/{path}" + (("&" if "?" in path else "?") + "&".join(q) if q else "")


def _idle(page, timeout: float = 150, settle: float = 1.0) -> None:
    t0, ok = time.time(), 0
    while time.time() - t0 < timeout:
        try:
            ok = ok + 1 if page.evaluate(IDLE_JS) else 0
        except Exception:      # the page is navigating: try again
            ok = 0
        if ok >= 4:
            break
        time.sleep(0.4)
    time.sleep(settle)


def _context(pw, size: str, cls: bool = False):
    w, h, browser, phone = SIZES[size]
    b = getattr(pw, browser).launch()
    kw = {"viewport": {"width": w, "height": h}, "device_scale_factor": 1}
    if phone:
        kw.update(has_touch=True, user_agent=IPHONE_UA)
        if browser == "chromium":
            kw["is_mobile"] = True
    ctx = b.new_context(**kw)
    if cls:
        ctx.add_init_script(CLS_INIT)
    return b, ctx


class ImageWatch:
    """The image requests of the page shown (what PAGE_JS can't see, as the tables draw their images on a canvas):
    those that fail or answer 400+, and those still loading. clear() before each page: a request the page before
    started, cut off by leaving it, isn't this page's; settle() waits for this page's images."""

    def __init__(self, page):
        self.failed: list[str] = []
        self.pending: dict = {}         # this page's image requests not finished yet: request -> URL
        page.on("request", self._start)
        page.on("requestfinished", self._end)
        page.on("requestfailed", self._fail)
        page.on("response", self._response)

    def _start(self, rq) -> None:
        if rq.resource_type == "image":
            self.pending[rq] = rq.url

    def _end(self, rq) -> None:
        self.pending.pop(rq, None)

    def _fail(self, rq) -> None:
        if self.pending.pop(rq, None) is not None:
            self.failed.append(f"failed {rq.url[:90]}")

    def _response(self, r) -> None:
        if r.request.resource_type == "image" and r.status >= 400 and r.request in self.pending:
            self.failed.append(f"{r.status} {r.url[:90]}")

    def clear(self) -> None:
        """A new page: forget the last page's images (those still loading are cut off, not this page's)."""
        self.failed.clear()
        self.pending.clear()

    def settle(self, page, timeout: float = IMAGE_WAIT_S) -> list[str]:
        """Wait up to timeout s for this page's images; then every problem: failed, 400+, or still loading."""
        t0 = time.time()
        while self.pending and time.time() - t0 < timeout:
            page.wait_for_timeout(200)          # (Playwright delivers the request events while it waits)
        late = [f"still loading after {timeout:g} s: {u[:90]}" for u in self.pending.values()]
        return sorted(set(self.failed)) + late


def check_pages(pw, base: str, team: int, size: str, pages=PAGES) -> dict:
    """The page checks (PAGE_JS) on every page at one size, and the tab rows on the pages that have them."""
    b, ctx = _context(pw, size)
    p = ctx.new_page()
    images = ImageWatch(p)
    out = {}
    for name, path in pages.items():
        images.clear()
        p.goto(_url(base, path, team))
        _idle(p)
        found = p.evaluate(PAGE_JS, {**page_config(), "statusOptional": name == "more"})
        found["tab_rows"] = []
        if name == "home":       # Home's tabs are under "More about my team"
            more = p.query_selector('label:has-text("More about my team")')
            if more:
                more.click()
                _idle(p)
        for k, lst in enumerate(p.query_selector_all('[data-baseweb="tab-list"]')):
            for t in lst.query_selector_all('[role="tab"]'):
                t.click()
                time.sleep(0.8)
                rows = p.evaluate(TABS_JS)
                r = rows[k] if k < len(rows) else None
                if r and (r["lines"] > 1 or not r["under"]):
                    found["tab_rows"].append(f"{r['sel']}: {r['lines']} lines, underline {'under' if r['under'] else 'not under'} it")
        found["broken_images"] = found.get("broken_images", []) + images.settle(p)   # the tabs' images too
        out[name] = found
    b.close()
    return out


def check_top_bar(pw, base: str, team: int, analyst: bool | None = None) -> list[str]:
    """The top bar at every width from 640 to 1920 px and at the phone sizes: one line, everything inside it
    (across and up and down: a tab taller than the bar sticks out). analyst: whether the AI Analyst's tab must
    be there (an app with its key set, one tab more) or not; None: either."""
    b, ctx = _context(pw, "1920")
    p = ctx.new_page()
    p.goto(_url(base, "", team))
    _idle(p)
    found = []
    shown = p.evaluate("() => !!document.querySelector('.st-key-fl_nav_analyst')")
    if analyst is not None and shown != analyst:
        found.append(f"the AI Analyst's tab is {'missing' if analyst else 'there'} at {base}")
    for w in (*BAR_PHONE_WIDTHS, *BAR_WIDTHS):
        p.set_viewport_size({"width": w, "height": 800})
        time.sleep(0.25)
        found += [f"{w} px {x}" for x in p.evaluate(TOP_BAR_JS)]
    for w in (BAR_PHONE_WIDTHS[1], *STICKY_WIDTHS):      # scrolled: stays on a laptop, scrolls away on a phone
        p.set_viewport_size({"width": w, "height": 800})
        p.evaluate(f"() => {{ const m = document.querySelector('[data-testid=\"stMain\"]'); if (m) m.scrollTop = {STICKY_SCROLL_PX}; }}")
        time.sleep(0.4)
        found += sticky_problems(w, p.evaluate(STICKY_JS), w in BAR_PHONE_WIDTHS)
        p.evaluate("() => { const m = document.querySelector('[data-testid=\"stMain\"]'); if (m) m.scrollTop = 0; }")
    b.close()
    return found


def check_layout_shift(pw, base: str, team: int | str | None, size: str, pages=PAGES) -> list[str]:
    """Chromium's layout shift on a first load of each page (a new browser each time; no team: the entry screen)."""
    if SIZES[size][2] != "chromium":
        return []
    found = []
    for name, path in pages.items():
        b, ctx = _context(pw, size, cls=True)
        p = ctx.new_page()
        p.goto(_url(base, path, team))
        _idle(p, settle=3.0)
        score = session_cls([tuple(x) for x in p.evaluate("window.__ls")])
        if score > CLS_LIMIT:
            found.append(f"{name}: {score:.3f}")
        b.close()
    return found


def check_details_close(pw, base: str, team: int, size: str) -> list[str]:
    """A player's details on a phone: Close in view, above the tab bar, after the tap that opens them."""
    b, ctx = _context(pw, size)
    p = ctx.new_page()
    p.goto(_url(base, "", team))
    _idle(p)
    btn = p.query_selector('[class*="st-key-fl_pl_"] button')
    if not btn:
        b.close()
        return ["no player on the pitch"]
    btn.click()
    _idle(p, settle=1.5)
    found = p.evaluate("""() => { const c = document.querySelector('[class*="st-key-fl_close_"] button'); if (!c) return ['no Close'];
      const r = c.getBoundingClientRect(); const bar = document.querySelector('.st-key-fl_bottombar');
      const lim = bar && getComputedStyle(bar).display !== 'none' ? bar.getBoundingClientRect().top : innerHeight;
      return r.top < 0 || r.bottom > lim ? [`Close at ${Math.round(r.top)}-${Math.round(r.bottom)}, visible ${Math.round(lim)}`] : []; }""")
    b.close()
    return found


def check_cold_shift(pw, base: str, team: int | str, size: str, pages, loads: int = COLD_LOADS) -> list[str]:
    """check_layout_shift on loads cold first loads of each page (a new browser each time): a shift that shows on
    some loads only (what's painted before the CSS applies depends on how fast Streamlit's chunks arrive)."""
    found = []
    for k in range(loads):
        found += [f"load {k + 1}: {x}" for x in check_layout_shift(pw, base, team, size, {p: PAGES[p] for p in pages})]
    return found


def check_row_opens(pw, base: str, team: int, size: str) -> list[str]:
    """A tap on a row of the Players list (phone: its card; laptop: a cell) opens that player's page with the team
    in the URL; Reload keeps the page and the team; Back goes back to the list, the team kept."""
    b, ctx = _context(pw, size)
    p = ctx.new_page()
    p.goto(_url(base, PAGES["players"], team))
    _idle(p)
    p.get_by_role("tab", name="Table").first.click()
    _idle(p, settle=1.5)
    phone = SIZES[size][3]
    rows = p.locator('[class*="st-key-fl_rowlink_"]')
    grid = p.locator('[class*="st-key-fl_wide_"] [data-testid="stDataFrame"]').last
    if (phone and rows.count() <= ROW_TAPPED) or (not phone and grid.count() == 0):
        b.close()
        return ["the Players list has no row to tap"]
    if phone:
        target = rows.nth(ROW_TAPPED)
        target.scroll_into_view_if_needed()
        target.click()
    else:
        grid.scroll_into_view_if_needed()
        box = grid.bounding_box()
        p.mouse.click(box["x"] + GRID_NAME_X_PX, box["y"] + GRID_ROW_PX * (ROW_TAPPED + 1) + GRID_ROW_PX / 2)
    _idle(p, settle=1.5)
    on_page = "() => /This season/.test(document.body.innerText) && !!document.querySelector('[data-testid=stSelectbox]')"
    found, url = [], p.url
    if not (re.search(r"[?&]view=player\b", url) and re.search(r"[?&]player=\d+", url) and f"team_id={team}" in url
            and p.evaluate(on_page)):
        found.append(f"a row's tap left {url} (the player's page and the team expected)")
    p.reload()
    _idle(p, settle=1.5)
    if p.url != url or not p.evaluate(on_page):
        found.append(f"reload: {p.url}, the player's page {'kept' if p.evaluate(on_page) else 'lost'}")
    p.go_back()
    _idle(p, settle=1.5)
    if "view=player" in p.url or f"team_id={team}" not in p.url or not p.evaluate(
            "() => /Explorer Controls/.test(document.body.innerText) && !/This season/.test(document.body.innerText)"):
        found.append(f"back: {p.url} (the list and the team expected)")
    b.close()
    return found


def check_first_screen(pw, base: str, team: int, size: str, extra: str = "") -> list[str]:
    """Home's three calls above the fold (and above the phone's tab bar)."""
    b, ctx = _context(pw, size)
    p = ctx.new_page()
    p.goto(_url(base, "", team, extra))
    _idle(p)
    found = p.evaluate(FIT_JS)
    b.close()
    return found


def check_bad_team_id(pw, base: str) -> list[str]:
    """A link with a team ID that isn't one says so on the entry screen."""
    b, ctx = _context(pw, "1366")
    p = ctx.new_page()
    p.goto(_url(base, "", "abc"))
    _idle(p)
    said = "isn't a team ID" in p.inner_text("body")
    b.close()
    return [] if said else ["team_id=abc: the entry screen doesn't say the ID is wrong"]


def check_safe_area(pw, base: str, team: int) -> list[str]:
    """The phone's tab bar padded below for the iPhone home bar (at least SAFE_MIN_PX when the browser reports none)."""
    b, ctx = _context(pw, "390")
    p = ctx.new_page()
    p.goto(_url(base, "", team))
    _idle(p)
    pad = p.evaluate("() => parseFloat(getComputedStyle(document.querySelector('.st-key-fl_bottombar')).paddingBottom)")
    b.close()
    return [] if pad and pad >= 8 else [f"the tab bar's bottom padding is {pad}px"]


def check_other_teams(pw, base: str, teams, stub_base: str | None = None, stub_team: int | None = None) -> dict:
    """The page checks for the other teams and states at FIT_SIZES (each team's pages, the entry screen, a bad ID
    and, with a stub app, the stub weeks' pages), and the layout shift at OTHER_SHIFT_SIZES of each team's pages,
    the entry screen and a bad ID's.
    {size: {"state/page": {check: [problems]}}}, the shape run() gives under "sizes"."""
    states = [(str(t), base, t, "", PAGES) for t in teams]
    states += [("entry", base, None, "", {"home": ""}), ("abc", base, "abc", "", {"home": ""})]
    if stub_base:
        states += [(f"stub-{w}", stub_base, stub_team, f"stub={w}", {k: PAGES[k] for k in STUB_PAGES})
                   for w in STUB_WEEKS]
    out: dict = {}
    for size in FIT_SIZES:
        b, ctx = _context(pw, size)
        p = ctx.new_page()
        images = ImageWatch(p)
        for name, url_base, team, extra, pages in states:
            for page, path in pages.items():
                images.clear()
                p.goto(_url(url_base, path, team, extra))
                _idle(p)
                optional = name in ("entry", "abc") or page == "more"   # no data status before a team loads
                found = p.evaluate(PAGE_JS, {**page_config(), "statusOptional": optional})
                found["broken_images"] = found.get("broken_images", []) + images.settle(p)
                out.setdefault(size, {})[f"{name}/{page}"] = found
        b.close()
    for size in OTHER_SHIFT_SIZES:
        for t in teams:
            out.setdefault(size, {})[f"{t}/pages"] = {"layout_shift": check_layout_shift(pw, base, t, size)}
        for name, team in (("entry", None), ("abc", "abc")):
            out.setdefault(size, {}).setdefault(f"{name}/home", {})["layout_shift"] = check_layout_shift(
                pw, base, team, size, {"home": ""})
    return out


def run(pw, base: str, team: int, sizes=tuple(SIZES), stub_base: str | None = None, stub_team: int | None = None,
        others=(), analyst_base: str | None = None) -> dict:
    """Every check: the page checks at each size, layout shift at the Chromium sizes, the top bar's widths, a
    player's Close on the phones, Home's first screen (and the stub weeks when a stub app is given), a bad ID,
    the safe area, and the other teams and states (check_other_teams); with analyst_base (the app with the AI
    Analyst's key set) the top bar's widths again with its tab.
    {"sizes": {size: {page: {check: [problems]}}}, "global": {check: [problems]}}."""
    res: dict = {"sizes": {}, "global": {}}
    for size in sizes:
        res["sizes"][size] = check_pages(pw, base, team, size)
        res["sizes"][size]["home"]["layout_shift"] = check_layout_shift(pw, base, team, size)
        if SIZES[size][3]:
            res["sizes"][size]["home"]["details_close"] = check_details_close(pw, base, team, size)
        if size in FIT_SIZES:
            res["sizes"][size]["players"]["row_opens"] = check_row_opens(pw, base, team, size)
            res["sizes"][size]["home"]["first_screen"] = check_first_screen(pw, base, team, size)
            if stub_base:
                for week in STUB_WEEKS:
                    res["sizes"][size]["home"]["first_screen"] += [f"stub {week}: {x}" for x in check_first_screen(
                        pw, stub_base, stub_team or team, size, f"stub={week}")]
    res["global"]["top_bar"] = check_top_bar(pw, base, team)
    if analyst_base:
        res["global"]["top_bar_analyst"] = check_top_bar(pw, analyst_base, team, analyst=True)
        res["global"]["analyst_shift"] = check_cold_shift(pw, analyst_base, NOT_STARTED_TEAM, ANALYST_SHIFT_SIZE,
                                                          ANALYST_SHIFT_PAGES)
    res["global"]["bad_team_id"] = check_bad_team_id(pw, base)
    res["global"]["safe_area"] = check_safe_area(pw, base, team)
    for size, pages in check_other_teams(pw, base, others, stub_base, stub_team).items():
        res["sizes"].setdefault(size, {}).update(pages)
    return res
