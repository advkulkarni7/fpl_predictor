# UI / UX audit and redesign plan

Site tested: https://fplanalytics.streamlit.app/?team_id=5558831 (staging, branch `staging` at
`efa9ad6`, the same code as `main` apart from two bot data commits). Test team: "Dexter", 5558831,
2026/27, GW16 next. Screenshots: `docs/ui_audit/screenshots/` (`page_size_state.png`). Capture
script: `tools/ui_audit/capture.py` (re-run after every UI change). Raw measurements:
`docs/ui_audit/results_A.json` (phone 390 + laptop 1366, every control) and `results_B.json`
(phone 360, laptop 1920, dark mode, edge tests).

Sizes: `phone390` (WebKit, 390x844, 3x, touch, iPhone UA), `phone360` (Chromium, 360x800, 3x,
touch, Android UA), `laptop1366` (1366x768), `laptop1920` (1920x1080), `phone390-dark` and
`laptop1366-dark` (system dark mode).

Sections: 1 Summary · 2 Inventory and hidden features · 3 Issue log · 4 Benchmarks · 5 Redesign ·
6 Implementation plan · 7 Coverage and gaps.

---

## 1. Summary

**Verdict.** The engine is strong: one consistent plan for transfers, captain and chips, real
selling prices, autosubs, a 6-GW solver, and a lot more computed data than the site shows. The UI
doesn't do it justice, especially on a phone. On a 390 px phone the menu covers the screen on
arrival, every page change takes 3 taps and 2–6 s, 75–94% of the text is under 16 px, tables and
the fixture heatmap can't be read, and Streamlit's default white header and red accents clash
with the dark design in light mode. On a laptop it works, but each page repeats the same answer
3–5 times, mixes made-up "confidence %" with real numbers, and leaves half the screen empty. Five
displays show wrong or broken data: Season "Last 5 vs Prior 5", Fixture presets, Bench Boost gain
differing between two pages, and — right after the deadline — bank £0.0 / "No chips left" while FPL
was updating and raw HTML in the "CLOSE CALL" banner.

**Top 11 problems**

1. **I-SH-1** Phone: the sidebar opens over 77% of the screen on arrival; the decisions are hidden behind it (P1).
2. **I-HO-1** Home shows a "QUICK CHECK" until the Transfer Planner has been opened, and the quick-check move can differ from the plan's (P1).
3. **I-SH-2 / I-SH-6 / I-SH-7** Navigation: 3 taps and 2–6 s per page on a phone; no page URLs (reload and shared links always open Home); Back switches to the previous *team* (P1).
4. **I-SH-3 / I-SH-4 / I-EN-3** No theme config: white Streamlit header and red accents in light mode, white canvas tables in a dark app, a white entry page with an invisible Team ID label (P1).
5. **I-DL-1, I-DL-2** Right after the deadline: bank £0.0m and "No chips left" (with advice built on them) while FPL was updating, and raw HTML printed in the Transfer Decision box whenever the call is a "CLOSE CALL" (P0).
6. **I-ST-1, I-FP-1, I-CH-1** Wrong data: Season "Last 5 vs Prior 5" reads *future* fixtures; Fixture "Top 6"/"Promoted" presets are wrong; Bench Boost GW17 is +10.6 on My Squad but +17.0 on Use Chips (P0).
7. **I-HO-6 / I-MS-4 / I-SC-5** Misleading numbers: hand-made "Confidence 76/84/87%" next to "Risk: High"; Monte Carlo and "vs Average Manager" captain analyses that aren't what they say; a compare chart that mixes £, points and difficulty and calls Haaland "Preferred · 77%" (P1).
8. **I-SH-8 / I-SH-9 / I-SH-10** Readability: body text 9–13 px, 12–35 tap targets under 44 px per page, a thin font on iPhones (P1/P2).
9. **I-FP-3 / I-SC-1 / I-TP-3 / I-CH-3** Phone layouts that don't work: fixture heatmap (labels 1.1–2.6:1 contrast), price scatter, week-by-week plan and Free Hit tables cut off sideways (P1).
10. **I-MS-1 / I-MS-2 / I-MS-3** My Squad: a 1,700 px tile stack instead of a pitch, three different availability numbers for one player, the captain shown 5 times (P1).
11. **I-SC-6 / H2–H4** Player research has no season stats and no "why this number", though the data is already fetched or computed (P1).

**Recommendation.** Rebuild the front end as a static, installable web app with a small Python
API that reuses today's back end; fix the live Streamlit app first with six short steps (theme,
wrong data, plan on Home, page URLs and bottom nav, type scale, phone cards) so the weekly
decisions improve now. If a second host isn't wanted, track 1 alone gets the phone experience to
"acceptable" (section 5.1).

**Hidden features with the most value** (section 2.3): the 6-GW plan on arrival (H1); v2's
per-fixture probabilities and points breakdown (H2); the 8-week projection and start-chance grid
(H3); season stats (H4); FPL's price-change fields, saved since 18 Dec (H5); news return dates (H6);
proactive alerts (H7); points/rank history (H8).

### Keep: what works today and must survive the redesign

- **The after-deadline shift**: until new projections land, every page moves to the next GW and says so in one line (checked live at 16:30 UTC on 19 Dec: GW17 advice, the bank and chips left matching the FPL API).
- **One plan behind transfers, captain and chips**: once the 6-GW plan exists, Home, the Transfer Planner, My Squad, Use Chips and the AI context name the same move, the same captain (Cap EV rule) and the same chip weeks.
- **Real selling prices**: budgets use purchase price + half the rise (Money available £101.0m vs Team Value £103.2m), with the player-by-player table.
- **Pending transfers**: moves already made for the next GW are applied to the squad, bank and free transfers, with one line saying so.
- **Autosub-aware XI totals**: one figure on My Squad and Season Tracker ("60.1 incl. autosubs", likely 39–81), with the parts in the ⓘ.
- **The consistency checks that passed**: transfer, captain and vice on every page; bank, team value, the 15 players and chips used matching the FPL API.
- **The error states that work**: "No FPL team found" with a retry box, the "projections missing" view, the backup-model note, the stale-data warning over 30 h.
- **Hit margin and near-tie handling** in the plan's call (the wording, not the broken banner of I-DL-2).
- **Start chances, news return dates and the per-90/v2 mix** behind every projection.

## 2. Inventory and hidden features

`overnight-1218` (multi-week planner, Use Chips, bench order with autosubs, safe/differential
captain, AI Analyst fixes, price-change saving) **is merged** (`c4d4dd3`) and live on staging, so
there is no "built, not live" list. All line numbers are `fpl_dashboard.py` unless stated.

### 2.1 Shell (every page)

| Element | What it does | Code |
|---|---|---|
| Entry gate (no `?team_id`) | Title, 3-step "find your ID", Team ID input, "Enter Dashboard →", "Open FPL Website ↗" | `render_entry_gate` 1670 |
| Sidebar title + caption | "FPL AI Assistant / Decision-first FPL workflow" | 3232 |
| Settings expander (collapsed) | Team ID + GO; "Find your ID?" (dialog); Bank override; Money available (filled after load); Free transfers 0–5 (pre-filled estimate, typed value kept); Theme toggle (dark default); Refresh Data (this team only); "Data as of … UTC · Fresh" | `render_sidebar_settings` 1531 |
| Navigation | Radio with 8 pages and icon glyphs; "Planning • Analysis • Tracking"; "Report a problem" (new GitHub issue) | 3241–3254 |
| Top status bar | "FPL AI ASSISTANT / page title" + chips Team ID, Bank, "Data Fresh (Nm)" | `render_top_status_bar` 1826 |
| Notices | Stale > 30 h warning; after-deadline shift info; pending transfers info; backup-model info; "Data Pipeline Warnings" expander | 3411–3430 |
| Error states | FPL updating (503) + top-10 per position; wrong team ID + retry box; load failure; projections missing (squad, bank, money, chips, deadline) | 3358–3379, 3291–3348 |
| Page hero card | Title, subtitle, 3–4 chips (GW, FT, chips, bank — repeats the top bar) | `render_page_hero` 1858 |
| Footer | "Always verify bank balance in the FPL app…" | 6754 |
| URL | `?team_id=` only; the page is not in the URL | `_load_last_team_id` 26 |

### 2.2 Pages

**Home ("Decision Center")** — `page == "Home"` 3634
- Hero "Weekly Decision Snapshot".
- "This Week's 3 Decisions": Transfer card (QUICK CHECK until the 6-GW plan exists, then USE NOW /
  ROLL / BORDERLINE / CLOSE CALL / FREE HIT WEEK / WILDCARD WEEK + move + "Use now: X pts · Roll: Y
  pts ⓘ"), Captain card (2×/3× xPts maths, ⚠ start warnings, safe/differential picks), Chip card
  (PLAY TC / scheduled / HOLD; fallbacks with old thresholds) — `render_home_decision_cards` 2623,
  `transfer_decision` 2952, `planner.transfer_call`, `captain_picks_line` 3590.
- Confidence caption (hand-made formula `compute_transfer_decision_confidence` 2713).
- "What Needs Attention" (availability < 85%, blanks, low bench) — `build_home_risk_lines` 2580.
- "Deadline" strip (GW, first fixture of the GW, deadline UTC, hours left, data age) —
  `render_home_deadline_strip` 2671.

**My Squad** — 3892
- Section header "GW15 Completed → Optimized for GW16"; squad-rule warnings (`validate_squad`).
- Strip: formation, "xPts incl. autosubs ⓘ", "Likely lo–hi", risk flags, bench xPts, bank · FT,
  money available — `cached_xi_total` → `tm.xi_total_and_range`.
- Expander "Money available £X, player by player" (Bought / Now / Sells for / Kept / Lost).
- Tab "Starting XI": lineup board (faces, pts pill, C/VC/BLK/DGW, "Starts N% ⓘ") —
  `build_lineup_board_html` 2388; legend; "Tap a player to inspect" selectbox → status card, next 3
  fixtures, Best Replacements (`tm.replacements_for`), "Plan transfer for X →" (jumps to the
  Transfer Planner focus mode); expander "Formation alternatives" (`tm.formation_totals`).
- Tab "Captain & Chips": 4 chip availability tiles; chip plan table GW×chip (`plan_chips`);
  Bench Boost decision banner (own threshold formula + confidence) + "Bench in GWn: Starts %" +
  4 stat cards; Captain Decision banner (confidence formula, reliability, upside, DGW note, safe/
  differential, start warnings); 3 stat cards; Captain podium (3 cards); VC box; expander "Monte
  Carlo Captain Analysis" (`run_monte_carlo_captain`); expander "Captaincy Differential (vs Average
  Manager)" (`get_captaincy_differential_analysis`); "Full Squad xPts Ranking" bar chart; "Captain
  Matrix: Upside vs Reliability" scatter.
- Expander "Bench details" (open): 4 cards (Red/Amber/Green %, "Full N%", Starts).
- "Injury & Availability Urgency" table (players < 100%).
- Expander "Full squad stats": table (faces, xPts, Q10, Q90, 5GW pts, Avg Diff, Run, Blanks, DGWs,
  Owned%) + "Sell Price Breakdown" (only Player + Sell £: asks for columns that don't exist).
- "Ask AI" bar (only with an AI key).

**Fixture Planner** — 4662
- Filters: position multiselect, team preset (My Squad Teams / Top 6 / Promoted / Custom), custom
  teams multiselect, "Show all 20 teams" toggle, GW range select-slider, sort mode; radio "Rate
  fixtures for" attackers / GK & DEF.
- 3 stat cards repeating the filters; 4 metrics (best run, worst run, blanks, teams).
- "Fixture Decision" banner (target/avoid/swing + confidence formula).
- Plotly heatmap "Fixture Radar" (team × GW, opponent (H/A) + difficulty; blanks white).
- "Two-Team Compare" (multiselect max 2 → table).
- "Top Transfer Targets by Fixture Run": 4 position tabs, top 10 by 5-GW points (likely starters).

**Transfer Planner** — 5020
- Focus mode (from My Squad): focused player banner, planned transfer card, 5 replacement rows
  (OUT card, arrow+gain, IN card, next 3 fixture pills, Select), "✕ Clear focus".
- Header line "Bank · FTs · Hit analysis available".
- "Transfer Decision" banner (call, reasons, confidence %, risk).
- RECOMMENDED card: plan line or best move, ALT (best over 5 GWs, 2 moves), DIFFERENTIAL pill.
- "Week-by-week plan": totals line ⓘ, radio Use now / Roll / Wildcard now / Wildcard later / With
  the hit, table GW · Chip · Moves · Free transfers · Hit · Points · Captain — `render_week_plan`.
- Tabs "1 Transfer" (move cards, stat cards, Before vs After XI), "2 Transfers (−4)" (2 move cards,
  4 stat cards, Before/After, expander "Other 2-move options"), "Take a Hit" (options table).
- "Ask AI" bar (only with an AI key).

**Use Chips** — 5579 (needs the plan; it computes it on first visit)
- "Play or hold" table (Chip · Call · Why) — `planner.chip_calls`.
- "Free Hit squad": GW selectbox, Free Hit XI vs your XI tables — `cached_free_hit`.
- "Triple Captain": plan captain per GW and TC gain.
- "Wildcard squad": call + squad table + "Out:" (only if you hold a Wildcard).
- "Bench Boost": bench points per GW + "Bench upgrades before GWn".

**Scout** — 5672
- Objective radio Value / Ceiling / Safety; Reset filters; Position multiselect; Price slider;
  Min xPts slider; Search box; "N players shown"; 4 stat cards.
- Tabs: "Pts vs Price" (scatter with medians, top-5 diamonds, your squad stars; quadrant caption;
  "Top Picks by mode" 6 cards; expander shortlist table), "Top Differentials" (bar chart),
  "Player Comparison" (2 selectboxes → identity cards, grouped bar of 9 mixed-unit metrics, 5-GW
  fixture table, "Comparison Verdict" banner), "Full Table" (pool table).

**Season Tracker** — 6141
- Tab "Season": Team Value / Starting Value / Total Change metrics; 3 cards (Value growth/GW, Money
  available, Manager Scorecard); 3 cards (Next GW / Over 3 GWs / Hits); expander "Your transfers,
  scored"; "Starting XI xPts incl. autosubs" card; "Team Value and Bank by Gameweek" chart; "Period
  Comparison: Last 5 vs Prior 5" (reads the next GWs' difficulty — wrong) + "What worked / what hurt".
- Tab "Market": (price risers/fallers hidden), 3 ownership cards, ownership scatter, "Market
  Watchlist" Shield Picks card + expander.
- Tab "Model": "Weekly Accuracy of Live Projections" (empty until GW16 is scored: info text).

**AI Analyst** — 6579 (in the menu even without a key)
- Proactive alerts (injuries, captain blank, deadline, DGW + chip) — shown without a key.
- Without `GROQ_API_KEY`: "The AI Analyst is off: it needs an AI key…" and stop.
- With a key: chat thread with "Sources & Confidence" expanders, 8 quick-question buttons, Clear,
  chat input, footer "Powered by Groq…".

### 2.3 Hidden features (computed or stored, no UI or hard to find)

Ranked by value to the weekly decisions and player research.

| # | What it is | Where it lives | Why a user would care | Where it should go |
|---|---|---|---|---|
| H1 | **The 6-GW plan only appears on Home after visiting the Transfer Planner or Use Chips** (Home shows "QUICK CHECK" first) | `PLAN_PAGES`, `week_plan_and_chips` 3548–3574 | The main answer of the app is hidden on first visit | Compute it for Home (background/precomputed for the top N teams, or on Home with a progress line) — Home card |
| H2 | **Per-fixture probabilities from model v2**: team expected goals, clean-sheet chance, goal chance, expected saves, P(start/60'), points by component (appearance, goals, assists, CS, DC, bonus, saves, cards) | `fpl_model_v2.expected_points`, discarded by `project_live` (only `xpts`, `lo`, `hi`, `start` kept) | "Why is he 6.7?" and "who keeps a clean sheet?" — the core of captain and GK/DEF choices | Precompute: save per-fixture rows; Player page "Why this number" breakdown; Fixtures page CS% and team xG per fixture |
| H3 | **8-week projection grid per player** (`proj_gw16`–`proj_gw23`) and **start chance per week** (`start_gw*`) | `data/player_fixture_scores.csv` | Planning ahead and rotation; today only a 5-GW sum and one "Starts %" badge are shown | Player page sparkline/grid; squad grid (players × GWs) on My Team; Scout columns |
| H4 | **Season stats** already fetched per player: minutes, starts, goals, assists, xG, xA, xGI, xGC, DC, BPS, bonus, saves, form, per-90s | history cache (`build_player_history_df`), `analysis/players_gw15.csv` (54 cols) | Player research is the 4th job; Scout shows only projections | Player page + Scout "Stats" view (precompute a season table) |
| H5 | **FPL's price-change fields**, saved every run (progress %, likelihood tonight/+1/+2, locked) | `data/price_changes.csv` (`precompute.append_price_changes`) | Price rises/falls before you buy/sell; selling value | "Price watch" (after GW25 backtest) — Player page + My Team; until then a "collecting data" note |
| H6 | **News return dates** (who is back in which GW) | `pipeline_meta.json` `model_v2.news_returns` | Injured players' return week drives transfers | Player page and My Team injury list "Back GW17" |
| H7 | **Proactive alerts** (injuries, captain blank, deadline < 3 h / 24 h, DGW + chip) | `generate_proactive_alerts` (phase 7), shown only on AI Analyst | Works without an AI key, but is buried on a page that says "off" | Home "What needs attention" |
| H8 | **Points, rank, overall rank, points on bench per GW** | `entry/{id}/history/` `current` rows (fetched, ignored) | Season review: "how am I doing" is the first thing FPL managers check | Season page first chart (PLAN 4.7) and Home header |
| H9 | **Team name / manager name / overall points / rank** | `entry/{id}/` (not fetched) | The app shows "Team 5558831" instead of "Dexter" | Header |
| H10 | **Ownership momentum** (`transfers_in_event`, `transfers_out_event`, net transfers) | data files, never shown | Market signal and price risk | Player page, Scout column |
| H11 | **Set-piece and penalty order** | bootstrap `penalties_order`, `corners_and_indirect_freekicks_order`, `direct_freekicks_order` (used only for v2's penalty bump) | Player research | Player page tag "On pens" |
| H12 | **Model accuracy**: per-position RMSE/CV (`model_metrics.*`), the predictor mix (`xpts_source`), old/v2/per-90 components (`xpts_old`, `xpts_v2`, `ppg90`), odds source | data files | Trust ("how good is this?") | Season → Accuracy tab; Player "Why" breakdown |
| H13 | **Fixture trend / momentum** (`fixture_trend`, `momentum_score`) | phase 2 | Fixture swings | Fixtures page sort "getting easier" |
| H14 | **Analysis tables** (league table with xG/xGA, team form, DC leaders, over/under-performers, rotation risk among owned players, set pieces) | `analysis/season_stats.py`, `season_tables.md` (snapshot only) | Research | Precompute a weekly version; Fixtures "Teams" tab and Scout lists |
| H15 | **Transfer outcome per GW and captain record** (your captain vs best in squad) | `score_transfers` (partly shown), `analysis/walk_forward.py` idea | Learning from decisions | Season page |
| H16 | **Plan alternatives** already solved: "Wildcard later", "With the hit", "free" plan | `planner.roll_or_use` result | Only as a radio on the Transfer Planner | Transfer page "Other plans" cards |
| H17 | **Bench upgrades before Bench Boost**, **Free Hit XI for any GW** | Use Chips only | Chip prep | Chips page (keep) + Home chip card link |
| H18 | Removed earlier, worth restoring: "How it works" explainer (deleted in `9a33bf4`), multi-GW XI per week (`recommend_xi_multi_gw`, deleted in `9c18590`) | git history | Onboarding; planning lineups ahead | Help sheet; My Team "next 6 GWs" view |
| H19 | Dormant AI parts: source contradictions, staleness flags, Odds usage summary | phase 7 | Only with a key | Keep inside the AI answer "Sources" |
| H20 | `TRANSFER_LOG_FILE` "memory of past advice" | phase 7 `load_transfer_memory` — nothing writes the file any more | — | Remove, or feed it from the scored transfers |

## 3. Issue log

Severity: **P0** broken or wrong data · **P1** blocks or confuses a main task · **P2** minor · **P3**
polish. Effort: S (< 1 h), M (half a day), L (a day or more). Sizes: 390 = phone390 (WebKit), 360 =
phone360 (Chromium), 1366/1920 = laptops; "all" = every size. Screenshots in
`docs/ui_audit/screenshots/`.

### Shell, navigation and theme (every page)

| ID | Page | Size | Sev | What's wrong | Why it matters | Fix | Effort | Screenshot |
|---|---|---|---|---|---|---|---|---|
| I-SH-1 | all | 390, 360 | P1 | The sidebar opens on arrival and covers the page (300 px of 390, 77%); Home's decisions are behind it until the user finds the `»` control | The first thing a phone user sees is a menu, not the transfer call | `initial_sidebar_state="collapsed"` (or "auto"); in the redesign a bottom tab bar | S | `home_phone390_arrival.png` |
| I-SH-2 | all | 390, 360 | P1 | Changing page takes 3 taps (open sidebar, pick, close sidebar) and 2.2–6 s each (median 3.4 s at 390) | Moving between Home, Transfers and Team is the core loop | Bottom nav (5 tabs); `st.navigation` with `st.page_link` buttons in a fixed footer until the rebuild | M | `my-squad_phone390_first.png` |
| I-SH-3 | all | 390, 360, 1366, 1920 (light system mode) | P1 | Streamlit's own header bar is **white** above the dark app (and the sidebar's radio dots, tab underline and slider are Streamlit's default **red**), because there's no `.streamlit/config.toml` theme; with the system in dark mode the bar is dark | Looks broken; red reads as "error" | Add `.streamlit/config.toml` (base dark, primaryColor teal, backgroundColor/secondaryBackgroundColor/textColor) — PLAN 4.1 | S | `home_laptop1920_first.png` vs `home_phone390-dark_first.png` |
| I-SH-4 | all tables | 390, 360, 1366 (light mode) | P1 | Every `st.dataframe` renders as a **light/white canvas table** inside the dark page (header white, grey text); CSS overrides don't reach the canvas grid | Tables are where the numbers are; low contrast and jarring | Theme config (I-SH-3) fixes the colour; on phones replace dataframes with HTML card lists | S (colour) / M (cards) | `my-squad_phone390_ctl-expander-…formation-alternative.png` (money table) |
| I-SH-5 | all | 390, 360 | P1 | About 280 px of the first phone screen is chrome: Streamlit header (60 px) + empty padding + "FPL AI ASSISTANT / page" top bar + a hero card repeating Bank and GW | Pushes the answer below the fold (Home's chip card bottom at 712 of 800 px at 360) | Remove the hero card and top-bar duplicates; one 44 px header line (team, GW, deadline) | S | `home_phone360_full.png` |
| I-SH-6 | all | all | P1 | Pages have no URL: reload, a bookmark or a copied link always opens Home (tested: on Scout, reload → "Decision Center"; reopened URL → "Decision Center") | Can't share or bookmark "my transfers"; reload loses your place | `st.navigation` with `url_path` per page (Streamlit ≥ 1.36) | M | `scout_laptop1366_after-reload.png` |
| I-SH-7 | all | 1366, 390 | P1 | The browser **Back** button leaves the team: from Use Chips, Back returned to the *previous team's* URL (team 863740) | A user comparing a friend's team and then pressing Back lands on the wrong squad | Page URLs (I-SH-6) give Back something to go to | (with I-SH-6) | results_B edge `after_back_url` |
| I-SH-8 | all | all | P1 | Body text is small: 75–94% of the text on every page except AI Analyst is under 16 px; smallest 9 px (Scout), 9.3 px (My Squad, Transfer Planner); card labels are 10–11 px letter-spaced monospace | Hard to read on a phone; HIG body 17 pt | Type scale in 5.4: 16 px body, 14 px minimum | M | `transfer-planner_phone360_full.png` |
| I-SH-9 | all | 390, 360 | P2 | 12–35 tap targets per page under 44 px (e.g. expander summaries, multiselect "×", slider handles, "ⓘ" icons, radio labels 24 px high) | Mis-taps | Larger hit areas; whole-row taps | M | results_A `small_taps` |
| I-SH-10 | all | 390 (WebKit) | P2 | On iPhone WebKit the text renders in a very light weight (Manrope/Syne from Google Fonts don't load the weights used, so the fallback is thin) | Low legibility on iPhones in particular | One self-hosted font (Inter) or system-ui, weights 400/600/700 | S | `home_phone390_after-plan_first.png` vs `home_phone360_full.png` |
| I-SH-11 | My Squad, Transfer Planner, Scout, Fixture Planner | all | P2 | Player photos fail for several players (403 / `ERR_BLOCKED_BY_ORB` from `resources.premierleague.com/.../p{code}.png`: e.g. p647850, p494595, p473284) and show a broken-image icon | Looks broken next to the player's name | Use the `photo` field from bootstrap (`.jpg` → `.png` 250x250 path) and a styled initials fallback that actually replaces the `<img>` | S | `my-squad_laptop1366-dark_full.png` (Kostoulas, Wirtz, De Cuyper) |
| I-SH-12 | all | all | P2 | axe-core: images without `alt` (critical, up to 30 per page), `aria-allowed-attr` (critical, 2–7), an unnamed button (critical, 1: the sidebar toggle), scrollable regions not focusable (serious), landmarks (moderate, 6–45) | Screen readers and keyboard users | `alt` on every photo/badge; label custom buttons; the rebuild uses semantic HTML | S–M | results_A/B `axe` |
| I-SH-13 | all | all | P2 | The header says "Team 5558831" — no team name, manager, points or rank (FPL: "Dexter", 840 pts, rank 2,867,401) | The user recognises his team by name; rank is the headline metric | Fetch `entry/{id}/` (1 call) and show "Dexter · 840 pts · 2.87m" | S | `home_laptop1920_first.png` |
| I-SH-14 | all | all | P3 | Footer "Always verify bank balance in the FPL app before confirming transfers" on every page | Noise; the bank is live from FPL | Drop it; say once in Help | S | any `_full.png` |
| I-SH-15 | AI Analyst | all | P2 | AI Analyst is in the menu without a key and only says "The AI Analyst is off…" (with the proactive alerts above it) | A dead menu item; the useful alerts are hidden there | Hide the page without a key (PLAN 4.10); move alerts to Home (H7) | S | `ai-analyst_phone390_first.png` |
| I-SH-16 | Settings | 390, 1366 | P2 | Settings (Team ID, bank override, free transfers, theme, Refresh) live in a collapsed sidebar expander; on phones that is 3 taps away | The free-transfer number drives every transfer call | Show "1 FT ✎" in the header, editable in a sheet; Settings in the menu | M | `settings_phone390_open.png` |
| I-SH-17 | Settings | 390, 1366 | P2 | "Free transfers" accepts 9 and −1 in the box with no message (allowed 0–5); the pages silently keep using the last valid value (Home still says "1 FT") — the box and the advice disagree. Empty → 0. Team ID "abc"/empty + GO → "Enter a valid numeric Team ID, then click GO." (good) | A user who types 6 thinks the plan used 6 | Clamp and show "max 5"; show the value used in the header | S | `settings_ft-9_laptop1366.png`, `home_laptop1366_after-ft-9.png` |

### Home

| ID | Page | Size | Sev | What's wrong | Why it matters | Fix | Effort | Screenshot |
|---|---|---|---|---|---|---|---|---|
| I-HO-1 | Home | all | P1 | On a first visit the transfer card says "QUICK CHECK, this week only" with a single move; the real roll-or-use call appears only after the Transfer Planner or Use Chips has built the 6-GW plan. The quick-check move can differ from the plan's (team 863740: quick check "Virgil → Hill", plan "Virgil → Silva") | The app's main answer is not on its main page, and the two can disagree | Build the plan on Home on arrival (4–5 s with a skeleton) or precompute it hourly for saved teams; show only the plan's move | M | results_B edge (team 863740 Home vs Transfer Planner) |
| I-HO-2 | Home | all | P2 | A hero card "Weekly Decision Snapshot / Your next-GW recommendation layer…" repeats GW, FT, chips and Bank (Bank shown twice on the first screen) | Wasted space and jargon ("recommendation layer") | Remove the hero; one header line | S | `home_phone360_full.png` |
| I-HO-3 | Home | 390, 360, 1366 | P1 | The captain card's line is cut to 2 lines with "…": "3 × 7.21 xPts = 21.6 pts (Triple Captain) · Safe Haaland (78% owned) · No differential (under 10% owned) within 80% of the best captain's poi…" (measured as truncated at every size except 1920) | The safe/differential advice, and any "⚠ low start chance" warning, can be cut off | Shorter text and no clamp: "Haaland ×3 = 21.6 pts · safe pick (78% owned)"; differential on its own line only when there is one | S | `home_phone390_after-plan_first.png` |
| I-HO-4 | Home | all | P2 | The Transfer card mixes three sentences in muted 13 px text ("GW16: Konsa → Gabriel." + "Use now: 357.6 pts over 6 GWs · Roll and make 2 next GW: 356.1 pts over 6 GWs ⓘ") | The decision (which player out/in) doesn't stand out; totals of 357.6 mean little | Move as the big line with photos; "beats rolling by 1.5 pts over 6 GWs" as the why | S | `home_phone360_full.png` |
| I-HO-5 | Home | all | P2 | The deadline strip names the GW's first fixture ("GW16 · Brentford vs Newcastle"), shows UTC time and "1.7h remaining" in the same muted text as everything else, at the bottom | The deadline is the most urgent fact; the fixture is irrelevant | Header countdown in local time, amber < 24 h, red < 3 h; drop the fixture | S | `home_laptop1920_first.png` |
| I-HO-6 | Home, Transfer Planner, My Squad, Fixture Planner, Scout | all | P1 | "Confidence 76%" (transfers), "87%" (captain), "84%" (Bench Boost), "65%" (fixtures), compare verdicts — all hand-made formulas (`compute_transfer_decision_confidence`: 64 + 5×gain…), not probabilities; the Bench Boost card says "Risk: High" and "Confidence 84%" at once | Looks precise, means nothing; contradicts itself | Remove the percentages; show the margin in points ("beats rolling by 1.5 pts") and the 80% range where it is real | S | `my-squad_phone390_controls-full.png` (BB card) |
| I-HO-7 | Home | all | P2 | "What Needs Attention" says "Squad looks clean" while the plan sells Konsa (41% start chance) and the bench card shows Van Hecke 53% start | Misses rotation risk, the main reason for this week's move | Feed it start chances < 60%, news returns, AI alerts (H6, H7) | S | `home_phone360_full.png` |
| I-HO-8 | Home | 1920 | P3 | Half the 1920 screen is empty; no squad view on Home | Laptop space unused | Two columns: decisions + pitch | M | `home_laptop1920_first.png` |

### My Squad

| ID | Page | Size | Sev | What's wrong | Why it matters | Fix | Effort | Screenshot |
|---|---|---|---|---|---|---|---|---|
| I-MS-1 | My Squad | 390, 360 | P1 | The lineup board is a stack of 2-per-row tiles 1,700 px tall on a phone; each tile carries 6 facts in 10–12 px (photo, pts, club, price, "Run: ● Tough", "Starts 93% ⓘ"); the pitch shape is lost | You can't see your XI at a glance | Compact pitch (shirt + name + one data line) with a data switch (official FPL pattern) | M | `my-squad_phone360_full.png` |
| I-MS-2 | My Squad | all | P1 | Three different availability numbers for one player, side by side: Belloumi "Green 100% · Full 58%" and "Starts 45%"; Raya "Full 100%", "Starts 95%"; captain card "Reliability 100%" vs "Starts 93%" | Which one decides? (chance of playing, minutes share, start chance) | One "Minutes" badge from the start chance (Nailed / Rotation / Doubt / Out) with the FPL % in the sheet | S | `my-squad_laptop1366-dark_full.png` |
| I-MS-3 | My Squad | all | P1 | The captain appears 5 times on the Captain & Chips tab (decision banner, 3 stat cards, podium, VC box, bar chart) plus a captain/differential line, Monte Carlo and "vs Average Manager" | Noise around a one-word answer | One captain card: C, VC, why, safe/differential | M | `my-squad_phone390_controls-full.png` |
| I-MS-4 | My Squad | all | P1 | "Monte Carlo Captain Analysis" treats the triangular mode as the mean; "Captaincy Differential (vs Average Manager)" averages *your own* squad, not the field (`get_captaincy_differential_analysis`) | Wrong numbers presented as analysis (AUDIT #17) | Remove, or rebuild from ownership data under "Advanced" | S | `my-squad_laptop1366_tab-captain-chips.png` |
| I-MS-5 | My Squad | all | P1 | The Bench Boost card says "SAVE FOR GW17 (expires after GW19) · Risk: High · Confidence 84%" in a red danger box, while the chip plan says BB GW17 is the plan | Red + "High risk" for "wait a week" reads like an alarm | One chip card fed by the chip plan; no risk/confidence | S | `my-squad_phone390_controls-full.png` |
| I-MS-6 | My Squad | all | P2 | "Sell Price Breakdown" asks for `buy_price`/`current_price` columns that don't exist, so it shows only Player + Sell £, duplicating the "Money available, player by player" table above | Broken duplicate | Delete it | S | `my-squad_laptop1366_controls-full.png` |
| I-MS-7 | My Squad | all | P2 | "Tap a player to inspect" is a dropdown under the pitch; the inspector shows 3 cards in a row that stack on phones | Tapping the player on the pitch is the expected gesture | Tap a shirt → player sheet | M | `my-squad_phone390_full.png` |
| I-MS-8 | My Squad | 390, 360 | P2 | The tabs "Starting XI / Captain & Chips" sit ~720 px down on a phone, so the captain content starts off-screen; the active-tab underline is Streamlit red | The captain decision is hidden two screens down | Captain card above the pitch; tabs removed | S | `my-squad_phone390_tab-captain-chips.png` |
| I-MS-9 | My Squad | all | P2 | The chip plan table on My Squad shows Bench Boost GW17 "+10.6" while Use Chips shows "+17.0 pts" for the same chip and week | Two answers for one number (see I-CH-1) | One source | (I-CH-1) | `my-squad_phone390_controls-full.png` |
| I-MS-10 | My Squad | all | P3 | Legend "8+ pts elite / 5-7 strong / 3-4 playable / <3 risky" as code chips; "GW15 COMPLETED → OPTIMIZED FOR GW16" letter-spaced header | Jargon and noise | Drop; colour the pts pill with a number | S | `my-squad_laptop1366-dark_full.png` |

### Fixture Planner

| ID | Page | Size | Sev | What's wrong | Why it matters | Fix | Effort | Screenshot |
|---|---|---|---|---|---|---|---|---|
| I-FP-1 | Fixture Planner | all | P0 | Presets are wrong: "Top 6" looks for "Tottenham" (FPL: "Spurs") so lists 5 teams; "Promoted / Budget" is last season's Burnley/Leeds/Sunderland (2026/27 promoted: Coventry, Hull, Ipswich) | Wrong data | Build presets from FPL's team list (promoted = new this season) | S | `fixture-planner_laptop1366_controls-full.png` |
| I-FP-2 | Fixture Planner | all | P1 | The position filter does nothing while a preset (default "My Squad Teams") is selected; "Swing (last2−first2)" is actually Avg − Next2 | Controls that look like they work but don't | Remove the position filter from the team grid; rename/fix swing | S | `fixture-planner_laptop1366_controls-full.png` |
| I-FP-3 | Fixture Planner | 390, 360 | P1 | The heatmap at phone width squeezes 5 GW columns into ~250 px: cell text ("IPS (H) 2.1") overlaps and is unreadable; the colour bar takes 20% of the width | The fixture view is unusable on a phone | Phone: a list per team with 5 coloured fixture pills (number inside), sticky team column | M | `fixture-planner_phone360_full.png` |
| I-FP-4 | Fixture Planner | all | P2 | Difficulties are decimals on a custom 1–5 blend (1.8, 3.58) in a green-amber-red scale unlike FPL's FDR; cell text is 10 px `#eaf2ff` on bright cells: contrast 1.4:1 on green, 1.6:1 on amber, 2.6:1 on red, 1.1:1 on the white blank cells (WCAG needs 4.5:1); body text elsewhere is fine (5–9:1) | Users know FPL's 1–5 colours; the numbers in the cells can't be read | FPL FDR colours with the rounded number; the decimal in the tooltip | S | `fixture-planner_laptop1366-dark_full.png` |
| I-FP-5 | Fixture Planner | 390, 360 | P2 | Two phone screens of filters, then 3 cards that repeat the filters ("GW WINDOW 5", "ALL TEAMS Filtered", "SORT Easiest overall") and 4 metrics, then a "Fixture Decision" banner with a confidence %, before the heatmap | The grid starts at ~2,400 px | Filters as one row of chips; drop the repeat cards (PLAN 4.4) | S | `fixture-planner_phone360_full.png` |
| I-FP-6 | Fixture Planner | all | P3 | Two-Team Compare table has a fixed height with 5 empty rows | Looks unfinished | Size tables to rows (PLAN 4.5) | S | `fixture-planner_laptop1366-dark_full.png` |

### Transfer Planner

| ID | Page | Size | Sev | What's wrong | Why it matters | Fix | Effort | Screenshot |
|---|---|---|---|---|---|---|---|---|
| I-TP-1 | Transfer Planner | all | P1 | The same call appears 4 times above the fold: header line "BANK · 1 FREE TRANSFER · HIT ANALYSIS AVAILABLE", "TRANSFER DECISION USE NOW", "RECOMMENDED Plan: GW16: Konsa → Gabriel", and "Week-by-week plan: Use now 357.6…" | The page reads as repetition; the alternatives get lost | One verdict card, then plan cards | S | `transfer-planner_laptop1366-dark_first.png` |
| I-TP-2 | Transfer Planner | all | P2 | Horizons are mixed: gains "over 5 GWs" (+9.4) next to plans "over 6 GWs" (357.6) | Users compare numbers that don't match | Use the plan's 6 GWs everywhere, or label each clearly | M | `transfer-planner_laptop1366-dark_first.png` |
| I-TP-3 | Transfer Planner | 390, 360 | P1 | The week-by-week table is wider than the phone: "Free transfers", "Hit", "Points", "Captain" are off-screen inside the canvas table; "Free Hit squad (your squ…" cut | The plan's key columns are hidden | Phone: one card per GW (swipe), laptop: table | M | `transfer-planner_phone360_full.png` |
| I-TP-4 | Transfer Planner | 390, 360 | P2 | Move cards stack OUT / gain / IN vertically, each 300 px; the before/after XI is two long lists | The swap is hard to see as one thing | One row "Konsa → Gabriel +1.5 · +9.4 · £3.7m" with photos; before/after in a sheet | M | `transfer-planner_phone360_full.png` |
| I-TP-5 | Transfer Planner | all | P2 | Jargon: "Cap EV", "xPts", "5 GW", "Roll and make 2 next GW", "Hit analysis available", "With the hit" | Not plain language | Words in 5.4; ⓘ glossary | S | `transfer-planner_phone360_full.png` |
| I-TP-6 | Transfer Planner | all | P3 | "Konsa · sells £4.6M (now £4.6M)" when the two are equal | Noise | Show "sells for" only when different | S | `transfer-planner_phone360_full.png` |
| I-TP-7 | My Squad → Transfer Planner | 390 | P1 | "Plan transfer for Konsa →" (My Squad inspector) opens the Transfer Planner keeping the old scroll position, so on a phone the user lands on "TRANSFER DECISION", *below* the focus panel and its 5 replacements he asked for (laptop: visible). Flow timings 2.5–3.4 s per step, works end to end (select a replacement, Clear focus) | The hand-off looks like it did nothing | Scroll to top on page change; in the redesign the replacements live in the player sheet | S | `transfer-planner_phone390_focus-konsa.png` vs `transfer-planner_laptop1366_focus-konsa.png` |
| I-TP-8 | Transfer Planner (focus mode) | all | P3 | The OUT card (Konsa, same text) is repeated on all 5 replacement rows; fixture pills are 9 px | Noise, unreadable pills | One OUT header, 5 IN rows; pills with FDR colour and number | S | `transfer-planner_laptop1366_focus-konsa.png` |

### Use Chips

| ID | Page | Size | Sev | What's wrong | Why it matters | Fix | Effort | Screenshot |
|---|---|---|---|---|---|---|---|---|
| I-CH-1 | Use Chips vs My Squad | all | P0 | Bench Boost GW17: "+17.0 pts" on Use Chips (the plan's bench after its transfers) vs "+10.6" on My Squad's chip plan (today's bench); Free Hit "+10.3 pts (vs your best XI)" vs "+5.7" for GW16 on the same page — different bases, no label | Same figure, different numbers on two pages | One number per chip and week with its basis ("with the plan's squad") | S | `use-chips_phone360_full.png`, `my-squad_phone390_controls-full.png` |
| I-CH-2 | Use Chips | all | P1 | "Bench upgrades before GW17: Konsa → Gabriel (+2.7 pts, +£3.7M)" while the plan already sells Konsa for Gabriel in GW16 | Suggests a move the plan has already made | Compute upgrades on the plan's GW17 squad | S | `use-chips_phone360_full.png` |
| I-CH-3 | Use Chips | 390, 360 | P2 | Free Hit XI / Your XI tables cut the Pts column off-screen and scroll inside a 10-row frame | The comparison's key number is hidden | Pitch-style or card list | M | `use-chips_phone360_full.png` |
| I-CH-4 | Use Chips | all | P3 | "Play or hold" table: the "Why" text is cut ("+10.3 pts (vs your best X…") | Reason hidden | Card per chip | S | `use-chips_phone360_full.png` |

### Scout

| ID | Page | Size | Sev | What's wrong | Why it matters | Fix | Effort | Screenshot |
|---|---|---|---|---|---|---|---|---|
| I-SC-1 | Scout | 390, 360 | P1 | The price-vs-xPts scatter is unreadable on a phone: the legend takes a third of the width, player labels overlap, 683 dots in ~200 px | The page's main chart fails on the main device | Phone: themed lists ("Best value per position"), chart only on laptop | M | `scout_phone360_full.png` |
| I-SC-2 | Scout | all | P1 | "Top Picks by Value" are all cheap defenders and keepers (O'Nien £3.9m, Hume, Elvedi, Verbruggen, Trafford): points per £m always favours the cheapest starters | Not useful for a real transfer (PLAN 4.15) | Best value **per position** and per price band | S | `scout_phone360_full.png` |
| I-SC-3 | Scout | 390, 360 | P2 | Top-pick cards come out in order #1, #4, #2, #5, #3 on a phone (columns stack column by column) | Ranking scrambled (PLAN 4.3) | Single list in rank order | S | `scout_phone360_full.png` |
| I-SC-4 | Scout | 390, 360 | P2 | The 4 tabs overflow (the 4th, "Full Table", is cut to "F") | Hidden tab | Fewer tabs or scrollable chips | S | `scout_phone360_full.png` |
| I-SC-5 | Scout | all | P1 | Player Comparison (Haaland vs Thiago): one grouped bar chart mixes £, points, difficulty, "Momentum" and "p_plays_full" (a raw column name) on one axis — Haaland's £15.8m price bar reads like a win; the legend text is invisible (dark on dark); the verdict "Preferred: Haaland · 77%" blends 0.6 × xPts + 0.4 × difficulty and ignores the £8m price gap. The tab is empty until two names are picked from 683-item dropdowns | Misleading, and disagrees with the 5-GW points and value the rest of the app uses | Side-by-side stat rows (better value highlighted), verdict on 5-GW points and points per £m; open Compare from a player | M | `scout_laptop1366_compare-haaland-thiago_full.png` |
| I-SC-6 | Scout | all | P1 | No season stats anywhere (goals, assists, xG, xA, minutes, starts, DC, bonus) — only projections | Player research is the 4th job; the data is already fetched (H4) | Player page and table columns | M | `scout_laptop1366_tab-full-table.png` |
| I-SC-7 | Scout | 390 | P2 | Filters (objective, reset, position, price slider, min xPts, search) and 4 stat cards fill the first 1.5 screens | Results start below the fold | Search + chips row; stat cards removed | S | `scout_phone390_full.png` |

### Season Tracker

| ID | Page | Size | Sev | What's wrong | Why it matters | Fix | Effort | Screenshot |
|---|---|---|---|---|---|---|---|---|
| I-ST-1 | Season Tracker | all | P0 | "Period Comparison: Last 5 vs Prior 5" uses the **next** GWs' difficulty columns, and "What hurt: Fixture run hardened in the latest 5 GW window" is built on it | Wrong data presented as a review | Remove; replace with points and rank per GW (H8) | S | `season-tracker_phone360_full.png` |
| I-ST-2 | Season Tracker | all | P1 | No points or rank chart — the season page starts with team value; FPL's points and overall rank per GW are fetched and ignored (PLAN 4.7) | "How am I doing?" is the first season question | Points + rank per GW chart first | S | `season-tracker_laptop1366_first.png` |
| I-ST-3 | Season Tracker | 390, 360 | P2 | The value chart's x-axis labels are rotated "GW" stubs ("GW GW GW", PLAN 4.8), the legend overlaps; the period table has 7 empty rows | Unreadable chart, unfinished table | GW numbers only, legend under, size table to rows | S | `season-tracker_phone360_full.png` |
| I-ST-4 | Season Tracker | all | P2 | "Manager Scorecard 65% good" and "Over 3 GWs 65% good" are the same number in two cards (PLAN 4.8) | Duplicate | One card | S | `season-tracker_phone360_full.png` |
| I-ST-5 | Season Tracker | all | P3 | Model tab: "No gameweek scored yet" until GW16 is played (expected) | Fine, but the empty state could say when ("after GW16 finishes, around Mon 22 Dec") | Date in the empty state | S | `season-tracker_laptop1366_tab-model.png` |

### Entry and error states

| ID | Page | Size | Sev | What's wrong | Why it matters | Fix | Effort | Screenshot |
|---|---|---|---|---|---|---|---|---|
| I-EN-1 | Entry | all | P2 | `?team_id=0` and `?team_id=abc` silently show the entry screen with no message; `?team_id=99999999999` shows a good "No FPL team found with ID …" with a retry box | Confusing for a mistyped link | Same message for every invalid ID | S | `home_laptop1366_team-id-abc.png` |
| I-EN-3 | Entry | 390, 1366 (light system mode) | P1 | The entry screen is a dark card on a **white page** (the app's styles are injected only after the entry gate, `render_entry_gate` runs before `inject_global_styles`); the "Your FPL Team ID" label is near-invisible dark-on-dark; "Enter Dashboard →" is Streamlit's bright red; the warning "Please enter a valid numeric Team ID." is olive on dark olive. Typing `abc`, empty or `0` gives that warning; a real ID loads Home in ~1 s | It's every new user's first screen | Theme config (step 1.1) and inject styles before the gate; label colour; one accent | S | `entry_phone390_typed-abc.png` |
| I-EN-2 | Entry | 390 | P2 | The entry screen asks for a number found in a URL that "isn't visible in the FPL app" (3-step instructions); no paste-a-URL option, no "use last team" | Most phone users use the app | Accept a pasted FPL URL; remember the last ID on the device | S | `entry_phone390_no-team-id.png` |
### After the deadline (captured 19 Dec 11:10 UTC, FPL updating, and 16:30 UTC, GW16 live)

| ID | Page | Size | Sev | What's wrong | Why it matters | Fix | Effort | Screenshot |
|---|---|---|---|---|---|---|---|---|
| I-DL-1 | all | 390, 1366 | P0 | While FPL was updating after the deadline (11:10 UTC) the app showed **Bank £0.0M, "Chips 0", "No chips left — All chips used this half"** and "£96.6M money available", and re-planned on that ("CLOSE CALL… GW16: Evanilson → Mateta"). The real values: bank £0.7m (after Konsa → Gabriel), TC played, BB and FH still held. Cause: `entry/{id}/history/` failed during the update, and `fetch_transfer_info` / `build_chip_status` fall back to bank 0 and no chips without saying so; only a failure of the picks call triggers the "FPL is updating" view | Confidently wrong numbers and advice at the moment managers check their team | Treat a failed history/chips call like the 503 case: one line "FPL is updating, back shortly" and no advice built on defaults | S | `home_phone390_deadline1110_first.png`, `use-chips_laptop1366_deadline1110_first.png` |
| I-DL-2 | Transfer Planner | 390, 1366 | P0 | When the use/roll call is a near-tie ("CLOSE CALL – either is fine"), the Transfer Decision box prints **raw HTML** (`</div> … <ul style='margin:0.55rem…'>`) in a grey code block: with no risk and no confidence, `render_decision_banner` leaves indented blank lines, so Markdown turns the rest into a code block. Seen at 11:10 and again at 16:30 (Evanilson → N.Jackson, +0.4 pts) | Broken page in exactly the case the label was built for | Build the banner HTML without blank lines/indentation (or `st.html`); a test that renders the near-tie banner and checks for `</div>` text | S | `transfer-planner_laptop1366_deadline1110_first.png`, `transfer-planner_phone390_deadline-live_first.png` |
| I-DL-3 | all | 390, 1366 | P1 | At 16:30 UTC, 5.5 h after the deadline, the header still says **"Data Fresh (696m)"** while the page says "The GW16 deadline has passed and new projections aren't in yet…". Freshness is judged by age alone (30 h), so data made before the last deadline still reads "Fresh". (Correction, 19 Dec: the audit tested **staging**, which gets new data only when main is merged into it, so staging's data stayed at 04:46 UTC. On main, precompute runs landed at 08:07, 08:53, 09:53, 10:54 and 11:53 UTC that day: the outside scheduler works. The first version of this row blamed the scheduler; that was wrong.) | "Fresh" next to "not in yet" — the user can't tell whether to trust GW17 advice | Label only: when the projections were made before the most recent deadline that has passed, say so ("Waiting for new projections · updated 11 h ago") instead of "Fresh"; keep the 30 h stale warning | S | `home_laptop1366_deadline-live_first.png` |
| I-DL-4 | all | 390, 1366 | P2 | During the FPL update every page took 6–8 s to load (vs 1.4–3.5 s normally) with no message about why | Feels broken right after the deadline | Show the "FPL is updating" line as soon as any FPL call is slow/503 | S | `run_deadline1110.log` |

The after-deadline shift itself works: at 16:30 every page said "…uses the last update's
projections for GW17", advice moved to GW17, bank £0.7m and 2 chips matched the FPL API (TC played in
GW16, captain Haaland), and Home's call matched the Transfer Planner's.

### Speed (measured, the app awake)

| Size | First load (Home, warm app) | Page change, median (max) | Control rerun, median (max) |
|---|---|---|---|
| phone390 (WebKit) | 3.1 s | 3.4 s (My Squad 5.6 s) | 1.8 s (4.0 s, Scout multiselect) |
| phone360 (Chromium) | 1.7 s | 2.3 s (My Squad 3.5 s) | — |
| laptop1366 | 1.4 s | 1.8 s (My Squad 3.1 s) | 1.4 s (3.2 s) |
| laptop1920 | 1.3 s | 1.6 s (My Squad 2.9 s) | — |

- The first-ever 6-GW plan for a team and data version took **4.8 s** (Transfer Planner, laptop, smoke run); afterwards every session reads it from the shared store (Transfer Planner 1.6–3.4 s).
- Every control is a full rerun: 1.3 s minimum on laptop, 1.4–3 s on phone; Free Hit week changes 2.3–2.9 s (a new solve each).
- My Squad is the slowest page change everywhere (XI total + autosub sums + the chip plan).
- **Not tested:** a cold start from the sleeping app (it was awake for the whole audit; the capture script presses the wake-up button and records `wake.seconds` when it happens).

| ID | Page | Size | Sev | What's wrong | Why it matters | Fix | Effort | Screenshot |
|---|---|---|---|---|---|---|---|---|
| I-SP-1 | all | 390, 360 | P2 | Page changes take 2.2–6 s on phones and every tap reruns the page (1.4–4 s) with no skeleton, only a faint "Running…" in the header | Feels slow; the user doesn't know whether the tap worked | Skeleton states; track 2 removes server round trips for navigation | M (track 1) | results_A `nav` |
| I-SP-2 | My Squad | all | P3 | My Squad is consistently the slowest page (2.8–6.1 s) | Most-visited page after Home | Cache the XI total and chip plan per team/data like the plan | S | results_A/B |

### Consistency check (same figure on every page; FPL API spot check)

| Figure | Where | Result |
|---|---|---|
| Suggested transfer | Home, Transfer Planner (banner, RECOMMENDED, plan table), AI context | Same (Konsa → Gabriel) **once the plan exists**; before it, Home's quick check can name a different move (team 863740: Virgil → Hill vs Virgil → Silva) → I-HO-1 |
| Captain / vice | Home, My Squad (banner, cards, podium, lineup C/VC), Use Chips TC table, Transfer Planner XI (C) | Same (Haaland / De Cuyper) |
| Haaland's points | Home "3 × 7.21 = 21.6", lineup "7.2 pts", Use Chips "TC adds +7.2", My Squad "Cap EV 16.1" | Consistent, but three formats (7.21 / 7.2 / Cap EV 16.1) → I-TP-5 |
| XI total next GW | Transfer Planner "57.8 → 59.3", Use Chips "your XI 57.8", My Squad and Season "60.1 incl. autosubs" | Consistent by design, explained only in ⓘ → say "57.8 + 2.3 autosubs" everywhere |
| Bench Boost GW17 | My Squad chip table +10.6, Use Chips +17.0 | **Different** → I-CH-1 |
| Bench Boost verdict | Home "plan … BB GW17", My Squad banner "SAVE FOR GW17 · Risk High · 84%", Use Chips "Play GW17" | Same week, contradictory tone → I-MS-5 |
| Bank / team value | App: Bank £4.4m, Team Value £103.2m | FPL API: bank 4.4, value 103.2 ✔ |
| Squad (15) | App lineup + bench | FPL API GW15 picks: same 15 ✔ |
| Team name, points, rank | App: not shown ("Team 5558831") | FPL API: "Dexter", 840 pts, rank 2,867,401 → I-SH-13 |
| Chips left | App: Wildcard used GW6; FH, BB, TC available | FPL API chips: wildcard GW6 ✔ |

## 4. Benchmarks: patterns worth borrowing (public pages; "unverified" = no public source)

| Source | Pattern | Where it applies in our app |
|---|---|---|
| Official FPL 2026/27 | **One pitch, switchable data line per player**: Pitch/List views show one chosen line under each shirt: fixture difficulty, ownership % with arrow, next opponent, form or price-change progress ([PL](https://www.premierleague.com/en/news/4679873/all-you-need-to-know-about-changes-to-fpl-for-202627), [FFS](https://www.fantasyfootballscout.co.uk/2026/07/21/fpl-2026-27-new-ways-to-view-your-fpl-squad)) | My Team pitch: a segmented control "xPts · Next 3 · Starts % · Price" instead of tiles crammed with 6 facts (I-MS-1) |
| Official FPL 2026/27 | **Official Price Change Predictor**: progress %, then a "predicted progress" where over 100% means expected at 00:00 UK; labels "Very likely to rise" / "Likely to drop"; filters My team / Watchlist / All ([PL](https://www.premierleague.com/en/news/4680462/whats-new-in-202627-fantasy-price-change-predictor)) | Price watch (H5): use FPL's own labels and the same 100% meaning so users don't see two systems; My Team badge "Price falls tonight" |
| Official FPL | **Selling price (SP) vs current price (CP) vs purchase price (PP)** in the List view ([FFS guide](https://www.fantasyfootballscout.co.uk/2026/07/20/how-to-make-fpl-transfers-and-explaining-a-points-hit-2)) | Our "Money available" already does this; show SP/CP on the transfer cards in the same CP/SP vocabulary |
| Official FPL | FDR colours 1–5 (community values said to match the ticker, unverified): 1 #375523, 2 #01FC7A, 3 #E7E7E7, 4 #FF1751, 5 #80072D | Fixtures heatmap, fixture pills everywhere: use the scale users already know, with the number in the cell (our heatmap uses its own green-amber-red and decimals) |
| FPL Review | **Recommended XI with Auto/Manual toggle and one-tap revert** ([docs](https://docs.fplreview.com/the-model/planner-interface/xi-selection/)) | My Team: show the recommended XI, captain and bench order; let the user swap and see the points change |
| FPL Review | **Saved draft plans side by side with EV per GW** ([docs](https://docs.fplreview.com/the-model/planner-interface/draft-management/)) | Transfers: "Use now / Roll / Wildcard GWx" as 2–3 plan cards with total and per-GW points, not a radio over one table |
| FPL Review | **Minutes bands as words** (80–95 nailed, 60–80 sub risk, 40–60 rotation, under 40 backup) ([docs](https://docs.fplreview.com/the-model/planner-interface/editing-xmins/)) | One "Minutes" badge (Nailed / Rotation risk / Bench) replacing our three numbers per player (chance %, Full %, Starts %) |
| FPL Review | **Top N distinct plans**, not just the best ([docs](https://docs.fplreview.com/the-model/solvers/settings/)) | Transfers "Other plans" (H16): with the hit, Wildcard later, free plan |
| Fantasy Football Hub | **Navigation grouped by job**: My Team / Toolbox / Calendars & Planners ([app page](https://www.fantasyfootballhub.co.uk/fantasy-football-hub-app)) | Our 8-item radio becomes 5 jobs (section 5) |
| Fantasy Football Hub | **Team ID onboarding with fallbacks** (ID, search by manager name) ([page](https://www.fantasyfootballhub.co.uk/ai-team-rating)) | Entry screen: accept a pasted FPL URL and extract the ID; remember the last team |
| Fantasy Football Hub | **Swipe between gameweeks** on phones instead of wide GW columns ([review](https://allaboutfpl.com/2026/08/complete-detailed-review-of-fantasy-football-hub/)) | Week-by-week plan and Free Hit/BB per GW on phones: one GW per card with GW chips at the top |
| Fantasy Football Hub | **Compare from any player** (profile → Compare 2–3) ([App Store](https://apps.apple.com/app/id1513399239)) | Player sheet "Compare with…" instead of a separate tab with two empty dropdowns |
| Fantasy Football Hub | **Risk preset** Conservative / Optimized / Aggressive for AI transfers | Transfers: hit margin as a 3-way setting instead of a hidden constant |
| LiveFPL | **"Main threats to your rank"** and effective-ownership impact ([site](https://www.livefpl.net/2)) | Captain card: "Haaland 78% owned: not captaining him risks −X vs the field" (our safe/differential pick, said plainly) |
| FF Scout price predictions | **Signed progress bar**, Risers/Fallers filter, "Next price update: midnight UK", clear empty state ([page](https://www.fantasyfootballscout.co.uk/fpl/price-predictions)) | Price watch view (after GW25) |
| Apple HIG | **Hit regions ≥ 44×44 pt**; body text 17 pt default; contrast 4.5:1; don't use colour alone ([buttons](https://developer.apple.com/design/human-interface-guidelines/buttons), [accessibility](https://developer.apple.com/design/human-interface-guidelines/accessibility)) | Every control (we measured 12–35 under 44 px per page), all text (75–94% of text under 16 px), FDR cells and the lineup "Run" dot (colour only) |
| Apple HIG | **Tab bar: ≤ 5 items, always visible, for navigation only; badges only for critical info** ([tab bars](https://developer.apple.com/design/human-interface-guidelines/tab-bars)) | Phone bottom bar: Home · Team · Transfers · Chips · Players; a badge for "deadline < 24 h" or "injury in your XI" |
| Apple HIG | **One or two prominent buttons per view** ([buttons](https://developer.apple.com/design/human-interface-guidelines/buttons)) | Home: one primary action ("See the plan") per decision card, not 4 chips + 3 cards + 2 captions repeating the same numbers |
| Apple HIG | **Half-height sheet for details** ([sheets](https://developer.apple.com/design/human-interface-guidelines/sheets)) | Tap a player anywhere → player sheet (fixtures, minutes, why-this-number, replacements) instead of the "Tap a player to inspect" dropdown |
| Apple HIG | **Show placeholders while loading** ([loading](https://developer.apple.com/design/human-interface-guidelines/loading)) | The 3–6 s page runs and the 5–10 s plan: skeleton cards in the final layout, not a blank area and a spinner |
| Netflix | **Themed rows with a reason, best item top-left** ([Netflix TechBlog mirror](https://gwern.net/doc/www/netflixtechblog.com/2f5717e8bbdc98d2caf5c7a972359fbb7e7c0b28.html)) | Players page: horizontal rows "Best value DEF", "Captain options", "Nailed under £5.5m", "Back from injury", "Price risers" — each card with its one reason |
| Netflix | **4-item bottom bar + swipeable filter chips at the top** ([help](https://help.netflix.com/en/node/575087423404644)) | Players: position/price chips that scroll sideways instead of a multiselect + two sliders that take a whole phone screen |
| Netflix | **Badges on cards** ("Highly rewatched") ([Tudum](https://www.netflix.com/tudum/articles/netflix-new-homepage-layout-user-guide)) | Player cards: "Nailed", "Back GW17", "Blank GW", "On pens", "Price rise tonight" |

Not verified (JavaScript-only or no source): the official FPL player pop-up's tab layout and the PL app's bottom bar, FPL Review's mobile layout, LiveFPL's phone tables, fplstatistics.co.uk.

## 5. Redesign proposal

### 5.1 Stay on Streamlit or rebuild? **Rebuild the front end; keep the Python back end.**

Recommendation: a static, installable web app (PWA) for the pages, plus a small Python API that
wraps the code we already have (`transfer_maths`, `planner`, `chip_planner`, the FPL fetchers, the
AI Analyst). Do it in stages behind the live Streamlit app, which gets a short list of fixes first
(section 6, track 1) so the weekly decisions don't wait for the rebuild.

| | Streamlit (with custom CSS/components) | Static front end + small Python API |
|---|---|---|
| Phone quality | Capped. Every tap reruns the whole script (measured 1.5–6 s per page change, 3 taps per page change on a phone); the sidebar is the menu; tables are canvas grids that ignore our CSS (white tables in light mode, I-G-4); no real bottom tab bar, sheets or swipe; the app sits in an iframe on Streamlit Cloud | Native-feeling: bottom tab bar, player sheets, swipe between GWs, instant page changes (no server round trip for page changes), installable on the home screen |
| Speed | 1.3–1.7 s cold page on a warm app, 1.5–6 s per page change; free apps sleep after a period without visitors (wake-up screen; not timed here, the app was awake) | Public data (projections, fixtures, player stats) served as static JSON from a CDN in < 0.5 s; only team-specific calls (squad, transfers, plan) hit the API |
| Free hosting | Streamlit Community Cloud (free, sleeps) | Front end: Cloudflare Pages / GitHub Pages (free, no sleep). API: a free container host — Hugging Face Spaces (no card, sleeps after inactivity) or Google Cloud Run free tier (needs a billing account; scales to zero, ~2–5 s cold start) |
| Precomputed data | Read from `data/` in the repo | The same GitHub workflow also writes JSON for the front end (players, fixtures, per-fixture probabilities, price watch). A static page **can read these directly**. **The FPL API can't be called from a browser** (no CORS headers: checked, `bootstrap-static` returns no `Access-Control-Allow-Origin`, `OPTIONS` → 405), so team data needs the API as a proxy |
| AI Analyst key | Streamlit secrets | API environment variable (server side only) |
| Effort | Low per change; ~1,400 lines of CSS fighting Streamlit already (`inject_global_styles`, `inject_dropdown_overrides` injected twice per run) | High once (≈ 12–15 sessions to parity), then each page is ordinary HTML/CSS. Two languages (Python + TypeScript) |
| Risk | Low | Medium: run both side by side; switch only at parity |

**Why rebuild:** the priority is a site you use equally on phone and laptop. The phone problems with the
most impact are structural to Streamlit: the menu lives in a sidebar that opens over 77% of the
screen on arrival (I-SH-1), every interaction is a full server rerun, data tables are canvas widgets,
and pages have no URLs (I-SH-6). CSS can soften these, not remove them.

**If you'd rather not add a second host**, track 1 alone (6 sessions) gets the Streamlit app from
"poor on phones" to "acceptable": theme config, page URLs with `st.navigation`, a fixed bottom nav
made of `st.page_link`s, cards instead of dataframes on phones, the plan on Home. It won't reach the
quality of the official app or FPL Review on a phone.

### 5.2 Structure: 5 jobs, 5 tabs

Phone: a bottom tab bar, always visible, one word each, with a badge for urgent items. Laptop: the
same 5 as a left rail (icons + labels), content max 1200 px.

| Tab | Main question (answered in the first screen) | Absorbs today's |
|---|---|---|
| **Home** | "What do I do before the deadline?" Transfer, captain, chip, in that order, each with one line of why, plus the deadline countdown, GW points and rank | Home, AI proactive alerts, My Squad injury table, deadline strip |
| **Team** | "Is my XI, bench order and captain right?" | My Squad (pitch, bench, captain, VC, money), Use Chips' "your XI" |
| **Transfers** | "Should I use or roll, and which moves?" | Transfer Planner (plan, alternatives, 1/2 moves, hits, focus mode, before/after) |
| **Chips** | "When do I play each chip?" | Use Chips + My Squad's chip plan table + Bench Boost banner |
| **Players** | "Who's worth buying, and why?" | Scout, Fixture Planner (as a Fixtures view), player detail sheet, compare, price watch |
| Header menu (≡) | Season review, Accuracy, AI Analyst (only with a key), Settings, Help ("How it works") | Season Tracker, AI Analyst, Settings expander |

Every page URL is shareable: `/home?team=5558831`, `/players/haaland`, `/transfers?plan=roll`.

### 5.3 Page wireframes

Notation: `[ ]` card, `( )` button/chip, `>` tap target that opens a sheet or page.

**Home**

Phone (390 px):
```
┌ Dexter · GW16 · Deadline Fri 11:00 (in 1 h 40 m)   ≡ ┐   ← one line, red under 3 h
│ 840 pts · rank 2,867,401 · £4.4m bank · 1 FT          │
├───────────────────────────────────────────────────────┤
│ [ TRANSFER                                  USE NOW ]  │
│   Konsa → Gabriel           +1.5 next GW · +9.4 / 6 GW │
│   Beats rolling by 1.5 pts over 6 GWs          (Plan >)│
│ [ CAPTAIN                    Haaland   ×3 = 21.6 pts ] │
│   Triple Captain week · 78% owned (safe pick)  (Why >) │
│ [ CHIP                               Play TC this GW ] │
│   Then BB GW17 · FH GW19 · all expire after GW19      │
│ [ ⚠ Needs attention (2) ]  Van Hecke 75% · ...    >    │
├───────────────────────────────────────────────────────┤
│  Home   Team   Transfers   Chips   Players             │  ← fixed bottom bar
└───────────────────────────────────────────────────────┘
```
Laptop (1366): header line as above; left column the three decision cards stacked; right column
the pitch (read-only, captain marked) and "Needs attention"; no hero card, no repeated chips.

Moves/merges: hero card and the 3 duplicated chips removed (I-HO-2); confidence % removed (I-HO-6);
the plan is ready on arrival (I-HO-1); AI alerts move here (H7); "Brentford vs Newcastle" removed
(I-HO-5).

**Team**

Phone: the pitch fills the width; each shirt = photo/initials, name, one data line chosen by a
segmented control `( xPts | Next 3 | Minutes | Price )` (official FPL pattern); C/VC badges; bench
row in autosub order with "1st sub" labels; tap a shirt → player sheet (status, next 5 fixtures with
FDR, minutes band, why-this-number, best replacements, "Plan a transfer"). Below: XI total "60.1
expected (likely 39–81)" with one ⓘ, Captain card (C, VC, safe/differential in plain words),
Money available card (expands to the player-by-player table as cards).
Laptop: pitch left (60%), right column with captain card, bench, money, injuries.

Moves/merges: captain shown once (today 5 times, I-MS-3); Monte Carlo and "vs average manager"
move under "Advanced" with corrected wording (I-MS-4); bar chart and scatter move to "Advanced";
the chip table moves to Chips; "Formation alternatives" becomes one line "Best formation 3-4-3
(+0.4 over 4-4-2)"; Sell Price Breakdown removed (duplicate, broken, I-MS-6).

**Transfers**

Phone: the verdict card (as Home) → 2–3 plan cards side by side as a swipeable row: "Use now 357.6",
"Roll 356.1", "With −4 hit 357.4" (FPL Review drafts pattern); tap a plan → its weeks as swipeable
GW cards (moves, FT banked, hit, chip, captain, points); below: "Best single moves" list (OUT → IN,
+next GW, +6 GW, cost, sells-for), each row opens a before/after sheet; "Two moves" and "Take a hit"
as filter chips on the same list. Focus mode = the player sheet's "Replace" list.
Laptop: plan cards in a row, the selected plan's GW table (no horizontal scroll at 1366), moves list
to the right.

Moves/merges: "USE NOW" said once (today 4 times, I-TP-1); RECOMMENDED card + banner + header line
merged; confidence/risk removed; the week table becomes GW cards on phones (I-TP-3).

**Chips**

Phone: one card per chip you hold, in calendar order: "Triple Captain — play GW16 (Haaland ×3,
+7.2)", "Bench Boost — GW17 (+17.0 with the plan's squad)", "Free Hit — GW19", "Wildcard — hold".
Each card expands: the per-GW gain strip (GW16…GW21 with the planned week highlighted), the Free Hit
XI for the chosen GW, bench upgrades before BB. Expiry line "First-half chips expire at the GW19
deadline (Fri 1 Jan 18:30)".
Laptop: a chip × GW grid (the My Squad table, kept), cards below.

Fixes: one source for chip gains (I-CH-1: BB +17.0 on Use Chips vs +10.x on My Squad).

**Players**

Phone: search bar; filter chips (position, price band, "nailed", "not in my team") scroll sideways;
themed rows (Netflix): "Best value per position" (fixes the "all cheap defenders" list, PLAN 4.15),
"Captain options", "Form", "Back from injury" (H6), "Price risers" (H5, after GW25); a "Table" view
toggle for power users (cards on phones: name, team, price, next-GW xPts, 5-GW pts, minutes badge).
Tap → player page: header (photo, team, price, ownership, status), next 8 GWs projections strip
(H3), season stats (H4: minutes, starts, goals, assists, xG, xA, DC, bonus, per 90), why-this-number
(H2), set pieces (H11), ownership trend (H10), compare with… (2–3 players).
Fixtures view: the FDR grid in FPL colours with the number in each cell; rate for attackers / for
defenders; phone: 5 GWs, team short names, sticky team column; team row tap → team page (CS%, xG
per fixture from H2).
Laptop: filters in a left column, results table with sticky header, player page as a side panel.

**Season (menu)**: points and rank per GW chart first (H8), transfers scored, captain record
(H15), value and bank, then "Accuracy" (tracking chart, model metrics H12). "Period comparison"
replaced (I-ST-1).

**AI Analyst (menu, only with a key)**: chat with quick questions; without a key the menu item is
hidden and the alerts live on Home.

### 5.4 Design rules

- **Type** (rem at 16 px): body 1.0 (16 px), secondary 0.875 (14 px) minimum for anything a user
  reads, labels 0.8125 (13 px) uppercase only for card labels, card value 1.375 (22 px) bold, page
  title 1.5 (24 px), Home verdict 1.75 (28 px). One family: Inter or system-ui (drop Syne, Space
  Mono, Manrope, IBM Plex Mono). Tabular numbers (`font-variant-numeric: tabular-nums`). No
  letter-spaced monospace headings.
- **Colour** (dark default, light supported; both set in `.streamlit/config.toml` or CSS variables,
  never mixed): background #0B1220, surface #121A2B, line #22304A, text #E8EEF8, muted #9AA8BF
  (≥ 4.5:1 on surface), one accent teal #2DD4A7 for primary actions only. Good #22C55E, warning
  #F59E0B, bad #EF4444, always with a sign or word (+1.5, "Out", "75%"), never colour alone.
- **Fixture difficulty**: FPL's 1–5 scale, number in every cell: 1 #375523/white, 2
  #01FC7A/#08170F, 3 #E7E7E7/#1D1D1D, 4 #FF1751/white, 5 #80072D/white; blank = striped grey
  "BLANK"; double = two stacked opponents.
- **Spacing**: 4-pt grid (4, 8, 12, 16, 24, 32); card padding 16; 12 between cards; page side
  padding 16 (phone) / 24 (laptop).
- **Cards**: radius 12, 1 px line, no gradients, no hover lift on touch devices; one label, one
  value, one line of why, one action.
- **Tap targets**: ≥ 44×44 px (whole card rows tappable), 8 px apart.
- **Tables**: laptop only; sticky header and first column; ≤ 7 columns; right-aligned numbers; on
  phones become lists of cards. Never a fixed height with empty rows.
- **Charts**: one message each, title says the takeaway ("Your value rose £3.2m since GW1"), direct
  labels instead of legends on phones, no axis label rotation (use GW numbers), height ≤ 60% of the
  screen, no zoom/pan on touch.
- **Numbers**: one decimal for points, "£8.3m" money, "+1.5 pts" gains, ranges as "39–81"; every
  model number has one ⓘ that says what it is in one sentence.
- **Words**: plain verbs ("Use your free transfer now", "Roll it"), jargon explained once in Help
  and in ⓘ: xPts → "expected points", FDR, DGW/BGW → "double/blank gameweek", EO, hit, roll.
- **States**: skeleton cards while loading; "Projections updating after the deadline" banner with
  the time of the next update; feature-off states hide the feature and say where it would appear.

### 5.5 Where each hidden feature goes

| Hidden feature (section 2.3) | New home |
|---|---|
| H1 6-GW plan on arrival | Home transfer card (computed on load, cached per team; precomputed hourly for saved teams) |
| H2 per-fixture probabilities and points breakdown | Player page "Why this number"; Fixtures team page CS% and team xG; captain card "Haaland: 64% to score" |
| H3 8-week projections and start chances | Player page strip; Team pitch data line "Next 3"; Transfers before/after per GW |
| H4 season stats | Player page; Players table columns |
| H5 price-change fields | Players row "Price risers/fallers" and player badge (after the GW25 backtest); until then nothing user-facing |
| H6 news return dates | Player badge "Back GW17"; Home "Needs attention" |
| H7 proactive alerts | Home "Needs attention" |
| H8, H9 points, rank, team name | Header line and Season first chart |
| H10 ownership momentum | Player page; Players row "Most transferred in" |
| H11 set pieces | Player badge "On pens"; player page |
| H12 model accuracy and mix | Season → Accuracy; player "Why this number" footnote |
| H13 fixture trend | Fixtures sort "Getting easier" |
| H14 analysis tables | Fixtures "Teams" view (table with xG/xGA, form); Players rows (DC leaders, over/under-performers) — precomputed weekly |
| H15 transfer and captain record | Season |
| H16 alternative plans | Transfers plan cards |
| H17 bench upgrades, Free Hit XI | Chips cards |
| H18 How it works, multi-GW XI | Help sheet; Team "Next 6 GWs" toggle |

## 6. Implementation plan

Each step fits one Claude Code session, ends with the app working, and is checked the same way:
re-run `tools/ui_audit/capture.py` (pages at least; `--configs phone390,laptop1366`), compare the
screenshots named in the step, and walk the **phone pass/fail list**:

1. No sideways scroll at 360 px (`main_overflow` = 0, `wide_elements` empty).
2. Tap targets ≥ 44×44 px (`small_taps_n` = 0 for content; Streamlit chrome excepted until track 2).
3. Body text ≥ 16 px (`text_under16_share` < 0.2; nothing under 13 px).
4. Home: transfer, captain and chip visible without scrolling at 390×844 (`first_screen.*.in_first_screen`).
5. Tables usable: no table on phone pages, or a frozen first column and no cut columns.
6. Navigation one thumb tap away (`nav.taps` = 1 on phones).
Plus: no console errors, no failed requests, no `stException`, the full test suite passes, and the
same transfer/captain/chip text on Home, Transfers, Team and Chips.

### Track 1 — fix the live Streamlit app (do first; each step is worth it even if track 2 follows)

**Order agreed 19 Dec 2026** (replaces the numeric order in the table below, and the earlier order
1.2b → 1.1 → 1.3 → 1.4 → 1.5 → 1.6; the table stays as the detail of each change):

1. **Wrong data** (1.2a: I-DL-1, I-DL-2, I-CH-1/2, I-ST-1, I-FP-1/2, the I-DL-3 label): done, live.
2. **Honest numbers and the new look**: every confidence % and risk label removed, the Monte Carlo
   and "vs Average Manager" sections, Sell Price Breakdown and the mixed-unit compare chart; one
   availability figure per player; the theme, one header line (team name, GW, deadline countdown,
   bank, FT, data status) and the entry screen (table rows 1.1 and the rest of 1.2).
3. **Navigation and type**: the structure Advait picks (5 tabs or 4 pages) with a link per page; a
   bottom bar on phones; Settings as a page and the AI Analyst hidden without a key; one font, the
   type scale and 44 px tap targets (rows 1.4 and 1.5).
4. **Home**: the plan on arrival; the three calls, each with one line of why; "needs attention" from
   start chances, return dates and the AI alerts (row 1.3).
5. **Team**: a pitch with one data line per player and the bench in autosub order; the captain shown
   once and the money card; tap a player for details; player ranges only after a calibration check
   against the tracked GWs.
6. **Transfers**: the call shown once; plan cards (use, roll, with a hit, Wildcard later); one horizon
   throughout (the plan's 6 GWs); GW cards on phones.
7. **Chips**: one card per chip with its per-GW strip, the Free Hit XI and bench upgrades.
8. **Players** (may take two sessions): first search, filter chips, value per position, compare from
   a player and fixtures in FPL's colours; then a player page with season stats, the 8-week grid and
   "why this number" (the data job saves v2's per-fixture parts).
9. **Season**: points and rank first, then the transfers and captain record, then accuracy.

After track 1, consider moving to Railway with a rebuilt front end (track 2 below). Hosting stays on
Streamlit Community Cloud until then.

| Step | What changes | How to check |
|---|---|---|
| 1.1 Theme and chrome | Add `.streamlit/config.toml` (dark base, teal primary, background/text colours, `font = "sans serif"`); `initial_sidebar_state="collapsed"`; remove the page hero cards and the repeated top-bar chips; one header line: team name (fetch `entry/{id}/`), GW, deadline countdown in local time (amber < 24 h, red < 3 h), bank, FT. Fixes I-SH-1/3/4(colour)/5/10/13, I-HO-2/5 | Light and dark mode screenshots: no white bar, no red accents, dataframes dark; Home first screen at 390 shows all 3 decision cards |
| 1.2 Wrong data first | Raw HTML in the near-tie "CLOSE CALL" banner (I-DL-2); no advice on default bank/chips when FPL's history call fails during the update (I-DL-1); freshness measured against the last deadline (I-DL-3); delete Period Comparison and "worked/hurt" (I-ST-1); fix Fixture presets and swing (I-FP-1/2); one chip-gain source with its basis (I-CH-1) and bench upgrades on the plan's squad (I-CH-2); delete Sell Price Breakdown (I-MS-6); bench card "Full 100%" (PLAN 4.14); remove Monte Carlo and "vs Average Manager" (I-MS-4); remove every confidence % and the BB risk label (I-HO-6, I-MS-5); compare page: no mixed-unit chart, verdict on 5-GW points (I-SC-5) | Unit tests for chip-gain basis and presets; consistency check: BB GW17 equal on Team and Chips |
| 1.3 The plan on Home | Build the 6-GW plan on Home on arrival with a skeleton card (4–5 s first time, then cached per team and data); Home, Team and the AI context show only the plan's move (I-HO-1); captain line without clamp (I-HO-3); "Needs attention" with start chance < 60%, news return dates and the AI alerts (I-HO-7, H6, H7) | Fresh session on Home at 390: no "QUICK CHECK"; Home move = Transfer Planner move for 5558831 and two other teams |
| 1.4 Page URLs and phone navigation | `st.navigation` with `url_path` per page; a fixed bottom bar of 5 `st.page_link`s on phones (CSS `position: fixed` on a keyed container), the sidebar kept for laptop; Settings as a page in the menu; FT editable from the header; AI Analyst hidden without a key (I-SH-2/6/7/15/16) | Reload on /transfers stays on Transfers; copied URL opens the same page and team; Back goes to the previous page; `nav.taps` = 1 |
| 1.5 Type, spacing and tap targets | One font (Inter or system-ui), the type scale and spacing in 5.4, ≥ 44 px targets, delete the duplicate CSS blocks (static block, light/dark split, `inject_dropdown_overrides` twice) — PLAN 4.1/4.2 (I-SH-8/9) | Pass/fail items 2 and 3; CSS lines down from ~1,400 |
| 1.6 Phone cards instead of tables | Replace dataframes with HTML card lists below 640 px on Transfers (week plan as GW cards, I-TP-3), Chips (I-CH-3/4), Players (I-SC-1/3/4), Fixtures (team rows with FDR pills, I-FP-3/4/5); pitch with one data line per shirt and tap-to-open player sheet via `st.dialog` (I-MS-1/2/7/8) | Pass/fail items 1 and 5 on every page |

After track 1, consider Railway and a rebuilt front end (track 2) with the pass/fail results and how
the phone feels.

### Track 2 — static front end + small Python API (the recommendation)

| Step | What changes | How to check |
|---|---|---|
| 2.1 Data export | Precompute also writes `site/data/*.json`: players (projections 8 GWs, start chances, season stats H4, set pieces H11, ownership trend H10, news returns H6), fixtures with FDR and per-fixture CS%/team xG (H2), price watch (H5, flag off until GW25), model accuracy (H12); published to GitHub Pages by the workflow | JSON schema test; files < 1 MB gzipped; same numbers as `data/*.csv` |
| 2.2 API | FastAPI app reusing the back-end modules: `GET /team/{id}` (squad, bank, FTs, selling prices, pending transfers, chips; FPL proxy with 5-min cache), `GET /team/{id}/plan` (planner, cached per team+data), `GET /team/{id}/moves`, `GET /team/{id}/chips`, `POST /analyst` (only with a key). Deployed to a free container host | Contract tests; plan for 5558831 equals the Streamlit plan; cold start time recorded |
| 2.3 App shell | Vite + TypeScript (SvelteKit or React), routes per page, bottom tab bar (phone) / left rail (laptop), design tokens from 5.4, installable PWA, skeleton states, team ID onboarding with URL paste | Lighthouse mobile ≥ 90 performance and accessibility; axe 0 critical |
| 2.4 Home | Header line, three decision cards, needs attention, pitch on laptop | Pass/fail list; same call as the API |
| 2.5 Team | Pitch with data switch, bench order, captain card, money card, player sheet | Pass/fail list; XI total = API |
| 2.6 Transfers | Verdict, plan cards, GW cards/table, moves list with before/after sheet, hits | Pass/fail list; plan totals = API |
| 2.7 Chips | Chip cards with per-GW strip, Free Hit XI, bench upgrades | Pass/fail list |
| 2.8 Players | Search, chips, themed rows, table view, player page (season stats, 8-GW strip, why-this-number, compare) | Pass/fail list; season stats match FPL |
| 2.9 Fixtures | FDR grid (FPL colours), attackers/defenders toggle, team page with CS% and xG | Pass/fail list |
| 2.10 Season and AI | Points/rank chart, transfers scored, captain record, accuracy; AI chat via the API | Pass/fail list |
| 2.11 Switch | Run both for 2 GWs, compare calls every day, then point the domain at the new app and keep Streamlit as a fallback | Capture both and diff the calls |

## 7. Coverage and gaps

**Screenshots: complete.** Every page (Home, My Squad, Fixture Planner, Transfer Planner, Use Chips,
Scout, Season Tracker, AI Analyst, plus Home after the plan) has a first-screen and full-page
screenshot at all six sizes (phone390, phone360, laptop1366, laptop1920, phone390-dark,
laptop1366-dark), plus the phone arrival view, every tab at phone390 and laptop1366, state shots
(entry, invalid IDs, two other teams, focus mode, compare, Settings) — 239 files.

**Controls: tested** at phone390 and laptop1366: every tab, expander, selectbox option (first 8),
slider end, radio option, multiselect, Scout search (valid / no match / empty), Settings inputs
(FT 0/5/9/−1/empty, bank override, Team ID letters/empty, theme toggle, Refresh), and the flows the
generic pass can't reach (inspector → Plan transfer → focus → Select → Clear; 2 Transfers →
Other 2-move options; plan Use/Roll; compare two players; shortlist; Season expanders). No
exceptions or console errors from the app; failures were image 403s (I-SH-11).

**Edge tests: done** — no team_id, `team_id` 0 / 99999999999 / abc, two other real teams (54837
rank 1, 863740 rank 50 of the overall league), reload, Back, reopening a copied URL.

**Accessibility:** axe-core on every page at phone390, laptop1366 and both dark sizes; contrast
computed by hand for the colours axe couldn't assess (gradients, canvas charts).

**Not tested**
- A cold start of the sleeping app (it stayed awake); the script handles it and records the time.
- The AI Analyst with a key (no key set: tested the off state only).
- Odds-API-on state (football-data.co.uk is the current odds source).
- Backup-model data, missing data files, stale (> 30 h) data — not live states today (covered by the
  repo's smoke tests, not by this browser audit).
- Blank and double gameweeks (none before GW30).
- A pending transfer already made for next GW (would need changing the real team).
- Keyboard-only navigation was not walked through manually (axe checks only).
- After-deadline states: **tested** at 11:10 UTC (FPL updating: `results_deadline1110.json`) and 16:30 UTC
  (GW16 live, projections not yet refreshed: `results_deadline-live.json`), pages only at phone390 and
  laptop1366, screenshots `*_deadline1110_*` and `*_deadline-live_*`. The 12:10 UTC capture didn't run
  (the background job exited with code 4 before starting it; no log). Controls were not re-tested in these states.
- The "projections refreshed after the deadline" state (new GW17 data) was not reached during the audit.

**Files**
- `docs/UI_AUDIT.md` (this report), `docs/ui_audit/screenshots/` (239 PNG, ~66 MB),
  `docs/ui_audit/results_A.json` (phone390 + laptop1366 with controls), `results_B.json` (other
  sizes + edge), `results_C.json` (edge re-run), `results_flows.json`, `run_*.log`.
- `tools/ui_audit/capture.py` (re-run: `--configs`, `--only pages|edge|flows|all`, `--no-controls`,
  `--no-axe`, `--tag`); its venv and browsers in `tools/ui_audit/.venv/` (gitignored).
