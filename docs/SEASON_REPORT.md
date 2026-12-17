# 2026/27 season report: GW1–15 and the road ahead

Written 2026-12-17, before the GW16 deadline (19 Dec 11:00 UTC). This is Step 2 in `docs/PLAN.md`.

**Sources.**

- **Numbers:** the public FPL API, pulled 2026-12-17 after GW15: `bootstrap-static/`, `fixtures/` and `element-summary/{id}/` for all 683 players. Cached in `analysis/cache/` and turned into tables by `analysis/season_stats.py`. The per-player table is `analysis/players_gw15.csv` (54 columns).
- **Last season:** the May 2026 snapshot of `data/fpl_predictions.csv` (commit `6d43d98`, 2026-05-31, GW38 of 2025/26).
- **Rules and news:** web research with links. "Unconfirmed" means the source was a search snippet or sources conflicted.

## Top findings in plain language

1. **The rules barely changed, and the chip deadline is the thing to plan around.**
   - Chips: two sets of all four chips, one per half.
   - Free transfers: up to 5 can be banked; there is no AFCON top-up this season.
   - Defensive contributions: unchanged, 2 pts for 10+ CBIT (DEF) or 12+ CBIRT (MID/FWD).
   - BPS: changed (see below).
   - Chip deadline: first-half chips expire at the **GW19 deadline, Fri 1 Jan 18:30 UTC** according to the FPL API. The PL article's "Sat 2 Jan 13:30" is wrong for this season's fixture list.
2. **Brighton are the season's FPL engine.**
   - They have the best goal difference (+17) and the most clean sheets (9).
   - Gross is the top midfielder (92 pts at £6.3m), and De Cuyper (91) and Vuskovic (89) are the top two defenders.
   - Their run from GW16 to GW20 is kind (average FDR 2.4).
3. **The promoted sides split.**
   - Hull are 6th and the in-form team over the last five gameweeks (13 pts, 10 scored and 3 conceded).
   - Their goalkeeper Tzolakis (£4.7m, 84 pts) is the top-scoring keeper.
   - Coventry (15th) and Ipswich (18th, 0 clean sheets) are leaking goals.
4. **Defensive contributions matter more than ever for cheap defenders.**
   - Hill, Silva (BOU) and Muharemović (LEE) each hit the threshold in 10–11 of their 15 matches. That is roughly 20 points from DC alone.
5. **Haaland (101 pts, 78% owned) is the only premium who has clearly paid off.**
   - Isak (−240k net transfers this week) and Bruno Fernandes (−83k) are being sold.
   - Ødegaard (+231k), Hill (+196k) and Calvert-Lewin (+169k) are being bought.
6. **There are no blanks or doubles before mid-March.**
   - Every gameweek from GW16 to GW25 has 10 fixtures.
   - So the festive period is about rotation and fixture swings, not chip windows.
   - Swings to watch: Arsenal and Brighton have the best GW16–20 fixtures, then theirs turn harder in GW21–25. Villa, Spurs and Hull get easier from GW21.

---

## 1. 2026/27 rules

| Area | 2026/27 | Source |
|---|---|---|
| Chips | 2 × (Wildcard, Free Hit, Bench Boost, Triple Captain): one set for GW1–19, one for GW20–38. Unused first-half chips are lost. Wildcard and Free Hit can't be played in GW1; the windows start at GW2 in `bootstrap-static` "chips". | [PL, 2026-07-31](https://www.premierleague.com/en/news/4679873/all-you-need-to-know-about-changes-to-fpl-for-202627); FPL API |
| First-half chip deadline | **GW19 deadline: 2027-01-01 18:30 UTC** (FPL API `events`). The PL article's "13:30 GMT Sat 2 Jan" conflicts with Leeds v Everton on Fri 1 Jan 20:00; the API is authoritative. | FPL API; [PL fixtures, ~Sep 2026](https://www.premierleague.com/en/news/4713230/seven-boxing-day-matches-confirmed-as-festive-fixtures-are-released/) |
| Free transfers | Bank up to 5. No AFCON top-up this season (AFCON moved to summer 2027). That FTs are kept on Wildcard/Free Hit weeks is assumed from 2025/26; no 2026/27 source restates it. | [PL, 2026-07-31](https://www.premierleague.com/en/news/4679873/all-you-need-to-know-about-changes-to-fpl-for-202627); [FFS, 2026-07-20](https://www.fantasyfootballscout.co.uk/2026/07/20/fpl-2026-27-5-rule-changes-new-features-announced) |
| Defensive contributions | Unchanged: DEF 10+ CBIT, MID/FWD 12+ CBIRT, 2 pts, capped at 2 per match. Goalkeepers are not eligible. | [PL, 2026-07-20](https://www.premierleague.com/en/news/4361991/whats-happening-with-defensive-contribution-points-in-202627-fantasy) |
| BPS | No −1 for being tackled. CBI earns 1 BPS per 3, down from per 2, to reduce overlap with DC. GK: the "save from outside the box" award is removed, other saves earn 2, and a new +1 is given for a big-chance save. | [FFS, 2026-07-20](https://www.fantasyfootballscout.co.uk/2026/07/20/fpl-2026-27-5-rule-changes-new-features-announced) |
| Scoring lock | Scores lock 09:00 UK the day after a GW ends, so bonus and DC can still change until then. Live projected bonus appears after 20 minutes. | [PL, 2026-07-31](https://www.premierleague.com/en/news/4679873/all-you-need-to-know-about-changes-to-fpl-for-202627) |
| Prices | Haaland launched at a record £15.5m (now £15.8m). Budget £100.0m. There is a new official daily Price Change Predictor, and the API now exposes `price_change_projections`, `price_change_hourly_rate`, `price_change_percent`, `price_change_locked_until` and `price_change_calibrating`. | [PL, 2026-07-22](https://www.premierleague.com/en/news/4680490/haaland-handed-a-record-price-for-202627-fantasy); FPL API |

**Position changes.** These were confirmed by comparing the API with the May 2026 file, where the name matched:

| Player | Club | Old position | New position | Price |
|---|---|---|---|---|
| Lewis-Potter | Brentford | DEF | MID | £5.6m |
| Lewis-Skelly | Arsenal | DEF | MID | £5.2m |
| Dorgu | Man Utd | DEF | MID | £5.7m |
| Bogarde | Aston Villa | DEF | MID | £4.8m |
| Marmoush | Spurs | MID | FWD | £7.0m |
| Georginio Rutter | Brighton | MID | FWD | £5.2m |
| Kroupi Jr | Bournemouth | FWD | MID | £7.3m |
| Graham | Everton | FWD | MID | £4.4m |
| Sessegnon | Fulham | MID | DEF | £4.3m |
| Wieffer | Brighton | MID | DEF | £4.8m |
| Cardines | Crystal Palace | MID | DEF | £4.5m |

Rutter's direction (MID → FWD) is confirmed by the API, which settles a conflict in the press. FFS's list of 11 has Moreira (NFO, MID → DEF) where the API diff has Graham. Moreira wasn't matched by name, so he may have moved too.

**Fields new in the API since last season (to verify).** I can't compare against a 2025/26 copy of the raw API, because the May 2026 file in `data/` is the app's output, not the raw feed. These `bootstrap-static` element fields aren't in my knowledge of the 2025/26 schema:
- the five `price_change_*` fields,
- `scout_risks`,
- `has_temporary_code`.

The per-match fields (`defensive_contribution`, `clearances_blocks_interceptions`, `recoveries`, `tackles`, `starts`, `expected_*`) already existed in 2025/26.

## 2. GW1–15: teams

**Table after GW15** (computed from finished fixtures). Team xG is summed over players; xGA is per match from the player with the most minutes.

| Pos | Team | P | W-D-L | GF | GA | GD | Pts | CS | xG | xGA |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Arsenal | 15 | 10-4-1 | 25 | 12 | +13 | 34 | 7 | 27.2 | 15.0 |
| 2 | Man City | 15 | 8-4-3 | 30 | 20 | +10 | 28 | 4 | 29.9 | 24.0 |
| 3 | Brighton | 15 | 8-3-4 | 28 | 11 | +17 | 27 | 9 | 28.5 | 20.3 |
| 4 | Liverpool | 15 | 7-5-3 | 21 | 15 | +6 | 26 | 6 | 27.7 | 19.2 |
| 5 | Brentford | 15 | 6-7-2 | 28 | 13 | +15 | 25 | 6 | 25.3 | 24.7 |
| 6 | Hull City (P) | 15 | 6-6-3 | 21 | 14 | +7 | 24 | 6 | 16.8 | 22.1 |
| 7 | Leeds | 15 | 6-6-3 | 19 | 12 | +7 | 24 | 6 | 21.8 | 17.6 |
| 8 | Chelsea | 15 | 7-2-6 | 30 | 27 | +3 | 23 | 3 | 22.2 | 24.1 |
| 9 | Aston Villa | 15 | 5-7-3 | 27 | 23 | +4 | 22 | 4 | 24.0 | 22.6 |
| 10 | Newcastle | 15 | 6-4-5 | 21 | 20 | +1 | 22 | 4 | 18.6 | 23.2 |
| 11 | Bournemouth | 15 | 6-4-5 | 21 | 21 | 0 | 22 | 5 | 27.5 | 20.6 |
| 12 | Spurs | 15 | 5-5-5 | 16 | 15 | +1 | 20 | 6 | 20.1 | 16.2 |
| 13 | Everton | 15 | 4-6-5 | 17 | 21 | −4 | 18 | 4 | 20.1 | 23.7 |
| 14 | Nott'm Forest | 15 | 3-6-6 | 15 | 20 | −5 | 15 | 2 | 24.2 | 21.6 |
| 15 | Coventry City (P) | 15 | 5-0-10 | 16 | 33 | −17 | 15 | 2 | 16.4 | 26.3 |
| 16 | Fulham | 15 | 2-7-6 | 15 | 20 | −5 | 13 | 3 | 21.4 | 22.5 |
| 17 | Sunderland | 15 | 3-4-8 | 12 | 23 | −11 | 13 | 5 | 20.7 | 24.9 |
| 18 | Ipswich Town (P) | 15 | 3-3-9 | 18 | 31 | −13 | 12 | 0 | 17.1 | 28.7 |
| 19 | Man Utd | 15 | 2-5-8 | 19 | 32 | −13 | 11 | 0 | 27.5 | 29.7 |
| 20 | Crystal Palace | 15 | 3-2-10 | 20 | 36 | −16 | 11 | 1 | 20.4 | 31.8 |

What the xG says:
- **Hull are over-performing:** 21 scored from 16.8 xG, and 14 conceded from 22.1 xGA, so expect some regression.
- **Bournemouth, Man Utd and Forest are under-performing in attack:** 21 from 27.5, 19 from 27.5 and 15 from 24.2. Their attackers are cheap buy-low candidates if minutes hold.
- **Arsenal's defence is genuinely elite:** 15.0 xGA is the lowest.

**Form, GW11–15.**
- In form: Hull 13 pts (10 GF, 3 GA), Brentford 11 (12–2), Leeds 10, Newcastle 10.
- Out of form: Ipswich 1 pt, Everton 2, Man Utd 3, Fulham 3.

**Promoted clubs.**
- Coventry City (champions, Lampard), Ipswich Town (O'Neil) and Hull City (play-off winners after Southampton's expulsion) [NBC, ~May 2026](https://www.nbcsportsbayarea.com/soccer/premier-league-teams-2026-27/1957114/); [Sky, 2026-08-20](https://www.skysports.com/football/news/13574814/premier-league-managers-2026-27-record-new-bosses-manager-changes-and-tenure).
- Hull's new arrivals are carrying FPL teams: Tzolakis (84 pts), Ajayi (DEF £4.2m, 72), McBurnie (FWD £5.6m, 73, on penalties), Belloumi (MID £5.1m, 68, on corners and free kicks).

**Manager changes.**
- A record nine new managers started the season, including Alonso (Chelsea), Iraola (Liverpool), Maresca (Man City) and Glasner (Forest) [Sky, 2026-08-20](https://www.skysports.com/football/news/13574814/premier-league-managers-2026-27-record-new-bosses-manager-changes-and-tenure).
- In-season changes:
  - Man Utd sacked Carrick on 12 Nov; Pochettino started 18 Nov [Al Jazeera, 2026-11-12](https://www.aljazeera.com/news/2026/11/12/manchester-united-sack-michael-carrick-as-manager); [beIN, 2026-11-13](https://www.beinsports.com/en-us/soccer/premier-league/articles/man-utd-confirm-pochettino-as-new-head-coach-2026-11-13).
  - Crystal Palace sacked Sage around 12 Nov and appointed Thomas Frank on 16 Nov [SI, ~2026-11-12](https://www.si.com/soccer/pierre-sage-fired-crystal-palace-just-two-hours-after-michael-carrick-axe); [SoccerNews, ~2026-11-16](https://www.soccernews.com/frank-vows-to-turn-crystal-palaces-fortunes-around-after-replacing-sage/408289/).
- Spurs' manager is unconfirmed: De Zerbi per Rotowire, not confirmed by Sky.

**Summer transfers that matter.**
- **Matched by name** (60 players changed clubs):
  - Vuskovic Spurs → Brighton (89 pts).
  - N. Jackson Chelsea → Villa (81).
  - Trafford Man City → Leeds (77).
  - Rogers Villa → Chelsea (74).
  - Van Hecke Brighton → Spurs (72).
  - Konsa Villa → Arsenal (62).
  - Robertson Liverpool → Spurs (57).
  - Enzo Fernández Chelsea → Man City; Anderson Forest → Man City.
  - Marmoush Man City → Spurs (now FWD).
- **Big departures:** Salah (left Liverpool on a free), Son, Luis Díaz, Bowen, Gordon (→ Barcelona), Trossard, Højlund, Cucurella (→ Real Madrid), Casemiro [Rotowire, 2026-07-28](https://www.rotowire.com/soccer/article/fantasy-premier-league-fpl-2026-27-biggest-premier-league-summer-transfers-and-fantasy-impact-guide-124881); [Al Jazeera, 2026-09-02](https://aljazeera.com/sports/2026/9/2/summer-transfers-2026-all-to-know-as-premier-league-signings-break-records).
- **In-season:** the API marks Watkins "Has joined Al Hilal permanently".
- **Counting caveat:** FPL resets player IDs each season, so I matched seasons by full name. 475 of this season's players matched. "208 new" and "366 departed" are therefore upper bounds, inflated by name-format changes.

## 3. GW1–15: players

**Top by points, 450+ minutes.**

| Pos | Player | Club | £m | Pts | Pts/£m | Pts/90 | xGI/90 | DC matches | Own % |
|---|---|---|---|---|---|---|---|---|---|
| GK | Tzolakis | Hull | 4.7 | 84 | 17.9 | 5.6 | – | – | 14.4 |
| GK | Verbruggen | Brighton | 4.9 | 82 | 16.7 | 5.5 | – | – | 27.7 |
| GK | Trafford | Leeds | 5.2 | 77 | 14.8 | 5.1 | – | – | 10.6 |
| DEF | De Cuyper | Brighton | 5.7 | 91 | 16.0 | 6.7 | 0.47 | 0 | 53.5 |
| DEF | Vuskovic | Brighton | 5.5 | 89 | 16.2 | 6.2 | 0.14 | 5 | 13.9 |
| DEF | Gabriel | Arsenal | 8.3 | 82 | 9.9 | 5.5 | 0.16 | 5 | 29.8 |
| DEF | Muharemović | Leeds | 5.4 | 79 | 14.6 | 5.3 | 0.10 | 10 | 13.4 |
| DEF | Hill | Bournemouth | 5.9 | 77 | 13.1 | 5.1 | 0.14 | 10 | 11.4 |
| DEF | Ajayi | Hull | 4.2 | 72 | 17.1 | 5.0 | 0.08 | 6 | 11.9 |
| MID | Gross | Brighton | 6.3 | 92 | 14.6 | 6.2 | 0.55 | 1 | 48.7 |
| MID | Wirtz | Liverpool | 8.1 | 82 | 10.1 | 6.0 | 0.51 | 0 | 36.5 |
| MID | Tavernier | Bournemouth | 6.9 | 81 | 11.7 | 6.1 | 0.58 | 1 | 37.0 |
| MID | Barnes | Newcastle | 6.5 | 80 | 12.3 | 5.5 | 0.44 | 0 | 24.0 |
| MID | Gomez | Brighton | 5.0 | 73 | 14.6 | 5.2 | 0.36 | 3 | 4.4 |
| MID | Rudoni | Coventry | 5.1 | 71 | 13.9 | 5.6 | 0.45 | 2 | 4.6 |
| FWD | Haaland | Man City | 15.8 | 101 | 6.4 | 6.8 | 0.84 | 0 | 78.1 |
| FWD | N. Jackson | Villa | 7.1 | 81 | 11.4 | 6.6 | 0.63 | 0 | 31.6 |
| FWD | Evanilson | Bournemouth | 6.7 | 80 | 11.9 | 5.8 | 0.54 | 0 | 31.5 |
| FWD | Barry | Everton | 5.7 | 74 | 13.0 | 5.4 | 0.71 | 0 | 11.3 |
| FWD | McBurnie | Hull | 5.6 | 73 | 13.0 | 5.5 | 0.42 | 0 | 3.4 |

**Defensive-contribution specialists.** These are matches at or over the threshold, out of 15:
- Silva (BOU) 11.
- 10 each: Muharemović, Hill, Branthwaite (EVE), Murillo (NFO, suspended until 27 Dec) and Richards (CRY, 0.5% owned).
- 8 each: Hall (NEW), Jacquet (LIV), Mendy (HUL), Mukiele (SUN), Thomas (COV, £3.9m), and Mainoo (MUN) as the only midfielder.

**Over-performers** (goals plus assists minus xGI): Alysson (AVL, +6.1 from 591 min), McBurnie (+5.4), João Pedro (+4.6, now injured), Gvardiol (+4.6, assist-driven), Neto (+4.4) and Palmer (+3.7). Expect cooling.

**Under-performers** (the chances are there): Gonzalo (FUL, 1 G+A from 5.6 xGI), Rayan (BOU, −3.8), Iwobi (FUL), Silva (BOU) and Le Fée (SUN, now injured). Barry (EVE) has the best xGI per 90 of any forward under £8m (0.71).

**Minutes and rotation risk among players owned by 5%+.** The table shows starts and minutes over GW11–15:

| Player | Club | Own % | Starts | Minutes | Note |
|---|---|---|---|---|---|
| Calafiori | Arsenal | 40.3 | 4 | 265 | Early subs |
| Cherki | Man City | 19.1 | 0 | 41 | Lost his place |
| Konsa | Arsenal | 18.5 | 3 | 270 | |
| Gvardiol | Man City | 17.5 | 3 | 306 | |
| Dubravka | Spurs | 13.0 | 0 | 0 | Backup GK: Kinsky starts |
| Mbeumo | Man Utd | 12.2 | 3 | 276 | |
| Rice | Arsenal | 11.8 | 3 | 299 | |
| Tarkowski | Everton | 11.1 | 2 | 129 | Ban served |
| Schade | Brentford | 7.3 | 1 | 203 | |
| Wissa | Newcastle | 6.0 | 0 | 56 | |
| Semenyo | Man City | 5.3 | 2 | 138 | |

**Injuries and suspensions.** This is the FPL API status at pull time (17 Dec), which comes before the GW16 press conferences on 18–19 Dec.
- Van Hecke (SPU, illness, 75%) – 22.7% owned
- João Pedro (CHE, thigh, unknown return) – 22.4%
- Van Dijk (LIV, knee, 50%) – 13.6%
- Cunha (MUN, 75%)
- Ajer (BRE, illness, 75%)
- Saka (ARS, thigh, expected back 27 Dec)
- McBurnie (HUL, thigh, 75%)
- Reece James (CHE, knee, unknown return)
- Murillo (NFO, suspended until 27 Dec)
- Le Fée and Xhaka (SUN, out)
- King (FUL, back 16 Jan)
- Okafor (LEE, back 1 Jan)
- Dunk (BHA, hip)

Press reports from 10–11 Dec add Ekitike, Gravenberch, Bradley and Leoni (all LIV) and Xavi Simons (TOT, ACL) as long-term absentees [FFS, 2026-12-11](https://www.fantasyfootballscout.co.uk/2026/12/11/fpl-gameweek-15-team-news-fridays-live-injury-updates-2).

**Price risers and fallers since GW1.**
- Risers: De Cuyper +£1.2m, Tavernier +£0.9m, Gross +£0.8m, Evanilson +£0.7m, Wirtz and N. Jackson +£0.6m.
- Fallers: Gyökeres −£0.6m (16 pts), Tzolis, Maguire and Mosquera −£0.5m, Mbeumo and Semenyo −£0.4m.

**Ownership and transfers.**
- Most owned: Haaland 78.1%, De Cuyper 53.5%, Gross 48.7%, Raya 42.5%, Rogers 41.2%, Calafiori 40.3%.
- Net transfers this GW:
  - In: Ødegaard +231k, Hill +196k, Calvert-Lewin +169k, Muharemović +167k, Evanilson +107k.
  - Out: Isak −240k, Konsa −225k, Van Hecke −195k (illness), Van Dijk −123k, Cherki −111k.

**Penalty takers** (FPL API order, first choice).

| Club | Taker | Club | Taker | Club | Taker | Club | Taker |
|---|---|---|---|---|---|---|---|
| ARS | Saka (out) → Gyökeres | AVL | McGinn | BOU | Kroupi Jr | BRE | Thiago |
| BHA | Gross | CHE | Palmer | COV | Rudoni | CRY | Mateta |
| EVE | Barry | FUL | Muniz | HUL | McBurnie | IPS | Clarke |
| LEE | Calvert-Lewin | LIV | Szoboszlai | MCI | Haaland | MUN | B. Fernandes |
| NEW | Barnes | NFO | Gibbs-White | TOT | Solanke | SUN | Le Fée (out) → Diarra |

Corner and free-kick order is in `analysis/out/season_tables.md`.

## 4. Ahead: GW16–25

**Deadlines** (FPL API, UTC):

| GW | Deadline |
|---|---|
| GW16 | 19 Dec 11:00 |
| GW17 | 26 Dec 11:00 |
| GW18 | 29 Dec 18:00 |
| GW19 | 1 Jan 18:30 (first-half chips expire) |
| GW20 | 5 Jan 18:00 |
| GW21 | 16 Jan 11:00 |
| GW22 | 23 Jan 13:30 |
| GW23 | 30 Jan 11:00 |
| GW24 | 6 Feb 13:30 |
| GW25 | 10 Feb 18:30 (midweek) |

**Fixture difficulty** (FPL FDR, lower is easier):

| Team | Avg GW16–20 | Avg GW21–25 | Swing | GW16–20 run |
|---|---|---|---|---|
| Arsenal | 2.2 | 3.4 | harder | MUN(H) CRY(a) FUL(a) IPS(H) BRE(H) |
| Brighton | 2.4 | 3.4 | harder | IPS(H) FUL(a) TOT(a) MUN(H) BOU(H) |
| Chelsea | 2.4 | 2.8 | | AVL(H) COV(a) IPS(a) NEW(H) CRY(a) |
| Bournemouth | 2.8 | 2.8 | | COV(H) TOT(a) CRY(a) AVL(H) BHA(a) |
| Brentford | 2.8 | 2.8 | | NEW(H) IPS(a) COV(a) CRY(H) ARS(a) |
| Liverpool | 2.8 | 3.0 | | TOT(H) HUL(a) AVL(a) COV(H) SUN(a) |
| Aston Villa | 3.4 | 2.4 | easier | CHE(a) LEE(H) LIV(H) BOU(a) EVE(a) |
| Spurs | 3.6 | 2.6 | easier | LIV(a) BOU(H) BHA(H) MCI(a) FUL(a) |
| Hull | 3.6 | 2.8 | easier | MCI(a) LIV(H) LEE(H) SUN(a) NFO(a) |
| Fulham | 3.6 | 3.0 | | LEE(a) BHA(H) ARS(H) NFO(a) TOT(H) |

The full GW16–25 grid is in `analysis/out/season_tables.md`.

**Festive rotation.**
- GW17–20 fall in 12 days (26 Dec to 7 Jan), with at least 60 hours between a club's matches [PL, ~Sep 2026](https://www.premierleague.com/en/news/4713230/seven-boxing-day-matches-confirmed-as-festive-fixtures-are-released/).
- **Higher rotation risk:** the clubs in Europe are Arsenal, Man City, Man Utd, Villa and Liverpool (UCL), Bournemouth, Sunderland and Palace (UEL), and Brighton (UECL). They face midweek European games around the turn of the year, and teams with thin squads also rotate at Christmas.
- **No European football:** Chelsea, Newcastle, Spurs and Forest [Sky, ~May 2026](https://www.skysports.com/football/news/11741/13548546/premier-league-sides-in-europe-26-27-who-has-qualified-plus-dates-and-schedule-for-champions-league-europa-league-and-conference-league).
- **League Cup:** semi-finals on 12–13 Jan and 2–3 Feb.

**Blanks and doubles.** None in GW16–25: every GW has 10 fixtures in the API. The forecasts are blanks in GW30 (League Cup final, 20 Mar) and GW33 (FA Cup semis), and doubles in GW32, GW35 and GW36 [FFS, ~2026-11-09](https://www.fantasyfootballscout.co.uk/2026/11/09/when-are-the-fpl-blank-and-double-gameweeks-in-2026-27). So for the first-half chips the choice is simply which normal week to play each one in.

**January window.**
- **Dates:** opens 1 Jan and closes 1 Feb 2027 at 23:00 GMT [Sports Mole](https://www.sportsmole.co.uk/football/feature/when-is-the-january-transfer-window-opening-and-closing-dates-for-premier-league_604293.html).
- **Rumours only** [dave.sport, 2026-12-16](https://dave.sport/news/january-transfer-rumours-16-december-2026/):
  - Mateta (CRY, under 7 months left on his deal) linked with Man Utd.
  - Aït-Nouri (MCI, 0 PL minutes) expected to leave.
  - Lankshear (Middlesbrough) linked with Man Utd, Brighton and Bournemouth.
- **FPL impact:** watch Palace's penalties if Mateta leaves.

## Gaps

- **Injuries:** the API status is from the 17 Dec pull, so re-check after the 18–19 Dec press conferences.
- **Suspensions:** no "one booking from a ban" list was found; 5 yellows before GW19 means a one-match ban.
- **Not found:** League Cup quarter-final results (15–17 Dec), FA Cup third-round dates, and Spurs' manager.
