"""Transfers (step D, 20 Dec 2026): the plans the planner solved as cards, close calls and "why this transfer".
Pure functions on planner.roll_or_use's result and transfer_maths' moves: the page only calls them and renders.
Display only: nothing here changes a call or a plan."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

import planner
import team_view
import transfer_maths as tm

# Each plan the planner solves, in the order the cards show them after the chosen one (planner.roll_or_use's keys)
PLAN_ORDER = ("use", "roll", "hit", "wildcard", "wc_later")
CLOSE_CALLS_PER_MOVE = 2   # alternatives shown for one move


@dataclass(frozen=True)
class PlanCard:
    key: str             # planner.roll_or_use's key
    title: str           # "Use now", "Roll", "With a −4 hit", "Wildcard now", "Wildcard in GW20"
    first_line: str      # what the plan does next GW
    total: float         # points less hits over the horizon (Plan.total)
    gap: float           # total less the chosen plan's (0.0 for the chosen plan)
    chosen: bool
    note: str            # why a plan with more points isn't the one chosen ("" otherwise)


def _title(key: str, plan: planner.Plan) -> str:
    hit = f" (\u2212{plan.first.hit} hit)" if plan.first.hit else ""
    if plan.first.chip == "Free Hit":
        return "Free Hit now"
    if key == "use":
        return f"Use now{hit}"
    if key == "hit":
        return f"With a \u2212{plan.first.hit} hit"
    if key == "wildcard":
        return "Wildcard now"
    if key == "wc_later":
        return f"Wildcard in GW{planner.wildcard_week(plan)}"
    return "Roll"


def plan_cards(result: dict | None, names: dict) -> list[PlanCard]:
    """One card per distinct plan the planner solved, the chosen one first: its next GW, its total over the horizon
    and its gap to the chosen plan. A plan with more points than the chosen one says why it wasn't chosen."""
    chosen = planner.best_plan(result)
    if chosen is None:
        return []
    keys = [result["call"]] + [k for k in PLAN_ORDER if k != result["call"]]
    seen, cards = set(), []
    for k in keys:
        plan = result.get(k)
        if plan is None or id(plan) in seen or (k == "hit" and not result.get("hit_close") and plan is not chosen):
            continue
        seen.add(id(plan))
        gap = round(round(plan.total, 1) - round(chosen.total, 1), 1) + 0.0   # the totals as shown: they add up
        note = ""
        if plan is not chosen and gap > 0:
            note = (f"Under the {float(result.get('margin', planner.HIT_MARGIN)):g} pts a hit must gain"
                    if plan.first.hit and not chosen.first.hit else
                    "The chosen plan keeps more for later (free transfers, chips)")
        cards.append(PlanCard(k, _title(k, plan), planner.first_week_line({"call": k, k: plan}, names),
                              round(plan.total, 1), gap, plan is chosen, note))
    return cards


def shown_plan(result: dict | None, key: str | None) -> tuple[str | None, planner.Plan | None]:
    """(key, plan) whose weeks the page shows: the one asked for when the planner solved it, else the chosen one."""
    if not result:
        return None, None
    if key and result.get(key) is not None:
        return key, result[key]
    return result.get("call"), planner.best_plan(result)


def week_moves(plan: planner.Plan | None) -> list[tuple[int, int]]:
    """The plan's moves next GW, (out, in): none for a roll, a Wildcard or a Free Hit (their own lines say those)."""
    if plan is None or plan.first.chip in tm.CHIP_WEEKS:
        return []
    return list(plan.first.moves)


def close_calls(singles: pd.DataFrame, moves: list[tuple[int, int]], bank_left: float,
                margin: float = planner.NEAR_TIE_PTS, per_move: int = CLOSE_CALLS_PER_MOVE) -> list[dict]:
    """For each move, other players the same money buys whose best-XI gain over the horizon (tm.single_moves'
    gain_horizon) is within margin points of the chosen player's: {"out", "in", "alt", "pts_gap" (the
    alternative's gain less the chosen one's), "price_gap" (its price less the chosen one's)}, closest first.
    The same money: the chosen move's cost plus what the week's moves leave in the bank. Display only."""
    out = []
    if singles is None or singles.empty:
        return out
    for o, i in moves:
        rows = singles[singles["out_id"] == o]
        chosen = rows[rows["in_id"] == i]
        if chosen.empty:
            continue
        gain, cost, price = (float(chosen[c].iloc[0]) for c in ("gain_horizon", "cost", "in_price"))
        alts = rows[(rows["in_id"] != i) & ((rows["gain_horizon"] - gain).abs() < margin)
                    & (rows["cost"] <= cost + max(0.0, float(bank_left)) + 1e-6)]
        alts = alts.assign(_d=(alts["gain_horizon"] - gain).abs()).sort_values(["_d", "in_price"], kind="stable")
        for r in alts.head(per_move).itertuples(index=False):
            out.append({"out": o, "in": i, "alt": int(r.in_id), "pts_gap": round(float(r.gain_horizon) - gain, 1) + 0.0,
                        "price_gap": round(float(r.in_price) - price, 1) + 0.0})
    return out


def why_rows(row: pd.Series, gw_cols: dict[int, str], fixtures: list[dict], short_names: dict) -> list[dict]:
    """A player's next GWs for "why this transfer": {"gw", "fixture" ('ARS (H)', 'No game'), "pts"} per GW of the
    horizon (gw_cols: planner.week_columns), from FPL's fixtures and the projections. The points are unrounded:
    ui_html.why_html rounds each week, and the total once (audit A4-04)."""
    gws = list(gw_cols)
    fx = team_view.next_fixtures(fixtures, int(row.get("team_id") or 0), gws, short_names)
    return [{"gw": g, "fixture": team_view.fixture_text(fx[g]), "pts": _points(row, gw_cols[g])} for g in gws]


def _points(row: pd.Series, col: str) -> float:
    """A projection as it is; 0.0 when it's missing (no game, or no projection that far ahead)."""
    v = pd.to_numeric(row.get(col), errors="coerce")
    return 0.0 if v is None or pd.isna(v) else float(v)


def single_moves_note(weeks: int = tm.HORIZON_GWS) -> str:
    """Under Transfers' "Single moves" (audit A4-03): its figures are tm.single_moves' best-XI gains, not the players'
    own projections that Why this transfer lists."""
    return (f"Next GW and {weeks} GWs are what the move adds to your best XI, so a week he'd sit on "
            "your bench adds nothing (Why this transfer lists each player's own projected points).")


PLAN_TOTALS_STARTS = ("Use now", "Roll", "Wildcard now")   # planner.transfer_call's totals line starts with a plan's name


def card_lines(reasons: list[str], move_line: str) -> list[str]:
    """The call card's lines on Transfers: planner.transfer_call's reasons less the move line (the card's first
    line already) and the plans' totals line (the plan cards show each plan's total)."""
    return [r for r in reasons if r and r != move_line and not r.startswith(PLAN_TOTALS_STARTS)]


def call_card_lines(move_line: str, margin_line: str, reasons: list[str], margin_help: str) -> list:
    """The transfer call card's lines, one list for Home and Transfers (audit A4-01: Home showed only the first
    reason, so a close call's or a close hit's line was on Transfers only): the move line, then card_lines, the
    margin line with its ⓘ (ui_html.call_card_html's (text, help))."""
    return [move_line] + [(r, margin_help) if r == margin_line else r for r in card_lines(reasons, move_line)]


def money_for_moves(moves: list[tuple[int, int]], squad: pd.DataFrame, pool: pd.DataFrame,
                    bank: float) -> tuple[float, float]:
    """(the bank left after the moves; the most one move's money grows by from the week's other moves): a move
    costs the player in's price less the selling price of the player out (FPL's rule, as tm.single_moves)."""
    sell = dict(zip(squad["player_id"], squad["sell_price"] if "sell_price" in squad.columns else squad["price"]))
    price = dict(zip(pool["player_id"], pool["price"]))
    cost = {m: round(float(price.get(m[1], 0.0)) - float(sell.get(m[0], 0.0)), 1) for m in moves}
    freed = max([0.0] + [-sum(c for m2, c in cost.items() if m2 != m) for m in moves])
    return round(float(bank) - sum(cost.values()), 1), round(freed, 1)
