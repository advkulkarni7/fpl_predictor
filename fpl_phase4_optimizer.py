"""
FPL AI Assistant: the XI's score range on My Squad (compute_score_range).

The XI picker, captain and vice-captain moved to transfer_maths.pick_xi; this last function goes
with Phase 3 item 3 (My Squad's total and range from transfer_maths).
"""
import pandas as pd


def compute_score_range(starting_xi: pd.DataFrame,
                         rmse_map: dict) -> tuple:
    """
    Expected XI score confidence interval.

    v4 fix: uses pts_low / pts_high (Q10/Q90 from Phase 1 v5 quantile
    regression) when available — these are player-specific and asymmetric.
    Falls back to symmetric RMSE ± if quantile columns absent.

    Returns (lower_bound, upper_bound) as a 68%/80% CI approximation.
    """
    has_quantiles = (
        "pts_low"  in starting_xi.columns and
        "pts_high" in starting_xi.columns
    )

    lower = 0.0
    upper = 0.0

    for _, row in starting_xi.iterrows():
        pts = float(row.get("predicted_pts", 0))
        if has_quantiles:
            lo = float(row.get("pts_low",  max(0, pts - rmse_map.get(row["position"], 2.0))))
            hi = float(row.get("pts_high", pts + rmse_map.get(row["position"], 2.0)))
        else:
            rmse = rmse_map.get(row["position"], 2.0)
            lo   = max(0.0, pts - rmse)
            hi   = pts + rmse
        lower += lo
        upper += hi

    ci_label = "Q10–Q90" if has_quantiles else "68% CI (RMSE)"
    return round(lower, 1), round(upper, 1), ci_label
