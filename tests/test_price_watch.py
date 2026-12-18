"""Price watch: FPL's half-the-rise selling rule, and the backtest's night / flow / scoring logic
(analysis/exp_price_watch.py). The backtest found no signal good enough to show (MODEL_CHECK.md)."""
import sys

import pandas as pd
import pytest

from conftest import ROOT
from fpl_phase1_model import selling_price

sys.path.insert(0, str(ROOT / "analysis"))
import exp_price_watch as pw  # noqa: E402


@pytest.mark.parametrize("buy,now,sell", [
    (50, 50, 50),     # no change
    (50, 51, 50),     # +0.1: half of it rounds down to nothing
    (50, 52, 51),     # +0.2: you keep +0.1
    (50, 53, 51),     # +0.3: still +0.1
    (50, 48, 48),     # a fall: the full current price
    (80, 95, 87),     # +1.5: +0.7
])
def test_half_the_rise_rule(buy, now, sell):
    assert selling_price(buy, now) == sell


def snaps():
    """Snapshots on three evenings (18:00 UTC) and the mornings after the 01:30 UK change.
    Player 1 is bought heavily and rises the second night; player 2 is sold and falls the first."""
    rows = []
    def add(t, p1, p2):
        rows.extend([{"player_id": 1, "time": pd.Timestamp(t, tz="UTC"), "selected_pct": 10.0, **p1},
                     {"player_id": 2, "time": pd.Timestamp(t, tz="UTC"), "selected_pct": 20.0, **p2}])
    p = lambda price, tin, tout: {"price": price, "transfers_in_event": tin, "transfers_out_event": tout}
    add("2026-11-01 18:00", p(5.0, 1000, 0), p(6.0, 0, 1000))
    add("2026-11-02 06:00", p(5.0, 1500, 0), p(5.9, 0, 1500))
    add("2026-11-02 18:00", p(5.0, 50000, 0), p(5.9, 0, 2000))
    add("2026-11-03 06:00", p(5.1, 52000, 0), p(5.9, 0, 2100))
    add("2026-11-03 18:00", p(5.1, 300, 0), p(5.9, 0, 100))       # a deadline: the counts restart
    add("2026-11-04 06:00", p(5.1, 400, 0), p(5.9, 0, 150))
    return pd.DataFrame(rows)


def test_nights_flow_and_changes():
    N = pw.nights(snaps()).set_index(["night", "player_id"]).sort_index()
    nights = sorted(N.index.get_level_values(0).unique())
    assert len(nights) == 2                                           # the first night has no previous one
    second, third = nights
    assert N.loc[(second, 1), "change"] == pytest.approx(0.1)        # player 1 rose on the second night
    assert N.loc[(second, 1), "flow"] == 49000                        # 50,000 - 1,000 since the evening before
    assert N.loc[(third, 1), "flow"] == 300                           # restarted counts: all of them
    assert N.loc[(second, 1), "since"] == 49000 and N.loc[(third, 1), "since"] == 300   # reset after the rise


def test_score_precision_and_recall():
    N = pd.DataFrame({"ratio": [5000, 4000, 100, -3000, -50], "change": [0.1, 0.0, 0.1, -0.1, 0.0]})
    s = pw.score(N, rise=1000, fall=1000)
    assert (s["rise_precision"], s["rise_recall"]) == (0.5, 0.5)
    assert (s["fall_precision"], s["fall_recall"]) == (1.0, 1.0)
