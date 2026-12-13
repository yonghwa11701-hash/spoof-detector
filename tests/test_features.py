"""Smoke tests on a tiny synthetic day (no real data needed)."""
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from detector.features import FEATURES, add_day_context, day_features  # noqa: E402


def _day():
    t0 = datetime(2026, 1, 5, 9, 0)
    rows = []
    # (ms offset, type, side, price, size, order_id, aggressor)
    ev = [
        (0, "PLACE", 1, 99.9, 100, "a", None),      # ordinary bid
        (1, "PLACE", -1, 100.1, 100, "b", None),    # genuine ask (the one the spoofer wants filled)
        (2, "PLACE", 1, 99.7, 5000, "s1", None),    # spoof layer 1, 2 ticks behind
        (3, "PLACE", 1, 99.6, 5000, "s2", None),    # spoof layer 2
        (50, "TRADE", -1, 100.1, 100, "b", "x"),    # ask 'b' gets lifted (opposite side trade)
        (60, "CANCEL", 1, 99.7, 5000, "s1", None),  # spoofs pulled right after
        (61, "CANCEL", 1, 99.6, 5000, "s2", None),
        (100, "PLACE", -1, 100.2, 100, "c", None),  # still resting at the close
    ]
    for i, (ms, mt, sd, px, sz, oid, ag) in enumerate(ev):
        r = {"seq": i, "timestamp": t0 + timedelta(milliseconds=ms), "msg_type": mt, "side": sd,
             "price": px, "size": sz, "fill_type": "FULL" if mt == "TRADE" else None,
             "order_id": oid, "aggressor_order_id": ag}
        for k in range(1, 11):
            r[f"bid_price_{k}"], r[f"bid_size_{k}"], r[f"bid_count_{k}"] = 99.9 - 0.1 * (k - 1), 1000, 3
            r[f"ask_price_{k}"], r[f"ask_size_{k}"], r[f"ask_count_{k}"] = 100.1 + 0.1 * (k - 1), 1000, 3
        rows.append(r)
    return pl.DataFrame(rows)


def test_runs_and_has_all_features():
    f = add_day_context(day_features(_day(), 0.1, 100).with_columns(pl.lit("d1").alias("file_id")))
    assert set(FEATURES) <= set(f.columns)
    assert f.height == 5  # one row per order with a PLACE row
    assert f["order_id"].is_unique().all()


def test_spoof_like_orders_look_spoof_like():
    f = day_features(_day(), 0.1, 100).to_pandas().set_index("order_id")
    assert f.loc["s1", "dist_ticks"] == 2 and f.loc["s1", "ended_cancel"] == 1
    assert f.loc["s1", "gap_opp_tr_cancel_ms"] == 10      # cancelled 10 ms after the opposite-side fill
    assert f.loc["s1", "tr_opp_life"] == 1
    assert f.loc["s1", "size_vs_lvl1"] == 5


def test_still_open_order_lives_to_close():
    f = day_features(_day(), 0.1, 100).to_pandas().set_index("order_id")
    assert f.loc["c", "still_open"] == 1
    assert f.loc["a", "still_open"] == 1 and f.loc["a", "log_life_ms"] > np.log1p(90)


def test_neighbour_features_see_the_episode():
    from detector.features import add_neighbour_features
    f = day_features(_day(), 0.1, 100).with_columns(pl.lit("d1").alias("file_id"))
    s1 = {"a": 0.0, "b": 0.0, "s1": 0.9, "s2": 0.8, "c": 0.0}
    f = f.with_columns(pl.col("order_id").replace_strict(s1).alias("s1"))
    g = add_neighbour_features(f).to_pandas().set_index("order_id")
    assert abs(g.loc["s1", "nb_cx200_sum"] - 0.8) < 1e-9   # its co-layer s2, not itself
    assert abs(g.loc["a", "nb_pl1000_sum"] - 1.7) < 1e-9   # bid 'a' sees both spoof layers
    assert g.loc["b", "nb_opp1000_sum"] > 1.6              # the genuine ask sees spoofs opposite


def test_genuine_order_link():
    f = day_features(_day(), 0.1, 100).to_pandas().set_index("order_id")
    # ask 'b' (placed 1 ms before the spoofs) fills at 50 ms while s1 is alive; s1 is pulled 10 ms later
    assert f.loc["s1", "helped_n"] == 1 and f.loc["s1", "helped_gap_ms"] == 10
    assert f.loc["a", "helped_n"] == 1            # 'a' was alive too (it never cancelled)
    assert np.isnan(f.loc["a", "helped_gap_ms"])  # but it was not pulled after the fill
    assert f.loc["c", "helped_n"] == 0
