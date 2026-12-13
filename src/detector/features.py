"""Order-level features for spoof detection, built one trading day at a time.

Every feature is relative (ticks, lots, day medians, ratios) so the model can
carry over to instruments and days it has not seen.
"""
from __future__ import annotations

import numpy as np
import polars as pl

MS = 1_000  # microseconds per millisecond


def _window_count(pop_g, pop_t, q_g, q_t, before_us, after_us):
    """For each query, count population rows in the same group with time in
    [q_t - before, q_t + after]."""
    if len(q_t) == 0:
        return np.zeros(0, dtype=np.int64)
    if len(pop_t) == 0:
        return np.zeros(len(q_t), dtype=np.int64)
    allg = np.concatenate([pop_g, q_g])
    _, inv = np.unique(allg, return_inverse=True)
    pg, qg = inv[: len(pop_g)], inv[len(pop_g):]
    tmin = min(pop_t.min(), q_t.min())
    span = int(max(pop_t.max(), q_t.max()) - tmin) + before_us + after_us + 1
    padj = pg.astype(np.int64) * span + (pop_t - tmin)
    qadj = qg.astype(np.int64) * span + (q_t - tmin)
    s = np.sort(padj)
    hi = np.searchsorted(s, qadj + after_us, side="right")
    lo = np.searchsorted(s, qadj - before_us, side="left")
    return hi - lo


def _ffill(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.float64).copy()
    bad = ~np.isfinite(a) | (a <= 0)
    idx = np.where(~bad, np.arange(len(a)), 0)
    np.maximum.accumulate(idx, out=idx)
    out = a[idx]
    out[bad & (idx == 0) & bad[0]] = np.nan
    return out


def day_features(day: pl.DataFrame, tick: float, lot: int) -> pl.DataFrame:
    day = day.sort("seq")
    n = day.height
    t = day["timestamp"].dt.epoch("us").to_numpy().astype(np.int64)
    mt = day["msg_type"].to_numpy()
    side = day["side"].to_numpy().astype(np.int64)
    size = day["size"].to_numpy().astype(np.float64)

    bb = _ffill(day["bid_price_1"].to_numpy())
    ba = _ffill(day["ask_price_1"].to_numpy())
    mid = (bb + ba) / 2
    bs1 = day["bid_size_1"].to_numpy().astype(np.float64)
    as1 = day["ask_size_1"].to_numpy().astype(np.float64)
    bdep = sum(day[f"bid_size_{k}"].fill_null(0).to_numpy().astype(np.float64) for k in range(1, 6))
    adep = sum(day[f"ask_size_{k}"].fill_null(0).to_numpy().astype(np.float64) for k in range(1, 6))
    bcnt1 = day["bid_count_1"].fill_null(0).to_numpy().astype(np.float64)
    acnt1 = day["ask_count_1"].fill_null(0).to_numpy().astype(np.float64)

    is_tr = mt == "TRADE"
    is_pl = mt == "PLACE"
    is_cx = mt == "CANCEL"
    cum_tr_b = np.cumsum(is_tr & (side == 1))
    cum_tr_a = np.cumsum(is_tr & (side == -1))
    cum_vol_b = np.cumsum(np.where(is_tr & (side == 1), size, 0.0))
    cum_vol_a = np.cumsum(np.where(is_tr & (side == -1), size, 0.0))
    cum_pl_same = {1: np.cumsum(is_pl & (side == 1)), -1: np.cumsum(is_pl & (side == -1))}
    cum_cx_same = {1: np.cumsum(is_cx & (side == 1)), -1: np.cumsum(is_cx & (side == -1))}

    base = day.select("order_id", "msg_type", "side", "price", "size").with_row_index("i")
    first = (
        base.filter(pl.col("msg_type") == "PLACE")
        .group_by("order_id", maintain_order=True)
        .agg(
            pl.col("i").first().alias("i0"),
            pl.col("side").first().alias("side"),
            pl.col("price").first().alias("price0"),
            pl.col("size").first().alias("size0"),
            pl.col("price").last().alias("price_last"),
            pl.col("size").max().alias("size_max"),
            pl.len().alias("n_place"),
        )
    )
    ev = base.group_by("order_id").agg(
        pl.col("i").last().alias("i_end"),
        pl.col("msg_type").last().alias("last_type"),
        (pl.col("msg_type") == "CANCEL").sum().alias("n_cancel"),
        (pl.col("msg_type") == "AMEND").sum().alias("n_amend"),
        (pl.col("msg_type") == "TRADE").sum().alias("n_fill"),
        pl.col("size").filter(pl.col("msg_type") == "TRADE").sum().alias("vol_filled"),
        pl.col("i").filter(pl.col("msg_type") == "TRADE").min().alias("i_fill0"),
    )
    aggr = (
        day.filter(pl.col("aggressor_order_id").is_not_null())
        .group_by("aggressor_order_id")
        .agg(pl.len().alias("n_aggr"))
        .rename({"aggressor_order_id": "order_id"})
    )
    o = first.join(ev, on="order_id", how="left").join(aggr, on="order_id", how="left")

    i0 = o["i0"].to_numpy().astype(np.int64)
    ie_raw = o["i_end"].to_numpy().astype(np.int64)
    lt = o["last_type"].to_numpy()
    # An order whose last row is PLACE/AMEND is still resting at the close: its life (and the
    # window for trades, cancels and mid moves) runs to the end of the day, not to its last row.
    still_open = (lt == "PLACE") | (lt == "AMEND")
    ie = np.where(still_open, n - 1, ie_raw)
    sd = o["side"].to_numpy().astype(np.int64)
    p0 = o["price0"].to_numpy().astype(np.float64)
    s0 = o["size0"].to_numpy().astype(np.float64)
    ip = np.maximum(i0 - 1, 0)  # book before the order arrived
    last_cancel = (o["last_type"] == "CANCEL").to_numpy()
    filled = o["vol_filled"].fill_null(0).to_numpy().astype(np.float64)

    best_same_before = np.where(sd == 1, bb[ip], ba[ip])
    best_opp_before = np.where(sd == 1, ba[ip], bb[ip])
    dist = np.where(sd == 1, best_same_before - p0, p0 - best_same_before) / tick
    dist_opp = np.abs(best_opp_before - p0) / tick
    spread = (ba[ip] - bb[ip]) / tick
    lvl1_same = np.where(sd == 1, bs1[ip], as1[ip])
    dep_same = np.where(sd == 1, bdep[ip], adep[ip])
    dep_opp = np.where(sd == 1, adep[ip], bdep[ip])
    cnt1_same = np.where(sd == 1, bcnt1[ip], acnt1[ip])
    imb_before = (dep_same - dep_opp) / np.maximum(dep_same + dep_opp, 1)
    dep_same_after = np.where(sd == 1, bdep[i0], adep[i0])
    dep_opp_after = np.where(sd == 1, adep[i0], bdep[i0])
    imb_after = (dep_same_after - dep_opp_after) / np.maximum(dep_same_after + dep_opp_after, 1)

    life_us = (t[ie] - t[i0]).astype(np.float64)
    # trades during the order's life, by resting side relative to the order
    tr_b = cum_tr_b[ie] - cum_tr_b[i0]
    tr_a = cum_tr_a[ie] - cum_tr_a[i0]
    vb = cum_vol_b[ie] - cum_vol_b[i0]
    va = cum_vol_a[ie] - cum_vol_a[i0]
    tr_same = np.where(sd == 1, tr_b, tr_a)
    tr_opp = np.where(sd == 1, tr_a, tr_b)
    vol_same = np.where(sd == 1, vb, va)
    vol_opp = np.where(sd == 1, va, vb)
    mid_move = (mid[ie] - mid[ip]) * sd / tick
    pl_same_life = np.where(sd == 1, cum_pl_same[1][ie] - cum_pl_same[1][i0], cum_pl_same[-1][ie] - cum_pl_same[-1][i0])
    cx_same_life = np.where(sd == 1, cum_cx_same[1][ie] - cum_cx_same[1][i0], cum_cx_same[-1][ie] - cum_cx_same[-1][i0])

    # time from the last trade to the order's cancel, and which side that trade rested on
    tr_idx = np.flatnonzero(is_tr)
    pos = np.searchsorted(tr_idx, ie, side="left") - 1
    has_prev = pos >= 0
    prev_tr = tr_idx[np.clip(pos, 0, None)] if len(tr_idx) else np.zeros_like(ie)
    gap_tr_cancel = np.where(last_cancel & has_prev, (t[ie] - t[prev_tr]) / MS, np.nan)
    prev_tr_opp = np.where(last_cancel & has_prev, (side[prev_tr] == -sd).astype(np.float64), np.nan)
    prev_tr_after_place = np.where(last_cancel & has_prev, (prev_tr > i0).astype(np.float64), np.nan)
    # The genuine order a spoof helps: placed on the OTHER side shortly before (or just after) this
    # order, and filled while this order was alive. Decoy layers usually have no such fill.
    fill0 = o["i_fill0"].to_numpy()
    has_fill = ~np.isnan(fill0.astype(np.float64)) if fill0.dtype.kind == "f" else o["i_fill0"].is_not_null().to_numpy()
    f0 = np.where(has_fill, np.nan_to_num(fill0.astype(np.float64), nan=0).astype(np.int64), -1)
    helped = np.zeros(len(i0))
    helped_vol = np.zeros(len(i0))
    helped_gap = np.full(len(i0), np.nan)
    t_place = t[i0]
    for sgn in (1, -1):
        cand = np.flatnonzero((sd == -sgn) & has_fill)       # filled orders on the other side
        if not len(cand):
            continue
        oc = cand[np.argsort(t_place[cand], kind="stable")]
        tc = t_place[oc]
        q = np.flatnonzero(sd == sgn)
        lo = np.searchsorted(tc, t_place[q] - 5000 * MS, side="left")
        hi = np.searchsorted(tc, t_place[q] + 200 * MS, side="right")
        for k, a, b in zip(q, lo, hi):
            if b <= a:
                continue
            c = oc[a:b]
            ok = (f0[c] > i0[k]) & (f0[c] <= ie[k])
            if ok.any():
                helped[k] = ok.sum()
                helped_vol[k] = s0[c[ok]].sum() / max(s0[k], 1)
                if last_cancel[k]:
                    helped_gap[k] = (t[ie[k]] - t[f0[c[ok]].max()]) / MS
    # last trade on the SAME resting side before the cancel (spoofer selling with a market order hits
    # resting orders on the spoof's own side)
    gap_same = np.full(len(i0), np.nan)
    for sgn in (1, -1):
        ti = np.flatnonzero(is_tr & (side == sgn))
        q = last_cancel & (sd == sgn)
        if len(ti) and q.any():
            k = np.searchsorted(ti, ie[q], side="left") - 1
            prev = ti[np.clip(k, 0, None)]
            gap_same[q] = np.where((k >= 0) & (prev > i0[q]), (t[ie[q]] - t[prev]) / MS, np.nan)
    gap_opp = np.full(len(i0), np.nan)
    for sgn in (1, -1):
        # trades resting on the side opposite to orders of side sgn
        ti = np.flatnonzero(is_tr & (side == -sgn))
        q = last_cancel & (sd == sgn)
        if len(ti) and q.any():
            k = np.searchsorted(ti, ie[q], side="left") - 1
            ok = k >= 0
            prev = ti[np.clip(k, 0, None)]
            g = np.where(ok & (prev > i0[q]), (t[ie[q]] - t[prev]) / MS, np.nan)
            gap_opp[q] = g

    # layering: other orders placed / cancelled on the same side around the same time
    pi = np.flatnonzero(is_pl)
    ci = np.flatnonzero(is_cx)
    sz_key = lambda s, z: s * (1 << 40) + z.astype(np.int64)
    pl_side_1s = _window_count(side[pi], t[pi], sd, t[i0], 1000 * MS, 1000 * MS) - 1
    pl_side_100ms = _window_count(side[pi], t[pi], sd, t[i0], 100 * MS, 100 * MS) - 1
    pl_samesize_1s = _window_count(sz_key(side[pi], size[pi]), t[pi], sz_key(sd, s0), t[i0], 1000 * MS, 1000 * MS) - 1
    pl_opp_1s = _window_count(side[pi], t[pi], -sd, t[i0], 1000 * MS, 1000 * MS)
    q = last_cancel
    cx_side_200ms = np.zeros(len(i0))
    cx_samesize_500ms = np.zeros(len(i0))
    cx_side_200ms[q] = _window_count(side[ci], t[ci], sd[q], t[ie[q]], 200 * MS, 200 * MS) - 1
    cx_samesize_500ms[q] = _window_count(sz_key(side[ci], size[ci]), t[ci], sz_key(sd[q], s0[q]), t[ie[q]], 500 * MS, 500 * MS) - 1

    med_size = np.median(s0) if len(s0) else 1.0
    life_rank = pl.Series(life_us).rank("average").to_numpy() / max(len(life_us), 1)
    size_rank = pl.Series(s0).rank("average").to_numpy() / max(len(s0), 1)

    feats = {
        "side": sd.astype(np.float64),
        "dist_ticks": dist,
        "dist_opp_ticks": dist_opp,
        "spread_ticks": spread,
        "size_lots": s0 / lot,
        "log_size_rel_med": np.log1p(s0 / max(med_size, 1)),
        "size_rank": size_rank,
        "size_vs_lvl1": s0 / np.maximum(lvl1_same, 1),
        "size_vs_depth": s0 / np.maximum(dep_same, 1),
        "cnt1_same": cnt1_same,
        "imb_before": imb_before,
        "imb_after": imb_after,
        "imb_shift": imb_after - imb_before,
        "log_life_ms": np.log1p(life_us / MS),
        "life_rank": life_rank,
        "ended_cancel": last_cancel.astype(np.float64),
        "still_open": still_open.astype(np.float64),
        "helped_n": helped,
        "helped_vol_rel": helped_vol,
        "helped_gap_ms": helped_gap,
        "log_helped_gap": np.log1p(np.nan_to_num(helped_gap, nan=1e7)),
        "gap_same_tr_cancel_ms": gap_same,
        "gap_opp_tr_cancel_ms": gap_opp,
        "log_gap_opp_tr_cancel": np.log1p(np.nan_to_num(gap_opp, nan=1e7)),
        "fill_frac": filled / np.maximum(s0, 1),
        "n_place": o["n_place"].to_numpy().astype(np.float64),
        "n_cancel": o["n_cancel"].fill_null(0).to_numpy().astype(np.float64),
        "n_amend": o["n_amend"].fill_null(0).to_numpy().astype(np.float64),
        "n_aggr": o["n_aggr"].fill_null(0).to_numpy().astype(np.float64),
        "reprice_ticks": (o["price_last"].to_numpy() - p0) * sd / tick,
        "size_growth": o["size_max"].to_numpy() / np.maximum(s0, 1),
        "tr_same_life": tr_same.astype(np.float64),
        "tr_opp_life": tr_opp.astype(np.float64),
        "vol_opp_rel": vol_opp / np.maximum(s0, 1),
        "vol_same_rel": vol_same / np.maximum(s0, 1),
        "opp_share": tr_opp / np.maximum(tr_same + tr_opp, 1),
        "mid_move_ticks": mid_move,
        "pl_same_life": pl_same_life.astype(np.float64),
        "cx_same_life": cx_same_life.astype(np.float64),
        "gap_tr_cancel_ms": gap_tr_cancel,
        "prev_tr_opp": prev_tr_opp,
        "prev_tr_after_place": prev_tr_after_place,
        "pl_side_1s": pl_side_1s.astype(np.float64),
        "pl_side_100ms": pl_side_100ms.astype(np.float64),
        "pl_samesize_1s": pl_samesize_1s.astype(np.float64),
        "pl_opp_1s": pl_opp_1s.astype(np.float64),
        "pl_side_vs_opp": (pl_side_1s + 1) / (pl_opp_1s + 1),
        "cx_side_200ms": cx_side_200ms,
        "cx_samesize_500ms": cx_samesize_500ms,
    }
    # prices are floats: snap tick counts so 2 ticks is exactly 2, not 2.0000000000000284
    for k in ("dist_ticks", "dist_opp_ticks", "spread_ticks", "reprice_ticks", "mid_move_ticks"):
        feats[k] = np.round(feats[k], 4)
    out = pl.DataFrame({"order_id": o["order_id"], **feats})
    # keep extra context for the dashboard
    return out.with_columns(
        pl.Series("t0_us", t[i0]),
        pl.Series("t_end_us", t[ie]),
        pl.Series("price0", p0),
        pl.Series("size0", s0),
    )


FEATURES = [
    "side", "dist_ticks", "dist_opp_ticks", "spread_ticks", "size_lots", "log_size_rel_med",
    "size_rank", "size_vs_lvl1", "size_vs_depth", "cnt1_same", "imb_before", "imb_after",
    "imb_shift", "log_life_ms", "life_rank", "ended_cancel", "still_open", "helped_n", "helped_vol_rel",
    "helped_gap_ms", "log_helped_gap", "gap_same_tr_cancel_ms", "gap_opp_tr_cancel_ms",
    "log_gap_opp_tr_cancel", "fill_frac", "n_place", "n_cancel",
    "n_amend", "n_aggr", "reprice_ticks", "size_growth", "tr_same_life", "tr_opp_life",
    "vol_opp_rel", "vol_same_rel", "opp_share", "mid_move_ticks", "pl_same_life", "cx_same_life",
    "gap_tr_cancel_ms", "prev_tr_opp", "prev_tr_after_place", "pl_side_1s", "pl_side_100ms",
    "pl_samesize_1s", "pl_opp_1s", "pl_side_vs_opp", "cx_side_200ms", "cx_samesize_500ms",
]


# Per-day context: the metric ranks orders within each day, and instruments differ a lot, so
# express key features as within-day ranks and ratios to the day's typical order.
_CTX_RANK = ["size_vs_depth", "size_vs_lvl1", "dist_ticks", "log_life_ms", "pl_side_1s",
             "pl_samesize_1s", "cx_side_200ms", "cx_samesize_500ms", "vol_opp_rel", "imb_shift"]
_CTX_RATIO = ["size0", "log_life_ms", "pl_side_1s", "cx_side_200ms"]


def add_day_context(df: pl.DataFrame) -> pl.DataFrame:
    """Add within-day ranks and ratio-to-day-median columns. Needs file_id; works on one or many days."""
    exprs = [(pl.col(c).rank("average").over("file_id") / pl.len().over("file_id")).alias(f"{c}__dr")
             for c in _CTX_RANK]
    exprs += [(pl.col(c) / pl.col(c).median().over("file_id").clip(lower_bound=1e-9)).alias(f"{c}__dm")
              for c in _CTX_RATIO]
    return df.with_columns(exprs)


FEATURES = FEATURES + [f"{c}__dr" for c in _CTX_RANK] + [f"{c}__dm" for c in _CTX_RATIO]


# ---- Stage 2: episode context from first-stage scores -------------------------------------
# Spoofs come in episodes: several orders on one side, placed close together, pulled together
# after a trade on the other side. Stage 2 lets each order see how spoof-like its neighbours look.
_NB = [("pl", "t0_us", 1000), ("pl", "t0_us", 100), ("cx", "t_end_us", 200), ("cx", "t_end_us", 50)]


def _window_sum(t_sorted, v_cum, q_t, w_ms):
    lo = np.searchsorted(t_sorted, q_t - w_ms * MS, side="left")
    hi = np.searchsorted(t_sorted, q_t + w_ms * MS, side="right")
    return v_cum[hi] - v_cum[lo], hi - lo


def add_neighbour_features(df: pl.DataFrame, score_col: str = "s1") -> pl.DataFrame:
    """For each order: sum/count/mean of first-stage scores of OTHER orders on the same side
    placed (or ended) within a window, and of opposite-side orders placed within 1 s."""
    parts = []
    for (fid,), g in df.group_by(["file_id"], maintain_order=True):
        s = g[score_col].to_numpy()
        sd = g["side"].to_numpy()
        cols = {}
        for kind, tcol, w in _NB:
            t = g[tcol].to_numpy()
            tot = np.zeros(len(g)); cnt = np.zeros(len(g))
            for sgn in (1, -1):
                m = sd == sgn
                if not m.any():
                    continue
                o = np.argsort(t[m], kind="stable")
                ts, vs = t[m][o], s[m][o]
                cum = np.concatenate([[0.0], np.cumsum(vs)])
                a, c = _window_sum(ts, cum, t[m], w)
                tot[m], cnt[m] = a - s[m], c - 1  # exclude the order itself
            cols[f"nb_{kind}{w}_sum"] = tot
            cols[f"nb_{kind}{w}_mean"] = tot / np.maximum(cnt, 1)
        t = g["t0_us"].to_numpy()
        opp = np.zeros(len(g))
        for sgn in (1, -1):
            m_q, m_p = sd == sgn, sd == -sgn
            if not (m_q.any() and m_p.any()):
                continue
            o = np.argsort(t[m_p], kind="stable")
            cum = np.concatenate([[0.0], np.cumsum(s[m_p][o])])
            opp[m_q] = _window_sum(t[m_p][o], cum, t[m_q], 1000)[0]
        cols["nb_opp1000_sum"] = opp
        cols["s1_day_rank"] = pl.Series(s).rank("average").to_numpy() / len(s)
        cols[score_col] = s
        parts.append(g.select("file_id", "order_id").with_columns([pl.Series(k, v) for k, v in cols.items()]))
    nb = pl.concat(parts)
    return df.drop([c for c in nb.columns if c in df.columns and c not in ("file_id", "order_id")]).join(
        nb, on=["file_id", "order_id"], how="left")


NB_FEATURES = ["s1", "s1_day_rank", "nb_opp1000_sum"] + [
    f"nb_{k}{w}_{a}" for k, _, w in _NB for a in ("sum", "mean")]
FEATURES2 = FEATURES + NB_FEATURES


def score_frame(feats: pl.DataFrame, model1: str, model2: str) -> pl.DataFrame:
    """Cached day_features rows (with file_id) -> file_id, order_id, score using both stages."""
    import lightgbm as lgb
    df = add_day_context(feats)
    m1, m2 = lgb.Booster(model_str=model1), lgb.Booster(model_str=model2)
    df = df.with_columns(pl.Series("s1", m1.predict(df.select(FEATURES).to_numpy().astype(np.float32))))
    df = add_neighbour_features(df, "s1")
    s = m2.predict(df.select(FEATURES2).to_numpy().astype(np.float32))
    return df.select("file_id", "order_id").with_columns(pl.Series("score", s))
