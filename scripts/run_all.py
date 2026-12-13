"""Download data, build features, train LightGBM, write and upload public-test predictions.

Usage:  source ~/.config/pulse/env && uv run python scripts/run_all.py [--max-train-days N] [--no-submit]
"""
from __future__ import annotations

import argparse
import io
import json
import os
import random
import subprocess
import sys
import zipfile
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from detector.features import FEATURES, day_features  # noqa: E402

API = "https://f-hackathon-api-f-hackathon.apps.pulse.gcp.simudyne.com"
DATA = ROOT / "data"
CACHE = DATA / "cache"
MODEL = ROOT / "src" / "detector" / "model.txt"


def download(route: str, name: str) -> Path:
    z = DATA / f"{name}.zip"
    if not z.exists():
        print(f"downloading {name} ...", flush=True)
        subprocess.run(
            ["curl", "-fL", "-sS", "-H", f"X-API-Key: {os.environ['PULSE_API_KEY']}",
             "-o", str(z), f"{API}/hackathon/{route}"],
            check=True,
        )
    out = DATA / name
    if not out.exists():
        zipfile.ZipFile(z).extractall(DATA)
    # the zip may unpack into a folder named after the split, or flat
    for cand in (DATA / name, DATA / name.replace("_", "-"), DATA):
        if (cand / "files.parquet").exists():
            return cand
    raise SystemExit(f"cannot find files.parquet for {name} under {DATA}")


def feats_for(split_dir: Path, split: str, fids=None) -> pl.DataFrame:
    files = pl.read_parquet(split_dir / "files.parquet")
    if fids is not None:
        files = files.filter(pl.col("file_id").is_in(fids))
    (CACHE / split).mkdir(parents=True, exist_ok=True)
    parts = []
    for k, row in enumerate(files.iter_rows(named=True)):
        c = CACHE / split / f"{row['file_id']}.parquet"
        if c.exists():
            f = pl.read_parquet(c)
        else:
            day = pl.read_parquet(split_dir / "features" / f"{row['file_id']}.parquet")
            f = day_features(day, row["tick_size"], row["lot_size"]).with_columns(
                pl.lit(row["file_id"]).alias("file_id")
            )
            f.write_parquet(c)
        parts.append(f)
        print(f"  {split} {k + 1}/{files.height}", end="\r", flush=True)
    print()
    return pl.concat(parts, how="vertical_relaxed")


def ap(y: np.ndarray, s: np.ndarray) -> float:
    if y.sum() == 0:
        return np.nan
    o = np.argsort(-s, kind="stable")
    y = y[o]
    tp = np.cumsum(y)
    prec = tp / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / y.sum())


def per_day_ap(df: pl.DataFrame, score_col: str) -> float:
    vals = [ap(g["label"].to_numpy(), g[score_col].to_numpy()) for _, g in df.group_by("file_id")]
    return float(np.nanmean(vals))


PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_data_in_leaf=100,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
              verbose=-1, num_threads=0)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--max-train-days", type=int, default=80)
    a.add_argument("--rounds", type=int, default=400)
    a.add_argument("--no-submit", action="store_true")
    args = a.parse_args()
    DATA.mkdir(exist_ok=True)

    train_dir = download("train", "train")
    test_dir = download("public-test", "public_test")

    files = pl.read_parquet(train_dir / "files.parquet")
    print(files.select("symbol", "exchange", "tick_size", "lot_size", "n_rows").describe())
    fids = files["file_id"].to_list()
    random.Random(0).shuffle(fids)
    fids = fids[: args.max_train_days]

    labels = pl.read_parquet(train_dir / "labels.parquet").select("file_id", "order_id", "label")
    tr = feats_for(train_dir, "train", fids).join(labels, on=["file_id", "order_id"], how="inner")
    print("train orders", tr.height, "spoofs", int(tr["label"].sum()))

    # hold out ~20% of days for an honest score
    n_val = max(1, len(fids) // 5)
    val_f, fit_f = set(fids[:n_val]), set(fids[n_val:])
    fit = tr.filter(pl.col("file_id").is_in(list(fit_f)))
    val = tr.filter(pl.col("file_id").is_in(list(val_f)))
    dfit = lgb.Dataset(fit.select(FEATURES).to_numpy(), fit["label"].to_numpy(), feature_name=FEATURES)
    dval = lgb.Dataset(val.select(FEATURES).to_numpy(), val["label"].to_numpy(), reference=dfit)
    m = lgb.train({**PARAMS, "metric": "average_precision"}, dfit, args.rounds, valid_sets=[dval],
                  callbacks=[lgb.early_stopping(50), lgb.log_evaluation(50)])
    val = val.with_columns(pl.Series("score", m.predict(val.select(FEATURES).to_numpy())))
    best = m.best_iteration or args.rounds
    print(f"HOLD-OUT per-day AP: {per_day_ap(val, 'score'):.4f}  (best iter {best})")
    imp = sorted(zip(FEATURES, m.feature_importance("gain")), key=lambda x: -x[1])[:12]
    print("top features:", [f for f, _ in imp])

    # refit on all chosen days and save
    dall = lgb.Dataset(tr.select(FEATURES).to_numpy(), tr["label"].to_numpy(), feature_name=FEATURES)
    final = lgb.train(PARAMS, dall, best)
    final.save_model(str(MODEL))
    print("saved", MODEL)

    te = feats_for(test_dir, "public_test")
    te = te.with_columns(pl.Series("score", final.predict(te.select(FEATURES).to_numpy())))
    pred = DATA / "predictions_public.parquet"
    te.select("file_id", "order_id", "score").write_parquet(pred)
    print("wrote", pred, te.height, "rows")
    if not args.no_submit:
        r = subprocess.run(["curl", "-fsS", "-H", f"X-API-Key: {os.environ['PULSE_API_KEY']}",
                            "-F", f"file=@{pred}", f"{API}/hackathon/submissions"],
                           capture_output=True, text=True)
        print("SUBMISSION:", r.stdout or r.stderr)


if __name__ == "__main__":
    main()
