"""Run the whole pipeline on Modal: download -> features (one container per day) -> train -> predict.

  modal run scripts/modal_run.py                    # cross-validate, train final model, predict public test
  modal run scripts/modal_run.py --submit-public    # ... and upload public predictions (unlimited, a guide only)

Needs Modal Secret "pulse" (PULSE_API_KEY). Never touches the private test submission (one shot, final).
Outputs locally: src/detector/model.txt, data/predictions_public.parquet, data/cv_report.json
"""
from __future__ import annotations

import json
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
API = "https://f-hackathon-api-f-hackathon.apps.pulse.gcp.simudyne.com"
V = "/vol"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("polars==1.*", "numpy<3", "lightgbm==4.*", "pyarrow", "requests")
    .add_local_dir(ROOT / "src" / "detector", "/root/detector")
)
vol = modal.Volume.from_name("spoof-data", create_if_missing=True)
app = modal.App("spoof-detector", image=image)
pulse = modal.Secret.from_name("pulse")


def _split_dir(name: str) -> Path:
    for cand in (Path(V) / name, Path(V) / name.replace("_", "-"), Path(V)):
        if (cand / "files.parquet").exists():
            return cand
    raise FileNotFoundError(name)


@app.function(volumes={V: vol}, secrets=[pulse], timeout=3600, cpu=2, memory=4096)
def download(route: str, name: str) -> str:
    import os, zipfile, requests
    try:
        return str(_split_dir(name))
    except FileNotFoundError:
        pass
    z = Path(V) / f"{name}.zip"
    with requests.get(f"{API}/hackathon/{route}", headers={"X-API-Key": os.environ["PULSE_API_KEY"]},
                      stream=True, timeout=600) as r:
        r.raise_for_status()
        with open(z, "wb") as fh:
            for chunk in r.iter_content(1 << 22):
                fh.write(chunk)
    zipfile.ZipFile(z).extractall(V)
    z.unlink()
    vol.commit()
    return str(_split_dir(name))


@app.function(volumes={V: vol}, timeout=1800, cpu=2, memory=12288, retries=1)
def feats(split: str, name: str, fid: str, tick: float, lot: int, version: str) -> str:
    import sys
    sys.path.insert(0, "/root")
    import polars as pl
    from detector.features import day_features
    out = Path(V) / "cache" / version / split / f"{fid}.parquet"
    if out.exists():
        return fid
    vol.reload()
    day = pl.read_parquet(_split_dir(name) / "features" / f"{fid}.parquet")
    f = day_features(day, tick, lot).with_columns(pl.lit(fid).alias("file_id"))
    out.parent.mkdir(parents=True, exist_ok=True)
    f.write_parquet(out)
    vol.commit()
    return fid


def _ap(y, s):
    import numpy as np
    if y.sum() == 0:
        return float("nan")
    o = np.argsort(-s, kind="stable")
    y = y[o]
    prec = np.cumsum(y) / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / y.sum())


def _per_day_ap(df, col="score"):
    import numpy as np
    vals = [_ap(g["label"].to_numpy(), g[col].to_numpy()) for _, g in df.group_by("file_id")]
    return float(np.nanmean(vals))


@app.function(volumes={V: vol}, timeout=7200, cpu=16, memory=65536)
def train(version: str, params: dict, rounds: int) -> dict:
    """Stage 1 (order features) and stage 2 (+ neighbours' out-of-fold stage-1 scores).
    Honest scores: 5-fold CV grouped by day, and leave-one-instrument-out for the final stage."""
    import sys
    sys.path.insert(0, "/root")
    import numpy as np
    import polars as pl
    import lightgbm as lgb
    from detector.features import FEATURES, FEATURES2, add_day_context, add_neighbour_features

    vol.reload()
    tdir = _split_dir("train")
    files = pl.read_parquet(tdir / "files.parquet")
    labels = pl.read_parquet(tdir / "labels.parquet").select("file_id", "order_id", "label")
    parts = [pl.read_parquet(Path(V) / "cache" / version / "train" / f"{fid}.parquet") for fid in files["file_id"]]
    tr = add_day_context(pl.concat(parts, how="vertical_relaxed")).join(labels, on=["file_id", "order_id"], how="inner")
    tr = tr.join(files.select("file_id", "symbol"), on="file_id")
    y = tr["label"].to_numpy()
    p = {**params, "objective": "binary", "verbose": -1, "num_threads": 16, "seed": 0}

    def fit_eval(X, names, mask_val):
        dfit = lgb.Dataset(X[~mask_val], y[~mask_val], feature_name=names, free_raw_data=False)
        dval = lgb.Dataset(X[mask_val], y[mask_val], reference=dfit)
        m = lgb.train({**p, "metric": "average_precision"}, dfit, rounds, valid_sets=[dval],
                      callbacks=[lgb.early_stopping(60, verbose=False)])
        pv = m.predict(X[mask_val])
        v = tr.filter(pl.Series(mask_val)).select("file_id", "label").with_columns(pl.Series("score", pv))
        return _per_day_ap(v), (m.best_iteration or rounds), pv

    fids = files["file_id"].to_list()
    np.random.default_rng(0).shuffle(fids)
    fold = tr["file_id"].replace_strict({f: i % 5 for i, f in enumerate(fids)}).to_numpy()

    # stage 1 with out-of-fold scores
    X1 = tr.select(FEATURES).to_numpy().astype(np.float32)
    oof = np.zeros(len(y)); s1_scores, it1 = [], []
    for k in range(5):
        sc, it, pv = fit_eval(X1, FEATURES, fold == k)
        oof[fold == k] = pv; s1_scores.append(sc); it1.append(it)
    tr = add_neighbour_features(tr.with_columns(pl.Series("s1", oof)), "s1")
    X2 = tr.select(FEATURES2).to_numpy().astype(np.float32)
    y = tr["label"].to_numpy()  # join keeps order per file, but re-read to be safe
    fold = tr["file_id"].replace_strict({f: i % 5 for i, f in enumerate(fids)}).to_numpy()

    s2_scores, it2 = [], []
    for k in range(5):
        sc, it, _ = fit_eval(X2, FEATURES2, fold == k)
        s2_scores.append(sc); it2.append(it)
    sym = tr["symbol"].to_numpy()
    inst = {s_: fit_eval(X2, FEATURES2, sym == s_)[0] for s_ in sorted(set(sym))}

    b1, b2 = int(np.median(it1)), int(np.median(it2))
    X1 = tr.select(FEATURES).to_numpy().astype(np.float32)
    m1 = lgb.train(p, lgb.Dataset(X1, y, feature_name=FEATURES), b1)
    m2 = lgb.train(p, lgb.Dataset(X2, y, feature_name=FEATURES2), b2)
    imp = sorted(zip(FEATURES2, m2.feature_importance("gain").tolist()), key=lambda x: -x[1])
    return {
        "stage1_cv_day_ap": float(np.mean(s1_scores)), "stage2_cv_day_ap": float(np.mean(s2_scores)),
        "stage2_cv_folds": s2_scores, "stage2_leave_instrument_out_ap": inst,
        "best_iter": [b1, b2], "n_orders": int(len(y)), "n_spoofs": int(y.sum()),
        "top_features": imp[:20], "model1": m1.model_to_string(), "model2": m2.model_to_string(),
    }


@app.function(volumes={V: vol}, timeout=3600, cpu=8, memory=32768)
def predict(version: str, model1: str, model2: str, split: str = "public_test") -> bytes:
    import io, sys
    sys.path.insert(0, "/root")
    import polars as pl
    from detector.features import score_frame
    vol.reload()
    d = _split_dir(split)
    files = pl.read_parquet(d / "files.parquet")
    te = pl.concat([pl.read_parquet(Path(V) / "cache" / version / split / f"{fid}.parquet")
                    for fid in files["file_id"]], how="vertical_relaxed")
    out = score_frame(te, model1, model2)
    assert out.select(pl.struct("file_id", "order_id").is_unique().all()).item(), "duplicate ids"
    assert out["score"].is_finite().all(), "non-finite scores"
    # coverage: every order with a PLACE row in every file must be scored
    for fid in files["file_id"]:
        placed = (pl.scan_parquet(d / "features" / f"{fid}.parquet").filter(pl.col("msg_type") == "PLACE")
                  .select(pl.col("order_id").n_unique()).collect().item())
        got = out.filter(pl.col("file_id") == fid).height
        assert got == placed, f"{fid}: scored {got} of {placed} placed orders"
    assert out["file_id"].n_unique() == files.height, "missing files"
    buf = io.BytesIO()
    out.write_parquet(buf)
    return buf.getvalue()


@app.function(secrets=[pulse], timeout=600)
def submit(data: bytes, private: bool = False) -> str:
    import os, requests
    route = "private-submissions" if private else "submissions"
    r = requests.post(f"{API}/hackathon/{route}", headers={"X-API-Key": os.environ["PULSE_API_KEY"]},
                      files={"file": ("predictions.parquet", data)}, timeout=600)
    return f"{r.status_code} {r.text[:500]}"


PARAMS = dict(learning_rate=0.05, num_leaves=63, min_data_in_leaf=100, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0)


@app.local_entrypoint()
def main(version: str = "v2", rounds: int = 800, submit_public: bool = False, final_private: bool = False):
    """final_private=True uses the ONE private submission. It is final and cannot be replaced."""
    import polars as pl
    import hashlib
    tag = version + "-" + hashlib.md5((ROOT / "src/detector/features.py").read_bytes()).hexdigest()[:8]
    print("feature cache tag", tag)
    splits = [("train", "train"), ("public-test", "public_test")] + ([("private-test", "private_test")] if final_private else [])
    for route, name in splits:
        print(name, "->", download.remote(route, name))

    jobs = []
    for _, split in splits:
        files = _files.remote(split)
        jobs += [(split, split, f["file_id"], f["tick_size"], f["lot_size"], tag) for f in files]
    print("feature jobs", len(jobs))
    done = list(feats.starmap(jobs))
    print("features done", len(done))

    res = train.remote(tag, PARAMS, rounds)
    m1, m2 = res.pop("model1"), res.pop("model2")
    (ROOT / "src/detector/model.txt").write_text(m1)
    (ROOT / "src/detector/model2.txt").write_text(m2)
    (ROOT / "data").mkdir(exist_ok=True)
    (ROOT / "data/cv_report.json").write_text(json.dumps({"tag": tag, "params": PARAMS, **res}, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "top_features"}, indent=2))
    print("top features:", [f for f, _ in res["top_features"]])

    pred = predict.remote(tag, m1, m2)
    (ROOT / "data/predictions_public.parquet").write_bytes(pred)
    print("predictions rows", pl.read_parquet(ROOT / "data/predictions_public.parquet").height)
    if submit_public:
        print("PUBLIC SUBMISSION:", submit.remote(pred))
    if final_private:
        priv = predict.remote(tag, m1, m2, "private_test")   # asserts 25 files + full coverage first
        (ROOT / "data/predictions_private.parquet").write_bytes(priv)
        n = pl.read_parquet(ROOT / "data/predictions_private.parquet")
        print("private rows", n.height, "files", n["file_id"].n_unique())
        print("PRIVATE SUBMISSION (final):", submit.remote(priv, True))


@app.function(volumes={V: vol}, timeout=300)
def _files(split: str) -> list[dict]:
    import polars as pl
    vol.reload()
    return pl.read_parquet(_split_dir(split) / "files.parquet").select("file_id", "tick_size", "lot_size").to_dicts()
