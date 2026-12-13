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


@app.function(volumes={V: vol}, timeout=3600, cpu=8, memory=32768)
def predict_stage1(version: str, model1: str, split: str = "public_test") -> bytes:
    """Ablation: stage-1 scores only (no episode/neighbour stage)."""
    import io, sys
    sys.path.insert(0, "/root")
    import numpy as np
    import polars as pl
    import lightgbm as lgb
    from detector.features import FEATURES, add_day_context
    vol.reload()
    files = pl.read_parquet(_split_dir(split) / "files.parquet")
    df = add_day_context(pl.concat([pl.read_parquet(Path(V) / "cache" / version / split / f"{fid}.parquet")
                                    for fid in files["file_id"]], how="vertical_relaxed"))
    s = lgb.Booster(model_str=model1).predict(df.select(FEATURES).to_numpy().astype(np.float32))
    buf = io.BytesIO()
    df.select("file_id", "order_id").with_columns(pl.Series("score", s)).write_parquet(buf)
    return buf.getvalue()


@app.local_entrypoint()
def ablate_stage1(version: str = "v2"):
    import hashlib
    tag = version + "-" + hashlib.md5((ROOT / "src/detector/features.py").read_bytes()).hexdigest()[:8]
    m1 = (ROOT / "src/detector/model.txt").read_text()
    pred = predict_stage1.remote(tag, m1)
    (ROOT / "data/predictions_public_stage1.parquet").write_bytes(pred)
    print("STAGE-1 PUBLIC SUBMISSION:", submit.remote(pred))


@app.function(volumes={V: vol}, timeout=7200, cpu=16, memory=65536)
def train1(version: str, params: dict, rounds: int) -> dict:
    """Single-stage model: 5-fold CV grouped by day, then a final fit. Returns the model and scores."""
    import sys
    sys.path.insert(0, "/root")
    import numpy as np
    import polars as pl
    import lightgbm as lgb
    from detector.features import FEATURES, add_day_context
    vol.reload()
    tdir = _split_dir("train")
    files = pl.read_parquet(tdir / "files.parquet")
    labels = pl.read_parquet(tdir / "labels.parquet").select("file_id", "order_id", "label")
    tr = add_day_context(pl.concat([pl.read_parquet(Path(V) / "cache" / version / "train" / f"{f}.parquet")
                                    for f in files["file_id"]], how="vertical_relaxed"))
    tr = tr.join(labels, on=["file_id", "order_id"], how="inner")
    X, y = tr.select(FEATURES).to_numpy().astype(np.float32), tr["label"].to_numpy()
    fids = files["file_id"].to_list()
    np.random.default_rng(0).shuffle(fids)
    fold = tr["file_id"].replace_strict({f: i % 5 for i, f in enumerate(fids)}).to_numpy()
    p = {**params, "objective": "binary", "verbose": -1, "num_threads": 16, "seed": 0}
    scores, iters = [], []
    for k in range(5):
        m = fold == k
        dfit = lgb.Dataset(X[~m], y[~m], feature_name=FEATURES)
        dval = lgb.Dataset(X[m], y[m], reference=dfit)
        b = lgb.train({**p, "metric": "average_precision"}, dfit, rounds, valid_sets=[dval],
                      callbacks=[lgb.early_stopping(60, verbose=False)])
        v = tr.filter(pl.Series(m)).select("file_id", "label").with_columns(pl.Series("score", b.predict(X[m])))
        scores.append(_per_day_ap(v)); iters.append(b.best_iteration or rounds)
    best = int(np.median(iters))
    final = lgb.train(p, lgb.Dataset(X, y, feature_name=FEATURES), best)
    imp = sorted(zip(FEATURES, final.feature_importance("gain").tolist()), key=lambda x: -x[1])
    return {"cv_day_ap": float(np.mean(scores)), "folds": scores, "best_iter": best,
            "top_features": [f for f, _ in imp[:15]], "model": final.model_to_string()}


REG = dict(learning_rate=0.05, num_leaves=31, min_data_in_leaf=400, feature_fraction=0.7,
           bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0)


@app.local_entrypoint()
def single(version: str = "v3", rounds: int = 1000, submit_public: bool = True):
    """Features -> single-stage CV -> public predictions (+ upload). Never touches the private set."""
    import hashlib
    tag = version + "-" + hashlib.md5((ROOT / "src/detector/features.py").read_bytes()).hexdigest()[:8]
    print("tag", tag)
    jobs = []
    for split in ("train", "public_test"):
        jobs += [(split, split, f["file_id"], f["tick_size"], f["lot_size"], tag) for f in _files.remote(split)]
    print("features", len(list(feats.starmap(jobs))))
    res = train1.remote(tag, REG, rounds)
    model = res.pop("model")
    out = ROOT / "data" / f"model_{tag}.txt"
    out.write_text(model)
    print(json.dumps(res, indent=1))
    pred = predict_stage1.remote(tag, model)
    (ROOT / "data" / f"predictions_public_{tag}.parquet").write_bytes(pred)
    if submit_public:
        print("PUBLIC SUBMISSION:", submit.remote(pred))


@app.function(volumes={V: vol}, timeout=600, memory=16384)
def check_coverage(split: str, data: bytes) -> str:
    """Every placed order in every file scored once, finite scores, no extra files."""
    import io
    import polars as pl
    vol.reload()
    d = _split_dir(split)
    files = pl.read_parquet(d / "files.parquet")
    out = pl.read_parquet(io.BytesIO(data))
    assert out.columns == ["file_id", "order_id", "score"], out.columns
    assert out.select(pl.struct("file_id", "order_id").is_unique().all()).item(), "duplicate ids"
    assert out["score"].is_finite().all(), "non-finite scores"
    assert set(out["file_id"].unique()) == set(files["file_id"]), "file set differs"
    for fid in files["file_id"]:
        placed = set(pl.scan_parquet(d / "features" / f"{fid}.parquet").filter(pl.col("msg_type") == "PLACE")
                     .select("order_id").unique().collect()["order_id"])
        got = set(out.filter(pl.col("file_id") == fid)["order_id"])
        assert got == placed, f"{fid}: {len(placed - got)} placed orders missing, {len(got - placed)} unknown"
    return f"OK: {files.height} files, {out.height} rows, every placed order scored once"


@app.local_entrypoint()
def private_stage1(model_file: str, go: bool = False):
    """Score the private test set with a single-stage model. Submits ONLY with --go (one shot, final)."""
    import hashlib
    tag = "v3-" + hashlib.md5((ROOT / "src/detector/features.py").read_bytes()).hexdigest()[:8]
    print("private ->", download.remote("private-test", "private_test"))
    jobs = [("private_test", "private_test", f["file_id"], f["tick_size"], f["lot_size"], tag)
            for f in _files.remote("private_test")]
    print("features", len(list(feats.starmap(jobs))))
    pred = predict_stage1.remote(tag, Path(model_file).read_text(), "private_test")
    out = ROOT / "data" / "predictions_private.parquet"
    out.write_bytes(pred)
    print(check_coverage.remote("private_test", pred))
    if go:
        print("PRIVATE SUBMISSION (final):", submit.remote(pred, True))
    else:
        print("dry run: not submitted")


@app.function(volumes={V: vol}, timeout=1800, cpu=4, memory=16384)
def cli_check(model_str: str, submitted: bytes, n: int = 3) -> str:
    """Run the `predict` code path on n private files and compare with the submitted scores."""
    import io, sys, tempfile
    sys.path.insert(0, "/root")
    import numpy as np
    import polars as pl
    from detector import cli
    d = _split_dir("private_test")
    tmp = Path(tempfile.mkdtemp())
    (tmp / "features").mkdir()
    files = pl.read_parquet(d / "files.parquet").head(n)
    files.write_parquet(tmp / "files.parquet")
    for fid in files["file_id"]:
        (tmp / "features" / f"{fid}.parquet").symlink_to(d / "features" / f"{fid}.parquet")
    cli.MODEL.write_text(model_str)
    sys.argv = ["predict", "--input", str(tmp), "--output", str(tmp / "p.parquet")]
    cli.main()
    a = pl.read_parquet(tmp / "p.parquet")
    b = pl.read_parquet(io.BytesIO(submitted)).filter(pl.col("file_id").is_in(files["file_id"]))
    j = a.join(b, on=["file_id", "order_id"], how="full", coalesce=True)
    diff = float(np.nanmax(np.abs(j["score"].to_numpy() - j["score_right"].to_numpy())))
    return f"{a.height} rows vs {b.height} submitted; max |diff| = {diff:.2e}"


@app.local_entrypoint()
def verify_cli():
    print(cli_check.remote((ROOT / "src/detector/model.txt").read_text(),
                           (ROOT / "data/predictions_private.parquet").read_bytes()))
