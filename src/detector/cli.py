"""Entry point: predict --input <folder> --output predictions.csv"""
import argparse
from pathlib import Path

import polars as pl

import lightgbm as lgb
import numpy as np

from detector.features import FEATURES, add_day_context, day_features

MODEL = Path(__file__).with_name("model.txt")  # v3: the model behind the final private submission


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    a = ap.parse_args()
    model = lgb.Booster(model_file=str(MODEL))
    files = pl.read_parquet(a.input / "files.parquet")
    out = []
    for row in files.iter_rows(named=True):
        day = pl.read_parquet(a.input / "features" / f"{row['file_id']}.parquet")
        f = day_features(day, row["tick_size"], row["lot_size"]).with_columns(pl.lit(row["file_id"]).alias("file_id"))
        f = add_day_context(f)  # one day at a time keeps memory small
        s = model.predict(f.select(FEATURES).to_numpy().astype(np.float32))
        out.append(f.select("file_id", "order_id").with_columns(pl.Series("score", s)))
    res = pl.concat(out)
    if a.output.suffix == ".parquet":
        res.write_parquet(a.output)  # safest: ids stay strings
    else:
        res.write_csv(a.output)


if __name__ == "__main__":
    main()
