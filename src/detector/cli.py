"""Entry point: predict --input <folder> --output predictions.csv"""
import argparse
from pathlib import Path

import polars as pl

from detector.features import day_features, score_frame

MODEL1 = Path(__file__).with_name("model.txt")
MODEL2 = Path(__file__).with_name("model2.txt")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    a = ap.parse_args()
    m1, m2 = MODEL1.read_text(), MODEL2.read_text()
    files = pl.read_parquet(a.input / "files.parquet")
    out = []
    for row in files.iter_rows(named=True):
        day = pl.read_parquet(a.input / "features" / f"{row['file_id']}.parquet")
        f = day_features(day, row["tick_size"], row["lot_size"]).with_columns(pl.lit(row["file_id"]).alias("file_id"))
        out.append(score_frame(f, m1, m2))  # one day at a time keeps memory small
    res = pl.concat(out)
    if a.output.suffix == ".parquet":
        res.write_parquet(a.output)  # safest: ids stay strings
    else:
        res.write_csv(a.output)


if __name__ == "__main__":
    main()
