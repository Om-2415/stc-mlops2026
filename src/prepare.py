"""Split the raw AI4I data into train and test sets (stratified on Machine failure).

usage: python src/prepare.py   ->  data/processed/train.csv, data/processed/test.csv

The processed files keep the raw columns (UDI, Product ID, Type letter, sensors) and drop only the
leaky failure-mode columns. All feature engineering happens inside the model pipeline
(src/features.py), so the registered model can score raw rows from the plant.
"""
import pathlib
import sys

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features import LEAKY, TARGET  # noqa: E402

RAW = ROOT / "data" / "raw" / "ai4i2020.csv"
OUT = ROOT / "data" / "processed"


def prepare(raw_path=RAW, out_dir=OUT):
    p = yaml.safe_load((ROOT / "params.yaml").read_text())["prepare"]
    df = pd.read_csv(raw_path, encoding="utf-8-sig").drop(columns=LEAKY)
    train, test = train_test_split(df, test_size=p["test_size"], random_state=p["seed"], stratify=df[TARGET])
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train.to_csv(out_dir / "train.csv", index=False)
    test.to_csv(out_dir / "test.csv", index=False)
    print(f"train={len(train)} test={len(test)} failure rate={df[TARGET].mean():.3%}")
    return out_dir


if __name__ == "__main__":
    prepare()
