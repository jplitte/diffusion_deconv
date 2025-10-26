from __future__ import annotations
from pathlib import Path
import yaml
import pandas as pd


def load_categories(p: Path):
    s = p.suffix.lower()
    if s in {".yaml", ".yml"}:
        return yaml.safe_load(open(p, "r"))
    if s == ".parquet":
        return pd.read_parquet(p)
    if s in (".csv", ".tsv"):
        sep = "," if s == ".csv" else "\t"
        return pd.read_csv(p, sep=sep)
    raise ValueError(f"Unsupported category marker file: {p}")
