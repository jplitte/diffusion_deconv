from __future__ import annotations
from pathlib import Path
import anndata as ad
import pandas as pd


def read_h5ad(p: Path) -> ad.AnnData:
    return ad.read_h5ad(str(p))


def write_h5ad(adata: ad.AnnData, p: Path) -> None:
    adata.write_h5ad(str(p))


def read_table(p: Path) -> pd.DataFrame:
    s = p.suffix.lower()
    if s == ".parquet":
        return pd.read_parquet(p)
    if s == ".csv":
        return pd.read_csv(p)
    if s in (".tsv", ".txt"):
        return pd.read_csv(p, sep="\t")
    raise ValueError(f"Unsupported table: {p}")


def write_table(df, p: Path) -> None:
    s = p.suffix.lower()
    if s == ".parquet":
        df.to_parquet(p, index=False)
    elif s == ".csv":
        df.to_csv(p, index=False)
    elif s in (".tsv", ".txt"):
        df.to_csv(p, sep="\t", index=False)
    else:
        raise ValueError(f"Unsupported table: {p}")
