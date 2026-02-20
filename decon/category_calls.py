from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests
from .io import read_h5ad, write_table
from .markers import load_categories


def _score_categories(X: np.ndarray, var_names, categories) -> pd.DataFrame:
    """
    Very simple scorer: sum counts over marker lists.
    `categories` can be dict{name: [genes]} or a DataFrame with columns ['category','gene_symbol','weight'?]
    Returns DataFrame (spots x categories) with raw sums.
    """
    gene_index = {g: i for i, g in enumerate(var_names)}
    if isinstance(categories, dict):
        cats = list(categories.keys())
        M = np.zeros((X.shape[0], len(cats)), dtype=np.float32)
        for j, c in enumerate(cats):
            idx = [gene_index[g] for g in categories[c] if g in gene_index]
            if idx:
                M[:, j] = X[:, idx].sum(axis=1)
        return pd.DataFrame(M, columns=cats)
    elif isinstance(categories, pd.DataFrame):
        if not {"category", "gene_symbol"}.issubset(categories.columns):
            raise ValueError(
                "markers DataFrame must have ['category','gene_symbol'] columns"
            )
        cats = sorted(categories["category"].unique())
        M = np.zeros((X.shape[0], len(cats)), dtype=np.float32)
        for j, c in enumerate(cats):
            genes = categories.loc[categories["category"] == c, "gene_symbol"]
            idx = [gene_index[g] for g in genes if g in gene_index]
            if idx:
                M[:, j] = X[:, idx].sum(axis=1)
        return pd.DataFrame(M, columns=cats)
    else:
        raise ValueError("Unsupported categories type")


def category_calls_main(
    in_h5ad: Path, markers: Path, out_csv: Path | None, fdr: float = 0.05
):
    adata = read_h5ad(in_h5ad)
    # prefer cleaned layer if present
    X = adata.layers.get("X_clean", adata.X)
    X = X.A if hasattr(X, "A") else X
    X = np.asarray(X, dtype=np.float32)
    var_names = adata.var_names.astype(str).to_list()

    cat_def = load_categories(markers)
    scores = _score_categories(X, var_names, cat_def)  # spots x categories

    # naive p-values via permutation on total counts (stub)
    totals = X.sum(axis=1, keepdims=True)
    pvals = (1.0 / (scores + 1.0)) * (
        totals / (totals.mean() + 1e-6)
    )  # placeholder heuristic
    pvals = np.minimum(pvals, 1.0)

    # FDR per category
    qvals = np.vstack(
        [multipletests(pvals[:, j], method="fdr_bh")[1] for j in range(scores.shape[1])]
    ).T
    labels = scores.columns.to_numpy()
    top_idx = scores.values.argmax(axis=1)
    top_label = labels[top_idx]
    top_q = qvals[np.arange(qvals.shape[0]), top_idx]

    # store to obs & obsm
    adata.obs["category_label"] = top_label
    adata.obs["category_q"] = top_q
    adata.obsm["category_scores"] = scores.values
    adata.uns["category_scores_cols"] = list(scores.columns)

    if out_csv:
        df = adata.obs[["category_label", "category_q"]].copy()
        df.to_csv(out_csv, index=True)

    # no write-back here (we don't take a path), CLI just emits CSV if requested
