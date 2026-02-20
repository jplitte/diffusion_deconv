from __future__ import annotations
from pathlib import Path
import pandas as pd
import numpy as np
import anndata as ad


def run_celltyping_with_gene_info(
    adata: ad.AnnData,
    *,
    markers_path: str | Path,
    species: str = "human",
    n_top_markers: int = 50,
) -> ad.AnnData:
    try:
        from gene_info.classify import OnlineClassifier
    except Exception as e:
        raise SystemExit(
            "Failed to import gene_info. Install it or add to PYTHONPATH. "
            f"Original error: {e!r}"
        )

    # load markers
    mpath = Path(markers_path)
    if mpath.suffix.lower() == ".parquet":
        markers = pd.read_parquet(mpath)
    else:
        sep = "," if mpath.suffix.lower() == ".csv" else "\t"
        markers = pd.read_csv(mpath, sep=sep)
    clf = OnlineClassifier(markers)

    # cluster markers (very light stub)
    if "leiden" not in adata.obs:
        import scanpy as sc

        sc.pp.neighbors(adata, n_neighbors=15)
        sc.tl.leiden(adata, key_added="leiden")

    rows = []
    for cl, idx in adata.obs.groupby("leiden").groups.items():
        sub = adata[idx]
        X = sub.X.toarray() if hasattr(sub.X, "toarray") else np.asarray(sub.X)
        means = X.mean(axis=0)
        order = np.argsort(means)[::-1][:n_top_markers]
        genes = (
            sub.var["gene_symbol"]
            if "gene_symbol" in sub.var.columns
            else sub.var_names
        ).to_numpy()[order]
        rows += [
            {"cluster": cl, "gene_symbol": str(g)} for g in genes if isinstance(g, str)
        ]
    marker_table = pd.DataFrame(rows)

    labeled = clf.label_cluster(marker_table, species=species, top_k=2)
    cl_map = dict(zip(labeled["cluster"].astype(str), labeled["label"]))
    adata.obs["cluster_label"] = (
        adata.obs["leiden"].astype(str).map(cl_map).fillna("unlabeled")
    )

    # optional per-spot scores
    X = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
    gene_symbols = (
        adata.var["gene_symbol"].astype(str).tolist()
        if "gene_symbol" in adata.var
        else adata.var_names.astype(str).tolist()
    )
    topk = min(50, X.shape[1])
    ct_names = None
    rows = []
    for i in range(X.shape[0]):
        idx = np.argpartition(X[i], -topk)[-topk:]
        syms = [gene_symbols[j] for j in idx]
        scdf = clf.score_genes(syms, species=species)
        if scdf.empty:
            rows.append([])
            continue
        if ct_names is None:
            ct_names = scdf["cell_type_norm"].tolist()
        smap = dict(zip(scdf["cell_type_norm"], scdf["score"]))
        rows.append([smap.get(ct, 0.0) for ct in ct_names])
    if ct_names:
        S = np.zeros((adata.n_obs, len(ct_names)), dtype=np.float32)
        for i, row in enumerate(rows):
            if row:
                S[i, : len(row)] = row
        adata.obsm["ct_scores"] = S
        adata.uns["ct_scores_cols"] = ct_names

    return adata
