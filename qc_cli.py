#!/usr/bin/env python3
# qc_cli.py
"""
Xenotranscriptome QC & Analysis – one-stop CLI for pig/human datasets stored in AnnData (.h5ad)

Subcommands (run `-h` on each for details):

Probabilities / distributions
-----------------------------
  probs             : p(pig) vs p(human) scatter+hexbin (+ optional violins by cell_type)
  entropy           : compute & plot species-entropy histogram and UMAP coloring (if UMAP exists)
  mixing            : neighborhood species-mixing score distribution (requires neighbors/graph)

Expression-level checks
-----------------------
  umi_scatter       : human vs pig UMI scatter colored by p(human)
  complexity        : log10(UMI/gene) vs species probability
  genes_hexbin      : hexbin of detected pig vs human genes per cell
  gene_curve        : detected genes vs UMIs curve per species

Marker & embedding sanity
-------------------------
  markers           : marker heatmap sorted by p(human) (needs uns['markers'] or --markers file)
  cluster_entropy   : cluster-level entropy boxplots (e.g., by obs['leiden'])
  umap_probs        : color UMAP by provided probability columns (reuses existing X_umap)

Compositional
-------------
  ternary           : ternary plot of p_human / p_pig / p_other (requires python-ternary)

Ortholog audits
---------------
  ortholog_scatter  : pig vs human ortholog expression scatter by cell type (needs var['ortholog_id'])
  confusion         : gene-level confusion heatmap for cross-map culprits (needs ortholog mapping)

Ambient / artifacts / lanes
---------------------------
  ambient_compare   : pre/post decontam shifts (needs layers['raw'] and current X)
  doublet_overlay   : overlay doublet scores vs species probabilities (obs['doublet_score'])
  lanes             : lane/library summaries of species probabilities (obs['lane'] or ['library_id'])

QC regressions
--------------
  qc_regress        : regress p(human) on QC metrics, scatter residuals (needs sklearn)

Wordmap
-------
  wordmap           : cell-type text cloud: size = mean probability, color = broad type, position = centroid
"""

from __future__ import annotations
import argparse, sys, json, math, pathlib
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib.pyplot as plt

# --------- Optional deps ---------
try:
    from adjustText import adjust_text

    _HAS_ADJUST = True
except Exception:
    _HAS_ADJUST = False

try:
    import ternary  # python-ternary

    _HAS_TERNARY = True
except Exception:
    _HAS_TERNARY = False

try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    _HAS_SK = True
except Exception:
    _HAS_SK = False


# =========================
# Helpers / derived metrics
# =========================
def ensure_cols(df: pd.DataFrame, cols: Sequence[str], where: str = "obs") -> List[str]:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        print(f"[warn] Missing {where} columns: {missing}", file=sys.stderr)
    return missing


def load_adata(path: str):
    print(f"[xeno_qc] Reading {path} ...", file=sys.stderr)
    ad = sc.read_h5ad(path)
    return ad


def ensure_output(outdir: Optional[str]) -> Optional[pathlib.Path]:
    if not outdir:
        return None
    p = pathlib.Path(outdir)
    p.mkdir(parents=True, exist_ok=True)
    return p


def savefig(outdir: Optional[pathlib.Path], fname: str, tight=True):
    if outdir:
        fp = outdir / fname
        if tight:
            plt.tight_layout()
        plt.savefig(fp, dpi=300)
        print(f"[xeno_qc] saved: {fp}", file=sys.stderr)


def compute_species_entropy(
    adata, prob_cols=("p_human", "p_pig"), out_col="species_entropy"
):
    miss = ensure_cols(adata.obs, list(prob_cols), "obs")
    if miss:
        return None
    P = np.clip(adata.obs.loc[:, prob_cols].to_numpy(float), 1e-12, 1.0)
    P = P / P.sum(axis=1, keepdims=True)
    H = -(P * np.log(P)).sum(axis=1)
    adata.obs[out_col] = H
    return H


def add_species_counts_from_var(adata, species_col="species"):
    if species_col not in adata.var:
        raise ValueError(f"Need var['{species_col}'] to compute per-species counts.")
    import scipy.sparse as sp

    X = adata.X.tocsr() if sp.issparse(adata.X) else adata.X
    for spc in ["human", "pig"]:
        mask = adata.var[species_col].values == spc
        Ms = X[:, mask]
        if sp.issparse(Ms):
            sums = np.asarray(Ms.sum(axis=1)).ravel()
            nz = np.diff(Ms.tocsr().indptr)
        else:
            sums = Ms.sum(axis=1)
            nz = (Ms > 0).sum(axis=1)
        adata.obs.setdefault(f"total_{spc}_umis", sums)
        adata.obs.setdefault(f"{spc}_genes", nz)


# ======================
# Subcommand: probs
# ======================
def cmd_probs(args):
    ad = load_adata(args.h5ad)
    miss = ensure_cols(ad.obs, ["p_human", "p_pig"], "obs")
    if miss:
        sys.exit(1)

    x = ad.obs["p_pig"].to_numpy(float)
    y = ad.obs["p_human"].to_numpy(float)

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    sc1 = ax[0].scatter(x, y, s=4, alpha=0.6)
    ax[0].set_xlabel("p(pig)")
    ax[0].set_ylabel("p(human)")
    ax[0].set_title("Species probability scatter")

    hb = ax[1].hexbin(x, y, gridsize=args.gridsize, bins="log")
    ax[1].set_xlabel("p(pig)")
    ax[1].set_ylabel("p(human)")
    ax[1].set_title("Species prob hexbin (log density)")
    plt.colorbar(hb, ax=ax[1], label="log10(count)")
    savefig(ensure_output(args.outdir), "probs.png")
    plt.show(block=False)

    if args.violin and ("cell_type" in ad.obs):
        sc.pl.violin(
            ad,
            keys="p_human",
            groupby="cell_type",
            rotation=45,
            stripplot=True,
            jitter=0.2,
            show=True,
        )
        if args.outdir:
            savefig(pathlib.Path(args.outdir), "p_human_by_celltype.png")


# ======================
# Subcommand: entropy
# ======================
def cmd_entropy(args):
    ad = load_adata(args.h5ad)
    compute_species_entropy(ad)
    ad.obs["species_entropy"].hist(bins=50)
    plt.xlabel("species entropy")
    plt.ylabel("cells")
    plt.title("Species entropy histogram")
    savefig(ensure_output(args.outdir), "entropy_hist.png")
    plt.show(block=False)

    if "X_umap" in ad.obsm:
        sc.pl.umap(ad, color="species_entropy", cmap="viridis")
        if args.outdir:
            savefig(pathlib.Path(args.outdir), "umap_entropy.png")


# ======================
# Subcommand: mixing
# ======================
def cmd_mixing(args):
    ad = load_adata(args.h5ad)
    for k in ["p_human", "p_pig"]:
        if k not in ad.obs:
            sys.exit("[err] need p_human/p_pig in obs")
    if "neighbors" not in ad.uns or "connectivities" not in ad.obsp:
        print("[info] computing neighbors (n_neighbors=15) ...", file=sys.stderr)
        sc.pp.neighbors(
            ad, n_neighbors=15, use_rep="X_pca" if "X_pca" in ad.obsm else None
        )
    C = ad.obsp["connectivities"].tocsr()
    ph = ad.obs["p_human"].to_numpy(float)
    pp = ad.obs["p_pig"].to_numpy(float)

    # define hard species for mixing
    hard = np.where(ph > pp, 1, 0)
    neigh_mismatch = []
    indptr, indices = C.indptr, C.indices
    for i in range(C.shape[0]):
        nb = indices[indptr[i] : indptr[i + 1]]
        if len(nb) == 0:
            neigh_mismatch.append(0.0)
            continue
        neigh_mismatch.append((hard[nb] != hard[i]).mean())
    ad.obs["species_mixing"] = neigh_mismatch

    ad.obs["species_mixing"].hist(bins=50)
    plt.xlabel("neighbor species mismatch fraction")
    plt.ylabel("cells")
    plt.title("Species mixing score")
    savefig(ensure_output(args.outdir), "mixing_hist.png")
    plt.show(block=False)


# ======================
# Subcommand: umi_scatter
# ======================
def cmd_umi_scatter(args):
    ad = load_adata(args.h5ad)
    for c in ["total_human_umis", "total_pig_umis", "p_human"]:
        if c not in ad.obs:
            print(f"[info] deriving {c} from var['species'] and X", file=sys.stderr)
    if "total_human_umis" not in ad.obs or "total_pig_umis" not in ad.obs:
        add_species_counts_from_var(ad)
    x = ad.obs["total_pig_umis"].to_numpy(float)
    y = ad.obs["total_human_umis"].to_numpy(float)
    if args.log:
        x = np.log10(x + 1.0)
        y = np.log10(y + 1.0)
        xlabel, ylabel = "log10(pig UMIs+1)", "log10(human UMIs+1)"
    else:
        xlabel, ylabel = "pig UMIs", "human UMIs"
    c = ad.obs["p_human"].to_numpy(float)
    plt.figure(figsize=(5, 5))
    sc1 = plt.scatter(x, y, s=4, c=c, alpha=0.7)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title("UMI scatter colored by p(human)")
    cb = plt.colorbar(sc1)
    cb.set_label("p(human)")
    savefig(ensure_output(args.outdir), "umi_scatter.png")
    plt.show(block=False)


# ======================
# Subcommand: complexity
# ======================
def cmd_complexity(args):
    ad = load_adata(args.h5ad)
    # compute per-species ratios if missing
    for spc in ["human", "pig"]:
        umis, genes = f"total_{spc}_umis", f"{spc}_genes"
        if umis not in ad.obs or genes not in ad.obs:
            add_species_counts_from_var(ad)
        ratio = f"{spc}_umi_per_gene"
        if ratio not in ad.obs:
            u = ad.obs[umis].to_numpy(float)
            g = np.maximum(ad.obs[genes].to_numpy(float), 1.0)
            ad.obs[ratio] = u / g

    for spc, prob in [("human", "p_human"), ("pig", "p_pig")]:
        if prob not in ad.obs:
            continue
        x = ad.obs[prob].to_numpy(float)
        y = np.log10(ad.obs[f"{spc}_umi_per_gene"].to_numpy(float) + 1.0)
        plt.figure(figsize=(5, 4))
        plt.scatter(x, y, s=4, alpha=0.6)
        plt.xlabel(prob)
        plt.ylabel(f"log10({spc}_UMI/gene + 1)")
        plt.title(f"Complexity vs {prob}")
        savefig(ensure_output(args.outdir), f"complexity_{spc}.png")
    plt.show(block=False)


# ======================
# Subcommand: genes_hexbin
# ======================
def cmd_genes_hexbin(args):
    ad = load_adata(args.h5ad)
    for c in ["pig_genes", "human_genes"]:
        if c not in ad.obs:
            add_species_counts_from_var(ad)
    x = ad.obs["pig_genes"].to_numpy(float)
    y = ad.obs["human_genes"].to_numpy(float)
    plt.figure(figsize=(5, 5))
    hb = plt.hexbin(x, y, gridsize=args.gridsize, bins="log")
    plt.xlabel("Pig detected genes")
    plt.ylabel("Human detected genes")
    plt.title("Detected genes per cell (hexbin, log density)")
    plt.colorbar(hb, label="log10(count)")
    savefig(ensure_output(args.outdir), "genes_hexbin.png")
    plt.show(block=False)


# ======================
# Subcommand: gene_curve
# ======================
def cmd_gene_curve(args):
    ad = load_adata(args.h5ad)
    for c in ["total_human_umis", "total_pig_umis", "human_genes", "pig_genes"]:
        if c not in ad.obs:
            add_species_counts_from_var(ad)
    plt.figure(figsize=(10, 4))
    for i, (spc, u_col, g_col) in enumerate(
        [
            ("pig", "total_pig_umis", "pig_genes"),
            ("human", "total_human_umis", "human_genes"),
        ],
        1,
    ):
        ax = plt.subplot(1, 2, i)
        u = ad.obs[u_col].to_numpy(float)
        g = ad.obs[g_col].to_numpy(float)
        ax.scatter(np.log10(u + 1), g, s=3, alpha=0.3)
        ax.set_xlabel(f"log10({spc} UMIs+1)")
        ax.set_ylabel(f"{spc} detected genes")
        ax.set_title(f"{spc}: genes vs UMIs")
    savefig(ensure_output(args.outdir), "gene_detection_curves.png")
    plt.show(block=False)


# ======================
# Subcommand: markers
# ======================
def load_markers_from_uns_or_file(ad, path: Optional[str]):
    if path:
        with open(path, "r") as f:
            if path.endswith(".json"):
                return json.load(f)
            else:
                # simple YAML-less parser: key: gene1,gene2
                d = {}
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    k, v = line.split(":")
                    d[k.strip()] = [g.strip() for g in v.split(",") if g.strip()]
                return d
    if "markers" in ad.uns:
        return ad.uns["markers"]
    return None


def cmd_markers(args):
    ad = load_adata(args.h5ad)
    markers = load_markers_from_uns_or_file(ad, args.markers)
    if not markers:
        sys.exit("[err] provide markers via --markers or adata.uns['markers']")
    prob_col = args.prob
    if prob_col not in ad.obs:
        sys.exit(f"[err] need obs['{prob_col}']")

    present = [g for gs in markers.values() for g in gs if g in ad.var_names]
    if not present:
        sys.exit("[err] none of the marker genes found in var_names")
    # order cells by probability, subsample columns for speed
    order = np.argsort(ad.obs[prob_col].to_numpy())
    if len(order) > args.max_cells:
        order = np.linspace(0, len(order) - 1, args.max_cells).astype(int)
    ad_sub = ad[order, present].copy()

    sc.pl.matrixplot(
        ad_sub,
        var_names=present,
        standard_scale="var",
        swap_axes=True,
        cmap="viridis",
        dendrogram=False,
        show=True,
    )
    savefig(ensure_output(args.outdir), "markers_matrixplot.png")


# ======================
# Subcommand: cluster_entropy
# ======================
def cmd_cluster_entropy(args):
    ad = load_adata(args.h5ad)
    compute_species_entropy(ad)
    if args.cluster not in ad.obs:
        sys.exit(f"[err] need obs['{args.cluster}']")
    df = ad.obs[[args.cluster, "species_entropy"]].copy()
    ax = df.boxplot(by=args.cluster, column="species_entropy", rot=45, figsize=(10, 4))
    plt.suptitle("")
    plt.title(f"Species entropy by {args.cluster}")
    plt.xlabel(args.cluster)
    plt.ylabel("entropy")
    savefig(ensure_output(args.outdir), "cluster_entropy.png")
    plt.show(block=False)


# ======================
# Subcommand: umap_probs
# ======================
def cmd_umap_probs(args):
    ad = load_adata(args.h5ad)
    if "X_umap" not in ad.obsm:
        print("[info] computing a quick UMAP ...", file=sys.stderr)
        sc.pp.normalize_total(ad)
        sc.pp.log1p(ad)
        sc.pp.highly_variable_genes(ad, n_top_genes=3000, subset=True)
        sc.pp.scale(ad, max_value=10)
        sc.tl.pca(ad, n_comps=30)
        sc.pp.neighbors(ad, n_neighbors=15, n_pcs=30)
        sc.tl.umap(ad)
    for c in args.cols:
        if c in ad.obs:
            sc.pl.umap(ad, color=c, cmap="viridis", show=True)
            if args.outdir:
                savefig(pathlib.Path(args.outdir), f"umap_{c}.png")


# ======================
# Subcommand: ternary
# ======================
def cmd_ternary(args):
    if not _HAS_TERNARY:
        sys.exit(
            "[err] install python-ternary for this plot: pip install python-ternary"
        )
    ad = load_adata(args.h5ad)
    for c in ["p_human", "p_pig", args.other]:
        if c not in ad.obs:
            sys.exit(f"[err] need obs['{c}']")
    pts = ad.obs[["p_human", "p_pig", args.other]].to_numpy(float)
    pts = pts / np.clip(pts.sum(axis=1, keepdims=True), 1e-12, None)

    fig, tax = ternary.figure(scale=1.0)
    tax.boundary()
    tax.gridlines(color="grey", multiple=0.1)
    tax.scatter(pts, marker="o", s=4, alpha=0.4)
    tax.left_axis_label("p_pig")
    tax.right_axis_label(args.other)
    tax.bottom_axis_label("p_human")
    tax.ticks(axis="lbr", multiple=0.2, linewidth=1, offset=0.02)
    tax.set_title("Ternary species composition")
    tax.clear_matplotlib_ticks()
    if args.outdir:
        fp = pathlib.Path(args.outdir) / "ternary.png"
        fig.savefig(fp, dpi=300)
        print(f"[xeno_qc] saved: {fp}", file=sys.stderr)
    plt.show(block=False)


# ======================
# Subcommand: ortholog_scatter
# ======================
def cmd_ortholog_scatter(args):
    ad = load_adata(args.h5ad)
    for c in ["species"]:
        if c not in ad.var:
            sys.exit("[err] need var['species'] for gene species")
    if "ortholog_id" not in ad.var:
        sys.exit("[err] need var['ortholog_id'] for 1:1 mapping")
    # build per-cell mean expression on ortholog pairs
    human_mask = ad.var["species"].values == "human"
    pig_mask = ad.var["species"].values == "pig"
    df = pd.DataFrame(
        {
            "ortholog_id": ad.var["ortholog_id"].astype(str),
            "is_human": human_mask,
            "is_pig": pig_mask,
        },
        index=ad.var_names,
    )
    h = df[df.is_human]
    p = df[df.is_pig]
    # intersect ortholog ids present in both
    common = np.intersect1d(h["ortholog_id"].values, p["ortholog_id"].values)
    h_keep = h[h.ortholog_id.isin(common)]
    p_keep = p[p.ortholog_id.isin(common)]
    # build expression matrices
    import scipy.sparse as sp

    X = ad.X.tocsr() if sp.issparse(ad.X) else ad.X
    H = X[:, ad.var_names.get_indexer(h_keep.index)]
    P = X[:, ad.var_names.get_indexer(p_keep.index)]
    # mean expression per cell for each set (simple proxy)
    he = np.asarray(H.mean(axis=1)).ravel()
    pe = np.asarray(P.mean(axis=1)).ravel()
    plt.figure(figsize=(5, 5))
    plt.scatter(np.log1p(pe), np.log1p(he), s=3, alpha=0.3)
    plt.xlabel("log1p(mean pig ortholog expr)")
    plt.ylabel("log1p(mean human ortholog expr)")
    plt.title("Ortholog expression symmetry (per cell)")
    savefig(ensure_output(args.outdir), "ortholog_scatter.png")
    plt.show(block=False)


# ======================
# Subcommand: confusion
# ======================
def cmd_confusion(args):
    ad = load_adata(args.h5ad)
    for c in ["species", "ortholog_id"]:
        if c not in ad.var:
            sys.exit(f"[err] need var['{c}']")
    # build gene-level summary: fraction of total expression attributed to human vs pig for each ortholog pair
    df = pd.DataFrame(
        {
            "ortholog_id": ad.var["ortholog_id"].astype(str),
            "species": ad.var["species"].astype(str),
        },
        index=ad.var_names,
    )
    groups = df.groupby(["ortholog_id", "species"]).size().unstack(fill_value=0)
    # simple “confusion” proxy: count of pairs where both sides have expression in many cells
    # (for brevity we use detection frequency; could use summed counts if desired)
    import scipy.sparse as sp

    X = ad.X.tocsr() if sp.issparse(ad.X) else ad.X
    det = (X > 0).astype(int) if sp.issparse(X) else (X > 0).astype(int)
    # detection frequency per gene
    if sp.issparse(det):
        freq = np.asarray(det.sum(axis=0)).ravel() / det.shape[0]
    else:
        freq = det.sum(axis=0) / det.shape[0]
    freq_s = pd.Series(freq, index=ad.var_names)
    df["det_freq"] = freq_s
    pivot = df.pivot_table(
        index="ortholog_id", columns="species", values="det_freq", aggfunc="mean"
    ).fillna(0.0)
    # heatmap of pig vs human detection frequency on ortholog pairs
    plt.figure(figsize=(5, 4))
    plt.hexbin(
        pivot.get("pig", pd.Series()).to_numpy(float),
        pivot.get("human", pd.Series()).to_numpy(float),
        gridsize=40,
        bins="log",
    )
    plt.xlabel("pig detection freq (ortholog avg)")
    plt.ylabel("human detection freq (ortholog avg)")
    plt.title("Ortholog confusion heatmap (detection frequency)")
    plt.colorbar(label="log10(count)")
    savefig(ensure_output(args.outdir), "ortholog_confusion.png")
    plt.show(block=False)


# ======================
# Subcommand: ambient_compare
# ======================
def cmd_ambient_compare(args):
    ad = load_adata(args.h5ad)
    if "raw" not in ad.layers:
        sys.exit("[err] need layers['raw'] for pre-decontam comparison")
    pre = ad.copy()
    pre.X = pre.layers["raw"]

    for label, A in [("pre", pre), ("post", ad)]:
        if "total_human_umis" not in A.obs or "total_pig_umis" not in A.obs:
            add_species_counts_from_var(A)
        compute_species_entropy(A)
        A.obs[f"{label}_human_frac"] = A.obs["total_human_umis"] / np.clip(
            A.obs["total_human_umis"] + A.obs["total_pig_umis"], 1e-12, None
        )

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].hist(pre.obs["species_entropy"], bins=50, alpha=0.6, label="pre")
    ax[0].hist(ad.obs["species_entropy"], bins=50, alpha=0.6, label="post")
    ax[0].set_title("Entropy shift pre→post")
    ax[0].legend()

    ax[1].hist(pre.obs["pre_human_frac"], bins=50, alpha=0.6, label="pre")
    ax[1].hist(ad.obs["post_human_frac"], bins=50, alpha=0.6, label="post")
    ax[1].set_title("Human fraction shift pre→post")
    ax[1].legend()
    savefig(ensure_output(args.outdir), "ambient_compare.png")
    plt.show(block=False)


# ======================
# Subcommand: doublet_overlay
# ======================
def cmd_doublet_overlay(args):
    ad = load_adata(args.h5ad)
    if "doublet_score" not in ad.obs:
        sys.exit("[err] need obs['doublet_score']")
    if "p_human" not in ad.obs:
        sys.exit("[err] need obs['p_human']")
    x = ad.obs["doublet_score"].to_numpy(float)
    y = ad.obs["p_human"].to_numpy(float)
    plt.figure(figsize=(5, 4))
    plt.scatter(x, y, s=4, alpha=0.4)
    plt.xlabel("doublet_score")
    plt.ylabel("p(human)")
    plt.title("Doublet score vs species probability")
    savefig(ensure_output(args.outdir), "doublet_overlay.png")
    plt.show(block=False)


# ======================
# Subcommand: lanes
# ======================
def cmd_lanes(args):
    ad = load_adata(args.h5ad)
    key = (
        "lane"
        if "lane" in ad.obs
        else ("library_id" if "library_id" in ad.obs else None)
    )
    if key is None:
        sys.exit("[err] need obs['lane'] or obs['library_id']")
    cols = [c for c in ["p_human", "p_pig"] if c in ad.obs]
    if not cols:
        sys.exit("[err] need p_human/p_pig in obs")
    df = ad.obs[[key, *cols]].copy()
    means = df.groupby(key).mean(numeric_only=True)
    ax = means.plot(kind="bar", figsize=(8, 4))
    ax.set_ylabel("mean probability")
    ax.set_title(f"Species probabilities by {key}")
    savefig(ensure_output(args.outdir), f"lanes_{key}.png")
    plt.show(block=False)


# ======================
# Subcommand: qc_regress
# ======================
def cmd_qc_regress(args):
    if not _HAS_SK:
        sys.exit("[err] install scikit-learn to run qc_regress")
    ad = load_adata(args.h5ad)
    needed = ["p_human", "n_genes", "total_counts", "pct_counts_mt"]
    miss = ensure_cols(ad.obs, needed, "obs")
    if miss:
        sys.exit(1)
    X = ad.obs[["n_genes", "total_counts", "pct_counts_mt"]].to_numpy(float)
    y = ad.obs["p_human"].to_numpy(float)
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)
    lr = LogisticRegression(max_iter=1000)
    # clamp y into {0,1} bins with midpoint (you can switch to linear regression if you prefer)
    yb = (y > 0.5).astype(int)
    lr.fit(Xs, yb)
    probs = lr.predict_proba(Xs)[:, 1]
    resid = y - probs
    plt.figure(figsize=(5, 4))
    plt.scatter(probs, resid, s=4, alpha=0.4)
    plt.axhline(0, ls="--", lw=1, c="k")
    plt.xlabel("predicted p(human) from QC")
    plt.ylabel("residual")
    plt.title("QC-driven expected p(human) vs residual")
    savefig(ensure_output(args.outdir), "qc_regress_residuals.png")
    plt.show(block=False)


# ======================
# Subcommand: wordmap
# ======================
def cmd_wordmap(args):
    ad = load_adata(args.h5ad)
    key = args.probs_key
    if key not in ad.obsm:
        sys.exit(f"[err] need obsm['{key}'] as a pandas DataFrame (columns=cell types)")
    P = ad.obsm[key]
    if isinstance(P, np.ndarray):
        sys.exit("[err] obsm celltype_probs must be a DataFrame with named columns.")
    celltypes = list(P.columns)
    assign_col = args.assign_col
    if assign_col not in ad.obs:
        argmax_idx = np.asarray(P.values).argmax(axis=1)
        ad.obs[assign_col] = [celltypes[i] for i in argmax_idx]

    if "X_umap" in ad.obsm:
        X2 = ad.obsm["X_umap"]
        xlab, ylab = "UMAP-1", "UMAP-2"
    elif "X_pca" in ad.obsm:
        X2 = ad.obsm["X_pca"][:, :2]
        xlab, ylab = "PC1", "PC2"
    else:
        sys.exit("[err] need X_umap or X_pca")

    df = ad.obs.copy()
    df["_x"] = np.asarray(X2)[:, 0]
    df["_y"] = np.asarray(X2)[:, 1]

    # size metric
    sizes, counts = {}, {}
    for ct in celltypes:
        p_ct = P[ct].to_numpy(float)
        if args.mode == "assigned_mean":
            m = (ad.obs[assign_col] == ct).to_numpy()
            sizes[ct] = p_ct[m].mean() if m.any() else 0.0
            counts[ct] = int(m.sum())
        else:
            sizes[ct] = p_ct.mean()
            counts[ct] = int((ad.obs[assign_col] == ct).sum())
    keep = [
        ct for ct in celltypes if counts.get(ct, 0) >= args.min_cells and sizes[ct] > 0
    ]

    vals = np.array([sizes[ct] for ct in keep]) if keep else np.array([0.0])
    if vals.max() == vals.min():
        scaled = np.full_like(vals, (args.min_font + args.max_font) / 2.0)
    else:
        scaled = args.min_font + (vals - vals.min()) / (vals.max() - vals.min()) * (
            args.max_font - args.min_font
        )

    # centroids
    rng = np.random.default_rng(args.seed)
    centroids = {}
    for ct in keep:
        m = (ad.obs[assign_col] == ct).to_numpy()
        if m.any():
            cx, cy = float(df.loc[m, "_x"].mean()), float(df.loc[m, "_y"].mean())
        else:
            w = P[ct].to_numpy(float)
            w = w / (w.sum() + 1e-12)
            cx = float((w * df["_x"].to_numpy()).sum())
            cy = float((w * df["_y"].to_numpy()).sum())
        centroids[ct] = (cx, cy)

    # broad colors
    broad_map = None
    if args.broad_map:
        with open(args.broad_map, "r") as f:
            broad_map = json.load(f)  # {"CD4 T": "immune", ...}
    else:
        broad_map = {ct: ct.split("/")[0].split()[0] for ct in keep}
    broad_types = sorted({broad_map.get(ct, "other") for ct in keep})
    cmap = plt.get_cmap("tab20")
    palette = {
        bt: cmap(i / max(1, len(broad_types))) for i, bt in enumerate(broad_types)
    }
    colors = [palette.get(broad_map.get(ct, "other"), "gray") for ct in keep]

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(df["_x"], df["_y"], s=2, alpha=0.05, color="k")
    texts = []
    for ct, fs, col in zip(keep, scaled, colors):
        x, y = centroids[ct]
        x += rng.normal(0, 0.01)
        y += rng.normal(0, 0.01)
        t = ax.text(
            x,
            y,
            ct,
            fontsize=float(fs),
            color=col,
            alpha=args.alpha,
            ha="center",
            va="center",
        )
        texts.append(t)
    if _HAS_ADJUST:
        adjust_text(texts, ax=ax, arrowprops=dict(arrowstyle="-", lw=0.5, alpha=0.3))
    from matplotlib.lines import Line2D

    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=palette[bt],
            label=bt,
            markersize=8,
        )
        for bt in broad_types
    ]
    ax.legend(handles=handles, title="Broad type", loc="best", frameon=False)
    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)
    ax.set_title(f"Cell-type wordmap (size={args.mode.replace('_', ' ')})")
    savefig(ensure_output(args.outdir), "wordmap.png")
    plt.show(block=False)


# ======================
# Argparse / main
# ======================
def main():
    p = argparse.ArgumentParser(
        prog="xeno_qc_cli", description="Xeno QC & analysis CLI (AnnData-based)"
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    # probs
    sp = sub.add_parser("probs", help="p(pig) vs p(human) scatter + hexbin")
    sp.add_argument("--h5ad", required=True)
    sp.add_argument("--gridsize", type=int, default=40)
    sp.add_argument(
        "--violin",
        action="store_true",
        help="also plot p(human) violins by cell_type if present",
    )
    sp.add_argument("--outdir")
    sp.set_defaults(func=cmd_probs)

    # entropy
    sp = sub.add_parser("entropy", help="species entropy histogram (+UMAP if present)")
    sp.add_argument("--h5ad", required=True)
    sp.add_argument("--outdir")
    sp.set_defaults(func=cmd_entropy)

    # mixing
    sp = sub.add_parser(
        "mixing",
        help="neighbor species-mixing scores (requires neighbors or computes them)",
    )
    sp.add_argument("--h5ad", required=True)
    sp.add_argument("--outdir")
    sp.set_defaults(func=cmd_mixing)

    # umi_scatter
    sp = sub.add_parser(
        "umi_scatter", help="human vs pig UMI scatter colored by p(human)"
    )
    sp.add_argument("--h5ad", required=True)
    sp.add_argument("--log", action="store_true", help="use log10(UMI+1) axes")
    sp.add_argument("--outdir")
    sp.set_defaults(func=cmd_umi_scatter)

    # complexity
    sp = sub.add_parser("complexity", help="log10(UMI/gene) vs species probability")
    sp.add_argument("--h5ad", required=True)
    sp.add_argument("--outdir")
    sp.set_defaults(func=cmd_complexity)

    # genes_hexbin
    sp = sub.add_parser(
        "genes_hexbin", help="hexbin of detected pig vs human genes per cell"
    )
    sp.add_argument("--h5ad", required=True)
    sp.add_argument("--gridsize", type=int, default=50)
    sp.add_argument("--outdir")
    sp.set_defaults(func=cmd_genes_hexbin)

    # gene_curve
    sp = sub.add_parser("gene_curve", help="detected genes vs UMIs per species")
    sp.add_argument("--h5ad", required=True)
    sp.add_argument("--outdir")
    sp.set_defaults(func=cmd_gene_curve)

    # markers
    sp = sub.add_parser("markers", help="marker matrixplot sorted by p(human)")
    sp.add_argument("--h5ad", required=True)
    sp.add_argument(
        "--markers",
        help="markers file (.json or simple key: a,b,c lines) else uses uns['markers']",
    )
    sp.add_argument("--prob", default="p_human")
    sp.add_argument("--max-cells", type=int, default=3000)
    sp.add_argument("--outdir")
    sp.set_defaults(func=cmd_markers)

    # cluster_entropy
    sp = sub.add_parser("cluster_entropy", help="entropy distribution across clusters")
    sp.add_argument("--h5ad", required=True)
    sp.add_argument("--cluster", default="leiden")
    sp.add_argument("--outdir")
    sp.set_defaults(func=cmd_cluster_entropy)

    # umap_probs
    sp = sub.add_parser(
        "umap_probs", help="UMAP colored by specified obs probability columns"
    )
    sp.add_argument("--h5ad", required=True)
    sp.add_argument("--cols", nargs="+", default=["p_human", "p_pig"])
    sp.add_argument("--outdir")
    sp.set_defaults(func=cmd_umap_probs)

    # ternary
    sp = sub.add_parser("ternary", help="ternary plot of p_human / p_pig / p_other")
    sp.add_argument("--h5ad", required=True)
    sp.add_argument("--other", default="p_other")
    sp.add_argument("--outdir")
    sp.set_defaults(func=cmd_ternary)

    # ortholog_scatter
    sp = sub.add_parser(
        "ortholog_scatter",
        help="per-cell ortholog human vs pig mean expression scatter",
    )
    sp.add_argument("--h5ad", required=True)
    sp.add_argument("--outdir")
    sp.set_defaults(func=cmd_ortholog_scatter)

    # confusion
    sp = sub.add_parser(
        "confusion", help="ortholog confusion heatmap (detection frequency)"
    )
    sp.add_argument("--h5ad", required=True)
    sp.add_argument("--outdir")
    sp.set_defaults(func=cmd_confusion)

    # ambient_compare
    sp = sub.add_parser(
        "ambient_compare",
        help="pre/post decontamination comparisons (layers['raw'] vs X)",
    )
    sp.add_argument("--h5ad", required=True)
    sp.add_argument("--outdir")
    sp.set_defaults(func=cmd_ambient_compare)

    # doublet_overlay
    sp = sub.add_parser("doublet_overlay", help="doublet score vs p(human)")
    sp.add_argument("--h5ad", required=True)
    sp.add_argument("--outdir")
    sp.set_defaults(func=cmd_doublet_overlay)

    # lanes
    sp = sub.add_parser("lanes", help="lane/library summaries of species probabilities")
    sp.add_argument("--h5ad", required=True)
    sp.add_argument("--outdir")
    sp.set_defaults(func=cmd_lanes)

    # qc_regress
    sp = sub.add_parser(
        "qc_regress",
        help="regress p(human) on QC metrics; plot residuals (needs sklearn)",
    )
    sp.add_argument("--h5ad", required=True)
    sp.add_argument("--outdir")
    sp.set_defaults(func=cmd_qc_regress)

    # wordmap
    sp = sub.add_parser(
        "wordmap", help="cell-type text cloud using obsm celltype_probs"
    )
    sp.add_argument("--h5ad", required=True)
    sp.add_argument("--probs-key", default="celltype_probs")
    sp.add_argument("--assign-col", default="best_cell_type")
    sp.add_argument("--broad-map", help="JSON mapping of fine cell type -> broad type")
    sp.add_argument(
        "--mode", choices=["global_mean", "assigned_mean"], default="global_mean"
    )
    sp.add_argument("--min-cells", type=int, default=30)
    sp.add_argument("--min-font", type=int, default=10)
    sp.add_argument("--max-font", type=int, default=60)
    sp.add_argument("--alpha", type=float, default=0.9)
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--outdir")
    sp.set_defaults(func=cmd_wordmap)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
