from __future__ import annotations
from pathlib import Path
from typing import Optional
import anndata as ad

from .gene_info_adapter import run_celltyping_with_gene_info
from .scvi_destvi import run_celltyping_with_destvi


def run_celltyping_main(
    in_h5ad: Path,
    out_h5ad: Path,
    celltyping: str = "gene_info",
    markers: Optional[Path] = None,
    species: str = "human",
):
    adata: ad.AnnData = ad.read_h5ad(str(in_h5ad))
    if celltyping == "gene_info":
        if markers is None:
            raise SystemExit("--markers is required for gene_info adapter")
        adata = run_celltyping_with_gene_info(
            adata, markers_path=markers, species=species
        )
    elif celltyping == "destvi":
        adata = run_celltyping_with_destvi(adata)  # stub; expand as needed
    elif celltyping == "none":
        pass
    else:
        raise SystemExit(f"Unknown celltyping adapter: {celltyping}")
    adata.write_h5ad(str(out_h5ad))
