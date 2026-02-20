from __future__ import annotations
import anndata as ad


def run_celltyping_with_destvi(adata: ad.AnnData) -> ad.AnnData:
    """
    Placeholder for a scvi-tools DestVI flow.
    """
    adata.uns.setdefault("warnings", []).append("DestVI adapter is a stub. Not run.")
    return adata
