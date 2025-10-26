from __future__ import annotations
import typer
from typing import Optional
from pathlib import Path

from .fit_kernel import fit_kernel_main
from .category_calls import category_calls_main
from .celltyping_adapters import run_celltyping_main

app = typer.Typer(add_completion=False, no_args_is_help=True)


@app.command("fit-kernel")
def fit_kernel(
    in_h5ad: Path = typer.Option(..., help="Input AnnData .h5ad"),
    out_h5ad: Path = typer.Option(..., help="Output AnnData .h5ad with X_clean"),
    device: str = typer.Option("auto", help="auto|cuda|cpu"),
    init_sigma: tuple[float, float] = typer.Option(
        (1.5, 1.5), help="Initial sigma_x sigma_y (pixels)"
    ),
    init_alpha: float = typer.Option(0.2, help="Initial diffusion strength"),
    rl_iters: int = typer.Option(25, help="RL iterations per E-step"),
    outer_iters: int = typer.Option(5, help="Alternations"),
):
    fit_kernel_main(
        in_h5ad=in_h5ad,
        out_h5ad=out_h5ad,
        device=device,
        init_sigma=init_sigma,
        init_alpha=init_alpha,
        rl_iters=rl_iters,
        outer_iters=outer_iters,
    )


@app.command("category-calls")
def category_calls(
    in_h5ad: Path = typer.Option(
        ..., help="Input .h5ad (expects layer X_clean if available)"
    ),
    markers: Path = typer.Option(
        ..., help="YAML/CSV/Parquet of category marker definitions"
    ),
    out_csv: Optional[Path] = typer.Option(None, help="Write per-spot calls to CSV"),
    fdr: float = typer.Option(0.05, help="FDR threshold"),
):
    category_calls_main(in_h5ad=in_h5ad, markers=markers, out_csv=out_csv, fdr=fdr)


@app.command("celltype")
def celltype(
    in_h5ad: Path = typer.Option(...),
    out_h5ad: Path = typer.Option(...),
    celltyping: str = typer.Option("gene_info", help="gene_info|destvi|none"),
    markers: Optional[Path] = typer.Option(
        None, help="Path to marker table for adapter"
    ),
    species: str = typer.Option("human", help="Adapter hint (e.g. human|pig)"),
):
    run_celltyping_main(
        in_h5ad=in_h5ad,
        out_h5ad=out_h5ad,
        celltyping=celltyping,
        markers=markers,
        species=species,
    )


if __name__ == "__main__":
    app()
