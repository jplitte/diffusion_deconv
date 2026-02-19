from __future__ import annotations
import typer
from typing import Optional
from pathlib import Path

from .fit_kernel import fit_kernel_main
from .category_calls import category_calls_main
from .cell_typing_adapters import run_celltyping_main
from .spatial_qc import run_spatial_qc_cli
from .upfront_qc import run_upfront_qc_cli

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


@app.command("upfront-qc")
def upfront_qc(
    settings: Optional[Path] = typer.Option(
        None,
        help="Settings YAML with qc.inputs/qc.thresholds/qc.species_patterns values",
    ),
    grid: Optional[Path] = typer.Option(
        None, help="Grid-level raw h5ad (e.g., *grid*_raw.h5ad)"
    ),
    cell: Optional[Path] = typer.Option(
        None, help="Cell-level raw h5ad (e.g., *cell*_raw.h5ad)"
    ),
    grid_lib: Optional[Path] = typer.Option(
        None, help="Grid effective library sizes .txt"
    ),
    cell_lib: Optional[Path] = typer.Option(
        None, help="Cell effective library sizes .txt"
    ),
    manifest: Optional[Path] = typer.Option(None, help="Pipeline manifest JSON"),
    outdir: Optional[Path] = typer.Option(None, help="QC output directory"),
    backed: Optional[bool] = typer.Option(
        None, "--backed/--no-backed", help="Use backed AnnData reads"
    ),
    mixed_low: Optional[float] = typer.Option(
        None, help="Lower bound of mixed-species human fraction"
    ),
    mixed_high: Optional[float] = typer.Option(
        None, help="Upper bound of mixed-species human fraction"
    ),
    min_umi: Optional[int] = typer.Option(
        None, help="Minimum inferred species UMIs for valid observations"
    ),
    human_patterns: Optional[str] = typer.Option(
        None, help="Comma-separated tokens for human feature inference"
    ),
    pig_patterns: Optional[str] = typer.Option(
        None, help="Comma-separated tokens for pig feature inference"
    ),
    make_plots: Optional[bool] = typer.Option(
        None, "--make-plots/--no-make-plots", help="Write optional QC plots"
    ),
    chunk_size: Optional[int] = typer.Option(
        None, help="Row chunk size for large matrices"
    ),
):
    exit_code = run_upfront_qc_cli(
        settings_path=settings,
        grid=grid,
        cell=cell,
        grid_lib=grid_lib,
        cell_lib=cell_lib,
        manifest=manifest,
        outdir=outdir,
        backed=backed,
        mixed_low=mixed_low,
        mixed_high=mixed_high,
        min_umi=min_umi,
        human_patterns=human_patterns,
        pig_patterns=pig_patterns,
        make_plots=make_plots,
        chunk_size=chunk_size,
    )
    raise typer.Exit(code=exit_code)


@app.command("spatial-qc")
def spatial_qc(
    settings: Optional[Path] = typer.Option(
        None,
        help="YAML/JSON settings file with spatial_qc inputs/output/thresholds",
    ),
    h5ad: Optional[Path] = typer.Option(None, help="Primary AnnData .h5ad input"),
    image: Optional[Path] = typer.Option(None, help="Optional H&E image (.ome.tiff)"),
    nuclei_contours: Optional[Path] = typer.Option(
        None, help="Optional nuclei contour CSV"
    ),
    expanded_contours: Optional[Path] = typer.Option(
        None, help="Optional expanded cell contour CSV"
    ),
    outdir: Optional[Path] = typer.Option(None, help="Output directory"),
    x_col: Optional[str] = typer.Option(None, help="Obs x-coordinate column override"),
    y_col: Optional[str] = typer.Option(None, help="Obs y-coordinate column override"),
    contour_x_col: Optional[str] = typer.Option(
        None, help="Contour CSV x-coordinate column override"
    ),
    contour_y_col: Optional[str] = typer.Option(
        None, help="Contour CSV y-coordinate column override"
    ),
    contour_id_col: Optional[str] = typer.Option(
        None, help="Contour CSV object-id column override"
    ),
    max_dim: Optional[int] = typer.Option(
        None, help="Max image dimension for downsampled plotting"
    ),
    sample_size: Optional[int] = typer.Option(
        None, help="Obs sample size for overlay plot"
    ),
    analysis_sample_size: Optional[int] = typer.Option(
        None, help="Obs sample size for contour consistency calculations"
    ),
    max_contours_plot: Optional[int] = typer.Option(
        None, help="Maximum number of contours rendered per contour file"
    ),
    seed: Optional[int] = typer.Option(None, help="Random seed for deterministic sampling"),
    min_coord_coverage: Optional[float] = typer.Option(
        None, help="Minimum required finite-coordinate coverage fraction"
    ),
    min_in_bounds_fraction: Optional[float] = typer.Option(
        None, help="Minimum required fraction of coords within image bounds"
    ),
    min_bbox_fraction: Optional[float] = typer.Option(
        None, help="Minimum required fraction falling inside nearest contour bounding boxes"
    ),
    axis_swap_margin: Optional[float] = typer.Option(
        None, help="Swap-score margin used to flag axis-swap hints"
    ),
):
    exit_code = run_spatial_qc_cli(
        settings_path=settings,
        h5ad=h5ad,
        image=image,
        nuclei_contours=nuclei_contours,
        expanded_contours=expanded_contours,
        outdir=outdir,
        x_col=x_col,
        y_col=y_col,
        contour_x_col=contour_x_col,
        contour_y_col=contour_y_col,
        contour_id_col=contour_id_col,
        max_dim=max_dim,
        sample_size=sample_size,
        analysis_sample_size=analysis_sample_size,
        max_contours_plot=max_contours_plot,
        seed=seed,
        min_coord_coverage=min_coord_coverage,
        min_in_bounds_fraction=min_in_bounds_fraction,
        min_bbox_fraction=min_bbox_fraction,
        axis_swap_margin=axis_swap_margin,
    )
    raise typer.Exit(code=exit_code)


if __name__ == "__main__":
    app()
