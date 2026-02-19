from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import scipy.sparse as sp

from decon.upfront_qc import resolve_qc_run_config, run_upfront_qc


def _write_adata(path: Path, counts: np.ndarray, var_names: list[str]) -> None:
    obs_names = [f"obs_{i}" for i in range(counts.shape[0])]
    adata = ad.AnnData(X=sp.csr_matrix(counts))
    adata.var_names = var_names
    adata.obs_names = obs_names
    adata.write_h5ad(path)


def _example_var_names() -> list[str]:
    return [
        "ENSG000001_human_genea",
        "ENSG000002_human_geneb",
        "ENSSSCG000001_pig_genea",
        "ENSSSCG000002_pig_geneb",
    ]


def test_upfront_qc_writes_required_outputs(tmp_path: Path) -> None:
    var_names = _example_var_names()
    grid = np.array(
        [
            [120, 30, 0, 0],
            [0, 0, 90, 20],
            [80, 10, 2, 0],
            [1, 0, 70, 15],
        ],
        dtype=np.float64,
    )
    cell = np.array(
        [
            [100, 20, 0, 0],
            [0, 0, 110, 10],
            [90, 15, 0, 0],
            [0, 1, 95, 8],
        ],
        dtype=np.float64,
    )

    grid_path = tmp_path / "EXP01_grid_binned_10um_raw.h5ad"
    cell_path = tmp_path / "EXP01_cell_binned_raw.h5ad"
    _write_adata(grid_path, grid, var_names)
    _write_adata(cell_path, cell, var_names)

    outdir = tmp_path / "qc_out"
    exit_code, metrics = run_upfront_qc(
        grid=grid_path,
        cell=cell_path,
        outdir=outdir,
        make_plots=False,
    )

    assert exit_code == 0
    assert metrics["status"]["fail_count"] == 0
    assert (outdir / "qc_report.md").exists()
    assert (outdir / "qc_metrics.json").exists()
    assert (outdir / "qc_warnings.txt").exists()


def test_non_integer_raw_counts_emit_warning(tmp_path: Path) -> None:
    var_names = _example_var_names()
    grid = np.array(
        [
            [100.5, 20, 0, 0],
            [0, 0, 70, 10],
            [80, 0, 0, 0],
            [0, 0, 60, 5],
        ],
        dtype=np.float64,
    )
    cell = np.array(
        [
            [90, 10, 0, 0],
            [0, 0, 80, 15],
            [85, 5, 0, 0],
            [0, 0, 75, 10],
        ],
        dtype=np.float64,
    )

    grid_path = tmp_path / "EXP01_grid_binned_10um_raw.h5ad"
    cell_path = tmp_path / "EXP01_cell_binned_raw.h5ad"
    _write_adata(grid_path, grid, var_names)
    _write_adata(cell_path, cell, var_names)

    outdir = tmp_path / "qc_out"
    exit_code, _ = run_upfront_qc(
        grid=grid_path,
        cell=cell_path,
        outdir=outdir,
        make_plots=False,
    )

    warning_text = (outdir / "qc_warnings.txt").read_text(encoding="utf-8")
    assert exit_code == 0
    assert "GRID_NON_INTEGER_RAW" in warning_text


def test_cell_mixing_shift_triggers_fail(tmp_path: Path) -> None:
    var_names = _example_var_names()
    grid = np.array(
        [
            [120, 20, 0, 0],
            [0, 0, 100, 15],
            [90, 10, 0, 0],
            [0, 0, 95, 12],
        ],
        dtype=np.float64,
    )
    cell = np.array(
        [
            [30, 20, 30, 20],
            [40, 30, 20, 10],
            [25, 25, 25, 25],
            [45, 5, 45, 5],
        ],
        dtype=np.float64,
    )

    grid_path = tmp_path / "EXP01_grid_binned_10um_raw.h5ad"
    cell_path = tmp_path / "EXP01_cell_binned_raw.h5ad"
    _write_adata(grid_path, grid, var_names)
    _write_adata(cell_path, cell, var_names)

    outdir = tmp_path / "qc_out"
    exit_code, _ = run_upfront_qc(
        grid=grid_path,
        cell=cell_path,
        outdir=outdir,
        make_plots=False,
    )

    warning_text = (outdir / "qc_warnings.txt").read_text(encoding="utf-8")
    assert exit_code == 2
    assert "MIXING_CELL_HIGH_VS_GRID" in warning_text


def test_library_file_length_mismatch_is_fail(tmp_path: Path) -> None:
    var_names = _example_var_names()
    counts = np.array(
        [
            [100, 10, 0, 0],
            [0, 0, 90, 10],
            [80, 5, 0, 0],
            [0, 0, 85, 9],
        ],
        dtype=np.float64,
    )

    grid_path = tmp_path / "EXP01_grid_binned_10um_raw.h5ad"
    cell_path = tmp_path / "EXP01_cell_binned_raw.h5ad"
    _write_adata(grid_path, counts, var_names)
    _write_adata(cell_path, counts, var_names)

    grid_lib = tmp_path / "EXP01_grid_binned_10um_raw.effective_lib_sizes.txt"
    grid_lib.write_text("100\n200\n300\n", encoding="utf-8")

    outdir = tmp_path / "qc_out"
    exit_code, _ = run_upfront_qc(
        grid=grid_path,
        cell=cell_path,
        outdir=outdir,
        grid_lib=grid_lib,
        make_plots=False,
    )

    warning_text = (outdir / "qc_warnings.txt").read_text(encoding="utf-8")
    assert exit_code == 2
    assert "GRID_LIB_LEN_MISMATCH" in warning_text


def test_resolve_qc_config_reads_yaml_values(tmp_path: Path) -> None:
    settings = tmp_path / "settings.yml"
    settings.write_text(
        "\n".join(
            [
                "qc:",
                "  inputs:",
                "    grid: /data/EXP02_grid_binned_10um_raw.h5ad",
                "    cell: /data/EXP02_cell_binned_raw.h5ad",
                "  output:",
                "    outdir: /tmp/qc_results",
                "    backed: true",
                "    make_plots: false",
                "    chunk_size: 512",
                "  thresholds:",
                "    mixed_low: 0.2",
                "    mixed_high: 0.8",
                "    min_umi: 30",
                "  species_patterns:",
                "    human: [human, ensg]",
                "    pig: [pig, enssscg]",
            ]
        ),
        encoding="utf-8",
    )

    cfg = resolve_qc_run_config(
        settings_path=settings,
        grid=None,
        cell=None,
        grid_lib=None,
        cell_lib=None,
        manifest=None,
        outdir=None,
        backed=None,
        mixed_low=None,
        mixed_high=None,
        min_umi=None,
        human_patterns=None,
        pig_patterns=None,
        make_plots=None,
        chunk_size=None,
    )

    assert cfg["grid"] == Path("/data/EXP02_grid_binned_10um_raw.h5ad")
    assert cfg["cell"] == Path("/data/EXP02_cell_binned_raw.h5ad")
    assert cfg["outdir"] == Path("/tmp/qc_results")
    assert cfg["backed"] is True
    assert cfg["make_plots"] is False
    assert cfg["chunk_size"] == 512
    assert cfg["mixed_low"] == 0.2
    assert cfg["mixed_high"] == 0.8
    assert cfg["min_umi"] == 30
    assert cfg["human_patterns"] == ("human", "ensg")
    assert cfg["pig_patterns"] == ("pig", "enssscg")


def test_resolve_qc_config_uses_data_and_output_roots(tmp_path: Path) -> None:
    settings = tmp_path / "settings.yml"
    settings.write_text(
        "\n".join(
            [
                "paths:",
                f"  qc_data_root: {tmp_path / 'data_root'}",
                f"  output_root: {tmp_path / 'out_root'}",
                "qc:",
                "  inputs:",
                "    grid: EXP03_grid_raw.h5ad",
                "    cell: EXP03_cell_raw.h5ad",
                "    manifest: pipeline-manifest.json",
                "  output:",
                "    outdir: qc_out",
            ]
        ),
        encoding="utf-8",
    )
    cfg = resolve_qc_run_config(
        settings_path=settings,
        grid=None,
        cell=None,
        grid_lib=None,
        cell_lib=None,
        manifest=None,
        outdir=None,
        backed=None,
        mixed_low=None,
        mixed_high=None,
        min_umi=None,
        human_patterns=None,
        pig_patterns=None,
        make_plots=None,
        chunk_size=None,
    )

    assert cfg["grid"] == (tmp_path / "data_root" / "EXP03_grid_raw.h5ad")
    assert cfg["cell"] == (tmp_path / "data_root" / "EXP03_cell_raw.h5ad")
    assert cfg["manifest"] == (tmp_path / "data_root" / "pipeline-manifest.json")
    assert cfg["outdir"] == (tmp_path / "out_root" / "qc_out")
