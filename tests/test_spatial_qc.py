from __future__ import annotations

import csv
import json
from pathlib import Path

import anndata as ad
import numpy as np
import scipy.sparse as sp

from decon.spatial_qc import (
    MessageCollector,
    infer_obs_coordinates,
    resolve_spatial_qc_config,
    run_spatial_qc,
)


def _write_h5ad_with_coords(path: Path, x: np.ndarray, y: np.ndarray) -> None:
    X = sp.csr_matrix(np.ones((x.size, 4), dtype=np.float64))
    adata = ad.AnnData(
        X=X,
        obs={
            "pxl_col_in_fullres": x,
            "pxl_row_in_fullres": y,
        },
    )
    adata.obs_names = [f"obs_{i}" for i in range(x.size)]
    adata.var_names = [f"g{i}" for i in range(4)]
    adata.write_h5ad(path)


def _write_rect_contour_csv(path: Path, centers: np.ndarray, halfsize: float = 2.0) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["cell_id", "x", "y"])
        for idx, (cx, cy) in enumerate(centers):
            points = [
                (cx - halfsize, cy - halfsize),
                (cx + halfsize, cy - halfsize),
                (cx + halfsize, cy + halfsize),
                (cx - halfsize, cy + halfsize),
                (cx - halfsize, cy - halfsize),
            ]
            for px, py in points:
                writer.writerow([f"c{idx}", float(px), float(py)])


def test_coordinate_inference_prefers_high_coverage_pair() -> None:
    adata = ad.AnnData(
        X=sp.csr_matrix(np.ones((4, 2), dtype=np.float64)),
        obs={
            "x": [1.0, np.nan, np.nan, np.nan],
            "y": [2.0, np.nan, np.nan, np.nan],
            "col": [10.0, 11.0, 12.0, 13.0],
            "row": [20.0, 21.0, 22.0, 23.0],
        },
    )
    collector = MessageCollector()
    inferred = infer_obs_coordinates(adata, x_col=None, y_col=None, collector=collector)
    assert inferred["x_col"] == "col"
    assert inferred["y_col"] == "row"
    assert int(np.count_nonzero(inferred["valid_mask"])) == 4


def test_spatial_qc_runs_with_contours_and_is_deterministic(tmp_path: Path) -> None:
    n = 120
    x = np.linspace(100, 300, n)
    y = np.linspace(200, 400, n)
    coords = np.column_stack((x, y))

    h5ad = tmp_path / "EXP01_cell_binned_raw.h5ad"
    contours = tmp_path / "EXP01_nuclei_contour_coords.csv"
    out1 = tmp_path / "out1"
    out2 = tmp_path / "out2"

    _write_h5ad_with_coords(h5ad, x=x, y=y)
    _write_rect_contour_csv(contours, centers=coords, halfsize=3.0)

    code1, summary1 = run_spatial_qc(
        h5ad=h5ad,
        outdir=out1,
        nuclei_contours=contours,
        seed=7,
    )
    code2, summary2 = run_spatial_qc(
        h5ad=h5ad,
        outdir=out2,
        nuclei_contours=contours,
        seed=7,
    )

    assert code1 == 0
    assert code2 == 0
    assert summary1["pass2_contour_consistency"]["ran"] is True
    assert "nuclei" in summary1["pass2_contour_consistency"]["contour_sets"]
    assert summary1["pass2_contour_consistency"]["contour_sets"]["nuclei"] == summary2[
        "pass2_contour_consistency"
    ]["contour_sets"]["nuclei"]

    summary_path = out1 / "spatial_qc_summary.json"
    warnings_path = out1 / "spatial_qc_warnings.txt"
    report_path = out1 / "spatial_qc_report.md"
    overlay_path = out1 / "plots" / "pass1_coordinate_overlay.png"
    dist_plot = out1 / "plots" / "pass2_nuclei_distance_hist.png"

    assert summary_path.exists()
    assert warnings_path.exists()
    assert report_path.exists()
    assert overlay_path.exists()
    assert dist_plot.exists()

    loaded = json.loads(summary_path.read_text(encoding="utf-8"))
    assert loaded["status"]["exit_code"] == 0


def test_resolve_spatial_qc_config_uses_roots(tmp_path: Path) -> None:
    settings = tmp_path / "spatial_settings.yml"
    settings.write_text(
        "\n".join(
            [
                "paths:",
                f"  spatial_data_root: {tmp_path / 'spatial_data'}",
                f"  output_root: {tmp_path / 'out_root'}",
                "spatial_qc:",
                "  inputs:",
                "    h5ad: EXP01_cell_binned_raw.h5ad",
                "    image: EXP01.ome.tiff",
                "    nuclei_contours: EXP01_nuclei_contour_coords.csv",
                "  output:",
                "    outdir: spatial_qc_out",
            ]
        ),
        encoding="utf-8",
    )

    cfg = resolve_spatial_qc_config(
        settings_path=settings,
        h5ad=None,
        image=None,
        nuclei_contours=None,
        expanded_contours=None,
        outdir=None,
        x_col=None,
        y_col=None,
        contour_x_col=None,
        contour_y_col=None,
        contour_id_col=None,
        max_dim=None,
        sample_size=None,
        analysis_sample_size=None,
        max_contours_plot=None,
        seed=None,
        min_coord_coverage=None,
        min_in_bounds_fraction=None,
        min_bbox_fraction=None,
        axis_swap_margin=None,
    )

    assert cfg["h5ad"] == (tmp_path / "spatial_data" / "EXP01_cell_binned_raw.h5ad")
    assert cfg["image"] == (tmp_path / "spatial_data" / "EXP01.ome.tiff")
    assert cfg["nuclei_contours"] == (
        tmp_path / "spatial_data" / "EXP01_nuclei_contour_coords.csv"
    )
    assert cfg["outdir"] == (tmp_path / "out_root" / "spatial_qc_out")
