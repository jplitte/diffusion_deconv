from __future__ import annotations

import csv
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import anndata as ad
import numpy as np
import yaml
from scipy.spatial import cKDTree

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _HAS_MATPLOTLIB = True
except Exception:
    plt = None
    _HAS_MATPLOTLIB = False

try:
    import tifffile

    _HAS_TIFFFILE = True
except Exception:
    tifffile = None
    _HAS_TIFFFILE = False

try:
    from PIL import Image

    _HAS_PIL = True
except Exception:
    Image = None
    _HAS_PIL = False


DEFAULT_OBS_COORD_PAIRS = (
    ("x", "y"),
    ("X", "Y"),
    ("pxl_col_in_fullres", "pxl_row_in_fullres"),
    ("col", "row"),
    ("imagecol", "imagerow"),
)


@dataclass
class QCMessage:
    level: str
    code: str
    message: str


@dataclass
class ContourSet:
    label: str
    path: Path
    x_col: str
    y_col: str
    id_col: Optional[str]
    contour_ids: np.ndarray
    contours: list[np.ndarray]
    centroids: np.ndarray
    bbox_min: np.ndarray
    bbox_max: np.ndarray
    points_per_contour: np.ndarray


@dataclass
class ImageContext:
    path: Path
    full_height: int
    full_width: int
    downsample_factor: int
    display: np.ndarray


class MessageCollector:
    def __init__(self) -> None:
        self.messages: list[QCMessage] = []

    def warn(self, code: str, message: str) -> None:
        self.messages.append(QCMessage(level="WARN", code=code, message=message))

    def fail(self, code: str, message: str) -> None:
        self.messages.append(QCMessage(level="FAIL", code=code, message=message))

    @property
    def warn_count(self) -> int:
        return sum(1 for msg in self.messages if msg.level == "WARN")

    @property
    def fail_count(self) -> int:
        return sum(1 for msg in self.messages if msg.level == "FAIL")

    def as_lines(self) -> list[str]:
        return [f"{msg.level}: [{msg.code}] {msg.message}" for msg in self.messages]

    def as_dicts(self) -> list[dict[str, str]]:
        return [
            {"level": msg.level, "code": msg.code, "message": msg.message}
            for msg in self.messages
        ]


def _log(message: str) -> None:
    print(f"[spatial-qc] {message}", file=sys.stderr)


def _nested_get(dct: dict[str, Any], keys: Sequence[str]) -> Any:
    cur: Any = dct
    for key in keys:
        if not isinstance(cur, dict) or key not in cur:
            return None
        cur = cur[key]
    return cur


def _load_settings(path: Optional[Path]) -> dict[str, Any]:
    if path is None:
        return {}
    if not path.exists():
        raise FileNotFoundError(f"Settings file not found: {path}")

    suffix = path.suffix.lower()
    text = path.read_text(encoding="utf-8")
    if suffix == ".json":
        loaded = json.loads(text)
    else:
        loaded = yaml.safe_load(text)

    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ValueError("Settings file must decode to a mapping")
    return loaded


def _resolve_setting(
    override: Any,
    settings: dict[str, Any],
    nested_paths: Sequence[Sequence[str]],
    default: Any = None,
) -> Any:
    if override is not None:
        return override
    for path in nested_paths:
        value = _nested_get(settings, path)
        if value is not None:
            return value
    return default


def _resolve_root_path(
    root_value: Any, settings_path: Optional[Path]
) -> Optional[Path]:
    if root_value is None:
        return None
    root = Path(root_value).expanduser()
    if root.is_absolute() or settings_path is None:
        return root
    return settings_path.parent / root


def _resolve_config_path(
    path_value: Any,
    *,
    root: Optional[Path],
    settings_path: Optional[Path],
) -> Optional[Path]:
    if path_value is None:
        return None
    path = Path(path_value).expanduser()
    if path.is_absolute():
        return path
    if root is not None:
        return root / path
    if settings_path is not None:
        return settings_path.parent / path
    return path


def resolve_spatial_qc_config(
    *,
    settings_path: Optional[Path],
    h5ad: Optional[Path],
    image: Optional[Path],
    nuclei_contours: Optional[Path],
    expanded_contours: Optional[Path],
    outdir: Optional[Path],
    x_col: Optional[str],
    y_col: Optional[str],
    contour_x_col: Optional[str],
    contour_y_col: Optional[str],
    contour_id_col: Optional[str],
    max_dim: Optional[int],
    sample_size: Optional[int],
    analysis_sample_size: Optional[int],
    max_contours_plot: Optional[int],
    seed: Optional[int],
    min_coord_coverage: Optional[float],
    min_in_bounds_fraction: Optional[float],
    min_bbox_fraction: Optional[float],
    axis_swap_margin: Optional[float],
) -> dict[str, Any]:
    settings = _load_settings(settings_path)

    resolved_h5ad = _resolve_setting(
        h5ad,
        settings,
        (
            ("spatial_qc", "inputs", "h5ad"),
            ("qc", "spatial", "inputs", "h5ad"),
            ("inputs", "h5ad"),
            ("h5ad",),
        ),
    )
    resolved_image = _resolve_setting(
        image,
        settings,
        (
            ("spatial_qc", "inputs", "image"),
            ("qc", "spatial", "inputs", "image"),
            ("inputs", "image"),
            ("image",),
        ),
    )
    resolved_nuclei = _resolve_setting(
        nuclei_contours,
        settings,
        (
            ("spatial_qc", "inputs", "nuclei_contours"),
            ("qc", "spatial", "inputs", "nuclei_contours"),
            ("inputs", "nuclei_contours"),
            ("nuclei_contours",),
        ),
    )
    resolved_expanded = _resolve_setting(
        expanded_contours,
        settings,
        (
            ("spatial_qc", "inputs", "expanded_contours"),
            ("qc", "spatial", "inputs", "expanded_contours"),
            ("inputs", "expanded_contours"),
            ("expanded_contours",),
        ),
    )
    resolved_outdir = _resolve_setting(
        outdir,
        settings,
        (
            ("spatial_qc", "output", "outdir"),
            ("qc", "spatial", "output", "outdir"),
            ("output", "outdir"),
            ("outdir",),
        ),
        default=Path("spatial_qc_out"),
    )
    resolved_x_col = _resolve_setting(
        x_col,
        settings,
        (
            ("spatial_qc", "columns", "x_col"),
            ("qc", "spatial", "columns", "x_col"),
            ("columns", "x_col"),
            ("x_col",),
        ),
    )
    resolved_y_col = _resolve_setting(
        y_col,
        settings,
        (
            ("spatial_qc", "columns", "y_col"),
            ("qc", "spatial", "columns", "y_col"),
            ("columns", "y_col"),
            ("y_col",),
        ),
    )
    resolved_contour_x_col = _resolve_setting(
        contour_x_col,
        settings,
        (
            ("spatial_qc", "columns", "contour_x_col"),
            ("qc", "spatial", "columns", "contour_x_col"),
            ("columns", "contour_x_col"),
            ("contour_x_col",),
        ),
    )
    resolved_contour_y_col = _resolve_setting(
        contour_y_col,
        settings,
        (
            ("spatial_qc", "columns", "contour_y_col"),
            ("qc", "spatial", "columns", "contour_y_col"),
            ("columns", "contour_y_col"),
            ("contour_y_col",),
        ),
    )
    resolved_contour_id_col = _resolve_setting(
        contour_id_col,
        settings,
        (
            ("spatial_qc", "columns", "contour_id_col"),
            ("qc", "spatial", "columns", "contour_id_col"),
            ("columns", "contour_id_col"),
            ("contour_id_col",),
        ),
    )
    resolved_max_dim = _resolve_setting(
        max_dim,
        settings,
        (
            ("spatial_qc", "output", "max_dim"),
            ("qc", "spatial", "output", "max_dim"),
            ("output", "max_dim"),
            ("max_dim",),
        ),
        default=4000,
    )
    resolved_sample_size = _resolve_setting(
        sample_size,
        settings,
        (
            ("spatial_qc", "output", "sample_size"),
            ("qc", "spatial", "output", "sample_size"),
            ("output", "sample_size"),
            ("sample_size",),
        ),
        default=30000,
    )
    resolved_analysis_sample_size = _resolve_setting(
        analysis_sample_size,
        settings,
        (
            ("spatial_qc", "output", "analysis_sample_size"),
            ("qc", "spatial", "output", "analysis_sample_size"),
            ("output", "analysis_sample_size"),
            ("analysis_sample_size",),
        ),
        default=60000,
    )
    resolved_max_contours_plot = _resolve_setting(
        max_contours_plot,
        settings,
        (
            ("spatial_qc", "output", "max_contours_plot"),
            ("qc", "spatial", "output", "max_contours_plot"),
            ("output", "max_contours_plot"),
            ("max_contours_plot",),
        ),
        default=200,
    )
    resolved_seed = _resolve_setting(
        seed,
        settings,
        (
            ("spatial_qc", "output", "seed"),
            ("qc", "spatial", "output", "seed"),
            ("output", "seed"),
            ("seed",),
        ),
        default=0,
    )
    resolved_min_coord_coverage = _resolve_setting(
        min_coord_coverage,
        settings,
        (
            ("spatial_qc", "thresholds", "min_coord_coverage"),
            ("qc", "spatial", "thresholds", "min_coord_coverage"),
            ("thresholds", "min_coord_coverage"),
            ("min_coord_coverage",),
        ),
        default=0.95,
    )
    resolved_min_in_bounds_fraction = _resolve_setting(
        min_in_bounds_fraction,
        settings,
        (
            ("spatial_qc", "thresholds", "min_in_bounds_fraction"),
            ("qc", "spatial", "thresholds", "min_in_bounds_fraction"),
            ("thresholds", "min_in_bounds_fraction"),
            ("min_in_bounds_fraction",),
        ),
        default=0.9,
    )
    resolved_min_bbox_fraction = _resolve_setting(
        min_bbox_fraction,
        settings,
        (
            ("spatial_qc", "thresholds", "min_bbox_fraction"),
            ("qc", "spatial", "thresholds", "min_bbox_fraction"),
            ("thresholds", "min_bbox_fraction"),
            ("min_bbox_fraction",),
        ),
        default=0.5,
    )
    resolved_axis_swap_margin = _resolve_setting(
        axis_swap_margin,
        settings,
        (
            ("spatial_qc", "thresholds", "axis_swap_margin"),
            ("qc", "spatial", "thresholds", "axis_swap_margin"),
            ("thresholds", "axis_swap_margin"),
            ("axis_swap_margin",),
        ),
        default=0.15,
    )
    resolved_data_root = _resolve_setting(
        None,
        settings,
        (
            ("spatial_qc", "inputs", "data_dir"),
            ("paths", "spatial_data_root"),
            ("paths", "qc_data_root"),
            ("qc", "inputs", "data_dir"),
            ("paths", "data_root"),
            ("data_dir",),
        ),
    )
    resolved_output_root = _resolve_setting(
        None,
        settings,
        (
            ("spatial_qc", "output", "output_root"),
            ("paths", "output_root"),
            ("output_root",),
        ),
    )

    if resolved_h5ad is None:
        raise ValueError(
            "A primary .h5ad is required. Provide --h5ad or set spatial_qc.inputs.h5ad "
            "in the settings file."
        )

    data_root = _resolve_root_path(resolved_data_root, settings_path)
    output_root = _resolve_root_path(resolved_output_root, settings_path)
    cfg = {
        "settings_path": str(settings_path) if settings_path else None,
        "data_root": data_root,
        "output_root": output_root,
        "h5ad": _resolve_config_path(
            resolved_h5ad, root=data_root, settings_path=settings_path
        ),
        "image": _resolve_config_path(
            resolved_image, root=data_root, settings_path=settings_path
        ),
        "nuclei_contours": _resolve_config_path(
            resolved_nuclei, root=data_root, settings_path=settings_path
        ),
        "expanded_contours": _resolve_config_path(
            resolved_expanded, root=data_root, settings_path=settings_path
        ),
        "outdir": _resolve_config_path(
            resolved_outdir, root=output_root, settings_path=settings_path
        ),
        "x_col": str(resolved_x_col) if resolved_x_col else None,
        "y_col": str(resolved_y_col) if resolved_y_col else None,
        "contour_x_col": str(resolved_contour_x_col)
        if resolved_contour_x_col
        else None,
        "contour_y_col": str(resolved_contour_y_col)
        if resolved_contour_y_col
        else None,
        "contour_id_col": str(resolved_contour_id_col)
        if resolved_contour_id_col
        else None,
        "max_dim": int(resolved_max_dim),
        "sample_size": int(resolved_sample_size),
        "analysis_sample_size": int(resolved_analysis_sample_size),
        "max_contours_plot": int(resolved_max_contours_plot),
        "seed": int(resolved_seed),
        "min_coord_coverage": float(resolved_min_coord_coverage),
        "min_in_bounds_fraction": float(resolved_min_in_bounds_fraction),
        "min_bbox_fraction": float(resolved_min_bbox_fraction),
        "axis_swap_margin": float(resolved_axis_swap_margin),
    }
    _validate_config(cfg)
    return cfg


def _validate_config(cfg: dict[str, Any]) -> None:
    if cfg["max_dim"] < 64:
        raise ValueError("max_dim must be >= 64")
    if cfg["sample_size"] < 1 or cfg["analysis_sample_size"] < 1:
        raise ValueError("sample_size and analysis_sample_size must be positive")
    if cfg["max_contours_plot"] < 1:
        raise ValueError("max_contours_plot must be positive")
    for key in ("min_coord_coverage", "min_in_bounds_fraction", "min_bbox_fraction"):
        value = cfg[key]
        if value < 0 or value > 1:
            raise ValueError(f"{key} must be within [0, 1], got {value}")
    if cfg["axis_swap_margin"] < 0:
        raise ValueError("axis_swap_margin must be >= 0")
    if (cfg["x_col"] is None) ^ (cfg["y_col"] is None):
        raise ValueError("x_col and y_col must be provided together")


def _to_float_array(values: Any) -> np.ndarray:
    arr = np.asarray(values)
    out = np.full(arr.shape[0], np.nan, dtype=np.float64)
    if arr.dtype.kind in ("i", "u", "f"):
        out = arr.astype(np.float64, copy=False)
    else:
        for idx, value in enumerate(arr):
            if value is None:
                continue
            try:
                out[idx] = float(value)
            except Exception:
                continue
    return out


def _score_coordinate_pair(x: np.ndarray, y: np.ndarray, priority: int) -> tuple[Any, ...]:
    valid = np.isfinite(x) & np.isfinite(y)
    coverage = int(np.count_nonzero(valid))
    if coverage == 0:
        return (-1, -1.0, -1.0, -priority)
    xv = x[valid]
    yv = y[valid]
    range_x = float(np.max(xv) - np.min(xv))
    range_y = float(np.max(yv) - np.min(yv))
    nonnegative_fraction = float(np.mean((xv >= 0) & (yv >= 0)))
    finite_range = float((range_x > 0) and (range_y > 0))
    return (coverage, finite_range, nonnegative_fraction, -priority)


def _find_columns_like(columns: Sequence[str], tokens: Sequence[str]) -> list[str]:
    lowered = [(name, name.lower()) for name in columns]
    out: list[str] = []
    for original, lowered_name in lowered:
        if any(token in lowered_name for token in tokens):
            out.append(original)
    return out


def infer_obs_coordinates(
    adata: ad.AnnData,
    *,
    x_col: Optional[str],
    y_col: Optional[str],
    collector: MessageCollector,
) -> dict[str, Any]:
    columns = [str(col) for col in adata.obs.columns]
    cache: dict[str, np.ndarray] = {}

    def _col(name: str) -> np.ndarray:
        if name not in cache:
            cache[name] = _to_float_array(adata.obs[name])
        return cache[name]

    if x_col and y_col:
        if x_col not in columns or y_col not in columns:
            missing = [c for c in (x_col, y_col) if c not in columns]
            raise ValueError(f"Requested coordinate columns not found: {missing}")
        x = _col(x_col)
        y = _col(y_col)
        valid = np.isfinite(x) & np.isfinite(y)
        coords = np.column_stack((x, y))
        return {
            "x": x,
            "y": y,
            "coords": coords,
            "valid_mask": valid,
            "source": "obs_override",
            "x_col": x_col,
            "y_col": y_col,
        }

    candidates: list[tuple[str, str, int]] = []
    seen: set[tuple[str, str]] = set()
    for priority, (xc, yc) in enumerate(DEFAULT_OBS_COORD_PAIRS):
        if xc in columns and yc in columns:
            if (xc, yc) not in seen:
                candidates.append((xc, yc, priority))
                seen.add((xc, yc))

    x_like = _find_columns_like(
        columns,
        ("x", "col", "imagecol", "pxl_col", "coord_x", "pixel_x"),
    )
    y_like = _find_columns_like(
        columns,
        ("y", "row", "imagerow", "pxl_row", "coord_y", "pixel_y"),
    )
    for xc in x_like:
        for yc in y_like:
            if xc == yc:
                continue
            if (xc, yc) in seen:
                continue
            candidates.append((xc, yc, 999))
            seen.add((xc, yc))

    if not candidates and "spatial" in adata.obsm and adata.obsm["spatial"].shape[1] >= 2:
        spatial = np.asarray(adata.obsm["spatial"], dtype=np.float64)
        x = spatial[:, 0]
        y = spatial[:, 1]
        valid = np.isfinite(x) & np.isfinite(y)
        collector.warn(
            "COORD_FROM_OBSM",
            "No usable obs coordinate columns detected; fell back to obsm['spatial'].",
        )
        return {
            "x": x,
            "y": y,
            "coords": np.column_stack((x, y)),
            "valid_mask": valid,
            "source": "obsm_spatial",
            "x_col": None,
            "y_col": None,
        }

    if not candidates:
        raise ValueError(
            "Could not infer 2D coordinates from adata.obs. Pass --x-col and --y-col."
        )

    best_score = (-1, -1.0, -1.0, -9999)
    best: Optional[tuple[str, str]] = None
    for xc, yc, priority in candidates:
        score = _score_coordinate_pair(_col(xc), _col(yc), priority)
        if score > best_score:
            best_score = score
            best = (xc, yc)

    if best is None:
        raise ValueError("Failed to infer a valid coordinate column pair")

    x_best = _col(best[0])
    y_best = _col(best[1])
    valid_best = np.isfinite(x_best) & np.isfinite(y_best)
    return {
        "x": x_best,
        "y": y_best,
        "coords": np.column_stack((x_best, y_best)),
        "valid_mask": valid_best,
        "source": "obs_inferred",
        "x_col": best[0],
        "y_col": best[1],
    }


def _normalize_image_array(arr: np.ndarray) -> np.ndarray:
    while arr.ndim > 3:
        arr = arr[0]
    if arr.ndim == 3:
        if arr.shape[0] in (3, 4) and arr.shape[-1] not in (3, 4):
            arr = np.moveaxis(arr, 0, -1)
        if arr.shape[-1] not in (3, 4):
            arr = arr[..., 0]
    return arr


def _load_image(path: Path, max_dim: int) -> ImageContext:
    if not path.exists():
        raise FileNotFoundError(f"Image file not found: {path}")

    arr: Optional[np.ndarray] = None
    if _HAS_TIFFFILE:
        try:
            mem = tifffile.memmap(str(path))
            arr = np.asarray(mem)
        except Exception:
            arr = tifffile.imread(str(path))
    elif _HAS_PIL:
        with Image.open(path) as img:
            arr = np.asarray(img)
    else:
        raise RuntimeError(
            "Neither tifffile nor PIL is available to read the image input."
        )

    arr = _normalize_image_array(np.asarray(arr))
    if arr.ndim < 2:
        raise ValueError(f"Unsupported image shape: {arr.shape}")

    height, width = int(arr.shape[0]), int(arr.shape[1])
    downsample = max(1, int(math.ceil(max(height, width) / float(max_dim))))
    display = arr[::downsample, ::downsample]
    return ImageContext(
        path=path,
        full_height=height,
        full_width=width,
        downsample_factor=downsample,
        display=display,
    )


def _detect_csv_column(fieldnames: Sequence[str], candidates: Sequence[str]) -> Optional[str]:
    lower_to_original = {name.lower(): name for name in fieldnames}
    for token in candidates:
        if token in lower_to_original:
            return lower_to_original[token]
    for name in fieldnames:
        lowered = name.lower()
        if any(token in lowered for token in candidates):
            return name
    return None


def _parse_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        parsed = float(value)
    except Exception:
        return None
    if math.isfinite(parsed):
        return parsed
    return None


def _load_contour_csv(
    *,
    path: Path,
    label: str,
    x_col_override: Optional[str],
    y_col_override: Optional[str],
    id_col_override: Optional[str],
) -> tuple[ContourSet, dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Contour CSV not found: {path}")

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        if not fieldnames:
            raise ValueError(f"Contour CSV has no header: {path}")

        if x_col_override and x_col_override not in fieldnames:
            raise ValueError(f"Contour x-col not found in {path}: {x_col_override}")
        if y_col_override and y_col_override not in fieldnames:
            raise ValueError(f"Contour y-col not found in {path}: {y_col_override}")
        if id_col_override and id_col_override not in fieldnames:
            raise ValueError(f"Contour id-col not found in {path}: {id_col_override}")

        x_col = x_col_override or _detect_csv_column(
            fieldnames,
            (
                "x",
                "coord_x",
                "x_coord",
                "pxl_col_in_fullres",
                "imagecol",
                "col",
            ),
        )
        y_col = y_col_override or _detect_csv_column(
            fieldnames,
            (
                "y",
                "coord_y",
                "y_coord",
                "pxl_row_in_fullres",
                "imagerow",
                "row",
            ),
        )
        id_col = id_col_override or _detect_csv_column(
            fieldnames,
            (
                "cell_id",
                "nucleus_id",
                "id",
                "object_id",
                "seg_id",
                "label",
                "contour_id",
                "roi_id",
            ),
        )
        if x_col is None or y_col is None:
            raise ValueError(
                f"Could not infer contour x/y columns in {path}. "
                "Pass --contour-x-col and --contour-y-col."
            )

        groups: dict[str, list[tuple[float, float]]] = {}
        n_rows = 0
        n_valid = 0
        for row in reader:
            n_rows += 1
            x_val = _parse_float(row.get(x_col))
            y_val = _parse_float(row.get(y_col))
            if x_val is None or y_val is None:
                continue
            if id_col is None:
                contour_id = "all_points"
            else:
                raw_id = row.get(id_col, "")
                contour_id = str(raw_id).strip() or "missing_id"
            groups.setdefault(contour_id, []).append((x_val, y_val))
            n_valid += 1

    contour_ids = np.asarray(sorted(groups.keys()), dtype=object)
    contours: list[np.ndarray] = []
    centroids: list[list[float]] = []
    bbox_min: list[list[float]] = []
    bbox_max: list[list[float]] = []
    n_points_per: list[int] = []
    for contour_id in contour_ids:
        pts = np.asarray(groups[str(contour_id)], dtype=np.float64)
        contours.append(pts)
        centroids.append([float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1]))])
        bbox_min.append([float(np.min(pts[:, 0])), float(np.min(pts[:, 1]))])
        bbox_max.append([float(np.max(pts[:, 0])), float(np.max(pts[:, 1]))])
        n_points_per.append(int(pts.shape[0]))

    contour_set = ContourSet(
        label=label,
        path=path,
        x_col=x_col,
        y_col=y_col,
        id_col=id_col,
        contour_ids=contour_ids,
        contours=contours,
        centroids=np.asarray(centroids, dtype=np.float64),
        bbox_min=np.asarray(bbox_min, dtype=np.float64),
        bbox_max=np.asarray(bbox_max, dtype=np.float64),
        points_per_contour=np.asarray(n_points_per, dtype=np.int64),
    )
    metrics = {
        "path": str(path),
        "rows_total": int(n_rows),
        "rows_valid_xy": int(n_valid),
        "x_col": x_col,
        "y_col": y_col,
        "id_col": id_col,
        "n_contours": int(contour_ids.size),
        "median_points_per_contour": float(np.median(contour_set.points_per_contour))
        if contour_set.points_per_contour.size
        else 0.0,
    }
    return contour_set, metrics


def _sample_indices(valid_idx: np.ndarray, sample_size: int, seed: int) -> np.ndarray:
    if valid_idx.size <= sample_size:
        return np.asarray(valid_idx, dtype=np.int64)
    rng = np.random.default_rng(seed)
    chosen = rng.choice(valid_idx, size=sample_size, replace=False)
    return np.sort(np.asarray(chosen, dtype=np.int64))


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2 or b.size < 2:
        return float("nan")
    if np.nanstd(a) == 0 or np.nanstd(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _to_jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(key): _to_jsonable(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, tuple):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def _write_overlay_plot(
    *,
    out_path: Path,
    coords: np.ndarray,
    sample_idx: np.ndarray,
    image_ctx: Optional[ImageContext],
    contour_sets: Sequence[ContourSet],
    max_contours_plot: int,
    seed: int,
) -> None:
    if not _HAS_MATPLOTLIB:
        return

    fig, ax = plt.subplots(figsize=(10, 10))
    downsample = image_ctx.downsample_factor if image_ctx else 1
    if image_ctx is not None:
        ax.imshow(image_ctx.display, origin="upper")

    if sample_idx.size:
        xs = coords[sample_idx, 0] / float(downsample)
        ys = coords[sample_idx, 1] / float(downsample)
        ax.scatter(xs, ys, s=1.0, alpha=0.6, c="#ffcc00", linewidths=0, label="obs")

    colors = ("#ff6f61", "#4f7cac")
    for idx, contour_set in enumerate(contour_sets):
        color = colors[idx % len(colors)]
        n_total = len(contour_set.contours)
        if n_total == 0:
            continue
        keep = min(n_total, max_contours_plot)
        order = np.arange(n_total)
        if n_total > keep:
            rng = np.random.default_rng(seed + idx + 11)
            order = np.sort(rng.choice(order, size=keep, replace=False))
        for j in order:
            contour = contour_set.contours[int(j)]
            ax.plot(
                contour[:, 0] / float(downsample),
                contour[:, 1] / float(downsample),
                color=color,
                linewidth=0.3,
                alpha=0.5,
            )

    ax.set_title("QC Pass 1: Coordinate Overlay")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend(loc="upper right", frameon=False)
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _write_distance_hist_plot(
    *,
    out_path: Path,
    label: str,
    distances: np.ndarray,
    in_bbox_fraction: float,
) -> None:
    if not _HAS_MATPLOTLIB:
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(distances, bins=50, color="#4f7cac", alpha=0.9)
    ax.set_title(f"QC Pass 2: {label} nearest-centroid distances")
    ax.set_xlabel("Distance (pixels)")
    ax.set_ylabel("Observations")
    ax.text(
        0.98,
        0.95,
        f"in_bbox_fraction={in_bbox_fraction:.3f}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _write_outputs(
    *,
    outdir: Path,
    summary: dict[str, Any],
    collector: MessageCollector,
) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    summary_path = outdir / "spatial_qc_summary.json"
    warnings_path = outdir / "spatial_qc_warnings.txt"
    report_path = outdir / "spatial_qc_report.md"

    summary_path.write_text(
        json.dumps(_to_jsonable(summary), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    warning_lines = collector.as_lines()
    warnings_path.write_text(
        "\n".join(warning_lines) + ("\n" if warning_lines else ""), encoding="utf-8"
    )

    report_lines = [
        "# Spatial QC Report",
        "",
        "## Pass 1: Coordinate Overlay",
        (
            f"- Coordinate source: `{summary['pass1_coordinate_overlay']['coord_source']}` "
            f"({summary['pass1_coordinate_overlay']['x_col']}, "
            f"{summary['pass1_coordinate_overlay']['y_col']})"
        ),
        (
            "- Coordinate coverage: "
            f"`{summary['pass1_coordinate_overlay']['coord_coverage_fraction']:.6f}`"
        ),
        (
            "- In-image bounds fraction: "
            f"`{summary['pass1_coordinate_overlay']['in_image_bounds_fraction']}`"
        ),
        "",
        "## Pass 2: Contour Consistency",
    ]
    pass2 = summary["pass2_contour_consistency"]
    if pass2["ran"]:
        for key, value in pass2["contour_sets"].items():
            report_lines.extend(
                [
                    f"### {key}",
                    f"- in_bbox_fraction: `{value['in_bbox_fraction']:.6f}`",
                    f"- median_nearest_distance: `{value['median_nearest_distance']:.6f}`",
                    f"- axis_swap_score_delta: `{value['axis_swap_score_delta']:.6f}`",
                ]
            )
    else:
        report_lines.append("- Contour pass skipped (no contour CSV provided).")

    report_lines.extend(["", "## Messages"])
    if warning_lines:
        report_lines.extend([f"- {line}" for line in warning_lines])
    else:
        report_lines.append("- None")
    report_lines.extend(
        [
            "",
            "## Status",
            f"- WARN count: `{summary['status']['warn_count']}`",
            f"- FAIL count: `{summary['status']['fail_count']}`",
            f"- Exit code: `{summary['status']['exit_code']}`",
        ]
    )
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")


def _write_resolved_settings(outdir: Path, cfg: dict[str, Any]) -> None:
    payload = {
        "spatial_qc": {
            "inputs": {
                "data_dir": str(cfg["data_root"]) if cfg["data_root"] else None,
                "h5ad": str(cfg["h5ad"]),
                "image": str(cfg["image"]) if cfg["image"] else None,
                "nuclei_contours": str(cfg["nuclei_contours"])
                if cfg["nuclei_contours"]
                else None,
                "expanded_contours": str(cfg["expanded_contours"])
                if cfg["expanded_contours"]
                else None,
            },
            "columns": {
                "x_col": cfg["x_col"],
                "y_col": cfg["y_col"],
                "contour_x_col": cfg["contour_x_col"],
                "contour_y_col": cfg["contour_y_col"],
                "contour_id_col": cfg["contour_id_col"],
            },
            "output": {
                "outdir": str(cfg["outdir"]),
                "max_dim": int(cfg["max_dim"]),
                "sample_size": int(cfg["sample_size"]),
                "analysis_sample_size": int(cfg["analysis_sample_size"]),
                "max_contours_plot": int(cfg["max_contours_plot"]),
                "seed": int(cfg["seed"]),
            },
            "thresholds": {
                "min_coord_coverage": float(cfg["min_coord_coverage"]),
                "min_in_bounds_fraction": float(cfg["min_in_bounds_fraction"]),
                "min_bbox_fraction": float(cfg["min_bbox_fraction"]),
                "axis_swap_margin": float(cfg["axis_swap_margin"]),
            },
        }
    }
    if cfg.get("output_root") is not None:
        payload["paths"] = {"output_root": str(cfg["output_root"])}
    (outdir / "spatial_qc_settings_resolved.yml").write_text(
        yaml.safe_dump(payload, sort_keys=False),
        encoding="utf-8",
    )


def run_spatial_qc(
    *,
    h5ad: Path,
    outdir: Path,
    image: Optional[Path] = None,
    nuclei_contours: Optional[Path] = None,
    expanded_contours: Optional[Path] = None,
    x_col: Optional[str] = None,
    y_col: Optional[str] = None,
    contour_x_col: Optional[str] = None,
    contour_y_col: Optional[str] = None,
    contour_id_col: Optional[str] = None,
    max_dim: int = 4000,
    sample_size: int = 30000,
    analysis_sample_size: int = 60000,
    max_contours_plot: int = 200,
    seed: int = 0,
    min_coord_coverage: float = 0.95,
    min_in_bounds_fraction: float = 0.9,
    min_bbox_fraction: float = 0.5,
    axis_swap_margin: float = 0.15,
    settings_snapshot: Optional[dict[str, Any]] = None,
) -> tuple[int, dict[str, Any]]:
    _log("starting run")
    cfg_for_validation = {
        "h5ad": h5ad,
        "image": image,
        "nuclei_contours": nuclei_contours,
        "expanded_contours": expanded_contours,
        "outdir": outdir,
        "x_col": x_col,
        "y_col": y_col,
        "contour_x_col": contour_x_col,
        "contour_y_col": contour_y_col,
        "contour_id_col": contour_id_col,
        "max_dim": max_dim,
        "sample_size": sample_size,
        "analysis_sample_size": analysis_sample_size,
        "max_contours_plot": max_contours_plot,
        "seed": seed,
        "min_coord_coverage": min_coord_coverage,
        "min_in_bounds_fraction": min_in_bounds_fraction,
        "min_bbox_fraction": min_bbox_fraction,
        "axis_swap_margin": axis_swap_margin,
    }
    _validate_config(cfg_for_validation)
    collector = MessageCollector()

    if not h5ad.exists():
        raise FileNotFoundError(f"h5ad not found: {h5ad}")

    outdir.mkdir(parents=True, exist_ok=True)
    plot_dir = outdir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    _log(f"outputs will be written to {outdir}")

    _log(f"reading AnnData: {h5ad}")
    adata = ad.read_h5ad(h5ad)
    _log(f"AnnData loaded: n_obs={adata.n_obs}, n_vars={adata.n_vars}")
    _log("inferring observation coordinates")
    inferred = infer_obs_coordinates(adata, x_col=x_col, y_col=y_col, collector=collector)
    _log(
        f"coordinate source={inferred['source']} x_col={inferred['x_col']} "
        f"y_col={inferred['y_col']}"
    )
    coords = inferred["coords"]
    valid_mask = inferred["valid_mask"]
    valid_idx = np.flatnonzero(valid_mask)
    if valid_idx.size == 0:
        collector.fail("NO_VALID_COORDS", "No finite coordinates found for observations.")

    coverage_fraction = float(valid_idx.size / adata.n_obs) if adata.n_obs else 0.0
    _log(
        f"coordinate coverage: {valid_idx.size}/{adata.n_obs} "
        f"({coverage_fraction:.4f})"
    )
    if coverage_fraction < min_coord_coverage:
        collector.fail(
            "COORD_COVERAGE_LOW",
            (
                "Coordinate coverage is below threshold: "
                f"{coverage_fraction:.3f} < {min_coord_coverage:.3f}"
            ),
        )

    image_ctx: Optional[ImageContext] = None
    if image is not None:
        _log(f"loading image: {image}")
        image_ctx = _load_image(image, max_dim=max_dim)
        _log(
            "image loaded: "
            f"{image_ctx.full_width}x{image_ctx.full_height}, "
            f"downsample={image_ctx.downsample_factor}"
        )

    contour_sets: list[ContourSet] = []
    contour_metrics: dict[str, Any] = {}
    for label, path in (
        ("nuclei", nuclei_contours),
        ("expanded", expanded_contours),
    ):
        if path is None:
            continue
        _log(f"loading contour CSV ({label}): {path}")
        contour_set, metrics = _load_contour_csv(
            path=path,
            label=label,
            x_col_override=contour_x_col,
            y_col_override=contour_y_col,
            id_col_override=contour_id_col,
        )
        contour_sets.append(contour_set)
        contour_metrics[label] = metrics
        _log(
            f"loaded {label} contours: n_contours={metrics['n_contours']}, "
            f"rows_valid_xy={metrics['rows_valid_xy']}"
        )

    _log("running pass 1 (coordinate overlay)")
    sample_idx = _sample_indices(valid_idx, sample_size=sample_size, seed=seed)
    in_bounds_fraction: Optional[float] = None
    if image_ctx is not None and valid_idx.size:
        x_all = coords[valid_idx, 0]
        y_all = coords[valid_idx, 1]
        in_bounds = (
            (x_all >= 0.0)
            & (x_all < float(image_ctx.full_width))
            & (y_all >= 0.0)
            & (y_all < float(image_ctx.full_height))
        )
        in_bounds_fraction = float(np.mean(in_bounds))
        if in_bounds_fraction < min_in_bounds_fraction:
            collector.fail(
                "COORD_OUT_OF_IMAGE_BOUNDS",
                (
                    "In-image coordinate fraction is below threshold: "
                    f"{in_bounds_fraction:.3f} < {min_in_bounds_fraction:.3f}"
                ),
            )
        elif in_bounds_fraction < 0.98:
            collector.warn(
                "COORD_PARTIAL_IMAGE_BOUNDS",
                (
                    "Some coordinates are outside image bounds "
                    f"(fraction in-bounds={in_bounds_fraction:.3f})."
                ),
            )

    if _HAS_MATPLOTLIB:
        _write_overlay_plot(
            out_path=plot_dir / "pass1_coordinate_overlay.png",
            coords=coords,
            sample_idx=sample_idx,
            image_ctx=image_ctx,
            contour_sets=contour_sets,
            max_contours_plot=max_contours_plot,
            seed=seed,
        )
        _log(f"pass 1 overlay plot saved: {plot_dir / 'pass1_coordinate_overlay.png'}")
    else:
        collector.fail("MATPLOTLIB_MISSING", "matplotlib is required to save QC plots.")

    pass1_metrics = {
        "coord_source": inferred["source"],
        "x_col": inferred["x_col"],
        "y_col": inferred["y_col"],
        "n_obs": int(adata.n_obs),
        "n_valid_coords": int(valid_idx.size),
        "coord_coverage_fraction": float(coverage_fraction),
        "sampled_for_overlay": int(sample_idx.size),
        "x_range": [
            float(np.nanmin(coords[:, 0])) if coords.size else float("nan"),
            float(np.nanmax(coords[:, 0])) if coords.size else float("nan"),
        ],
        "y_range": [
            float(np.nanmin(coords[:, 1])) if coords.size else float("nan"),
            float(np.nanmax(coords[:, 1])) if coords.size else float("nan"),
        ],
        "image": {
            "provided": bool(image_ctx is not None),
            "path": str(image_ctx.path) if image_ctx else None,
            "full_width": int(image_ctx.full_width) if image_ctx else None,
            "full_height": int(image_ctx.full_height) if image_ctx else None,
            "downsample_factor": int(image_ctx.downsample_factor) if image_ctx else None,
        },
        "in_image_bounds_fraction": in_bounds_fraction,
        "contour_inputs": contour_metrics,
    }

    pass2_sets: dict[str, Any] = {}
    if contour_sets and valid_idx.size:
        _log(
            f"running pass 2 (contour consistency) on {len(contour_sets)} contour set(s)"
        )
        analysis_idx = _sample_indices(
            valid_idx,
            sample_size=analysis_sample_size,
            seed=seed + 101,
        )
        obs_xy = coords[analysis_idx]
        _log(f"pass 2 analysis observations: {obs_xy.shape[0]}")

        for i, contour_set in enumerate(contour_sets):
            _log(
                f"pass 2 processing {contour_set.label}: "
                f"n_contours={contour_set.contour_ids.size}"
            )
            if contour_set.centroids.size == 0:
                collector.fail(
                    f"{contour_set.label.upper()}_NO_CONTOURS",
                    f"No valid contours parsed from {contour_set.path}.",
                )
                continue

            tree = cKDTree(contour_set.centroids)
            distances, nearest_idx = tree.query(obs_xy, k=1)
            nearest_idx = np.asarray(nearest_idx, dtype=np.int64)
            nearest_centroids = contour_set.centroids[nearest_idx]
            bbox_min = contour_set.bbox_min[nearest_idx]
            bbox_max = contour_set.bbox_max[nearest_idx]
            in_bbox = (
                (obs_xy[:, 0] >= bbox_min[:, 0])
                & (obs_xy[:, 0] <= bbox_max[:, 0])
                & (obs_xy[:, 1] >= bbox_min[:, 1])
                & (obs_xy[:, 1] <= bbox_max[:, 1])
            )
            in_bbox_fraction = float(np.mean(in_bbox)) if in_bbox.size else float("nan")
            if not math.isnan(in_bbox_fraction):
                if in_bbox_fraction < min_bbox_fraction:
                    collector.fail(
                        f"{contour_set.label.upper()}_BBOX_COVERAGE_LOW",
                        (
                            f"{contour_set.label} bbox coverage below threshold: "
                            f"{in_bbox_fraction:.3f} < {min_bbox_fraction:.3f}"
                        ),
                    )
                elif in_bbox_fraction < (min_bbox_fraction + 0.2):
                    collector.warn(
                        f"{contour_set.label.upper()}_BBOX_COVERAGE_WARN",
                        (
                            f"{contour_set.label} bbox coverage is modest "
                            f"({in_bbox_fraction:.3f})."
                        ),
                    )

            corr_x = _safe_corr(obs_xy[:, 0], nearest_centroids[:, 0])
            corr_y = _safe_corr(obs_xy[:, 1], nearest_centroids[:, 1])
            corr_x_swap = _safe_corr(obs_xy[:, 0], nearest_centroids[:, 1])
            corr_y_swap = _safe_corr(obs_xy[:, 1], nearest_centroids[:, 0])
            regular_score = float(np.nanmean([abs(corr_x), abs(corr_y)]))
            swapped_score = float(np.nanmean([abs(corr_x_swap), abs(corr_y_swap)]))
            score_delta = swapped_score - regular_score
            if math.isfinite(score_delta) and score_delta > axis_swap_margin:
                collector.warn(
                    f"{contour_set.label.upper()}_AXIS_SWAP_HINT",
                    (
                        f"{contour_set.label} may be axis-swapped "
                        f"(swap_score_delta={score_delta:.3f})."
                    ),
                )

            contour_range_x = float(
                np.max(contour_set.centroids[:, 0]) - np.min(contour_set.centroids[:, 0])
            )
            contour_range_y = float(
                np.max(contour_set.centroids[:, 1]) - np.min(contour_set.centroids[:, 1])
            )
            obs_range_x = float(np.max(obs_xy[:, 0]) - np.min(obs_xy[:, 0]))
            obs_range_y = float(np.max(obs_xy[:, 1]) - np.min(obs_xy[:, 1]))
            x_scale_ratio = float(obs_range_x / contour_range_x) if contour_range_x else float("nan")
            y_scale_ratio = float(obs_range_y / contour_range_y) if contour_range_y else float("nan")
            if any(
                math.isfinite(v) and (v < 0.2 or v > 5.0)
                for v in (x_scale_ratio, y_scale_ratio)
            ):
                collector.warn(
                    f"{contour_set.label.upper()}_SCALE_MISMATCH_HINT",
                    (
                        f"{contour_set.label} range scale mismatch "
                        f"(x_ratio={x_scale_ratio:.3f}, y_ratio={y_scale_ratio:.3f})."
                    ),
                )

            if image_ctx is not None:
                norm = float(max(image_ctx.full_height, image_ctx.full_width))
            else:
                norm = float(max(obs_range_x, obs_range_y, 1.0))
            normalized_median = float(np.median(distances) / norm) if distances.size else float("nan")
            if math.isfinite(normalized_median) and normalized_median > 0.15:
                collector.warn(
                    f"{contour_set.label.upper()}_DISTANCE_HIGH",
                    (
                        f"{contour_set.label} median nearest distance is high "
                        f"(normalized={normalized_median:.3f})."
                    ),
                )

            pass2_sets[contour_set.label] = {
                "n_contours": int(contour_set.contour_ids.size),
                "analysis_obs_n": int(obs_xy.shape[0]),
                "median_nearest_distance": float(np.median(distances)),
                "p95_nearest_distance": float(np.percentile(distances, 95)),
                "normalized_median_distance": normalized_median,
                "in_bbox_fraction": in_bbox_fraction,
                "corr_x": corr_x,
                "corr_y": corr_y,
                "corr_x_swap": corr_x_swap,
                "corr_y_swap": corr_y_swap,
                "axis_swap_score_delta": score_delta,
                "x_scale_ratio": x_scale_ratio,
                "y_scale_ratio": y_scale_ratio,
            }

            if _HAS_MATPLOTLIB:
                _write_distance_hist_plot(
                    out_path=plot_dir / f"pass2_{contour_set.label}_distance_hist.png",
                    label=contour_set.label,
                    distances=np.asarray(distances, dtype=np.float64),
                    in_bbox_fraction=in_bbox_fraction,
                )
            _log(
                f"pass 2 {contour_set.label} done: "
                f"median_distance={np.median(distances):.3f}, "
                f"in_bbox_fraction={in_bbox_fraction:.3f}"
            )

        if "nuclei" in pass2_sets and "expanded" in pass2_sets:
            n_area = (
                (contour_sets[0].bbox_max[:, 0] - contour_sets[0].bbox_min[:, 0])
                * (contour_sets[0].bbox_max[:, 1] - contour_sets[0].bbox_min[:, 1])
            )
            e_area = (
                (contour_sets[-1].bbox_max[:, 0] - contour_sets[-1].bbox_min[:, 0])
                * (contour_sets[-1].bbox_max[:, 1] - contour_sets[-1].bbox_min[:, 1])
            )
            n_med = float(np.median(n_area)) if n_area.size else float("nan")
            e_med = float(np.median(e_area)) if e_area.size else float("nan")
            if math.isfinite(n_med) and math.isfinite(e_med) and e_med < n_med:
                collector.warn(
                    "EXPANDED_AREA_NOT_LARGER",
                    (
                        "Expanded contour median bbox area is smaller than nuclei "
                        f"({e_med:.2f} < {n_med:.2f})."
                    ),
                )
    elif not contour_sets:
        _log("pass 2 skipped: no contour CSV provided")
        collector.warn(
            "PASS2_SKIPPED_NO_CONTOURS",
            "No contour CSV was provided; pass 2 contour consistency was skipped.",
        )

    pass2_metrics = {"ran": bool(contour_sets), "contour_sets": pass2_sets}

    exit_code = 2 if collector.fail_count > 0 else 0
    summary = {
        "inputs": {
            "h5ad": str(h5ad),
            "image": str(image) if image else None,
            "nuclei_contours": str(nuclei_contours) if nuclei_contours else None,
            "expanded_contours": str(expanded_contours) if expanded_contours else None,
        },
        "settings": {
            "x_col": x_col,
            "y_col": y_col,
            "contour_x_col": contour_x_col,
            "contour_y_col": contour_y_col,
            "contour_id_col": contour_id_col,
            "max_dim": int(max_dim),
            "sample_size": int(sample_size),
            "analysis_sample_size": int(analysis_sample_size),
            "max_contours_plot": int(max_contours_plot),
            "seed": int(seed),
            "min_coord_coverage": float(min_coord_coverage),
            "min_in_bounds_fraction": float(min_in_bounds_fraction),
            "min_bbox_fraction": float(min_bbox_fraction),
            "axis_swap_margin": float(axis_swap_margin),
        },
        "pass1_coordinate_overlay": pass1_metrics,
        "pass2_contour_consistency": pass2_metrics,
        "messages": collector.as_dicts(),
        "status": {
            "warn_count": collector.warn_count,
            "fail_count": collector.fail_count,
            "exit_code": exit_code,
        },
    }

    _log("writing summary/report outputs")
    _write_outputs(outdir=outdir, summary=summary, collector=collector)
    if settings_snapshot is not None:
        _write_resolved_settings(outdir=outdir, cfg=settings_snapshot)
    _log(
        f"completed with {collector.warn_count} WARN and "
        f"{collector.fail_count} FAIL (exit={exit_code})"
    )
    return exit_code, summary


def run_spatial_qc_cli(
    *,
    settings_path: Optional[Path] = None,
    h5ad: Optional[Path] = None,
    image: Optional[Path] = None,
    nuclei_contours: Optional[Path] = None,
    expanded_contours: Optional[Path] = None,
    outdir: Optional[Path] = None,
    x_col: Optional[str] = None,
    y_col: Optional[str] = None,
    contour_x_col: Optional[str] = None,
    contour_y_col: Optional[str] = None,
    contour_id_col: Optional[str] = None,
    max_dim: Optional[int] = None,
    sample_size: Optional[int] = None,
    analysis_sample_size: Optional[int] = None,
    max_contours_plot: Optional[int] = None,
    seed: Optional[int] = None,
    min_coord_coverage: Optional[float] = None,
    min_in_bounds_fraction: Optional[float] = None,
    min_bbox_fraction: Optional[float] = None,
    axis_swap_margin: Optional[float] = None,
) -> int:
    try:
        _log(
            "resolving settings and CLI arguments"
            f"{f' from {settings_path}' if settings_path else ''}"
        )
        cfg = resolve_spatial_qc_config(
            settings_path=settings_path,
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
        _log(
            f"resolved inputs: h5ad={cfg['h5ad']}, "
            f"image={cfg['image']}, nuclei={cfg['nuclei_contours']}, "
            f"expanded={cfg['expanded_contours']}"
        )
        exit_code, _ = run_spatial_qc(
            h5ad=cfg["h5ad"],
            outdir=cfg["outdir"],
            image=cfg["image"],
            nuclei_contours=cfg["nuclei_contours"],
            expanded_contours=cfg["expanded_contours"],
            x_col=cfg["x_col"],
            y_col=cfg["y_col"],
            contour_x_col=cfg["contour_x_col"],
            contour_y_col=cfg["contour_y_col"],
            contour_id_col=cfg["contour_id_col"],
            max_dim=cfg["max_dim"],
            sample_size=cfg["sample_size"],
            analysis_sample_size=cfg["analysis_sample_size"],
            max_contours_plot=cfg["max_contours_plot"],
            seed=cfg["seed"],
            min_coord_coverage=cfg["min_coord_coverage"],
            min_in_bounds_fraction=cfg["min_in_bounds_fraction"],
            min_bbox_fraction=cfg["min_bbox_fraction"],
            axis_swap_margin=cfg["axis_swap_margin"],
            settings_snapshot=cfg,
        )
        return exit_code
    except Exception as exc:
        _log(f"runtime error: {exc}")
        return 1
