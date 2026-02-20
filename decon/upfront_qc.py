from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import anndata as ad
import numpy as np
import scipy.sparse as sp
import yaml

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _HAS_MATPLOTLIB = True
except Exception:
    plt = None
    _HAS_MATPLOTLIB = False


DEFAULT_HUMAN_PATTERNS = ("human", "hg", "grch", "ensg")
DEFAULT_PIG_PATTERNS = ("pig", "sus", "ssc", "sscrofa", "enssscg")


@dataclass
class QCMessage:
    level: str
    code: str
    message: str


@dataclass
class DatasetContext:
    label: str
    path: Path
    obs_names: np.ndarray
    var_names: np.ndarray
    row_sums: np.ndarray
    human_fraction: np.ndarray
    valid_mask: np.ndarray
    mixed_mask: np.ndarray
    mixed_fraction: float


class MessageCollector:
    def __init__(self) -> None:
        self.messages: list[QCMessage] = []

    def warn(self, code: str, message: str) -> None:
        self.messages.append(QCMessage(level="WARN", code=code, message=message))

    def fail(self, code: str, message: str) -> None:
        self.messages.append(QCMessage(level="FAIL", code=code, message=message))

    @property
    def fail_count(self) -> int:
        return sum(1 for msg in self.messages if msg.level == "FAIL")

    @property
    def warn_count(self) -> int:
        return sum(1 for msg in self.messages if msg.level == "WARN")

    def as_lines(self) -> list[str]:
        return [f"{msg.level}: [{msg.code}] {msg.message}" for msg in self.messages]

    def as_dicts(self) -> list[dict[str, str]]:
        return [
            {"level": msg.level, "code": msg.code, "message": msg.message}
            for msg in self.messages
        ]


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
        raise FileNotFoundError(f"Settings YAML was not found: {path}")
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Settings YAML must decode to a mapping: {path}")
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


def _normalize_patterns(value: Any, default: Sequence[str]) -> tuple[str, ...]:
    if value is None:
        return tuple(default)
    if isinstance(value, str):
        items = [token.strip().lower() for token in value.split(",")]
        return tuple(token for token in items if token)
    if isinstance(value, (list, tuple)):
        return tuple(str(token).strip().lower() for token in value if str(token).strip())
    raise ValueError(f"Unsupported species pattern value: {value!r}")


def resolve_qc_run_config(
    *,
    settings_path: Optional[Path],
    grid: Optional[Path],
    cell: Optional[Path],
    grid_lib: Optional[Path],
    cell_lib: Optional[Path],
    manifest: Optional[Path],
    outdir: Optional[Path],
    backed: Optional[bool],
    mixed_low: Optional[float],
    mixed_high: Optional[float],
    min_umi: Optional[int],
    human_patterns: Optional[str],
    pig_patterns: Optional[str],
    make_plots: Optional[bool] = None,
    chunk_size: Optional[int] = None,
) -> dict[str, Any]:
    settings = _load_settings(settings_path)

    resolved_grid = _resolve_setting(
        grid,
        settings,
        (("qc", "inputs", "grid"), ("inputs", "grid"), ("grid",)),
    )
    resolved_cell = _resolve_setting(
        cell,
        settings,
        (("qc", "inputs", "cell"), ("inputs", "cell"), ("cell",)),
    )
    resolved_grid_lib = _resolve_setting(
        grid_lib,
        settings,
        (("qc", "inputs", "grid_lib"), ("inputs", "grid_lib"), ("grid_lib",)),
    )
    resolved_cell_lib = _resolve_setting(
        cell_lib,
        settings,
        (("qc", "inputs", "cell_lib"), ("inputs", "cell_lib"), ("cell_lib",)),
    )
    resolved_manifest = _resolve_setting(
        manifest,
        settings,
        (("qc", "inputs", "manifest"), ("inputs", "manifest"), ("manifest",)),
    )
    resolved_outdir = _resolve_setting(
        outdir,
        settings,
        (("qc", "output", "outdir"), ("output", "outdir"), ("outdir",)),
        default=Path("qc_out"),
    )
    resolved_backed = _resolve_setting(
        backed,
        settings,
        (("qc", "output", "backed"), ("output", "backed"), ("backed",)),
        default=False,
    )
    resolved_make_plots = _resolve_setting(
        make_plots,
        settings,
        (
            ("qc", "output", "make_plots"),
            ("output", "make_plots"),
            ("make_plots",),
        ),
        default=True,
    )
    resolved_chunk_size = _resolve_setting(
        chunk_size,
        settings,
        (("qc", "output", "chunk_size"), ("output", "chunk_size"), ("chunk_size",)),
        default=2048,
    )
    resolved_mixed_low = _resolve_setting(
        mixed_low,
        settings,
        (
            ("qc", "thresholds", "mixed_low"),
            ("thresholds", "mixed_low"),
            ("mixed_low",),
        ),
        default=0.1,
    )
    resolved_mixed_high = _resolve_setting(
        mixed_high,
        settings,
        (
            ("qc", "thresholds", "mixed_high"),
            ("thresholds", "mixed_high"),
            ("mixed_high",),
        ),
        default=0.9,
    )
    resolved_min_umi = _resolve_setting(
        min_umi,
        settings,
        (("qc", "thresholds", "min_umi"), ("thresholds", "min_umi"), ("min_umi",)),
        default=50,
    )
    resolved_human_patterns = _resolve_setting(
        human_patterns,
        settings,
        (
            ("qc", "species_patterns", "human"),
            ("species_patterns", "human"),
            ("human_patterns",),
        ),
    )
    resolved_pig_patterns = _resolve_setting(
        pig_patterns,
        settings,
        (
            ("qc", "species_patterns", "pig"),
            ("species_patterns", "pig"),
            ("pig_patterns",),
        ),
    )
    resolved_data_root = _resolve_setting(
        None,
        settings,
        (
            ("qc", "inputs", "data_dir"),
            ("paths", "qc_data_root"),
            ("paths", "data_root"),
            ("data_dir",),
            ("qc_data_root",),
        ),
    )
    resolved_output_root = _resolve_setting(
        None,
        settings,
        (
            ("qc", "output", "output_root"),
            ("paths", "output_root"),
            ("output_root",),
        ),
    )

    if resolved_grid is None or resolved_cell is None:
        raise ValueError(
            "Both grid and cell raw .h5ad paths are required. Provide --grid/--cell "
            "or set qc.inputs.grid / qc.inputs.cell in the settings YAML."
        )

    data_root = _resolve_root_path(resolved_data_root, settings_path)
    output_root = _resolve_root_path(resolved_output_root, settings_path)
    config = {
        "settings_path": str(settings_path) if settings_path else None,
        "data_root": data_root,
        "output_root": output_root,
        "grid": _resolve_config_path(
            resolved_grid, root=data_root, settings_path=settings_path
        ),
        "cell": _resolve_config_path(
            resolved_cell, root=data_root, settings_path=settings_path
        ),
        "grid_lib": _resolve_config_path(
            resolved_grid_lib, root=data_root, settings_path=settings_path
        ),
        "cell_lib": _resolve_config_path(
            resolved_cell_lib, root=data_root, settings_path=settings_path
        ),
        "manifest": _resolve_config_path(
            resolved_manifest, root=data_root, settings_path=settings_path
        ),
        "outdir": _resolve_config_path(
            resolved_outdir, root=output_root, settings_path=settings_path
        ),
        "backed": bool(resolved_backed),
        "mixed_low": float(resolved_mixed_low),
        "mixed_high": float(resolved_mixed_high),
        "min_umi": int(resolved_min_umi),
        "human_patterns": _normalize_patterns(
            resolved_human_patterns, DEFAULT_HUMAN_PATTERNS
        ),
        "pig_patterns": _normalize_patterns(resolved_pig_patterns, DEFAULT_PIG_PATTERNS),
        "make_plots": bool(resolved_make_plots),
        "chunk_size": int(resolved_chunk_size),
    }
    _validate_thresholds(config["mixed_low"], config["mixed_high"], config["min_umi"])
    if config["chunk_size"] <= 0:
        raise ValueError(f"chunk_size must be positive, got {config['chunk_size']}")
    return config


def _validate_thresholds(mixed_low: float, mixed_high: float, min_umi: int) -> None:
    if mixed_low < 0 or mixed_high > 1 or mixed_low >= mixed_high:
        raise ValueError(
            f"Invalid thresholds: mixed_low={mixed_low}, mixed_high={mixed_high}. "
            "Require 0 <= mixed_low < mixed_high <= 1."
        )
    if min_umi < 1:
        raise ValueError(f"min_umi must be >= 1, got {min_umi}")


def _is_sparse_like(x: Any) -> bool:
    if sp.issparse(x):
        return True
    fmt = getattr(x, "format", None)
    return isinstance(fmt, str) and fmt.lower() in {"csr", "csc"}


def _close_backed(adata: ad.AnnData) -> None:
    file_manager = getattr(adata, "file", None)
    if file_manager is None:
        return
    close_fn = getattr(file_manager, "close", None)
    if callable(close_fn):
        close_fn()


def _count_non_integer_fraction(data: np.ndarray) -> int:
    return int(np.count_nonzero(np.abs(data - np.rint(data)) > 1e-6))


def _iter_blocks(adata: ad.AnnData, chunk_size: int) -> Iterable[tuple[int, int, Any]]:
    for start in range(0, adata.n_obs, chunk_size):
        end = min(start + chunk_size, adata.n_obs)
        yield start, end, adata.X[start:end]


def _compute_row_sums_and_integrity(
    adata: ad.AnnData, chunk_size: int
) -> dict[str, Any]:
    row_sums = np.zeros(adata.n_obs, dtype=np.float64)
    total_nonzero = 0
    non_integer_nonzero = 0
    negative_entries = 0

    for start, end, block in _iter_blocks(adata, chunk_size):
        if sp.issparse(block):
            block = block.tocsr()
            data = block.data
            row_sums[start:end] = np.asarray(block.sum(axis=1)).ravel()
            total_nonzero += int(data.size)
            if data.size:
                non_integer_nonzero += _count_non_integer_fraction(data)
                negative_entries += int(np.count_nonzero(data < 0))
        else:
            arr = np.asarray(block)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            row_sums[start:end] = arr.sum(axis=1, dtype=np.float64)
            nz_mask = arr != 0
            nz = int(np.count_nonzero(nz_mask))
            total_nonzero += nz
            if nz:
                non_integer_nonzero += _count_non_integer_fraction(arr[nz_mask])
            negative_entries += int(np.count_nonzero(arr < 0))

    non_integer_fraction = (
        float(non_integer_nonzero / total_nonzero) if total_nonzero else 0.0
    )
    return {
        "row_sums": row_sums,
        "total_nonzero": int(total_nonzero),
        "non_integer_nonzero": int(non_integer_nonzero),
        "non_integer_fraction_nonzero": non_integer_fraction,
        "negative_entries": int(negative_entries),
    }


def _infer_species_masks(
    var_names: np.ndarray, human_patterns: Sequence[str], pig_patterns: Sequence[str]
) -> dict[str, Any]:
    lowered = np.asarray([str(name).lower() for name in var_names], dtype=object)
    n_vars = lowered.size
    human_hit = np.zeros(n_vars, dtype=bool)
    pig_hit = np.zeros(n_vars, dtype=bool)

    for token in human_patterns:
        human_hit |= np.fromiter((token in name for name in lowered), dtype=bool)
    for token in pig_patterns:
        pig_hit |= np.fromiter((token in name for name in lowered), dtype=bool)

    ambiguous = human_hit & pig_hit
    human_only = human_hit & ~pig_hit
    pig_only = pig_hit & ~human_hit
    unassigned = ~(human_hit | pig_hit)

    strip_tokens = tuple(
        sorted(set([*human_patterns, *pig_patterns]), key=len, reverse=True)
    )

    def _normalize_symbol(name: str) -> str:
        symbol = name.lower()
        for token in strip_tokens:
            symbol = symbol.replace(token, "")
        return "".join(char for char in symbol if char.isalnum())

    symbol_species: dict[str, str] = {}
    for idx, gene in enumerate(var_names):
        if not (human_only[idx] or pig_only[idx]):
            continue
        normalized = _normalize_symbol(str(gene))
        if not normalized:
            continue
        label = "human" if human_only[idx] else "pig"
        current = symbol_species.get(normalized)
        if current is None:
            symbol_species[normalized] = label
        elif current != label:
            symbol_species[normalized] = "both"

    collisions = sorted([key for key, val in symbol_species.items() if val == "both"])

    return {
        "human_only_mask": human_only,
        "pig_only_mask": pig_only,
        "ambiguous_mask": ambiguous,
        "unassigned_mask": unassigned,
        "human_only_count": int(np.count_nonzero(human_only)),
        "pig_only_count": int(np.count_nonzero(pig_only)),
        "ambiguous_count": int(np.count_nonzero(ambiguous)),
        "unassigned_count": int(np.count_nonzero(unassigned)),
        "collision_count": int(len(collisions)),
        "collision_examples": collisions[:15],
    }


def _row_sums_for_feature_indices(
    adata: ad.AnnData, feature_idx: np.ndarray, chunk_size: int
) -> np.ndarray:
    out = np.zeros(adata.n_obs, dtype=np.float64)
    if feature_idx.size == 0:
        return out
    for start in range(0, adata.n_obs, chunk_size):
        end = min(start + chunk_size, adata.n_obs)
        block = adata.X[start:end, feature_idx]
        if sp.issparse(block):
            out[start:end] = np.asarray(block.sum(axis=1)).ravel()
        else:
            arr = np.asarray(block)
            if arr.ndim == 1:
                arr = arr.reshape(-1, 1)
            out[start:end] = arr.sum(axis=1, dtype=np.float64)
    return out


def _fraction(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return float("nan")
    return float(numerator / denominator)


def _summarize_dataset(
    *,
    path: Path,
    label: str,
    backed: bool,
    mixed_low: float,
    mixed_high: float,
    min_umi: int,
    human_patterns: Sequence[str],
    pig_patterns: Sequence[str],
    chunk_size: int,
    collector: MessageCollector,
) -> tuple[dict[str, Any], DatasetContext]:
    if not path.exists():
        raise FileNotFoundError(f"{label} input file not found: {path}")

    print(f"[upfront-qc] reading {label}: {path}", file=sys.stderr)
    mode = "r" if backed else None
    adata = ad.read_h5ad(path, backed=mode)
    try:
        x = adata.X
        is_sparse = _is_sparse_like(x)
        dtype = str(getattr(x, "dtype", "unknown"))
        integrity = _compute_row_sums_and_integrity(adata, chunk_size)
        row_sums = integrity["row_sums"]
        nnz = (
            int(getattr(x, "nnz", integrity["total_nonzero"]))
            if is_sparse
            else int(integrity["total_nonzero"])
        )

        var_names = np.asarray([str(v) for v in adata.var_names], dtype=object)
        obs_names = np.asarray([str(v) for v in adata.obs_names], dtype=object)
        var_unique = bool(adata.var_names.is_unique)
        obs_unique = bool(adata.obs_names.is_unique)
        casefold_dupes = int(len(var_names) - len({name.lower() for name in var_names}))

        species = _infer_species_masks(var_names, human_patterns, pig_patterns)
        human_idx = np.flatnonzero(species["human_only_mask"])
        pig_idx = np.flatnonzero(species["pig_only_mask"])

        human_counts = _row_sums_for_feature_indices(adata, human_idx, chunk_size)
        pig_counts = _row_sums_for_feature_indices(adata, pig_idx, chunk_size)
        species_total = human_counts + pig_counts
        valid_mask = species_total >= float(min_umi)
        n_valid = int(np.count_nonzero(valid_mask))
        human_fraction = np.full(adata.n_obs, np.nan, dtype=np.float64)
        positive_total = species_total > 0
        human_fraction[positive_total] = (
            human_counts[positive_total] / species_total[positive_total]
        )

        mixed_mask = (
            valid_mask
            & (human_fraction >= mixed_low)
            & (human_fraction <= mixed_high)
            & np.isfinite(human_fraction)
        )
        mixed_fraction = _fraction(
            float(np.count_nonzero(mixed_mask)),
            float(np.count_nonzero(valid_mask)),
        )
        human_dominant_fraction = _fraction(
            float(np.count_nonzero(valid_mask & (human_fraction > mixed_high))),
            float(np.count_nonzero(valid_mask)),
        )
        pig_dominant_fraction = _fraction(
            float(np.count_nonzero(valid_mask & (human_fraction < mixed_low))),
            float(np.count_nonzero(valid_mask)),
        )

        path_name_lower = path.name.lower()
        if "raw" in path_name_lower and integrity["non_integer_fraction_nonzero"] > 0.01:
            pct = 100.0 * integrity["non_integer_fraction_nonzero"]
            collector.warn(
                f"{label.upper()}_NON_INTEGER_RAW",
                (
                    f"{label} appears to be raw but {pct:.2f}% of nonzero entries are "
                    "non-integer-like."
                ),
            )

        if integrity["negative_entries"] > 0:
            collector.fail(
                f"{label.upper()}_NEGATIVE_COUNTS",
                f"{label} has {integrity['negative_entries']} negative count entries.",
            )

        if not var_unique:
            collector.fail(
                f"{label.upper()}_VAR_NOT_UNIQUE",
                f"{label} var_names are not unique.",
            )
        if not obs_unique:
            collector.fail(
                f"{label.upper()}_OBS_NOT_UNIQUE",
                f"{label} obs_names are not unique.",
            )
        if casefold_dupes > 0:
            collector.warn(
                f"{label.upper()}_VAR_CASE_COLLISION",
                f"{label} has {casefold_dupes} case-insensitive duplicate var_names.",
            )

        if species["human_only_count"] == 0:
            collector.fail(
                f"{label.upper()}_NO_HUMAN_FEATURES",
                f"{label} has zero human-like features with current patterns.",
            )
        if species["pig_only_count"] == 0:
            collector.fail(
                f"{label.upper()}_NO_PIG_FEATURES",
                f"{label} has zero pig-like features with current patterns.",
            )

        ambiguous_fraction = _fraction(
            float(species["ambiguous_count"]), float(adata.n_vars)
        )
        if not math.isnan(ambiguous_fraction) and ambiguous_fraction > 0.01:
            collector.warn(
                f"{label.upper()}_AMBIGUOUS_FEATURES",
                (
                    f"{label} has {100.0 * ambiguous_fraction:.2f}% ambiguous features "
                    "that match both species patterns."
                ),
            )
        if species["collision_count"] > 0:
            collector.warn(
                f"{label.upper()}_FEATURE_COLLISIONS",
                (
                    f"{label} has {species['collision_count']} normalized feature "
                    "symbols present in both species."
                ),
            )

        if n_valid == 0:
            collector.fail(
                f"{label.upper()}_NO_VALID_SPOTS",
                (
                    f"{label} has zero observations with >= {min_umi} inferred "
                    "species UMIs."
                ),
            )

        low_umi_fraction = _fraction(
            float(np.count_nonzero(row_sums < float(min_umi))), float(adata.n_obs)
        )
        if not math.isnan(low_umi_fraction) and low_umi_fraction > 0.25:
            collector.warn(
                f"{label.upper()}_LOW_UMI_FRACTION",
                (
                    f"{label} has {100.0 * low_umi_fraction:.2f}% observations with "
                    f"total counts below min_umi ({min_umi})."
                ),
            )

        metrics = {
            "path": str(path),
            "shape": [int(adata.n_obs), int(adata.n_vars)],
            "x_type": type(x).__name__,
            "x_dtype": dtype,
            "is_sparse_like": bool(is_sparse),
            "nnz": int(nnz),
            "row_sum_stats": {
                "min": float(np.min(row_sums)) if adata.n_obs else 0.0,
                "max": float(np.max(row_sums)) if adata.n_obs else 0.0,
                "mean": float(np.mean(row_sums)) if adata.n_obs else 0.0,
                "median": float(np.median(row_sums)) if adata.n_obs else 0.0,
                "total": float(np.sum(row_sums)),
            },
            "integrity": {
                "total_nonzero": int(integrity["total_nonzero"]),
                "non_integer_nonzero": int(integrity["non_integer_nonzero"]),
                "non_integer_fraction_nonzero": float(
                    integrity["non_integer_fraction_nonzero"]
                ),
                "negative_entries": int(integrity["negative_entries"]),
            },
            "name_checks": {
                "var_names_unique": var_unique,
                "obs_names_unique": obs_unique,
                "case_insensitive_var_name_collisions": int(casefold_dupes),
            },
            "species_features": {
                "human_only_count": int(species["human_only_count"]),
                "pig_only_count": int(species["pig_only_count"]),
                "ambiguous_count": int(species["ambiguous_count"]),
                "unassigned_count": int(species["unassigned_count"]),
                "collision_count": int(species["collision_count"]),
                "collision_examples": species["collision_examples"],
            },
            "mixing": {
                "mixed_low": float(mixed_low),
                "mixed_high": float(mixed_high),
                "min_umi": int(min_umi),
                "n_valid_obs": int(n_valid),
                "mixed_fraction": float(mixed_fraction),
                "human_dominant_fraction": float(human_dominant_fraction),
                "pig_dominant_fraction": float(pig_dominant_fraction),
            },
        }

        context = DatasetContext(
            label=label,
            path=path,
            obs_names=obs_names,
            var_names=var_names,
            row_sums=row_sums,
            human_fraction=human_fraction,
            valid_mask=valid_mask,
            mixed_mask=mixed_mask,
            mixed_fraction=float(mixed_fraction),
        )
        return metrics, context
    finally:
        if backed:
            _close_backed(adata)


def _try_parse_float(value: str) -> Optional[float]:
    try:
        return float(value)
    except Exception:
        return None


def _read_effective_lib_file(path: Path) -> tuple[np.ndarray, Optional[list[str]], str]:
    values: list[float] = []
    ids: list[str] = []
    with_ids = False

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "," in line and "\t" not in line:
            parts = [part.strip() for part in line.split(",") if part.strip()]
        else:
            parts = line.split()
        if not parts:
            continue

        if len(parts) == 1:
            parsed = _try_parse_float(parts[0])
            if parsed is None:
                continue
            values.append(parsed)
            if with_ids:
                ids.append(f"row_{len(values) - 1}")
            continue

        numeric_idx = None
        numeric_value: Optional[float] = None
        for idx in range(len(parts) - 1, -1, -1):
            parsed = _try_parse_float(parts[idx])
            if parsed is not None:
                numeric_idx = idx
                numeric_value = parsed
                break
        if numeric_idx is None or numeric_value is None:
            continue

        values.append(numeric_value)
        candidate_id = None
        for idx, token in enumerate(parts):
            if idx == numeric_idx:
                continue
            if _try_parse_float(token) is None:
                candidate_id = token
                break
        if candidate_id is not None:
            ids.append(candidate_id)
            with_ids = True
        elif with_ids:
            ids.append(f"row_{len(values) - 1}")

    if not values:
        raise ValueError(f"No numeric library sizes were parsed from {path}")
    if with_ids and len(ids) != len(values):
        raise ValueError(f"Failed to parse ids/values consistently from {path}")

    mode = "id_value" if with_ids else "value_only"
    return np.asarray(values, dtype=np.float64), (ids if with_ids else None), mode


def _safe_corrcoef(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2 or b.size < 2:
        return float("nan")
    if np.nanstd(a) == 0 or np.nanstd(b) == 0:
        return float("nan")
    corr = np.corrcoef(a, b)[0, 1]
    return float(corr)


def _check_library_sizes(
    *,
    lib_path: Optional[Path],
    ctx: DatasetContext,
    collector: MessageCollector,
) -> dict[str, Any]:
    if lib_path is None:
        return {"provided": False}
    if not lib_path.exists():
        collector.fail(
            f"{ctx.label.upper()}_LIB_MISSING",
            f"{ctx.label} library file not found: {lib_path}",
        )
        return {"provided": True, "path": str(lib_path), "exists": False}

    values, ids, parse_mode = _read_effective_lib_file(lib_path)
    metrics: dict[str, Any] = {
        "provided": True,
        "path": str(lib_path),
        "exists": True,
        "parse_mode": parse_mode,
        "rows_in_file": int(values.size),
    }

    if np.count_nonzero(np.isfinite(values)) != values.size:
        collector.fail(
            f"{ctx.label.upper()}_LIB_NONFINITE",
            f"{ctx.label} library file has non-finite values.",
        )
    if np.any(values < 0):
        collector.fail(
            f"{ctx.label.upper()}_LIB_NEGATIVE",
            f"{ctx.label} library file has negative values.",
        )

    if ids is None:
        if values.size != ctx.obs_names.size:
            collector.fail(
                f"{ctx.label.upper()}_LIB_LEN_MISMATCH",
                (
                    f"{ctx.label} library file length ({values.size}) does not match "
                    f"n_obs ({ctx.obs_names.size})."
                ),
            )
            n = min(values.size, ctx.obs_names.size)
        else:
            n = values.size
        aligned_lib = values[:n]
        aligned_counts = ctx.row_sums[:n]
        metrics["match_mode"] = "positional"
        metrics["matched_obs"] = int(n)
        metrics["match_fraction"] = _fraction(float(n), float(ctx.obs_names.size))
    else:
        obs_to_idx = {obs: idx for idx, obs in enumerate(ctx.obs_names)}
        obs_idx: list[int] = []
        lib_vals: list[float] = []
        for obs_id, value in zip(ids, values):
            idx = obs_to_idx.get(obs_id)
            if idx is None:
                continue
            obs_idx.append(idx)
            lib_vals.append(float(value))
        if not obs_idx:
            collector.fail(
                f"{ctx.label.upper()}_LIB_ID_MISMATCH",
                (
                    f"{ctx.label} library file ids did not match any obs_names in "
                    f"{ctx.path.name}."
                ),
            )
            aligned_lib = np.asarray([], dtype=np.float64)
            aligned_counts = np.asarray([], dtype=np.float64)
            overlap_fraction = 0.0
        else:
            order = np.argsort(np.asarray(obs_idx, dtype=np.int64))
            matched_idx = np.asarray(obs_idx, dtype=np.int64)[order]
            aligned_lib = np.asarray(lib_vals, dtype=np.float64)[order]
            aligned_counts = ctx.row_sums[matched_idx]
            overlap_fraction = float(matched_idx.size / ctx.obs_names.size)
            if overlap_fraction < 0.8:
                collector.fail(
                    f"{ctx.label.upper()}_LIB_LOW_ID_OVERLAP",
                    (
                        f"{ctx.label} library id overlap with obs_names is low: "
                        f"{100.0 * overlap_fraction:.2f}%."
                    ),
                )
            elif overlap_fraction < 0.95:
                collector.warn(
                    f"{ctx.label.upper()}_LIB_PARTIAL_ID_OVERLAP",
                    (
                        f"{ctx.label} library id overlap is partial: "
                        f"{100.0 * overlap_fraction:.2f}%."
                    ),
                )
        metrics["match_mode"] = "obs_id"
        metrics["matched_obs"] = int(aligned_lib.size)
        metrics["match_fraction"] = float(overlap_fraction)

    corr = _safe_corrcoef(aligned_lib, aligned_counts)
    metrics["pearson_corr_vs_total_counts"] = float(corr)
    if not math.isnan(corr):
        if corr < 0.6:
            collector.fail(
                f"{ctx.label.upper()}_LIB_CORR_LOW",
                f"{ctx.label} library sizes correlate poorly with total counts (r={corr:.3f}).",
            )
        elif corr < 0.9:
            collector.warn(
                f"{ctx.label.upper()}_LIB_CORR_WARN",
                f"{ctx.label} library sizes have moderate correlation with total counts (r={corr:.3f}).",
            )
    else:
        collector.warn(
            f"{ctx.label.upper()}_LIB_CORR_UNDEFINED",
            f"{ctx.label} library/total count correlation is undefined (insufficient variance).",
        )

    positive_mask = aligned_counts > 0
    if np.any(positive_mask):
        ratios = aligned_lib[positive_mask] / aligned_counts[positive_mask]
        median_ratio = float(np.median(ratios))
    else:
        median_ratio = float("nan")
    metrics["median_lib_to_count_ratio"] = median_ratio
    if not math.isnan(median_ratio) and (median_ratio < 0.05 or median_ratio > 20):
        collector.warn(
            f"{ctx.label.upper()}_LIB_SCALE_ODD",
            (
                f"{ctx.label} library size scale differs strongly from raw totals "
                f"(median ratio={median_ratio:.3f})."
            ),
        )
    return metrics


def _extract_experiment_token(path: Optional[Path]) -> Optional[str]:
    if path is None:
        return None
    stem = path.name
    if stem.endswith(".h5ad"):
        stem = stem[:-5]
    return stem.split("_")[0].split(".")[0]


def _flatten_json_strings(obj: Any, out: list[str]) -> None:
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, dict):
        for key, value in obj.items():
            out.append(str(key))
            _flatten_json_strings(value, out)
    elif isinstance(obj, list):
        for item in obj:
            _flatten_json_strings(item, out)


def _check_manifest(
    *,
    manifest_path: Optional[Path],
    grid_path: Path,
    cell_path: Path,
    grid_lib_path: Optional[Path],
    cell_lib_path: Optional[Path],
    collector: MessageCollector,
) -> dict[str, Any]:
    if manifest_path is None:
        return {"provided": False}

    if not manifest_path.exists():
        collector.fail("MANIFEST_MISSING", f"manifest file not found: {manifest_path}")
        return {"provided": True, "path": str(manifest_path), "exists": False}

    manifest_obj = json.loads(manifest_path.read_text(encoding="utf-8"))
    strings: list[str] = []
    _flatten_json_strings(manifest_obj, strings)
    lowered = [val.lower() for val in strings]

    inputs = {
        "grid": grid_path,
        "cell": cell_path,
        "grid_lib": grid_lib_path,
        "cell_lib": cell_lib_path,
    }
    mentions: dict[str, bool] = {}
    for key, path in inputs.items():
        if path is None:
            continue
        pname = path.name.lower()
        pfull = str(path).lower()
        mentioned = any((pname in token) or (pfull in token) for token in lowered)
        mentions[key] = bool(mentioned)
        if not mentioned:
            collector.warn(
                f"MANIFEST_MISSING_{key.upper()}",
                f"{key} path/name not found in manifest content: {path.name}",
            )

    return {
        "provided": True,
        "path": str(manifest_path),
        "exists": True,
        "mentions": mentions,
        "string_field_count": int(len(strings)),
    }


def _cross_dataset_checks(
    *,
    grid_ctx: DatasetContext,
    cell_ctx: DatasetContext,
    collector: MessageCollector,
) -> dict[str, Any]:
    grid_features = set(grid_ctx.var_names.tolist())
    cell_features = set(cell_ctx.var_names.tolist())
    inter = len(grid_features & cell_features)
    union = len(grid_features | cell_features)
    min_size = min(len(grid_features), len(cell_features))
    overlap_min = _fraction(float(inter), float(min_size)) if min_size else float("nan")
    overlap_union = _fraction(float(inter), float(union)) if union else float("nan")

    if not math.isnan(overlap_min):
        if overlap_min < 0.5:
            collector.fail(
                "GRID_CELL_VAR_OVERLAP_LOW",
                f"grid/cell feature overlap is low ({100.0 * overlap_min:.2f}% of min set).",
            )
        elif overlap_min < 0.9:
            collector.warn(
                "GRID_CELL_VAR_OVERLAP_WARN",
                (
                    "grid/cell feature overlap is below expected for matched outputs "
                    f"({100.0 * overlap_min:.2f}% of min set)."
                ),
            )

    grid_mixed = grid_ctx.mixed_fraction
    cell_mixed = cell_ctx.mixed_fraction
    delta = cell_mixed - grid_mixed
    ratio = (cell_mixed + 1e-9) / (grid_mixed + 1e-9)

    interpretation = "Unable to interpret mixing due to missing valid observations."
    if not (math.isnan(grid_mixed) or math.isnan(cell_mixed)):
        if grid_mixed < 0.05 and cell_mixed >= 0.15 and delta >= 0.1:
            interpretation = (
                "Cell/nucleus binning shows substantially more mixed-species signals "
                "than grid-level bins, consistent with binning/expansion artifacts."
            )
            collector.fail(
                "MIXING_CELL_HIGH_VS_GRID",
                (
                    "Cell mixed fraction is substantially higher than grid mixed "
                    f"fraction ({cell_mixed:.3f} vs {grid_mixed:.3f})."
                ),
            )
        elif grid_mixed >= 0.15 and cell_mixed >= 0.15:
            interpretation = (
                "Mixed-species signal is already present at grid level and remains "
                "high after cell/nucleus binning."
            )
            collector.warn(
                "MIXING_ALREADY_IN_GRID",
                (
                    "Both grid and cell have elevated mixed-species fractions "
                    f"({grid_mixed:.3f}, {cell_mixed:.3f})."
                ),
            )
        elif delta >= 0.1:
            interpretation = (
                "Cell/nucleus bins have moderately increased mixed-species signal "
                "relative to grid bins."
            )
            collector.warn(
                "MIXING_CELL_ELEVATED",
                (
                    "Cell mixed fraction exceeds grid mixed fraction by "
                    f"{delta:.3f}."
                ),
            )
        elif grid_mixed < 0.05 and cell_mixed < 0.05:
            interpretation = (
                "Both grid and cell outputs show low mixed-species fractions."
            )
        else:
            interpretation = (
                "Grid and cell mixed-species fractions are similar without a strong "
                "shift attributable to binning."
            )

        if grid_mixed >= 0.6 or cell_mixed >= 0.6:
            collector.fail(
                "MIXING_EXTREME",
                (
                    "At least one modality has an extreme mixed-species fraction "
                    f"(grid={grid_mixed:.3f}, cell={cell_mixed:.3f})."
                ),
            )

    return {
        "shared_feature_count": int(inter),
        "feature_overlap_fraction_of_min": float(overlap_min),
        "feature_overlap_fraction_of_union": float(overlap_union),
        "grid_mixed_fraction": float(grid_mixed),
        "cell_mixed_fraction": float(cell_mixed),
        "mixed_fraction_delta_cell_minus_grid": float(delta),
        "mixed_fraction_ratio_cell_over_grid": float(ratio),
        "interpretation": interpretation,
    }


def _check_path_alignment(
    *,
    grid_path: Path,
    cell_path: Path,
    grid_lib_path: Optional[Path],
    cell_lib_path: Optional[Path],
    collector: MessageCollector,
) -> dict[str, Any]:
    grid_token = _extract_experiment_token(grid_path)
    cell_token = _extract_experiment_token(cell_path)
    grid_lib_token = _extract_experiment_token(grid_lib_path)
    cell_lib_token = _extract_experiment_token(cell_lib_path)

    if grid_token and cell_token and grid_token != cell_token:
        collector.fail(
            "EXPERIMENT_TOKEN_MISMATCH_GRID_CELL",
            (
                f"grid and cell inputs appear to be from different experiments: "
                f"{grid_token} vs {cell_token}"
            ),
        )
    if grid_lib_token and grid_token and grid_lib_token != grid_token:
        collector.fail(
            "EXPERIMENT_TOKEN_MISMATCH_GRID_LIB",
            (
                "grid library file token does not match grid h5ad token: "
                f"{grid_lib_token} vs {grid_token}"
            ),
        )
    if cell_lib_token and cell_token and cell_lib_token != cell_token:
        collector.fail(
            "EXPERIMENT_TOKEN_MISMATCH_CELL_LIB",
            (
                "cell library file token does not match cell h5ad token: "
                f"{cell_lib_token} vs {cell_token}"
            ),
        )
    return {
        "grid_token": grid_token,
        "cell_token": cell_token,
        "grid_lib_token": grid_lib_token,
        "cell_lib_token": cell_lib_token,
    }


def _to_jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(key): _to_jsonable(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [_to_jsonable(value) for value in obj]
    if isinstance(obj, tuple):
        return [_to_jsonable(value) for value in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def _write_outputs(
    *,
    outdir: Path,
    metrics: dict[str, Any],
    collector: MessageCollector,
) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    warnings_path = outdir / "qc_warnings.txt"
    metrics_path = outdir / "qc_metrics.json"
    report_path = outdir / "qc_report.md"

    warning_lines = collector.as_lines()
    warnings_path.write_text(
        "\n".join(warning_lines) + ("\n" if warning_lines else ""),
        encoding="utf-8",
    )

    metrics_path.write_text(
        json.dumps(_to_jsonable(metrics), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    report_lines = [
        "# Upfront Xenograft QC Report",
        "",
        "## Inputs",
        f"- Grid raw h5ad: `{metrics['inputs']['grid']}`",
        f"- Cell raw h5ad: `{metrics['inputs']['cell']}`",
        f"- Grid effective lib size file: `{metrics['inputs']['grid_lib']}`",
        f"- Cell effective lib size file: `{metrics['inputs']['cell_lib']}`",
        f"- Manifest: `{metrics['inputs']['manifest']}`",
        f"- Backed mode: `{metrics['settings']['backed']}`",
        "",
        "## Thresholds",
        f"- `mixed_low`: `{metrics['settings']['mixed_low']}`",
        f"- `mixed_high`: `{metrics['settings']['mixed_high']}`",
        f"- `min_umi`: `{metrics['settings']['min_umi']}`",
        "",
        "## Dataset Summaries",
    ]
    for label in ("grid", "cell"):
        ds = metrics[label]
        report_lines.extend(
            [
                f"### {label.title()}",
                f"- Shape: `{tuple(ds['shape'])}`",
                f"- Matrix: `{ds['x_type']}` dtype=`{ds['x_dtype']}` sparse_like=`{ds['is_sparse_like']}` nnz=`{ds['nnz']}`",
                (
                    "- Non-integer nonzero fraction: "
                    f"`{ds['integrity']['non_integer_fraction_nonzero']:.6f}`"
                ),
                f"- Mixed fraction (valid obs): `{ds['mixing']['mixed_fraction']:.6f}`",
                (
                    "- Species features (human/pig/ambiguous/unassigned): "
                    f"`{ds['species_features']['human_only_count']}` / "
                    f"`{ds['species_features']['pig_only_count']}` / "
                    f"`{ds['species_features']['ambiguous_count']}` / "
                    f"`{ds['species_features']['unassigned_count']}`"
                ),
            ]
        )

    cross = metrics["cross_checks"]
    report_lines.extend(
        [
            "",
            "## Cross-File Checks",
            (
                "- Feature overlap (intersection/min-set): "
                f"`{cross['feature_overlap_fraction_of_min']:.6f}`"
            ),
            (
                "- Mixed fraction delta (cell-grid): "
                f"`{cross['mixed_fraction_delta_cell_minus_grid']:.6f}`"
            ),
            f"- Interpretation: {cross['interpretation']}",
            "",
            "## Warnings And Failures",
        ]
    )
    if warning_lines:
        report_lines.extend([f"- {line}" for line in warning_lines])
    else:
        report_lines.append("- None")

    report_lines.extend(
        [
            "",
            "## Final Status",
            f"- WARN count: `{metrics['status']['warn_count']}`",
            f"- FAIL count: `{metrics['status']['fail_count']}`",
            f"- Exit code: `{metrics['status']['exit_code']}`",
        ]
    )
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")


def _write_resolved_settings(outdir: Path, settings: dict[str, Any]) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    payload = {
        "qc": {
            "inputs": {
                "data_dir": str(settings["data_root"]) if settings["data_root"] else None,
                "grid": str(settings["grid"]),
                "cell": str(settings["cell"]),
                "grid_lib": str(settings["grid_lib"]) if settings["grid_lib"] else None,
                "cell_lib": str(settings["cell_lib"]) if settings["cell_lib"] else None,
                "manifest": str(settings["manifest"]) if settings["manifest"] else None,
            },
            "output": {
                "outdir": str(settings["outdir"]),
                "backed": bool(settings["backed"]),
                "make_plots": bool(settings["make_plots"]),
                "chunk_size": int(settings["chunk_size"]),
            },
            "thresholds": {
                "mixed_low": float(settings["mixed_low"]),
                "mixed_high": float(settings["mixed_high"]),
                "min_umi": int(settings["min_umi"]),
            },
            "species_patterns": {
                "human": list(settings["human_patterns"]),
                "pig": list(settings["pig_patterns"]),
            },
        }
    }
    if settings.get("output_root") is not None:
        payload["paths"] = {"output_root": str(settings["output_root"])}
    (outdir / "qc_settings_resolved.yml").write_text(
        yaml.safe_dump(payload, sort_keys=False),
        encoding="utf-8",
    )


def _write_plots(
    *,
    outdir: Path,
    grid_ctx: DatasetContext,
    cell_ctx: DatasetContext,
    mixed_low: float,
    mixed_high: float,
    collector: MessageCollector,
) -> None:
    if not _HAS_MATPLOTLIB:
        collector.warn(
            "MATPLOTLIB_UNAVAILABLE",
            "matplotlib is unavailable, skipping optional QC plots.",
        )
        return

    plot_dir = outdir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    for ctx in (grid_ctx, cell_ctx):
        mask = ctx.valid_mask & np.isfinite(ctx.human_fraction)
        vals = ctx.human_fraction[mask]
        if vals.size == 0:
            continue
        plt.figure(figsize=(6, 4))
        plt.hist(vals, bins=np.linspace(0.0, 1.0, 51), color="#4b6a9b", alpha=0.9)
        plt.axvline(mixed_low, color="orange", linestyle="--", linewidth=1)
        plt.axvline(mixed_high, color="orange", linestyle="--", linewidth=1)
        plt.xlabel("Human fraction among inferred species UMIs")
        plt.ylabel("Observations")
        plt.title(f"{ctx.label.title()} species fraction histogram")
        plt.tight_layout()
        plt.savefig(plot_dir / f"{ctx.label}_human_fraction_hist.png", dpi=180)
        plt.close()

    plt.figure(figsize=(5, 4))
    plt.bar(
        ["grid", "cell"],
        [grid_ctx.mixed_fraction, cell_ctx.mixed_fraction],
        color=["#507c5c", "#9d5d5d"],
    )
    plt.ylim(0.0, 1.0)
    plt.ylabel("Mixed-species fraction")
    plt.title("Grid vs Cell mixed-species fraction")
    plt.tight_layout()
    plt.savefig(plot_dir / "mixed_fraction_compare.png", dpi=180)
    plt.close()


def run_upfront_qc(
    *,
    grid: Path,
    cell: Path,
    outdir: Path,
    grid_lib: Optional[Path] = None,
    cell_lib: Optional[Path] = None,
    manifest: Optional[Path] = None,
    backed: bool = False,
    mixed_low: float = 0.1,
    mixed_high: float = 0.9,
    min_umi: int = 50,
    human_patterns: Sequence[str] = DEFAULT_HUMAN_PATTERNS,
    pig_patterns: Sequence[str] = DEFAULT_PIG_PATTERNS,
    make_plots: bool = True,
    chunk_size: int = 2048,
    settings_snapshot: Optional[dict[str, Any]] = None,
) -> tuple[int, dict[str, Any]]:
    _validate_thresholds(mixed_low, mixed_high, min_umi)
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")

    collector = MessageCollector()
    outdir.mkdir(parents=True, exist_ok=True)

    grid_metrics, grid_ctx = _summarize_dataset(
        path=grid,
        label="grid",
        backed=backed,
        mixed_low=mixed_low,
        mixed_high=mixed_high,
        min_umi=min_umi,
        human_patterns=human_patterns,
        pig_patterns=pig_patterns,
        chunk_size=chunk_size,
        collector=collector,
    )
    cell_metrics, cell_ctx = _summarize_dataset(
        path=cell,
        label="cell",
        backed=backed,
        mixed_low=mixed_low,
        mixed_high=mixed_high,
        min_umi=min_umi,
        human_patterns=human_patterns,
        pig_patterns=pig_patterns,
        chunk_size=chunk_size,
        collector=collector,
    )

    grid_metrics["library_size_check"] = _check_library_sizes(
        lib_path=grid_lib,
        ctx=grid_ctx,
        collector=collector,
    )
    cell_metrics["library_size_check"] = _check_library_sizes(
        lib_path=cell_lib,
        ctx=cell_ctx,
        collector=collector,
    )

    token_alignment = _check_path_alignment(
        grid_path=grid,
        cell_path=cell,
        grid_lib_path=grid_lib,
        cell_lib_path=cell_lib,
        collector=collector,
    )
    manifest_checks = _check_manifest(
        manifest_path=manifest,
        grid_path=grid,
        cell_path=cell,
        grid_lib_path=grid_lib,
        cell_lib_path=cell_lib,
        collector=collector,
    )
    cross_checks = _cross_dataset_checks(
        grid_ctx=grid_ctx,
        cell_ctx=cell_ctx,
        collector=collector,
    )

    if make_plots:
        _write_plots(
            outdir=outdir,
            grid_ctx=grid_ctx,
            cell_ctx=cell_ctx,
            mixed_low=mixed_low,
            mixed_high=mixed_high,
            collector=collector,
        )

    exit_code = 2 if collector.fail_count > 0 else 0
    metrics: dict[str, Any] = {
        "inputs": {
            "grid": str(grid),
            "cell": str(cell),
            "grid_lib": str(grid_lib) if grid_lib else None,
            "cell_lib": str(cell_lib) if cell_lib else None,
            "manifest": str(manifest) if manifest else None,
        },
        "settings": {
            "backed": bool(backed),
            "mixed_low": float(mixed_low),
            "mixed_high": float(mixed_high),
            "min_umi": int(min_umi),
            "human_patterns": list(human_patterns),
            "pig_patterns": list(pig_patterns),
            "make_plots": bool(make_plots),
            "chunk_size": int(chunk_size),
        },
        "grid": grid_metrics,
        "cell": cell_metrics,
        "cross_checks": cross_checks,
        "path_alignment": token_alignment,
        "manifest_checks": manifest_checks,
        "messages": collector.as_dicts(),
        "status": {
            "warn_count": collector.warn_count,
            "fail_count": collector.fail_count,
            "exit_code": exit_code,
        },
    }

    _write_outputs(outdir=outdir, metrics=metrics, collector=collector)
    if settings_snapshot is not None:
        _write_resolved_settings(outdir=outdir, settings=settings_snapshot)
    print(
        (
            f"[upfront-qc] completed with {collector.warn_count} WARN and "
            f"{collector.fail_count} FAIL entries (exit={exit_code})"
        ),
        file=sys.stderr,
    )
    return exit_code, metrics


def run_upfront_qc_cli(
    *,
    settings_path: Optional[Path] = None,
    grid: Optional[Path] = None,
    cell: Optional[Path] = None,
    grid_lib: Optional[Path] = None,
    cell_lib: Optional[Path] = None,
    manifest: Optional[Path] = None,
    outdir: Optional[Path] = None,
    backed: Optional[bool] = None,
    mixed_low: Optional[float] = None,
    mixed_high: Optional[float] = None,
    min_umi: Optional[int] = None,
    human_patterns: Optional[str] = None,
    pig_patterns: Optional[str] = None,
    make_plots: Optional[bool] = None,
    chunk_size: Optional[int] = None,
) -> int:
    try:
        cfg = resolve_qc_run_config(
            settings_path=settings_path,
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
        exit_code, _ = run_upfront_qc(
            grid=cfg["grid"],
            cell=cfg["cell"],
            outdir=cfg["outdir"],
            grid_lib=cfg["grid_lib"],
            cell_lib=cfg["cell_lib"],
            manifest=cfg["manifest"],
            backed=cfg["backed"],
            mixed_low=cfg["mixed_low"],
            mixed_high=cfg["mixed_high"],
            min_umi=cfg["min_umi"],
            human_patterns=cfg["human_patterns"],
            pig_patterns=cfg["pig_patterns"],
            make_plots=cfg["make_plots"],
            chunk_size=cfg["chunk_size"],
            settings_snapshot=cfg,
        )
        return exit_code
    except Exception as exc:
        print(f"[upfront-qc] runtime error: {exc}", file=sys.stderr)
        return 1
