"""Declarative YAML recipes for reproducing, archiving and scripting DigiQual analyses."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

import yaml

from . import __version__
from .core import SimulationStudy
from .defaults import (
    CONFIDENCE_LEVELS,
    DEFAULT_N_BOOT,
    MAX_ALLOWED_VIF,
    MAX_AVG_CV,
    MAX_GAP_RATIO,
    MAX_MAX_CV,
    MIN_R2_SCORE,
    N_THRESHOLD_POINTS,
)
from .integration import NUISANCE_DISTRIBUTIONS, estimate_nuisance_distribution
from .io import read_results_csv

__all__ = [
    "RECIPE_VERSION",
    "build_recipe",
    "validate_recipe",
    "dumps_recipe",
    "save_recipe",
    "load_recipe",
    "run_recipe",
    "recipe_to_script",
]

logger = logging.getLogger(__name__)

RECIPE_VERSION = 1
"""Schema version written into every recipe file."""

_VALID_OVERRIDES = ("auto", "polynomial", "kriging")


def _to_plain(value: Any) -> Any:
    """Convert numpy scalars/tuples into plain Python types safe for yaml.safe_dump."""
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, (list, tuple)):
        return [_to_plain(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _to_plain(v) for k, v in value.items()}
    return value


def _as_float(value: Any, name: str) -> float:
    try:
<<<<<<< HEAD
        as_float = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric, got {value!r}.") from exc
    if not math.isfinite(as_float):
        raise ValueError(f"{name} must be a finite number, got {value!r}.")
    return as_float
=======
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be numeric, got {value!r}.") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return result
>>>>>>> 22e57d05c71f6a84e2a158491e120b9afe5e5d73


def _as_int(value: Any, name: str, *, minimum: int = 0) -> int:
    try:
        as_float = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}.") from exc
    if not as_float.is_integer() or int(as_float) < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}.")
    return int(as_float)


def _default_diagnostics() -> dict[str, float]:
    return {
        "max_gap_ratio": float(MAX_GAP_RATIO),
        "min_r2_score": float(MIN_R2_SCORE),
        "max_avg_cv": float(MAX_AVG_CV),
        "max_max_cv": float(MAX_MAX_CV),
        "max_allowed_vif": float(MAX_ALLOWED_VIF),
    }


def build_recipe(
    data_path: str,
    inputs: list[str],
    outcome: str,
    *,
    plot: list[str],
    threshold: float,
    integrate: dict[str, dict[str, Any]] | None = None,
    slice_values: dict[str, float] | None = None,
    diagnostics: dict[str, float] | None = None,
    model_override: str = "auto",
    force_degree: int | None = None,
    n_threshold_points: int = N_THRESHOLD_POINTS,
    n_boot: int = DEFAULT_N_BOOT,
    n_jobs: int = 1,
    target_pod: int = 90,
    confidence_level: int = 95,
    design: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct and validate a normalized recipe dictionary for a single DigiQual analysis.

    Args:
        data_path (str): Path or filename of the simulation results CSV.
        inputs (list[str]): Input column names used to fit the surrogate model.
        outcome (str): Outcome (signal) column name.
        plot (list[str]): One or two input column names to plot as PoIs.
        threshold (float): Signal detection threshold.
        integrate (dict | None): Mapping ``{col: {"dist": str, "bounds": [lo, hi]}}``
            for nuisance parameters to marginalise over.
        slice_values (dict | None): Fixed values for remaining sliced inputs.
        diagnostics (dict | None): Optional diagnostic threshold overrides.
        model_override (str): One of ``"auto"``, ``"polynomial"`` or ``"kriging"``.
        force_degree (int | None): Polynomial degree when ``model_override="polynomial"``.
        n_threshold_points (int): Number of thresholds in the pre-computed spectrum.
        n_boot (int): Number of bootstrap iterations for confidence bounds.
        n_jobs (int): Worker count for the bootstrap (``-1`` uses all cores except two).
        target_pod (int): Target PoD percentage used for reporting (e.g. ``90``).
        confidence_level (int): Confidence level percentage used for reporting (50, 90, 95 or 99).
        design (dict | None): Optional LHS design specification (``n_samples``, ``ranges``).

    Returns:
        dict: A validated, YAML-serialisable recipe dictionary.
    """
    diag = {**_default_diagnostics(), **(diagnostics or {})}
    recipe: dict[str, Any] = {
        "recipe_version": RECIPE_VERSION,
        "digiqual_version": __version__,
        "data": {
            "path": str(data_path),
            "inputs": list(inputs),
            "outcome": str(outcome),
        },
        "diagnostics": diag,
        "model": {
            "override": str(model_override).lower(),
            "degree": None if force_degree is None else int(force_degree),
        },
        "pod": {
            "plot": list(plot),
            "integrate": {
                str(col): {
                    "dist": str(spec.get("dist", "Uniform")),
                    "bounds": _to_plain(spec["bounds"]),
                }
                for col, spec in (integrate or {}).items()
            },
            "slice": {str(col): _to_plain(val) for col, val in (slice_values or {}).items()},
            "threshold": _to_plain(threshold),
            "n_threshold_points": int(n_threshold_points),
            "n_boot": int(n_boot),
            "n_jobs": int(n_jobs),
            "target_pod": int(target_pod),
            "confidence_level": int(confidence_level),
        },
    }
    if design is not None:
        recipe["design"] = _to_plain(design)
    return validate_recipe(recipe)


def validate_recipe(recipe: dict[str, Any]) -> dict[str, Any]:
    """Validate a recipe dictionary and return a normalized copy with defaults applied.

    Args:
        recipe (dict): Raw recipe dictionary (e.g. parsed from YAML).

    Returns:
        dict: Validated and normalized recipe dictionary.
    """
    if not isinstance(recipe, dict):
        raise ValueError("Recipe must be a mapping (YAML dictionary).")

    # --- Data ---
    data = recipe.get("data")
    if not isinstance(data, dict):
        raise ValueError("Recipe is missing required 'data' section.")
    data_path = data.get("path")
    if not isinstance(data_path, str) or not data_path.strip():
        raise ValueError("'data.path' must be a non-empty string.")
    inputs = data.get("inputs")
    if not isinstance(inputs, list) or not inputs or not all(isinstance(c, str) and c for c in inputs):
        raise ValueError("'data.inputs' must be a non-empty list of column names.")
    if len(set(inputs)) != len(inputs):
        raise ValueError("'data.inputs' contains duplicate column names.")
    outcome = data.get("outcome")
    if not isinstance(outcome, str) or not outcome:
        raise ValueError("'data.outcome' must be a non-empty string.")
    if outcome in inputs:
        raise ValueError(f"'data.outcome' ({outcome!r}) cannot also be in 'data.inputs'.")

    # --- Diagnostics ---
    raw_diag = recipe.get("diagnostics") or {}
    if not isinstance(raw_diag, dict):
        raise ValueError("'diagnostics' must be a mapping.")
    defaults = _default_diagnostics()
    diag = {
        key: _as_float(raw_diag.get(key, default), f"diagnostics.{key}")
        for key, default in defaults.items()
    }

    # --- Model ---
    raw_model = recipe.get("model") or {}
    if not isinstance(raw_model, dict):
        raise ValueError("'model' must be a mapping.")
    override = str(raw_model.get("override", "auto")).lower()
    if override not in _VALID_OVERRIDES:
        raise ValueError(f"'model.override' must be one of {_VALID_OVERRIDES}, got {override!r}.")
    raw_degree = raw_model.get("degree")
    degree = None if raw_degree is None else _as_int(raw_degree, "model.degree", minimum=1)
    if override != "polynomial":
        degree = None if raw_degree is None else degree

    # --- PoD ---
    raw_pod = recipe.get("pod")
    if not isinstance(raw_pod, dict):
        raise ValueError("Recipe is missing required 'pod' section.")
    plot = raw_pod.get("plot")
    if not isinstance(plot, list) or not (1 <= len(plot) <= 2) or not all(isinstance(c, str) for c in plot):
        raise ValueError("'pod.plot' must contain 1 or 2 input column names.")
    if len(set(plot)) != len(plot):
        raise ValueError("'pod.plot' contains duplicate column names.")

    raw_integrate = raw_pod.get("integrate") or {}
    if not isinstance(raw_integrate, dict):
        raise ValueError("'pod.integrate' must be a mapping.")
    if len(raw_integrate) > 2:
        raise ValueError("At most 2 variables can be listed in 'pod.integrate'.")
    integrate: dict[str, dict[str, Any]] = {}
    for col, spec in raw_integrate.items():
        if not isinstance(spec, dict):
            raise ValueError(f"'pod.integrate.{col}' must be a mapping with 'dist' and 'bounds'.")
        dist = str(spec.get("dist", "Uniform"))
        if dist not in NUISANCE_DISTRIBUTIONS:
            raise ValueError(
                f"Unknown distribution {dist!r} for '{col}'; expected one of {NUISANCE_DISTRIBUTIONS}."
            )
        bounds = spec.get("bounds")
        if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
            raise ValueError(f"'pod.integrate.{col}.bounds' must be a [low, high] pair.")
        lo = _as_float(bounds[0], f"pod.integrate.{col}.bounds[0]")
        hi = _as_float(bounds[1], f"pod.integrate.{col}.bounds[1]")
        if lo >= hi:
            raise ValueError(f"'pod.integrate.{col}.bounds' requires low < high, got [{lo}, {hi}].")
        integrate[str(col)] = {"dist": dist, "bounds": [lo, hi]}

    raw_slice = raw_pod.get("slice") or {}
    if not isinstance(raw_slice, dict):
        raise ValueError("'pod.slice' must be a mapping.")
    slice_values = {str(col): _as_float(val, f"pod.slice.{col}") for col, val in raw_slice.items()}

    # Ensure plot, integrate and slice partition data.inputs cleanly
    role_lists = [("plot", list(plot)), ("integrate", list(integrate)), ("slice", list(slice_values))]
    seen: dict[str, str] = {}
    for role, cols in role_lists:
        for col in cols:
            if col not in inputs:
                raise ValueError(f"Column {col!r} in 'pod.{role}' is not listed in 'data.inputs'.")
            if col in seen:
                raise ValueError(f"Column {col!r} cannot be in both 'pod.{seen[col]}' and 'pod.{role}'.")
            seen[col] = role
    missing_roles = [c for c in inputs if c not in seen]
    if missing_roles:
        raise ValueError(f"Input column(s) missing a role (plot, integrate or slice): {missing_roles}.")

    if "threshold" not in raw_pod or raw_pod["threshold"] is None:
        raise ValueError("Recipe is missing required 'pod.threshold'.")
    threshold = _as_float(raw_pod["threshold"], "pod.threshold")
    n_threshold_points = _as_int(
        raw_pod.get("n_threshold_points", N_THRESHOLD_POINTS), "pod.n_threshold_points", minimum=2
    )
    n_boot = _as_int(raw_pod.get("n_boot", DEFAULT_N_BOOT), "pod.n_boot", minimum=0)
    raw_n_jobs = raw_pod.get("n_jobs", 1)
    try:
        n_jobs_float = float(raw_n_jobs)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"'pod.n_jobs' must be an integer, got {raw_n_jobs!r}.") from exc
    if isinstance(raw_n_jobs, bool) or not n_jobs_float.is_integer():
        raise ValueError(f"'pod.n_jobs' must be an integer, got {raw_n_jobs!r}.")
    n_jobs = int(n_jobs_float)
    if n_jobs == 0:
        raise ValueError("'pod.n_jobs' cannot be 0 (use 1 for serial or -1 for parallel).")

    target_pod = _as_int(raw_pod.get("target_pod", 90), "pod.target_pod", minimum=1)
    confidence_level = _as_int(raw_pod.get("confidence_level", 95), "pod.confidence_level", minimum=1)
    if confidence_level not in CONFIDENCE_LEVELS:
<<<<<<< HEAD
        raise ValueError(
            f"'pod.confidence_level' must be one of {list(CONFIDENCE_LEVELS)} "
            f"(the levels every bootstrap computes), got {confidence_level}."
        )
=======
        raise ValueError(f"'pod.confidence_level' must be one of {CONFIDENCE_LEVELS}, got {confidence_level}.")
>>>>>>> 22e57d05c71f6a84e2a158491e120b9afe5e5d73

    normalized: dict[str, Any] = {
        "recipe_version": _as_int(recipe.get("recipe_version", RECIPE_VERSION), "recipe_version", minimum=1),
        "digiqual_version": str(recipe.get("digiqual_version", __version__)),
        "data": {"path": data_path, "inputs": list(inputs), "outcome": outcome},
        "diagnostics": diag,
        "model": {"override": override, "degree": degree},
        "pod": {
            "plot": list(plot),
            "integrate": integrate,
            "slice": slice_values,
            "threshold": threshold,
            "n_threshold_points": n_threshold_points,
            "n_boot": n_boot,
            "n_jobs": n_jobs,
            "target_pod": target_pod,
            "confidence_level": confidence_level,
        },
    }

    # --- Optional Design ---
    raw_design = recipe.get("design")
    if raw_design is not None:
        if not isinstance(raw_design, dict):
            raise ValueError("'design' must be a mapping.")
        n_samples = _as_int(raw_design.get("n_samples"), "design.n_samples", minimum=1)
        raw_ranges = raw_design.get("ranges")
        if not isinstance(raw_ranges, dict) or not raw_ranges:
            raise ValueError("'design.ranges' must be a non-empty mapping of {name: [min, max]}.")
        ranges: dict[str, list[float]] = {}
        for col, pair in raw_ranges.items():
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError(f"'design.ranges.{col}' must be a [min, max] pair.")
            lo = _as_float(pair[0], f"design.ranges.{col}[0]")
            hi = _as_float(pair[1], f"design.ranges.{col}[1]")
            if lo >= hi:
                raise ValueError(f"'design.ranges.{col}' requires min < max, got [{lo}, {hi}].")
            ranges[str(col)] = [lo, hi]
        normalized["design"] = {"n_samples": n_samples, "ranges": ranges}

    return normalized


def dumps_recipe(recipe: dict[str, Any]) -> str:
    """Serialize a validated recipe dictionary to a YAML string.

    Args:
        recipe (dict): Recipe dictionary to validate and serialize.

    Returns:
        str: YAML text representation of the recipe.
    """
    validated = validate_recipe(recipe)
    return yaml.safe_dump(validated, sort_keys=False, default_flow_style=False)


def save_recipe(recipe: dict[str, Any], path: str | Path) -> Path:
    """Validate and write a recipe dictionary to a YAML file.

    Args:
        recipe (dict): Recipe dictionary to save.
        path (str | Path): Destination file path.

    Returns:
        Path: The resolved path that was written.
    """
    dest = Path(path)
    dest.write_text(dumps_recipe(recipe), encoding="utf-8")
    return dest


def _resolve_source(source: str | Path | dict[str, Any]) -> tuple[dict[str, Any], Path | None]:
    if isinstance(source, dict):
        return validate_recipe(source), None
    recipe_path = Path(source)
    raw = yaml.safe_load(recipe_path.read_text(encoding="utf-8"))
    return validate_recipe(raw), recipe_path.resolve().parent


def load_recipe(source: str | Path | dict[str, Any]) -> dict[str, Any]:
    """Load and validate a recipe from a YAML file path or dictionary.

    Args:
        source (str | Path | dict): Path to a YAML recipe file, or an in-memory dictionary.

    Returns:
        dict: Validated and normalized recipe dictionary.
    """
    recipe, _base_dir = _resolve_source(source)
    return recipe


def _fit_nuisance_dists(study: SimulationStudy, integrate: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Fit non-uniform nuisance distributions, falling back to Uniform on ValueError."""
    source_df = study.clean_data if not study.clean_data.empty else study.data
    dists: dict[str, Any] = {}
    for col, spec in integrate.items():
        if spec["dist"] == "Uniform":
            continue
        try:
            dist = estimate_nuisance_distribution(source_df[col], spec["dist"])
        except ValueError as exc:
            logger.warning("Nuisance '%s': %s Using Uniform instead.", col, exc)
            continue
        if dist is not None:
            dists[col] = dist
    return dists


def run_recipe(
    source: str | Path | dict[str, Any],
    *,
    run_diagnostics: bool = True,
    compute_spectrum: bool = True,
) -> SimulationStudy:
    """Execute a DigiQual analysis defined by a YAML recipe or dictionary.

    Relative ``data.path`` values are resolved relative to the YAML file's
    directory when ``source`` is a path.

    Args:
        source (str | Path | dict): Path to a YAML recipe file, or an in-memory dictionary.
        run_diagnostics (bool): Run ``study.diagnose()`` before fitting the model.
        compute_spectrum (bool): Pre-compute the threshold spectrum before ``study.pod()``.

    Returns:
        SimulationStudy: The populated study with diagnostics, fitted model and PoD results.
    """
    recipe, base_dir = _resolve_source(source)
    data_cfg = recipe["data"]
    data_path = Path(data_cfg["path"])
    if not data_path.is_absolute() and base_dir is not None:
        data_path = base_dir / data_path

    df = read_results_csv(data_path)
    study = SimulationStudy()
    study.add_data(df, outcome_col=data_cfg["outcome"], input_cols=data_cfg["inputs"], overwrite=True)

    if run_diagnostics:
        study.diagnose(**recipe["diagnostics"])

    model_cfg = recipe["model"]
    study.fit_model(model_override=model_cfg["override"], force_degree=model_cfg["degree"])

    pod_cfg = recipe["pod"]
    nuisance_dists = _fit_nuisance_dists(study, pod_cfg["integrate"])
    pod_kwargs: dict[str, Any] = {
        "poi_col": list(pod_cfg["plot"]),
        "nuisance_col": list(pod_cfg["integrate"]),
        "slice_values": dict(pod_cfg["slice"]),
        "nuisance_dists": nuisance_dists,
        "nuisance_bounds": {c: tuple(s["bounds"]) for c, s in pod_cfg["integrate"].items()},
        "model_override": model_cfg["override"],
        "force_degree": model_cfg["degree"],
    }

    if compute_spectrum:
        study.compute_pod_spectrum(n_threshold_points=pod_cfg["n_threshold_points"], **pod_kwargs)

    study.pod(
        threshold=pod_cfg["threshold"],
        n_boot=pod_cfg["n_boot"],
        n_jobs=pod_cfg["n_jobs"],
        **pod_kwargs,
    )
    return study


def recipe_to_script(source: str | Path | dict[str, Any]) -> str:
    """Compile a recipe into a standalone Python script using the ``digiqual`` API.

    Relative data paths in YAML files are resolved against the YAML file's directory.

    Args:
        source (str | Path | dict): Path to a YAML recipe file, or an in-memory dictionary.

    Returns:
        str: Executable Python source code reproducing the analysis.
    """
    recipe, base_dir = _resolve_source(source)
    data_cfg = recipe["data"]
    data_path = data_cfg["path"]
<<<<<<< HEAD
    if base_dir is not None and not Path(data_path).is_absolute():
=======
    if not Path(data_path).is_absolute() and base_dir is not None:
>>>>>>> 22e57d05c71f6a84e2a158491e120b9afe5e5d73
        data_path = str(base_dir / data_path)
    diag_cfg = recipe["diagnostics"]
    model_cfg = recipe["model"]
    pod_cfg = recipe["pod"]

    has_non_uniform = any(spec["dist"] != "Uniform" for spec in pod_cfg["integrate"].values())
    is_1d = len(pod_cfg["plot"]) == 1

    lines = [
        f'"""DigiQual analysis script (generated from recipe v{recipe["recipe_version"]})."""',
        "",
        "from digiqual import SimulationStudy",
    ]
    if has_non_uniform:
        lines.append("from digiqual.integration import estimate_nuisance_distribution")
    lines.append("from digiqual.io import read_results_csv")
    if is_1d:
        lines.append("from digiqual.pod import reliability_matrix")
    lines.append("")
    body_start = len(lines)

    if "design" in recipe:
        design = recipe["design"]
        lines.extend([
            "# Optional: reproduce the Latin Hypercube experimental design",
            "# from digiqual.sampling import generate_lhs",
            f"# design_df = generate_lhs(n={design['n_samples']!r}, ranges={design['ranges']!r})",
            "",
        ])

    # Everything that runs goes under a __main__ guard: on spawn-based platforms
    # (Windows, macOS) parallel bootstrap workers re-import this script.
    body = [
        "# 1. Load and clean simulation results (update the path if needed)",
        f"DATA_PATH = {data_path!r}",
        "df = read_results_csv(DATA_PATH)",
        "",
        "study = SimulationStudy()",
        "study.add_data(",
        "    df,",
        f"    outcome_col={data_cfg['outcome']!r},",
        f"    input_cols={data_cfg['inputs']!r},",
        "    overwrite=True,",
        ")",
        "",
        "# 2. Data sufficiency diagnostics",
        "diagnostics = study.diagnose(",
        f"    max_gap_ratio={diag_cfg['max_gap_ratio']!r},",
        f"    min_r2_score={diag_cfg['min_r2_score']!r},",
        f"    max_avg_cv={diag_cfg['max_avg_cv']!r},",
        f"    max_max_cv={diag_cfg['max_max_cv']!r},",
        f"    max_allowed_vif={diag_cfg['max_allowed_vif']!r},",
        ")",
        "print(diagnostics)",
        "",
        "# 3. Fit the surrogate model",
        "fit = study.fit_model(",
        f"    model_override={model_cfg['override']!r},",
        f"    force_degree={model_cfg['degree']!r},",
        ")",
        "",
        "# 4. Configure nuisance integration and slice values",
        "nuisance_dists = {}",
    ]

    if has_non_uniform:
        body.append("_source_df = study.clean_data if not study.clean_data.empty else study.data")
        for col, spec in pod_cfg["integrate"].items():
            if spec["dist"] == "Uniform":
                continue
            body.extend([
                "try:",
                f"    _dist = estimate_nuisance_distribution(_source_df[{col!r}], {spec['dist']!r})",
                "    if _dist is not None:",
                f"        nuisance_dists[{col!r}] = _dist",
                "except ValueError as exc:",
                f"    print(f\"Warning: nuisance {col!r}: {{exc}} Using Uniform instead.\")",
            ])

    bounds = {c: tuple(s["bounds"]) for c, s in pod_cfg["integrate"].items()}
    body.extend([
        "",
        "pod_kwargs = dict(",
        f"    poi_col={pod_cfg['plot']!r},",
        f"    nuisance_col={list(pod_cfg['integrate'])!r},",
        f"    slice_values={pod_cfg['slice']!r},",
        "    nuisance_dists=nuisance_dists,",
        f"    nuisance_bounds={bounds!r},",
        f"    model_override={model_cfg['override']!r},",
        f"    force_degree={model_cfg['degree']!r},",
        ")",
        "",
        "# 5. Compute threshold spectrum and PoD analysis",
        f"study.compute_pod_spectrum(n_threshold_points={pod_cfg['n_threshold_points']!r}, **pod_kwargs)",
        "results = study.pod(",
        f"    threshold={pod_cfg['threshold']!r},",
        f"    n_boot={pod_cfg['n_boot']!r},",
        f"    n_jobs={pod_cfg['n_jobs']!r},",
        "    **pod_kwargs,",
        ")",
        "",
        "# 6. Visualise and report",
        "study.visualise(",
        "    show=True,",
        f"    target_pod={pod_cfg['target_pod'] / 100!r},",
        f"    confidence_level={pod_cfg['confidence_level']!r},",
        ")",
    ])
    if is_1d:
        body.extend([
            "study.plot_pod_vs_threshold()",
            'if results.get("reliability_table"):',
            '    print(reliability_matrix(results["reliability_table"], as_text=True))',
        ])
<<<<<<< HEAD
    lines.append('if __name__ == "__main__":')
    lines.extend(f"    {line}" if line else "" for line in body)
    lines.append("")
    return "\n".join(lines)
=======
    return "\n".join(
        lines[:body_start]
        + ["def main():"]
        + [f"    {line}" if line else "" for line in lines[body_start:]]
        + ["", "", 'if __name__ == "__main__":', "    main()", ""]
    )
>>>>>>> 22e57d05c71f6a84e2a158491e120b9afe5e5d73
