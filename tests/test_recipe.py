"""Tests for declarative YAML recipes (`digiqual.recipe`)."""

import ast

import matplotlib
import numpy as np
import pandas as pd
import pytest

from digiqual import SimulationStudy
from digiqual.defaults import CONFIDENCE_LEVELS
from digiqual.recipe import (
    RECIPE_VERSION,
    build_recipe,
    dumps_recipe,
    load_recipe,
    recipe_to_script,
    run_recipe,
    save_recipe,
    validate_recipe,
)

matplotlib.use("Agg")


def _synthetic_csv(path, seed=42):
    rng = np.random.default_rng(seed)
    n = 40
    length = rng.uniform(0.5, 10.0, n)
    angle = rng.uniform(10.0, 80.0, n)
    noise = rng.uniform(-1.0, 1.0, n)
    signal = 2.0 * length + 0.05 * angle + 0.3 * noise + rng.normal(0, 0.5, n)
    df = pd.DataFrame({"Length": length, "Angle": angle, "Noise": noise, "Signal": signal})
    df.to_csv(path, index=False)
    return df


def _sample_recipe(data_path="results.csv", **overrides):
    kwargs = dict(
        data_path=data_path,
        inputs=["Length", "Angle", "Noise"],
        outcome="Signal",
        plot=["Length"],
        integrate={"Angle": {"dist": "Normal", "bounds": [15.0, 75.0]}},
        slice_values={"Noise": 0.0},
        threshold=10.0,
        model_override="polynomial",
        force_degree=1,
        n_threshold_points=10,
        n_boot=0,
        n_jobs=1,
    )
    kwargs.update(overrides)
    return build_recipe(**kwargs)


def test_build_save_load_roundtrip(tmp_path):
    recipe = _sample_recipe(
        threshold=np.float64(10.5),
        design={"n_samples": 20, "ranges": {"Length": (0.5, 10.0), "Angle": (10.0, 80.0)}},
    )
    path = tmp_path / "analysis.yaml"
    save_recipe(recipe, path)

    loaded = load_recipe(path)
    assert loaded["recipe_version"] == RECIPE_VERSION
    assert loaded["pod"]["threshold"] == 10.5
    assert loaded["model"] == {"override": "polynomial", "degree": 1}
    assert loaded["design"] == {"n_samples": 20, "ranges": {"Length": [0.5, 10.0], "Angle": [10.0, 80.0]}}
    assert dumps_recipe(loaded) == path.read_text(encoding="utf-8")


@pytest.mark.parametrize("mutator", [
    lambda r: r.pop("data"),
    lambda r: r["data"].update(inputs=[]),
    lambda r: r["data"].update(outcome="Length"),
    lambda r: r["model"].update(override="svm"),
    lambda r: r["pod"].update(plot=[]),
    lambda r: r["pod"].update(plot=["Length", "Angle", "Noise"]),
    lambda r: r["pod"].update(integrate={"Angle": {"dist": "Poisson", "bounds": [1, 2]}}),
    lambda r: r["pod"].update(integrate={"Angle": {"dist": "Uniform", "bounds": [50, 10]}}),
    lambda r: r["pod"].update(slice={"Length": 1.0, "Noise": 0.0}),
    lambda r: r["pod"].update(slice={}),
    lambda r: r["pod"].update(slice={"Unknown": 0.0, "Noise": 0.0}),
    lambda r: r["pod"].update(n_jobs=0),
    lambda r: r["pod"].update(threshold=None),
    lambda r: r["pod"].update(threshold=float("nan")),
    lambda r: r["pod"].update(threshold=float("inf")),
    lambda r: r["pod"].update(slice={"Noise": float("inf")}),
    lambda r: r["pod"].update(integrate={"Angle": {"dist": "Uniform", "bounds": [float("nan"), 75.0]}}),
    lambda r: r["diagnostics"].update(min_r2_score=float("nan")),
    lambda r: r["pod"].update(confidence_level=80),
    lambda r: r["pod"].update(n_jobs=2.5),
    lambda r: r["pod"].update(n_jobs=float("inf")),
])
def test_validate_recipe_rejects_invalid_configs(mutator):
    recipe = _sample_recipe()
    mutator(recipe)
    with pytest.raises(ValueError):
        validate_recipe(recipe)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("field", ["threshold", "slice", "bounds", "diagnostics", "design"])
def test_validate_recipe_rejects_nonfinite_values(value, field):
    recipe = _sample_recipe()
    if field == "threshold":
        recipe["pod"]["threshold"] = value
    elif field == "slice":
        recipe["pod"]["slice"]["Noise"] = value
    elif field == "bounds":
        recipe["pod"]["integrate"]["Angle"]["bounds"][0] = value
    elif field == "diagnostics":
        recipe["diagnostics"]["max_gap_ratio"] = value
    else:
        recipe["design"] = {"n_samples": 10, "ranges": {"Length": [0, value]}}
    with pytest.raises(ValueError, match="finite"):
        validate_recipe(recipe)


@pytest.mark.parametrize("level", CONFIDENCE_LEVELS)
def test_validate_recipe_accepts_computed_confidence_levels(level):
    recipe = _sample_recipe()
    recipe["pod"]["confidence_level"] = level
    assert validate_recipe(recipe)["pod"]["confidence_level"] == level


def test_validate_recipe_rejects_unsupported_confidence_level():
    recipe = _sample_recipe()
    recipe["pod"]["confidence_level"] = 80
    with pytest.raises(ValueError, match="pod.confidence_level"):
        validate_recipe(recipe)


def test_run_recipe_resolves_relative_path_and_populates_study(tmp_path):
    _synthetic_csv(tmp_path / "results.csv")
    recipe = _sample_recipe(data_path="results.csv")
    yaml_path = tmp_path / "recipe.yaml"
    save_recipe(recipe, yaml_path)

    study = run_recipe(yaml_path)
    assert not study.sufficiency_results.empty
    assert study.model_results["mean_model"].model_type_ == "Polynomial"
    assert study.model_results["mean_model"].model_params_ == 1
    assert study.pod_results["poi_cols"] == ["Length"]
    assert study.pod_results["nuisance_cols"] == ["Angle"]
    assert study.pod_results["threshold"] == 10.0


def test_run_recipe_falls_back_to_uniform_when_distribution_cannot_fit(tmp_path, monkeypatch):
    import digiqual.recipe as recipe_mod

    warnings = []
    monkeypatch.setattr(recipe_mod.logger, "warning", lambda msg, *args: warnings.append(msg % args))

    _synthetic_csv(tmp_path / "results.csv")
    # Noise contains negative values, so Lognormal fit raises ValueError and falls back to Uniform
    recipe = _sample_recipe(
        integrate={"Noise": {"dist": "Lognormal", "bounds": [-1.0, 1.0]}},
        slice_values={"Angle": 45.0},
    )
    yaml_path = tmp_path / "recipe.yaml"
    save_recipe(recipe, yaml_path)

    study = run_recipe(yaml_path, run_diagnostics=False, compute_spectrum=False)
    assert study.pod_results["nuisance_cols"] == ["Noise"]
    assert any("Using Uniform instead" in w for w in warnings)


def test_recipe_to_script_compiles_and_runs_end_to_end(tmp_path, monkeypatch):
    csv_path = tmp_path / "results.csv"
    _synthetic_csv(csv_path)
    recipe = _sample_recipe(
        data_path=csv_path.name,
        design={"n_samples": 10, "ranges": {"Length": [0.5, 10.0], "Angle": [10.0, 80.0]}},
    )
    yaml_path = tmp_path / "recipe.yaml"
    save_recipe(recipe, yaml_path)
    script = recipe_to_script(yaml_path)

    # Valid Python syntax
    ast.parse(script)
    assert "from digiqual import SimulationStudy" in script
    assert "estimate_nuisance_distribution" in script
    assert "generate_lhs" in script
    assert repr(str(csv_path)) in script
    assert repr(csv_path.name) in recipe_to_script(recipe)

<<<<<<< HEAD
    # Imported (as spawned multiprocessing workers do), the script runs nothing
    code = compile(script, "generated_analysis.py", "exec")
    imported = {"__name__": "generated_analysis"}
    exec(code, imported)
    assert "results" not in imported and "study" not in imported

    # Execute the generated script non-interactively
    monkeypatch.setattr("matplotlib.pyplot.show", lambda *a, **kw: None)
    namespace = {"__name__": "__main__"}
    exec(code, namespace)
    assert namespace["results"]["poi_cols"] == ["Length"]
    assert namespace["results"]["threshold"] == 10.0
    assert namespace["results"]["mean_model"].model_params_ == 1
=======
    # Importing the script must not start an analysis in a spawned worker.
    namespace = {"__name__": "generated_analysis"}
    exec(compile(script, "generated_analysis.py", "exec"), namespace)
    assert "main" in namespace
    assert "study" not in namespace

    # Execute the generated script as an entry point non-interactively.
    monkeypatch.setattr("matplotlib.pyplot.show", lambda *a, **kw: None)
    results = []
    original_pod = SimulationStudy.pod

    def capture_pod(self, *args, **kwargs):
        result = original_pod(self, *args, **kwargs)
        results.append(result)
        return result

    monkeypatch.setattr(SimulationStudy, "pod", capture_pod)
    namespace = {"__name__": "__main__"}
    exec(compile(script, "generated_analysis.py", "exec"), namespace)
    assert results[-1]["poi_cols"] == ["Length"]
    assert results[-1]["threshold"] == 10.0
    assert results[-1]["mean_model"].model_params_ == 1
>>>>>>> 22e57d05c71f6a84e2a158491e120b9afe5e5d73


def test_recipe_to_script_resolves_relative_path_against_yaml_dir(tmp_path):
    recipe = _sample_recipe(data_path="results.csv")
    yaml_path = tmp_path / "recipe.yaml"
    save_recipe(recipe, yaml_path)

    script = recipe_to_script(yaml_path)
    assert f"DATA_PATH = {str(tmp_path.resolve() / 'results.csv')!r}" in script
    # An in-memory recipe has no folder to resolve against: the path is kept as written
    assert "DATA_PATH = 'results.csv'" in recipe_to_script(recipe)


def test_example_recipe_yaml_is_valid():
    from pathlib import Path

    example_path = Path(__file__).parent.parent / "recipe_examples" / "example_recipe.yaml"
    loaded = load_recipe(example_path)
    assert loaded["data"]["outcome"] == "Signal"
    assert loaded["pod"]["plot"] == ["Length"]
