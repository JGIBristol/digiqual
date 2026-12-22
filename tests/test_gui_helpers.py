"""Tests of the GUI's pure helpers (no running Shiny session needed)."""

import pytest

pytest.importorskip("shiny")
pytest.importorskip("faicons")


def test_parse_n_boot_rejects_small_and_non_numeric_values():
    from digiqual.gui.stage_pod import MIN_N_BOOT, parse_n_boot

    assert parse_n_boot(1000) == 1000
    assert parse_n_boot(10.0) == 10
    assert parse_n_boot("200") == 200
    for bad in (None, "", "abc", MIN_N_BOOT - 1, 0, -5, 12.5, float("nan"), float("inf")):
        assert parse_n_boot(bad) is None, bad


def test_uq_metrics_uses_the_given_target_and_confidence():
    from digiqual.gui.stage_pod import uq_metrics

    res = {"threshold": 1.5, "n_boot": 100, "poi_cols": ["Length"],
           "reliability_table": {(90, 95): 2.5, (50, 90): 1.25}}
    rows = uq_metrics(res, 90, 95)
    assert rows["a90/95 Reliability Index"] == "2.500" and rows["Confidence Level (%)"] == "95%"
    assert uq_metrics(res, 50, 90)["a50/90 Reliability Index"] == "1.250"
    assert uq_metrics(res, 99, 99)["a99/99 Reliability Index"] == "Not Reached"
    # A PoD surface has no aX/Y value
    surface = uq_metrics({**res, "poi_cols": ["Length", "Angle"]}, 90, 95)
    assert "a90/95 Reliability Index" not in surface and surface["Confidence Level (%)"] == "95%"


def test_visualise_closes_the_figures_the_app_never_shows():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from digiqual.gui.state import visualise

    class FakeStudy:
        plots = {}

        def visualise(self, show):
            assert show is False
            self.plots = {
                "signal_model": plt.subplots()[1],
                "pod_curve": plt.subplots()[1],
                "model_selection": plt.figure(),
                "kriging_diagnostics": plt.subplots()[1],
            }

    plt.close("all")
    study = FakeStudy()
    visualise(study)
    assert set(study.plots) == {"signal_model", "pod_curve"}
    # Only the two figures the explorer draws are still open in pyplot
    open_figs = {plt.figure(n) for n in plt.get_fignums()}
    assert open_figs == {study.plots["signal_model"].get_figure(), study.plots["pod_curve"].get_figure()}
    plt.close("all")


def test_explorer_input_ids_change_with_each_study():
    from digiqual.gui.state import AppState

    state = AppState(input=None)
    first = state.col_id("int_lo", "Depth")
    state.study_version += 1
    # A new dataset gets fresh controls, not the previous one's (kept) input values
    assert state.col_id("int_lo", "Depth") != first
    assert state.col_id("role", "Depth") != state.col_id("dist", "Depth")


def test_recipe_from_record_translates_app_snapshot():
    from digiqual.gui.stage_pod import recipe_from_record
    from digiqual.recipe import dumps_recipe, recipe_to_script

    record = {
        "config": {
            "model": ("Polynomial", 2),
            "plot": ["Length"],
            "integrate": {"Angle": {"dist": "Normal", "bounds": (10.0, 80.0)}},
            "slice": {"Noise": 0.25},
            "threshold": 4.0,
        },
        "settings": {
            "n_boot": 100,
            "n_jobs": -1,
            "target": 90,
            "conf": 95,
            "csv_name": "sim.csv",
            "inputs": ["Length", "Angle", "Noise"],
            "outcome": "Signal",
            "thresholds": {
                "ui_max_gap": 0.15,
                "ui_min_r2": 0.6,
                "ui_avg_cv": 0.1,
                "ui_max_cv": 0.25,
                "ui_max_vif": 4.0,
            },
        },
    }
    recipe = recipe_from_record(record)
    assert recipe["data"] == {"path": "sim.csv", "inputs": ["Length", "Angle", "Noise"], "outcome": "Signal"}
    assert recipe["model"] == {"override": "polynomial", "degree": 2}
    assert recipe["diagnostics"]["max_gap_ratio"] == 0.15
    assert recipe["pod"]["integrate"]["Angle"] == {"dist": "Normal", "bounds": [10.0, 80.0]}
    assert "sim.csv" in dumps_recipe(recipe)
    assert "force_degree=2" in recipe_to_script(recipe)


def test_recipe_matches_df_and_choice_from_model():
    from types import SimpleNamespace

    import pandas as pd

    from digiqual.gui.stage_model import _parse_choice, _recipe_fit_choice, model_choices
    from digiqual.gui.state import choice_from_model, recipe_matches_df

    recipe = {"data": {"inputs": ["Length", "Angle"], "outcome": "Signal"}}
    ok, missing = recipe_matches_df(recipe, pd.DataFrame(columns=["Length", "Angle", "Signal", "Extra"]))
    assert ok and missing == []

    ok, missing = recipe_matches_df(recipe, pd.DataFrame(columns=["Length", "Extra"]))
    assert not ok and missing == ["Angle", "Signal"]

    assert choice_from_model("auto", None) == "auto"
    assert choice_from_model("kriging", None) == "kriging"
    assert choice_from_model("polynomial", 3) == "poly-3"
    assert choice_from_model("polynomial", None) == "poly-auto"
    assert _parse_choice("poly-auto") == ("polynomial", None)
    study = SimpleNamespace(inputs=["Length", "Angle"], outcome="Signal")
    recipe = {
        "data": {"inputs": ["Length", "Angle"], "outcome": "Signal"},
        "model": {"override": "polynomial", "degree": 3},
    }
    assert _recipe_fit_choice(recipe, study, "auto") == "poly-3"
    assert _recipe_fit_choice(recipe, study, "poly-3") is None
    # A running B fit must not hide an imported request to restore fitted model A.
    assert _recipe_fit_choice(recipe, study, "poly-3", "kriging") == "poly-3"
    assert _recipe_fit_choice(recipe, study, "poly-3", "poly-3") is None
    assert _recipe_fit_choice(recipe, SimpleNamespace(inputs=["Length"], outcome="Signal"), "auto") is None
    choices = model_choices(SimpleNamespace(
        cv_winner_key=("Kriging", None),
        cv_scores_cache={("Polynomial", 1): 1.0, ("Kriging", None): 0.5},
        models_cache={},
    ))
    assert "poly-auto" in choices and "auto" in choices and "kriging" in choices
    assert choices["poly-auto"] == "Polynomial (cross-validation pick: degree 1)"


def test_parse_choice_round_trips_recipe_model_choices():
    from digiqual.gui.stage_model import _parse_choice
    from digiqual.gui.state import choice_from_model

    assert _parse_choice("poly-auto") == ("polynomial", None)
    assert _parse_choice("poly-3") == ("polynomial", 3)
    assert _parse_choice("kriging") == ("kriging", None)
    assert _parse_choice("auto") == ("auto", None)
    for override, degree in [("auto", None), ("kriging", None), ("polynomial", None), ("polynomial", 4)]:
        assert _parse_choice(choice_from_model(override, degree)) == (override, degree)


def test_importing_recipe_resets_and_versions_explorer_state():
    from shiny import reactive

    from digiqual.gui.state import AppState

    state = AppState(input=None)
    state.slice_values.set({"Depth": 3.0})
    state.threshold.set(8.0)
    state.applied_structure.set({"plot": ["Depth"]})
    state.uq_result.set({"results": "old"})
    previous_id = state.col_id("role", "Depth")
    with reactive.isolate():
        previous_recipe_version = state.recipe_version()
    recipe = {"pod": {"threshold": 4.0}}

    state.begin_recipe_import(recipe)

    with reactive.isolate():
        assert state.pending_recipe() is recipe
        assert state.col_id("role", "Depth") != previous_id
        assert state.recipe_version() == previous_recipe_version + 1
        assert state.slice_values() == {}
        assert state.threshold() is None
        assert state.applied_structure() is None
        assert state.uq_result() is None


def test_mismatched_recipe_restores_current_study_explorer_defaults():
    from types import SimpleNamespace

    from digiqual.gui.stage_explorer import _initial_explorer_values

    study = SimpleNamespace(inputs=["Length", "Angle"], outcome="Signal")
    ranges = {
        "Length": (0.0, 4.0, 2.0, 0.1, 1),
        "Angle": (10.0, 50.0, 30.0, 1.0, 0),
        "Signal": (1.0, 9.0, 5.0, 0.1, 1),
    }
    other_recipe = {
        "data": {"inputs": ["Length"], "outcome": "Other"},
        "pod": {"slice": {"Length": 3.0}, "threshold": 8.0},
    }

    assert _initial_explorer_values(study, ranges, other_recipe) == (
        {"Length": 2.0, "Angle": 30.0}, 5.0
    )


def test_recipe_matches_study_guards_mismatched_columns():
    from types import SimpleNamespace

    from digiqual.gui.state import recipe_matches_study

    recipe = {"data": {"inputs": ["Length", "Angle"], "outcome": "Signal"}}
    assert recipe_matches_study(recipe, SimpleNamespace(inputs=["Angle", "Length"], outcome="Signal"))
    assert not recipe_matches_study(recipe, SimpleNamespace(inputs=["Length"], outcome="Signal"))
    assert not recipe_matches_study(recipe, SimpleNamespace(inputs=["Length", "Angle"], outcome="Other"))
    assert not recipe_matches_study(None, SimpleNamespace(inputs=["Length", "Angle"], outcome="Signal"))
    assert not recipe_matches_study(recipe, None)
