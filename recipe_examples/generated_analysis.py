"""DigiQual analysis script (generated from recipe v1)."""

from digiqual import SimulationStudy
from digiqual.integration import estimate_nuisance_distribution
from digiqual.io import read_results_csv
from digiqual.pod import reliability_matrix

<<<<<<< HEAD
if __name__ == "__main__":
    # 1. Load and clean simulation results (update the path if needed)
    DATA_PATH = 'recipe_examples/sample_results.csv'
=======
def main():
    # 1. Load and clean simulation results (update the path if needed)
    DATA_PATH = 'sample_results.csv'
>>>>>>> 22e57d05c71f6a84e2a158491e120b9afe5e5d73
    df = read_results_csv(DATA_PATH)

    study = SimulationStudy()
    study.add_data(
        df,
        outcome_col='Signal',
        input_cols=['Length', 'Angle', 'Noise'],
        overwrite=True,
    )

    # 2. Data sufficiency diagnostics
    diagnostics = study.diagnose(
        max_gap_ratio=0.2,
        min_r2_score=0.5,
        max_avg_cv=0.15,
        max_max_cv=0.3,
        max_allowed_vif=5.0,
    )
    print(diagnostics)

    # 3. Fit the surrogate model
    fit = study.fit_model(
        model_override='auto',
        force_degree=None,
    )

    # 4. Configure nuisance integration and slice values
    nuisance_dists = {}
    _source_df = study.clean_data if not study.clean_data.empty else study.data
    try:
        _dist = estimate_nuisance_distribution(_source_df['Angle'], 'Normal')
        if _dist is not None:
            nuisance_dists['Angle'] = _dist
    except ValueError as exc:
        print(f"Warning: nuisance 'Angle': {exc} Using Uniform instead.")

    pod_kwargs = dict(
        poi_col=['Length'],
        nuisance_col=['Angle'],
        slice_values={'Noise': 0.0},
        nuisance_dists=nuisance_dists,
        nuisance_bounds={'Angle': (15.0, 75.0)},
        model_override='auto',
        force_degree=None,
    )

    # 5. Compute threshold spectrum and PoD analysis
    study.compute_pod_spectrum(n_threshold_points=100, **pod_kwargs)
    results = study.pod(
        threshold=10.0,
        n_boot=200,
        n_jobs=1,
        **pod_kwargs,
    )

    # 6. Visualise and report
    study.visualise(
        show=True,
        target_pod=0.9,
        confidence_level=95,
    )
    study.plot_pod_vs_threshold()
    if results.get("reliability_table"):
        print(reliability_matrix(results["reliability_table"], as_text=True))
<<<<<<< HEAD
=======


if __name__ == "__main__":
    main()
>>>>>>> 22e57d05c71f6a84e2a158491e120b9afe5e5d73
