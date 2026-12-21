"""The `SimulationStudy` workflow class, and helpers for choosing its fitted model."""

import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from . import pod
from .adaptive import generate_targeted_samples, run_adaptive_search
from .ahat import bootstrap_linear_pod_ci, compute_linear_pod_curve, fit_linear_a_hat_model, plot_linear_signal_model
from .defaults import (
    CONFIDENCE_LEVELS,
    MAX_ALLOWED_VIF,
    MAX_AVG_CV,
    MAX_GAP_RATIO,
    MAX_MAX_CV,
    MIN_R2_SCORE,
    TARGET_PODS,
)
from .diagnostics import ValidationError, sample_sufficiency, validate_simulation
from .executors import Executor
from .plotting import plot_collinearity_matrix, plot_pod_curve, plot_signal_model

__all__ = [
    "SimulationStudy",
    "model_key_args",
    "model_override_args",
]

logger = logging.getLogger(__name__)


def model_key_args(model_key: Tuple[str, Any]) -> Tuple[str, int | None]:
    """The `model_override` and `force_degree` arguments that select a fitted model by its key.

    Args:
        model_key (tuple): A key of `models_cache`, e.g. ``('Polynomial', 3)`` or
            ``('Kriging', None)``.

    Returns:
        tuple: ``(model_override, force_degree)``, e.g. ``('polynomial', 3)`` or
        ``('kriging', None)``.

    Examples:
        ```python
        override, degree = model_key_args(("Polynomial", 3))
        study.pod(poi_col="Length", threshold=4.0,
                  model_override=override, force_degree=degree)
        ```
    """
    if model_key[0] == "Polynomial":
        return "polynomial", model_key[1]
    return "kriging", None


def model_override_args(mean_model) -> Tuple[str, int | None]:
    """The `model_override` and `force_degree` arguments that select `mean_model` again.

    Used to keep the same fitted model when re-running `pod()` with new settings.

    Args:
        mean_model: A fitted mean model (with ``model_type_`` and ``model_params_``
            attributes), such as ``study.pod_results["mean_model"]``.

    Returns:
        tuple: ``(model_override, force_degree)`` as for `model_key_args`.
    """
    if mean_model.model_type_ == "Polynomial":
        return model_key_args(("Polynomial", mean_model.model_params_))
    return model_key_args(("Kriging", None))


def _check_confidence_level(res: Dict[str, Any], confidence_level: float) -> None:
    """Raises if bootstrapped results have no bounds at `confidence_level` (rather than
    silently plotting other bounds under that label)."""
    if res.get("n_boot", 0) > 0 and confidence_level not in res.get("ci_bounds", {}):
        raise ValueError(
            f"No {confidence_level}% confidence bounds were computed. "
            f"Choose one of {sorted(res.get('ci_bounds', {}))}."
        )


class SimulationStudy:
    """
    A workflow manager for simulation reliability assessment.

    Attributes:
        inputs (List[str]): List of input variable names.
        outcome (str): Name of the outcome variable.
        data (pd.DataFrame): The raw simulation data.
        clean_data (pd.DataFrame): Data that has passed validation.
        removed_data (pd.DataFrame): Rows dropped by validation (missing, non-numeric or infinite values).
        sufficiency_results (pd.DataFrame): The latest diagnostic results.
        model_results (Dict): The fitted model from the latest `fit_model()` (or `pod()`) call.
        pod_results (Dict): Results from the latest PoD analysis.
        plots (Dict): Stores the latest generated figures.
        linear_pod_results (Dict): Results from the classical linear analysis.
        linear_plots (Dict): Stores figures from the classical linear analysis.
        models_cache (Dict): Cached mean models to prevent redundant fitting.
        cv_scores_cache (Dict): Cross-validation error of every candidate model.
        cv_winner_key (Tuple | None): Key of the model the one-standard-error rule picks.
        variance_cache (Dict): Cached variance models (residuals/bandwidth).
        pod_curves_cache (Dict): Cached integrated PoD curves.
        threshold_spectrum_cache (Dict): Cached threshold spectrum.

    Examples:
        ```python
        from digiqual.core import SimulationStudy

        # 1. Clean Initialization
        study = SimulationStudy()

        # 2. Add data (automatically infers input columns)
        study.add_data(df, outcome_col='Signal')

        # 3. Run diagnostics with custom strict thresholds
        results = study.diagnose(max_gap_ratio=0.10, min_r2_score=0.75)
        ```
    """
#### Initialisation ####
    def __init__(self):
        # Internal Data State
        self.inputs: List[str] = []
        self.outcome: str = ""
        self.data: pd.DataFrame = pd.DataFrame()
        self.clean_data: pd.DataFrame = pd.DataFrame()
        self.removed_data: pd.DataFrame = pd.DataFrame()

        # Initialize and clear all caches
        self._clear_caches()

    def _clear_caches(self) -> None:
        """Internal method to wipe all cached mathematical results and state."""
        # Generalized method storage
        self.sufficiency_results: pd.DataFrame = pd.DataFrame()
        self.model_results: Dict[str, Any] = {}
        self.pod_results: Dict[str, Any] = {}
        self.plots: Dict[str, Any] = {}

        # Linear a-hat vs a method storage
        self.linear_pod_results: Dict[str, Any] = {}
        self.linear_plots: Dict[str, Any] = {}

        # Layered Caches for performance optimization
        self.models_cache: Dict[str, Any] = {}       # Stores fitted mean models
        self.cv_scores_cache: Dict[Tuple, float] = {}  # CV error of each candidate
        self.cv_winner_key: Optional[Tuple] = None     # The automatic (1-SE rule) choice
        self.variance_cache: Dict[str, Any] = {}     # Stores residuals and bandwidths
        self.pod_curves_cache: Dict[str, Any] = {}   # Stores integrated PoD curves
        self.threshold_spectrum_cache: Dict[Tuple, Dict] = {} # Stores threshold spectrum

#### Adding Data & Cache Management ####
    def add_data(
        self,
        df: pd.DataFrame,
        outcome_col: str = None,
        input_cols: List[str] = None,
        overwrite: bool = False
    ) -> None:
        """
        Ingests raw simulation data, configures columns, and manages the cache.

        This method sets the outcome and input variables, subsets the data
        accordingly, and automatically clears the mathematical caches whenever
        new data is ingested to prevent state mismatches. If `input_cols` is not
        provided, it smartly infers that all columns other than the outcome are inputs.

        Args:
            df (pd.DataFrame): The DataFrame to ingest.
            outcome_col (str, optional): The name of the target/outcome variable.
                Required on first ingestion, optional when appending.
            input_cols (List[str], optional): Explicit list of input variables.
                Defaults to None (infers all non-outcome columns).
            overwrite (bool, optional): If True, replaces existing data.
                If False, appends to existing data. Defaults to False.
        """
        # 1. Configure Columns (Only if initializing or overwriting)
        if self.data.empty or overwrite:
            if outcome_col is None:
                raise ValueError("You must provide 'outcome_col' when initializing or overwriting data.")
            self.outcome = outcome_col

            if input_cols is None:
                # Smart Inference: Assume all other columns in the DataFrame are inputs
                self.inputs = [col for col in df.columns if col != outcome_col]
            else:
                self.inputs = input_cols
        else:
            # If appending, ignore new column definitions and strictly use the established ones
            if outcome_col is not None and outcome_col != self.outcome:
                logger.info(f"Note: Using established outcome '{self.outcome}' (ignoring '{outcome_col}').")

        required_cols = self.inputs + [self.outcome]

        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            raise ValueError(f"New data is missing required columns: {missing}")

        # This cleanly strips away any extra helper metadata (like 'Refinement_Reason')
        df_subset = df[required_cols].copy()

        # 2. Append or Overwrite Data
        if self.data.empty or overwrite:
            self.data = df_subset
            logger.info(f"Data initialized/overwritten. Total rows: {len(self.data)}")
        else:
            self.data = pd.concat([self.data, df_subset], ignore_index=True)
            logger.info(f"Data appended. Total rows: {len(self.data)}")

        # 3. Reset validation state
        self.clean_data = pd.DataFrame()
        self.removed_data = pd.DataFrame()

        # 4. CRITICAL: Data changed, math is invalid. Wipe the caches.
        self._clear_caches()


#### UI Helper Methods ####
    def get_unassigned_parameters(self, poi_cols: List[str], nuisance_cols: List[str] = None) -> List[str]:
        """
        Calculates which input variables are not currently assigned as a Parameter
        of Interest or a Nuisance parameter.

        Args:
            poi_cols (List[str]): Currently selected Parameters of Interest.
            nuisance_cols (List[str], optional): Currently selected Nuisance parameters. Defaults to None.

        Returns:
            List[str]: A list of unassigned column names.
        """
        nuisance_cols = nuisance_cols or []
        return [c for c in self.inputs if c not in poi_cols and c not in nuisance_cols]

    def get_data_summary(self, col_name: str) -> Dict[str, float]:
        """
        Calculates the minimum, maximum, and median values for a given column.
        Useful for instantly populating UI slider bounds or default thresholds.

        Args:
            col_name (str): The name of the column to summarize.

        Returns:
            Dict[str, float]: A dictionary containing 'min', 'median', and 'max'.
            Returns None values if the data is empty or the column does not exist.
        """
        if self.data.empty or col_name not in self.data.columns:
            return {"min": None, "median": None, "max": None}

        # Prefer cleaned data if validation has run
        df_target = self.clean_data if not self.clean_data.empty else self.data
        vals = pd.to_numeric(df_target[col_name], errors="coerce").dropna()

        if vals.empty:
            return {"min": None, "median": None, "max": None}

        return {
            "min": float(vals.min()),
            "median": float(vals.median()),
            "max": float(vals.max())
        }

#### Validating self.data ####
    def _validate(self) -> None:
        """
        Cleans and validates the raw data stored in `self.data`.

        Populates `self.clean_data` with valid rows and `self.removed_data`
        with invalid ones (e.g., NaNs, infinities or non-numeric values).

        Examples:
            ```python
            study._validate()
            # Output: Running validation...
            # Output: Validation passed. 50 valid rows ready.
            ```
        """
        logger.info("Running validation...")
        try:
            clean, removed = validate_simulation(self.data, self.inputs, self.outcome)
            self.clean_data = clean
            self.removed_data = removed
            logger.info(f"Validation passed. {len(clean)} valid rows ready.")
            if not removed.empty:
                logger.warning(f"Warning: {len(removed)} invalid rows were dropped. See .removed_data")
        except ValidationError as e:
            logger.warning(f"Validation FAILED: {e}")
            self.clean_data = pd.DataFrame()

#### Checking Sample Sufficiency ####
    def diagnose(
        self,
        max_gap_ratio: float = MAX_GAP_RATIO,
        min_r2_score: float = MIN_R2_SCORE,
        max_avg_cv: float = MAX_AVG_CV,
        max_max_cv: float = MAX_MAX_CV,
        max_allowed_vif: float = MAX_ALLOWED_VIF
    ) -> pd.DataFrame:
        """
        Runs statistical diagnostics to evaluate if the current sample size is sufficient.

        Args:
            max_gap_ratio (float): Largest allowed coverage gap, as a fraction of each input's range.
            min_r2_score (float): Minimum cross-validated R² for the model-fit check.
            max_avg_cv (float): Maximum average bootstrap spread (relative to the response std).
            max_max_cv (float): Maximum bootstrap spread at any probe point.
            max_allowed_vif (float): Maximum Variance Inflation Factor for the collinearity check.

        Returns:
            pd.DataFrame: One row per test with its value, threshold and pass/fail
            (empty if there is no valid data).
        """
        if self.clean_data.empty:
            if self.data.empty:
                logger.info("No data found. Please run add_data() first.")
                return pd.DataFrame()

            self._validate()

            if self.clean_data.empty:
                logger.warning("Cannot run diagnostics because validation failed.")
                return pd.DataFrame()

        logger.info("Checking sample sufficiency...")

        self.sufficiency_results = sample_sufficiency(
            self.clean_data, self.inputs, self.outcome,
            skip_validation=True,
            max_gap_ratio=max_gap_ratio,
            min_r2_score=min_r2_score,
            max_avg_cv=max_avg_cv,
            max_max_cv=max_max_cv,
            max_allowed_vif=max_allowed_vif
        )
        return self.sufficiency_results

#### Adaptive Refinement ####
    def refine(self, n_points: int = 10,
        max_gap_ratio: float = MAX_GAP_RATIO,
        min_r2_score: float = MIN_R2_SCORE,
        max_avg_cv: float = MAX_AVG_CV,
        max_max_cv: float = MAX_MAX_CV,
        max_allowed_vif: float = MAX_ALLOWED_VIF,
        seed: Optional[int] = None) -> pd.DataFrame:
        """
        Identifies gaps or high-variance regions and suggests new simulation points.

        Args:
            n_points (int): Number of new samples to suggest per detected issue.
            max_gap_ratio (float): Largest allowed coverage gap, as a fraction of each input's range.
            min_r2_score (float): Minimum cross-validated R² for the model-fit check.
            max_avg_cv (float): Maximum average bootstrap spread (relative to the response std).
            max_max_cv (float): Maximum bootstrap spread at any probe point.
            max_allowed_vif (float): Maximum Variance Inflation Factor for the collinearity check.
            seed (int, optional): Seed for reproducible suggestions.

        Returns:
            pd.DataFrame: A DataFrame of recommended new input coordinates.

        Examples:
            ```python
            # If diagnostics fail, ask for 10 new points to fix it
            new_samples = study.refine(n_points=10)
            print(new_samples.head())
            ```
        """

        if self.clean_data.empty:
            logger.info("No clean data available. Running validation...")
            self._validate()

            if self.clean_data.empty:
                return pd.DataFrame()

        new_samples = generate_targeted_samples(
            df=self.clean_data,
            input_cols=self.inputs,
            outcome_col=self.outcome,
            n_new_per_fix=n_points,
            failed_data=self.removed_data,
            max_gap_ratio=max_gap_ratio,
            min_r2_score=min_r2_score,
            max_avg_cv=max_avg_cv,
            max_max_cv=max_max_cv,
            max_allowed_vif=max_allowed_vif,
            seed=seed
        )

        return new_samples

#### Automated Optimisation ####
    def optimise(
        self,
        executor: Union[Executor, str],
        ranges: Dict[str, Tuple[float, float]],
        outcome_col: str = None,
        n_start: int = 20,
        n_step: int = 10,
        max_iter: int = 5,
        max_hours: float = None,
        max_gap_ratio: float = MAX_GAP_RATIO,
        min_r2_score: float = MIN_R2_SCORE,
        max_avg_cv: float = MAX_AVG_CV,
        max_max_cv: float = MAX_MAX_CV,
        output_csv: Optional[str] = None,
        max_allowed_vif: float = MAX_ALLOWED_VIF,
        seed: Optional[int] = None
    ) -> None:
        """
        Runs the automated Active Learning loop (Initialize -> Execute -> Diagnose -> Refine).

        Args:
            executor (Executor | str): The solver adapter to use (e.g., PythonExecutor, MatlabExecutor).
                                        Accepts a legacy command string for backward compatibility.
            ranges (Dict): Input bounds, e.g. {"Length": (0, 10)}. The keys must match
                the study's input columns.
            outcome_col (str, optional): Name of the outcome column. Required when the
                study has no data yet (cold start), in which case the inputs are taken
                from the keys of `ranges`; ignored otherwise. Defaults to None.
            n_start (int): Initial sample size (only if data is empty). Defaults to 20.
            n_step (int): Batch size for refinement. Defaults to 10.
            max_iter (int): Max refinement loops. Defaults to 5.
            max_hours (float, optional): Wall-clock time limit in hours after which the
                loop stops. Defaults to None (no limit).
            max_gap_ratio (float): Largest allowed coverage gap, as a fraction of each input's range.
            min_r2_score (float): Minimum cross-validated R² for the model-fit check.
            max_avg_cv (float): Maximum average bootstrap spread (relative to the response std).
            max_max_cv (float): Maximum bootstrap spread at any probe point.
            output_csv (str, optional): Path to write the output CSV results incrementally.
            max_allowed_vif (float): Collinearity (VIF) threshold. Collinearity cannot be
                fixed by sampling, so a failure stops the loop with a warning.
            seed (int, optional): Seed for reproducible designs and refinements.

        Returns:
            None: `data` (and the cleaned data) are replaced with all inputs and
            outcomes collected by the loop, existing rows included.

        Raises:
            ValueError: If `outcome_col` is missing on a cold start, or the keys of
                `ranges` do not match the study's inputs.

        Examples:
            ```python
            from digiqual.core import SimulationStudy
            from digiqual.executors import PythonExecutor

            # 1. Define the variable ranges
            ranges = {"Length": (0, 10), "Angle": (-45, 45)}
            study = SimulationStudy()

            # 2. Define a simple Python solver
            def my_solver(row):
                return row['Length'] * 2 + row['Angle']

            my_exec = PythonExecutor(solver_func=my_solver, outcome_col="Signal")

            # 3. Run the automated loop
            study.optimise(
                executor=my_exec,
                ranges=ranges,
                outcome_col="Signal",
                max_iter=3
            )

            # 4. View the results
            _ = study.pod(poi_col="Length", threshold=4.0)
            study.visualise()
            ```
        """

        # --- NEW: Cold Start Configuration ---
        if not self.outcome:  # If the study hasn't been configured yet
            if outcome_col is None:
                raise ValueError("When running optimise() from a cold start, you must provide an 'outcome_col'.")
            self.outcome = outcome_col
            self.inputs = list(ranges.keys())
        elif outcome_col is not None and outcome_col != self.outcome:
            logger.info(f"Note: Using established outcome '{self.outcome}' (ignoring '{outcome_col}').")

        # --- SAFEGUARD: Validate input ranges ---
        expected_inputs = set(self.inputs)
        provided_ranges = set(ranges.keys())

        if expected_inputs != provided_ranges:
            raise ValueError(
                f"Variable Mismatch! The keys in your 'ranges' dictionary {list(provided_ranges)} "
                f"do not match the 'input_cols' {list(expected_inputs)} defined in the SimulationStudy."
            )

        # 1. Delegate to the Agnostic Engine
        final_data = run_adaptive_search(
            executor=executor,
            input_cols=self.inputs,
            outcome_col=self.outcome,
            ranges=ranges,
            existing_data=self.data,
            n_start=n_start,
            n_step=n_step,
            max_iter=max_iter,
            max_hours=max_hours,
            max_gap_ratio=max_gap_ratio,
            min_r2_score=min_r2_score,
            max_avg_cv=max_avg_cv,
            max_max_cv=max_max_cv,
            output_csv=output_csv,
            max_allowed_vif=max_allowed_vif,
            seed=seed
        )

        # 2. Update Class State with the result
        self.data = pd.DataFrame() # Clear old state to avoid duplication
        self.add_data(final_data, outcome_col=self.outcome, input_cols=self.inputs)


    def compute_pod_spectrum(
        self,
        poi_col: list | str,
        nuisance_col: list | str | None = None,
        slice_values: dict | None = None,
        n_threshold_points: int = 100,
        bandwidth_ratio: float | None = None,
        model_override: str = "auto",
        force_degree: int | None = None,
        nuisance_dists: Dict[str, Tuple[str, Tuple]] = None,
        nuisance_bounds: Dict[str, Tuple[float, float]] | None = None
    ) -> Dict[str, Any]:
        """Pre-calculates a spectrum of PoD curves across a range of signal thresholds.

        Takes the same settings as `pod()`. Afterwards `pod()` calls with these settings,
        ``n_boot=0`` and a threshold inside the observed signal range interpolate from the
        spectrum instead of integrating. `plot_pod_vs_threshold()` also reads it.
        Existing ``self.pod_results`` and ``self.model_results`` are kept; if there
        were none, they hold the (unbootstrapped) analysis at the median signal.

        Args:
            poi_col (list | str): The parameter(s) of interest, as in `pod()`.
            nuisance_col (list | str | None): Parameters integrated out, as in `pod()`.
            slice_values (dict | None): Values of the sliced parameters, as in `pod()`.
            n_threshold_points (int): Number of thresholds, evenly spaced between the
                smallest and largest observed signal.
            bandwidth_ratio, model_override, force_degree, nuisance_dists, nuisance_bounds:
                As in `pod()`.

        Returns:
            Dict: ``thresholds`` (n_threshold_points,), ``pod_matrix`` (grid points x
            thresholds) and ``mean_curve``.

        Examples:
            ```python
            spec = study.compute_pod_spectrum(poi_col="Length")
            study.plot_pod_vs_threshold()
            ```
        """
        # 1. Standardize column configurations
        if isinstance(poi_col, str):
            poi_cols = [poi_col]
        else:
            poi_cols = poi_col

        nuisance_cols = [nuisance_col] if isinstance(nuisance_col, str) else (nuisance_col or [])
        slice_values = slice_values or {}

        # 2. Establish baseline model and variance
        logger.info("--- Initiating Threshold Spectrum Generation ---")
        if self.clean_data.empty:
            self._validate()
            if self.clean_data.empty:
                raise ValueError("Cannot compute a PoD spectrum: No valid data available.")
        median_thresh = float(self.clean_data[self.outcome].median())
        # pod() below is only a means to build the caches: keep the user's results
        saved_results = (self.pod_results, self.model_results)
        try:
            temp_results = self.pod(
                poi_col=poi_cols,
                threshold=median_thresh,
                nuisance_col=nuisance_cols,
                slice_values=slice_values,
                bandwidth_ratio=bandwidth_ratio,
                n_boot=0,
                model_override=model_override,
                force_degree=force_degree,
                nuisance_dists=nuisance_dists,
                nuisance_bounds=nuisance_bounds
            )
        finally:
            if saved_results[0]:
                self.pod_results, self.model_results = saved_results

        # Reuse the exact cache keys pod() just used, so the two always agree
        mean_model = temp_results['mean_model']
        spectrum_key = temp_results['spectrum_key']
        l3_key = temp_results['l3_key']

        # 3. Check if this exact spectrum configuration is already cached.
        # spectrum_key intentionally omits n_threshold_points (pod()'s own Layer 4
        # lookup at the matching `spectrum_key` construction has no such parameter
        # and must keep matching this one to interpolate from any cached spectrum),
        # so a resolution change is instead detected by comparing the cached
        # spectrum's actual threshold count.
        cached_spectrum = self.threshold_spectrum_cache.get(spectrum_key)
        if cached_spectrum is not None and len(cached_spectrum["thresholds"]) == n_threshold_points:
            logger.info("4. Threshold Spectrum already cached (Layer 4 Hit).")
            return cached_spectrum

        logger.info(f"4. Computing PoD Spectrum for {n_threshold_points} thresholds (Layer 4 Cache Miss)...")

        # 4. Generate Threshold Vector across the observed signal range
        y_min, y_max = float(self.clean_data[self.outcome].min()), float(self.clean_data[self.outcome].max())
        thresh_vec = np.linspace(y_min, y_max, n_threshold_points)

        # --- THE FIX: Pull matrices directly from Layer 2 and Layer 3 Caches ---
        l3_cache = self.pod_curves_cache[l3_key]

        from .integration import compute_multi_dim_pod
        pod_matrix, mean_curve = compute_multi_dim_pod(
            poi_grid=l3_cache['X_eval'],
            nuisance_ranges=l3_cache['nuisance_ranges'],
            nuisance_dists=l3_cache.get('nuisance_dists', None),
            model=mean_model,
            X_train=temp_results['X'],
            residuals=temp_results['residuals'],
            bandwidth=temp_results['bandwidth'],
            dist_info=temp_results['dist_info'],
            thresholds=thresh_vec,
            feature_names=self.inputs,
            poi_names=poi_cols
        )

        # 6. Package and store in Layer 4
        spectrum_data = {
            "thresholds": thresh_vec,
            "pod_matrix": pod_matrix,
            "mean_curve": mean_curve
        }

        self.threshold_spectrum_cache[spectrum_key] = spectrum_data
        logger.info("--- Spectrum Generation Complete ---")

        return spectrum_data



#### Time Heuristic ####
    def estimate_compute_time(self, model_type: str, n_boot: int, n_nuisances: int, n_jobs: int) -> float:
        """
        Estimates how long a PoD calculation will take, in seconds.

        A rough heuristic based on the number of samples. It accounts for the first
        model-selection pass (cross-validation, done when nothing is cached yet),
        the cost of Kriging, Monte Carlo integration over nuisance inputs and
        bootstrap parallelism. Intended for progress estimates, not precise timing.

        Args:
            model_type (str): ``"polynomial"`` or ``"kriging"`` (case-insensitive).
            n_boot (int): Number of bootstrap iterations; 0 for a single fit.
            n_nuisances (int): Number of nuisance inputs integrated out.
            n_jobs (int): Parallel workers for the bootstrap (as in `pod()`).

        Returns:
            float: Estimated time in seconds (0.0 if there is no data).
        """
        n_samples = len(self.clean_data) if not self.clean_data.empty else len(self.data)
        if n_samples == 0:
            return 0.0

        # 1. Base Fit Time (Per Iteration)
        t_poly = 0.001 * (n_samples / 100.0)
        t_kriging = (n_samples / 500.0) ** 3 * 1.5  # Kriging matrix inversion is heavy!

        # 2. Evaluate Caching State
        if n_boot == 0 and not self.models_cache:
            # INITIAL CACHE BUILD: 10 polys * 10 folds = 100 fits. Kriging = 4 full-data kernel fits
            # (LOO selection) + 10 CV folds of the winner, ~40% of the old 4x10-fold cost (~5 heavy fits).
            # Plus Leave-One-Out CV for the variance smoothing bandwidth (~2 seconds)
            if n_samples > 1000:
                t_fit = (100 * t_poly) + 2.0 # Kriging is skipped automatically for N>1000
            else:
                t_fit = (100 * t_poly) + (5 * t_kriging) + 2.0
        elif model_type.lower() == "kriging":
            t_fit = t_kriging
        else:
            t_fit = t_poly

        # 3. Integration Time (Per Iteration)
        if n_nuisances > 0:
            # SLOW PATH: 100 grid points * MC Samples
            t_int = 0.6 if model_type.lower() == "kriging" else 0.08
        else:
            # FAST PATH: Single Vectorized Matrix Operation
            t_int = 0.02 if model_type.lower() == "kriging" else 0.002

        t_single_iteration = t_fit + t_int

        # 4. Core scaling for Bootstrap
        from ._parallel import resolve_n_jobs
        cores = resolve_n_jobs(n_jobs)

        # 5. Total Time
        if n_boot == 0:
            total_time = t_fit + t_int + 0.5  # Initial fit or slider slice update
        else:
            total_time = ((t_single_iteration * n_boot) / cores) + 0.5  # Heavy UQ bootstrap

        return total_time


#### Model Fitting ####
    def _resolve_nuisance_bounds(
        self, nuisance_cols: List[str], nuisance_bounds: Dict[str, Tuple[float, float]] | None
    ) -> Dict[str, Tuple[float, float]]:
        """Integration limits per nuisance: user limits clamped to the observed data range."""
        nuisance_bounds = nuisance_bounds or {}
        resolved = {}
        for c in nuisance_cols:
            data_lo, data_hi = float(self.clean_data[c].min()), float(self.clean_data[c].max())
            lo, hi = nuisance_bounds.get(c, (data_lo, data_hi))
            lo = data_lo if lo is None else max(float(lo), data_lo)
            hi = data_hi if hi is None else min(float(hi), data_hi)
            if lo >= hi:
                raise ValueError(
                    f"Integration range for '{c}' is empty after limiting it to the data range "
                    f"[{data_lo:.4g}, {data_hi:.4g}]. Choose a lower limit below the upper limit."
                )
            resolved[c] = (lo, hi)
        return resolved

    def fit_model(
        self,
        model_override: str = "auto",
        force_degree: int | None = None,
        bandwidth_ratio: float | None = None,
        progress_callback: Any = None
    ) -> Dict[str, Any]:
        """
        Fits the surrogate (mean) model, the variance model and the error distribution.

        The models are always trained on all input columns, so this step does not
        depend on which parameters are later plotted, integrated or sliced in `pod()`.
        Results are cached, so calling `pod()` afterwards reuses them.

        Args:
            model_override (str): One of "auto", "polynomial" or "kriging".
            force_degree (int | None): Polynomial degree when model_override="polynomial".
            bandwidth_ratio (float | None): Variance smoother bandwidth; ``None`` picks it
                by leave-one-out cross-validation.
            progress_callback (callable | None): Called as ``(done, total, label)`` while
                the candidate models are cross-validated (the slow first call only).

        Returns:
            Dict: The selected mean model, its LaTeX equation, the variance model
            (residuals and bandwidth), error distribution and Sobol indices.

        Examples:
            ```python
            fit = study.fit_model()
            print(fit["equation"], fit["sobol_indices"])
            ```
        """
        model_override = (model_override or "auto").lower()
        if model_override not in ("auto", "polynomial", "kriging"):
            raise ValueError(f"model_override must be 'auto', 'polynomial' or 'kriging', not {model_override!r}.")

        if self.clean_data.empty:
            self._validate()
            if self.clean_data.empty:
                raise ValueError("Cannot fit a model: No valid data available.")

        all_cols = self.inputs
        X = self.clean_data[all_cols].values
        y = self.clean_data[self.outcome].values

        # ---------------------------------------------------------
        # LAYER 1 CACHE: Mean Models
        # ---------------------------------------------------------
        if not self.models_cache:
            logger.info("1. Training all surrogate models (Cache Miss)...")
            models, scores, winner = pod.fit_all_robust_mean_models(X, y, progress_callback=progress_callback)
            self.models_cache = models
            self.cv_scores_cache = scores
            self.cv_winner_key = winner
        else:
            logger.info("1. Loading surrogate models from cache (Cache Hit)...")

        # Select the specific model requested by the user
        if model_override == "polynomial" and force_degree is not None:
            selected_key = ('Polynomial', force_degree)
            if selected_key not in self.models_cache:
                raise ValueError(f"Polynomial degree {force_degree} was requested, but it is not available in the cache.")

        elif model_override == "polynomial":
            # User wants Poly but didn't force a degree -> pick it with the same
            # one-standard-error rule as "auto", restricted to the polynomials
            poly_scores = {k: v for k, v in self.cv_scores_cache.items() if k[0] == 'Polynomial'}
            cv_se = getattr(next(iter(self.models_cache.values())), 'cv_se_', None)
            selected_key = pod.select_cv_winner(poly_scores, cv_se)

        elif model_override == "kriging":
            selected_key = ('Kriging', None)
            if selected_key not in self.models_cache:
                raise ValueError(
                    "Kriging model was requested but is not available in the cache. "
                    "This usually occurs if your dataset exceeds 1,000 samples, "
                    "as Kriging evaluation is automatically skipped to prevent timeouts."
                )
        else:
            selected_key = self.cv_winner_key

        mean_model = self.models_cache[selected_key]

        # Attach the CV data to the model so plotting functions can still read it
        mean_model.cv_scores_ = self.cv_scores_cache
        mean_model.cv_winner_ = self.cv_winner_key
        mean_model.forced_model_ = (selected_key != self.cv_winner_key)

        equation = pod.generate_latex_equation(mean_model, all_cols, self.outcome)

        if mean_model.model_type_ == 'Polynomial':
            logger.info(f"-> Selected Model: Polynomial (Degree {mean_model.model_params_})")
        else:
            best_kernel = getattr(mean_model, 'best_kernel_name_', 'Gaussian Process')
            outlier_gamma = getattr(mean_model, 'outlier_scale_factor_', 1.0)
            logger.info(f"-> Selected Model: Kriging ({best_kernel}) | LOO outlier factor gamma (diagnostic): {outlier_gamma:.3f}")

        # ---------------------------------------------------------
        # LAYER 2 CACHE: Variance Model, Distribution & Sobol
        # ---------------------------------------------------------
        variance_key = (selected_key, bandwidth_ratio)
        if variance_key not in self.variance_cache:
            logger.info("2. Fitting Variance Model & Inferring Distribution (Cache Miss)...")

            residuals, bandwidth = pod.fit_variance_model(
                X, y, mean_model,
                auto_bandwidth=bandwidth_ratio is None,
                bandwidth_ratio=bandwidth_ratio if bandwidth_ratio is not None else 0.1,
            )
            dist_name, dist_params = pod.infer_best_distribution(residuals, X, bandwidth)

            logger.info("-> Calculating Total-Order Sobol Indices...")
            from digiqual.pod import calculate_sobol_indices
            sobol_indices = calculate_sobol_indices(
                mean_model=mean_model,
                feature_names=all_cols,
                data_df=self.clean_data
            )

            self.variance_cache[variance_key] = {
                "residuals": residuals,
                "bandwidth": bandwidth,
                "dist_info": (dist_name, dist_params),
                "sobol_indices": sobol_indices
            }
        else:
            logger.info("2. Loading Variance Model, Distribution & Sobol from cache (Cache Hit)...")
            cached_var = self.variance_cache[variance_key]
            residuals = cached_var["residuals"]
            bandwidth = cached_var["bandwidth"]
            dist_name, dist_params = cached_var["dist_info"]
            sobol_indices = cached_var.get("sobol_indices", None)

        logger.info(f"   -> Smoothing Bandwidth: {bandwidth:.4f} (input std devs)")
        logger.info(f"   -> Selected Distribution: {dist_name}")

        self.model_results = {
            "model_key": selected_key,
            "mean_model": mean_model,
            "equation": equation,
            "X": X,
            "y": y,
            "residuals": residuals,
            "bandwidth": bandwidth,
            "bandwidth_ratio": bandwidth_ratio,
            "dist_info": (dist_name, dist_params),
            "sobol_indices": sobol_indices,
        }
        return self.model_results

#### PoD Analysis ####
    def pod(
        self,
        poi_col: list | str,
        threshold: float,
        nuisance_col: list | str | None = None,
        slice_values: dict | None = None,
        bandwidth_ratio: float | None = None,
        n_boot: int = 1000,
        model_override: str = "auto",
        force_degree: int | None = None,
        n_jobs: int | None = None,
        nuisance_dists: Dict[str, Tuple[str, Tuple]] = None,
        progress_callback: Any = None,
        nuisance_bounds: Dict[str, Tuple[float, float]] | None = None
    ) -> Dict[str, Any]:
        """
        Runs the generalized Probability of Detection (PoD) analysis.

        Args:
            poi_col (list | str): The parameter(s) of interest (e.g., 'Crack Length', ['Angle', 'Depth']).
            threshold (float): The failure threshold (e.g., 4.0 dB).
            nuisance_col (list | str | None): The nuisance parameters to marginalize over via MC integration.
            slice_values (dict | None): The sliced parameters and their values.
            bandwidth_ratio (float | None): Bandwidth of the variance smoother. ``None``
                (default) chooses it automatically by leave-one-out cross-validation;
                a number fixes it as that fraction of the (standardised) input range.
            n_boot (int): Bootstrap iterations for confidence bounds.
            model_override (str): Force a model type. One of "auto",
                "polynomial", or "kriging". Defaults to "auto".
            force_degree (int | None): When model_override="polynomial",
                use this degree. Defaults to None (CV selects).
            n_jobs (int | None): Number of worker processes for the bootstrap.
                ``None`` or ``1`` (default) runs on a single core; ``-1`` uses all
                cores except two, so the machine stays responsive; ``n`` uses ``n``.
            nuisance_dists (dict | None): Non-uniform distributions for nuisance
                parameters, as returned by `estimate_nuisance_distribution`.
            progress_callback (callable | None): Called as ``(done, total)`` during the bootstrap.
            nuisance_bounds (dict | None): ``{col: (low, high)}`` limits for the
                integration over nuisance parameters. Defaults to the observed data
                range; limits outside it are clamped to it.

        Returns:
            Dict: Dictionary containing models, curves, and fit statistics.

        Examples:
            ```python
            results = study.pod(poi_col="Length", threshold=0.5)
            print(results['dist_info'])
            ```
        """
        # 0. Safety Checks
        if self.clean_data.empty:
            self._validate()
            if self.clean_data.empty:
                raise ValueError("Cannot run PoD analysis: No valid data available.")

        if isinstance(poi_col, str):
            poi_cols = [poi_col]
        else:
            poi_cols = poi_col

        # --- ADD THIS SAFETY CHECK ---
        if len(poi_cols) > 2:
            raise ValueError("digiqual currently only supports plotting 1 or 2 Parameters of Interest. "
                                "Please move additional variables to 'nuisance_col' or 'slice_values'.")

        if nuisance_col is None:
            nuisance_cols = []
        elif isinstance(nuisance_col, str):
            nuisance_cols = [nuisance_col]
        else:
            nuisance_cols = nuisance_col

        slice_values = slice_values or {}

        # 1. The model is ALWAYS trained on all initialized inputs
        all_cols = self.inputs

        # Validate that requested PoIs and Nuisances are actually in the dataset
        for c in poi_cols + nuisance_cols:
            if c not in all_cols:
                raise ValueError(f"Variable '{c}' is not in the initialized input_cols.")

        # 2. Automatically handle sliced parameters (Leftovers)
        final_slice_values = {}
        for c in all_cols:
            if c not in poi_cols and c not in nuisance_cols:
                if c in slice_values:
                    # Use the specific value the user provided
                    final_slice_values[c] = float(slice_values[c])
                else:
                    # Default to the median of the dataset
                    final_slice_values[c] = float(self.clean_data[c].median())

        # 3. Prepare Data Vectors
        logger.info(f"--- Starting Reliability Analysis (PoIs: {poi_cols} - Nuisance: {nuisance_cols}) ---")
        if final_slice_values:
            logger.info(f"-> Slicing surface at: {final_slice_values}")

        # 4. LAYERS 1 & 2: Mean model, variance model, distribution and Sobol indices
        fit = self.fit_model(model_override=model_override, force_degree=force_degree,
                             bandwidth_ratio=bandwidth_ratio)
        X, y = fit["X"], fit["y"]
        mean_model = fit["mean_model"]
        equation = fit["equation"]
        residuals, bandwidth = fit["residuals"], fit["bandwidth"]
        dist_name, dist_params = fit["dist_info"]
        sobol_indices = fit["sobol_indices"]
        variance_key = (fit["model_key"], bandwidth_ratio)

        # ---------------------------------------------------------
        # 6. LAYER 3 & 4 CACHE: Integration & Spectrum Interpolation
        # ---------------------------------------------------------
        # Format nuisance_dists for caching
        # (a None entry, as estimate_nuisance_distribution gives for "Uniform", means uniform)
        # Parameters become a tuple of floats, so a numpy array works and can be hashed
        nuisance_dists = {
            k: (v[0], tuple(float(p) for p in np.ravel(v[1])))
            for k, v in (nuisance_dists or {}).items() if v is not None
        } or None
        nuisance_dists_key = frozenset(nuisance_dists.items()) if nuisance_dists else frozenset()

        # Integration limits for each nuisance: the observed range, optionally narrowed
        integration_bounds = self._resolve_nuisance_bounds(nuisance_cols, nuisance_bounds)
        bounds_key = tuple(integration_bounds.items())

        # Define keys for the different caching layers
        # Keyed on the variance key (model + bandwidth setting), since both feed the PoD
        spectrum_key = (variance_key, tuple(poi_cols), tuple(nuisance_cols), frozenset(final_slice_values.items()), nuisance_dists_key, bounds_key)
        l3_key = (variance_key, threshold, tuple(poi_cols), tuple(nuisance_cols), frozenset(final_slice_values.items()), nuisance_dists_key, bounds_key)

        # A) Setup Evaluation Grid & Nuisance Parameters (Lightweight Setup)
        poi_grids = []
        for col in poi_cols:
            num_points = 100 if len(poi_cols) == 1 else 30
            poi_grids.append(np.linspace(self.clean_data[col].min(), self.clean_data[col].max(), num_points))

        if len(poi_cols) == 1:
            X_eval = poi_grids[0].reshape(-1, 1)
        else:
            mesh = np.meshgrid(*poi_grids, indexing='ij')
            X_eval = np.vstack([m.flatten() for m in mesh]).T

        # Build nuisance ranges (including sliced parameters locked as single-value ranges)
        nuisance_ranges = dict(integration_bounds)
        for c, val in final_slice_values.items():
            nuisance_ranges[c] = (val, val)

        # B) Resolve Analysis (Layer 4 -> Layer 3 -> Miss)
        # (the spectrum only covers the observed signal range; np.interp would clamp outside it)
        spec = self.threshold_spectrum_cache.get(spectrum_key)
        if (spec is not None and n_boot == 0
                and spec["thresholds"][0] <= threshold <= spec["thresholds"][-1]):
            logger.info("3. Interpolating PoD Curve from Threshold Spectrum (Layer 4 Hit)...")

            # Linear Interpolation across the pre-calculated threshold spectrum
            # pod_matrix shape: (n_grid_points, n_thresholds)
            pod_curve = np.array([
                np.interp(threshold, spec["thresholds"], spec["pod_matrix"][i, :])
                for i in range(len(X_eval))
            ])
            mean_curve = spec["mean_curve"]

            # Calculate Preliminary Reliability Point (1D only)
            a90_95 = np.nan
            if len(poi_cols) == 1:
                a90_95 = pod.calculate_reliability_point(X_eval.flatten(), pod_curve, target_pod=0.90)

        elif l3_key in self.pod_curves_cache:
            logger.info("3. Loading PoD Curve from Individual Cache (Layer 3 Hit)...")
            cached_l3 = self.pod_curves_cache[l3_key]
            pod_curve = cached_l3["pod_curve"]
            mean_curve = cached_l3["mean_curve"]
            a90_95 = cached_l3["a90_95"]

        else:
            logger.info("3. Integrating PoD Curve from Scratch (Cache Miss)...")
            from .integration import compute_multi_dim_pod
            pod_curve, mean_curve = compute_multi_dim_pod(
                X_eval, nuisance_ranges, mean_model, X, residuals, bandwidth, (dist_name, dist_params), threshold,
                feature_names=all_cols, poi_names=poi_cols, nuisance_dists=nuisance_dists
            )

            # Calculate Preliminary Reliability Point (1D only)
            a90_95 = np.nan
            if len(poi_cols) == 1:
                a90_95 = pod.calculate_reliability_point(X_eval.flatten(), pod_curve, target_pod=0.90)

            # Store in Layer 3 Cache for fast slicing/parameter swapping
            self.pod_curves_cache[l3_key] = {
                "X_eval": X_eval,
                "poi_grids": poi_grids,
                "nuisance_ranges": nuisance_ranges,
                "nuisance_dists": nuisance_dists,
                "pod_curve": pod_curve,
                "mean_curve": mean_curve,
                "a90_95": a90_95
            }


        # ---------------------------------------------------------
        # 7. Bootstrap Confidence Intervals (Parallelized)
        # ---------------------------------------------------------
        # We don't cache the bootstrap because n_boot can change, and it's heavily intentional when run.
        std_conf_levels = list(CONFIDENCE_LEVELS)
        std_target_pods = [p / 100 for p in TARGET_PODS]
        ci_bounds = {}
        reliability_table = {}

        if n_boot > 0:
            from ._parallel import resolve_n_jobs
            actual_cores = resolve_n_jobs(n_jobs)

            logger.info(f"4. Running Bootstrap ({n_boot} iterations on {actual_cores} cores)...")

            ci_bounds = pod.bootstrap_pod_ci(
                X, y, X_eval, threshold,
                mean_model.model_type_, mean_model.model_params_, bandwidth, (dist_name, dist_params),
                n_boot=n_boot, nuisance_ranges=nuisance_ranges,
                n_jobs=n_jobs, feature_names=all_cols, poi_names=poi_cols,
                confidence_levels=std_conf_levels, nuisance_dists=nuisance_dists,
                progress_callback=progress_callback
            )
            if isinstance(ci_bounds, dict):
                # Default lower_ci and upper_ci for backward compatibility
                lower_ci, upper_ci = ci_bounds[95]
            else:
                # Handle mocked or legacy tuple return
                lower_ci, upper_ci = ci_bounds
                ci_bounds = {cl: (lower_ci, upper_ci) for cl in std_conf_levels}

            # Recalculate true a90/95 based on the LOWER confidence bound
            if len(poi_cols) == 1 and lower_ci is not None:
                a90_95 = pod.calculate_reliability_point(X_eval.flatten(), lower_ci, target_pod=0.90)
                logger.info(f"   -> a90/95 Reliability Index: {a90_95:.3f}")
            else:
                a90_95 = np.nan

        else:
            logger.warning("4. Skipping Bootstrap (n_boot=0)...")
            lower_ci, upper_ci = None, None
            a90_95 = np.nan
            ci_bounds = {cl: (pod_curve, pod_curve) for cl in std_conf_levels}

        # Calculate reliability matrix for all combinations
        if len(poi_cols) == 1:
            for cl in std_conf_levels:
                cl_lower, _ = ci_bounds[cl]
                for tp in std_target_pods:
                    val = pod.calculate_reliability_point(X_eval.flatten(), cl_lower, target_pod=tp)
                    reliability_table[(int(round(tp * 100)), cl)] = val

        # 8. Package Results
        self.pod_results = {
            "poi_cols": poi_cols,
            "nuisance_cols": nuisance_cols,
            "slice_values": final_slice_values,
            "threshold": threshold,
            "n_boot" : n_boot,
            "nuisance_dists": nuisance_dists,
            "nuisance_bounds": integration_bounds,
            "bandwidth_ratio": bandwidth_ratio,
            "spectrum_key": spectrum_key,
            "l3_key": l3_key,
            "a90_95": a90_95,
            "reliability_table": reliability_table,
            "ci_bounds": ci_bounds,
            "X": X,
            "y": y,
            "X_eval": X_eval,
            "poi_grids": poi_grids,
            "mean_model": mean_model,
            "equation": equation,
            "bandwidth": bandwidth,
            "residuals": residuals,
            "dist_info": (dist_name, dist_params),
            "sobol_indices": sobol_indices,
            "outlier_scale_factor": getattr(mean_model, "outlier_scale_factor_", 1.0),
            "best_kernel_name": getattr(mean_model, "best_kernel_name_", None),
            "kriging_loo_residuals": getattr(mean_model, "loo_residuals_", None),
            "curves": {
                "mean_response": mean_curve,
                "pod": pod_curve,
                "ci_lower": lower_ci,
                "ci_upper": upper_ci
            }
        }

        logger.info("--- Analysis Complete ---")
        return self.pod_results

#### Real-Time Slice Evaluation ####
    def update_slice(self, slice_values: dict) -> Dict[str, Any]:
        """
        Updates the evaluated slice for the PoD surface using Layer 3 Caching.
        This allows for real-time plot updates when changing constant parameters in the UI.

        Re-runs `pod()` with the current settings, the new slice values and ``n_boot=0``.

        Args:
            slice_values (dict): New values for (some of) the sliced parameters.

        Returns:
            Dict: The new `pod_results` (empty if `pod()` hasn't been run). They have no
            bootstrap bounds, so ``a90_95`` is NaN; use ``results["curves"]["pod"]``, or
            re-run `pod()` with ``n_boot > 0`` for bounds.
        """
        if not self.pod_results:
            return {}

        override, degree = model_override_args(self.pod_results["mean_model"])

        # Just re-call .pod() with n_boot=0!
        # Because we built the Layer 1, 2, and 3 caches, this call will resolve in
        # microseconds if it's cached, or only run the lightweight Layer 3 if it's a new slice.

        return self.pod(
            poi_col=self.pod_results["poi_cols"],
            threshold=self.pod_results["threshold"],
            nuisance_col=self.pod_results["nuisance_cols"],
            slice_values=slice_values,
            n_boot=0, # Never run bootstrap during a slider drag!
            nuisance_dists=self.pod_results.get("nuisance_dists"),
            nuisance_bounds=self.pod_results.get("nuisance_bounds"),
            bandwidth_ratio=self.pod_results.get("bandwidth_ratio"),
            # Force it to use the exact same model we are currently looking at
            model_override=override,
            force_degree=degree
        )

#### Visualise Results ####
    def visualise(
        self,
        show: bool = True,
        save_path: str = None,
        target_pod: float = 0.90,
        confidence_level: float = 95
    ) -> None:
        """
        Generates and displays diagnostic plots (Signal Model and PoD Curve).

        Args:
            show (bool): If True, calls plt.show().
            save_path (str, optional): If provided, saves figures to disk (e.g., 'results/run1'). Appends '_signal.png' and '_pod.png'.
            target_pod (float): The target PoD value to plot.
            confidence_level (float): The confidence level (50, 90, 95, 99) for confidence bounds.
        """
        if not self.pod_results:
            logger.info("No PoD results found. Please run .pod() first.")
            return

        import matplotlib.pyplot as plt

        # --- THE FIX: Safely close ONLY DigiQual's previous figures to free memory ---
        for item in self.plots.values():
            try:
                # Check if the item is an Axes (needs .get_figure()) or a Figure itself
                fig = item.get_figure() if hasattr(item, 'get_figure') else item
                plt.close(fig)
            except Exception:
                pass
        self.plots.clear()

        res = self.pod_results
        poi_cols = res.get("poi_cols", ["Parameter of Interest"])

        # --- FIXED BLOCK: Multidimensional Local SD Calculation ---
        local_std = None
        if len(poi_cols) == 1:
            # 1. Create a full-dimension evaluation grid that matches the training data (e.g., 7 columns)
            n_samples_eval = len(res["X_eval"])
            n_total_vars = len(self.inputs)
            X_eval_full = np.zeros((n_samples_eval, n_total_vars))

            # 2. Gather the fixed values for this specific plot slice
            # We use the current slice values, and fallback to medians for nuisances
            current_view_values = res["slice_values"].copy()
            for c in res["nuisance_cols"]:
                current_view_values[c] = float(self.clean_data[c].median())

            # 3. Populate the high-dimensional grid for the noise estimator
            for i, col_name in enumerate(self.inputs):
                if col_name == poi_cols[0]:
                    # This column gets the sliding PoI values (x-axis)
                    X_eval_full[:, i] = res["X_eval"].flatten()
                else:
                    # These columns get the constant slice/nuisance values
                    X_eval_full[:, i] = current_view_values[col_name]

            # 4. Now the dimensions match (7 columns vs 7 columns)!
            local_std = pod.predict_local_std(
                res["X"], res["residuals"], X_eval_full, res["bandwidth"]
            )

        if hasattr(res["mean_model"], "cv_scores_"):
            mean_model = res["mean_model"]
            model_type = getattr(mean_model, 'model_type_', None)
            model_params = getattr(mean_model, 'model_params_', None)
            cv_winner_key = getattr(mean_model, 'cv_winner_', None)

            if model_type == 'Polynomial' and model_params is not None:
                used_key = ('Polynomial', model_params)
            elif model_type == 'Kriging':
                used_key = ('Kriging', None)
            else:
                used_key = None  # Let plot_model_selection fall back to argmin

            self.plots["model_selection"] = pod.plot_model_selection(
                mean_model.cv_scores_,
                used_key=used_key,
                cv_winner_key=cv_winner_key,
                cv_se=getattr(mean_model, 'cv_se_', None)
            )

        # 1. Signal Model Plot
        if len(poi_cols) == 1:
            poi_idx = self.inputs.index(poi_cols[0])
            self.plots["signal_model"] = plot_signal_model(
                X=res["X"][:, poi_idx],  # Safely grabbed the correct column!
                y=res["y"],
                X_eval=res["X_eval"].flatten(),
                mean_curve=res["curves"]["mean_response"],
                threshold=res["threshold"],
                local_std=local_std,
                poi_name=poi_cols[0],
                dist_info=res.get("dist_info")
            )
        else:
            from .plotting import plot_signal_surface
            poi_idx_0 = self.inputs.index(poi_cols[0])
            poi_idx_1 = self.inputs.index(poi_cols[1])

            self.plots["signal_model"] = plot_signal_surface(
                poi_grids=res["poi_grids"],
                mean_curve=res["curves"]["mean_response"],
                X_raw=res["X"][:, [poi_idx_0, poi_idx_1]], # Safely grabbed the 2 columns!
                y_raw=res["y"],
                threshold=res["threshold"],
                poi_names=poi_cols,
                outcome_name=self.outcome
            )

        # 2. PoD Curve/Surface Plot
        if len(poi_cols) == 1:
            # Extract the correct confidence bounds
            _check_confidence_level(res, confidence_level)
            cl_lower, cl_upper = None, None
            if "ci_bounds" in res and confidence_level in res["ci_bounds"] and res.get("n_boot", 0) > 0:
                cl_lower, cl_upper = res["ci_bounds"][confidence_level]
            else:
                cl_lower = res["curves"]["ci_lower"]
                cl_upper = res["curves"]["ci_upper"]

            self.plots["pod_curve"] = plot_pod_curve(
                X_eval=res["X_eval"].flatten(),
                pod_curve=res["curves"]["pod"],
                ci_lower=cl_lower,
                ci_upper=cl_upper,
                target_pod=target_pod,
                confidence_level=confidence_level,
                poi_name=poi_cols[0]
            )
        else:
            from .plotting import plot_pod_surface
            self.plots["pod_curve"] = plot_pod_surface(
                poi_grids=res["poi_grids"],
                pod_curve=res["curves"]["pod"],
                poi_names=poi_cols,
                ci_lower=res["curves"]["ci_lower"] # <-- ADD THIS
            )

        # 3. Kriging Diagnostics Plot (If Kriging is active)
        if getattr(res["mean_model"], "model_type_", None) == "Kriging" and hasattr(res["mean_model"], "loo_residuals_"):
            from .plotting import plot_kriging_diagnostics
            self.plots["kriging_diagnostics"] = plot_kriging_diagnostics(
                std_residuals=res["mean_model"].loo_residuals_,
                outlier_scale_factor=getattr(res["mean_model"], "outlier_scale_factor_", 1.0),
                best_kernel_name=getattr(res["mean_model"], "best_kernel_name_", "Matérn 5/2")
            )

        # Handle Saving
        if save_path:
            if "model_selection" in self.plots:
                self.plots["model_selection"].savefig(f"{save_path}_model_selection.png")
            if "kriging_diagnostics" in self.plots:
                self.plots["kriging_diagnostics"].get_figure().savefig(f"{save_path}_kriging_diagnostics.png")
            self.plots["signal_model"].get_figure().savefig(f"{save_path}_signal.png")
            self.plots["pod_curve"].get_figure().savefig(f"{save_path}_pod.png")
            logger.info(f"Plots saved to {save_path}_*.png")

        # Handle Display
        if show:
            try:
                import matplotlib.pyplot as plt
                plt.show()
            except ImportError:
                pass

#### Linear a-hat vs a Analysis ####
    def linear_pod(
        self,
        poi_col: str,
        threshold: float,
        xlog: bool = False,
        ylog: bool = False,
        n_boot: int = 1000,
        n_jobs: int | None = None,
        progress_callback: Any = None
    ) -> Dict[str, Any]:
        """
        Runs the classical linear a-hat vs a PoD analysis with bootstrapped bounds.

        Fits a straight line to the outcome against `poi_col` (optionally on log
        axes) with Gaussian residuals, computes the PoD curve on 100 points across
        the observed range and bootstraps confidence bounds. Uses the cleaned data
        and the study's outcome column. Results are stored in `linear_pod_results`.

        Args:
            poi_col (str): The parameter of interest (e.g. defect size).
            threshold (float): Detection threshold on the outcome, in its original units.
            xlog (bool): Fit against log(`poi_col`). Defaults to False.
            ylog (bool): Fit log(outcome). Defaults to False.
            n_boot (int): Bootstrap iterations for the confidence bounds; 0 skips
                them (bounds then equal the PoD curve and a90/95 is NaN). Defaults to 1000.
            n_jobs (int, optional): Parallel workers for the bootstrap. Defaults to None.
            progress_callback (callable, optional): Called with bootstrap progress.
                Defaults to None.

        Returns:
            Dict[str, Any]: The results, also stored in `linear_pod_results`. Keys
            include ``"model"``, ``"tau"`` (residual std), ``"X_eval"``,
            ``"curves"`` (``mean_response``, ``pod``, ``ci_lower``, ``ci_upper``),
            ``"ci_bounds"`` (per confidence level), ``"a90_95"`` and
            ``"reliability_table"`` (keyed by ``(target PoD %, confidence %)``).

        Raises:
            ValueError: If there is no valid data or `poi_col` is not a column.

        Examples:
            ```python
            res = study.linear_pod(poi_col="Length", threshold=4.0, n_boot=500)
            print(res["a90_95"])
            ```
        """
        if self.clean_data.empty:
            self._validate()
            if self.clean_data.empty:
                raise ValueError("Cannot run linear PoD analysis: No valid data available.")

        if poi_col not in self.clean_data.columns:
            raise ValueError(f"Variable '{poi_col}' not found in data columns.")

        logger.info(f"--- Starting Linear a-hat vs a Analysis (PoI: {poi_col}) ---")

        X = self.clean_data[poi_col].values
        y = self.clean_data[self.outcome].values

        # 1. Fit Base Model
        model, tau = fit_linear_a_hat_model(X, y, xlog=xlog, ylog=ylog)
        X_eval = np.linspace(X.min(), X.max(), 100)
        pod_curve, mean_curve = compute_linear_pod_curve(
            X_eval=X_eval, model=model, tau=tau, threshold=threshold, xlog=xlog, ylog=ylog
        )

        # 2. Bootstrap Confidence Intervals
        logger.info(f"Running Bootstrap ({n_boot} iterations) to establish classical confidence bounds...")
        std_conf_levels = list(CONFIDENCE_LEVELS)
        std_target_pods = [p / 100 for p in TARGET_PODS]
        ci_bounds = {}
        reliability_table = {}

        if n_boot > 0:
            ci_bounds = bootstrap_linear_pod_ci(
                X, y, X_eval, threshold, xlog, ylog, n_boot, n_jobs, confidence_levels=std_conf_levels,
                progress_callback=progress_callback
            )
            if isinstance(ci_bounds, dict):
                lower_ci, upper_ci = ci_bounds[95]
            else:
                lower_ci, upper_ci = ci_bounds
                ci_bounds = {cl: (lower_ci, upper_ci) for cl in std_conf_levels}

            # 3. Calculate classical a90/95 point
            a90_95 = pod.calculate_reliability_point(X_eval, lower_ci, target_pod=0.90)
            if not np.isnan(a90_95):
                logger.info(f"   -> Classical a90/95 Reliability Index: {a90_95:.3f} mm")
            else:
                a90_95 = np.nan
        else:
            lower_ci, upper_ci = None, None
            a90_95 = np.nan
            ci_bounds = {cl: (pod_curve, pod_curve) for cl in std_conf_levels}

        # Calculate reliability matrix for all combinations
        for cl in std_conf_levels:
            cl_lower, _ = ci_bounds[cl]
            for tp in std_target_pods:
                val = pod.calculate_reliability_point(X_eval, cl_lower, target_pod=tp)
                reliability_table[(int(tp*100), cl)] = val

        # 4. Store Results
        self.linear_pod_results = {
            "poi_col": poi_col,
            "threshold": threshold,
            "n_boot": n_boot,
            "xlog": xlog,
            "ylog": ylog,
            "X": X,
            "y": y,
            "X_eval": X_eval,
            "model": model,
            "tau": tau,
            "a90_95": a90_95,
            "reliability_table": reliability_table,
            "ci_bounds": ci_bounds,
            "curves": {
                "mean_response": mean_curve,
                "pod": pod_curve,
                "ci_lower": lower_ci,
                "ci_upper": upper_ci
            }
        }

        logger.info("--- Linear Analysis Complete ---")
        return self.linear_pod_results

#### Visualise Linear Results ####
    def visualise_linear(
        self,
        show: bool = True,
        save_path: str = None,
        target_pod: float = 0.90,
        confidence_level: float = 95
    ) -> None:
        """
        Plots the results of `linear_pod()`: the signal model and the PoD curve.

        The figures' axes are stored in `linear_plots` under ``"signal_model"`` and
        ``"pod_curve"``. Logs a message and does nothing if `linear_pod()` has not run.

        Args:
            show (bool): If True, calls plt.show(). Defaults to True.
            save_path (str, optional): Prefix for saved figures; writes
                ``{save_path}_linear_signal.png`` and ``{save_path}_linear_pod.png``.
                Defaults to None.
            target_pod (float): PoD level marked on the curve, as a fraction. Defaults to 0.90.
            confidence_level (float): Confidence level (%) of the bounds to draw. Defaults to 95.

        Raises:
            ValueError: If no bounds were bootstrapped at `confidence_level`.

        Examples:
            ```python
            study.linear_pod(poi_col="Length", threshold=4.0)
            study.visualise_linear(show=False, save_path="linear")
            ```
        """
        if not self.linear_pod_results:
            logger.info("No linear PoD results found. Please run .linear_pod() first.")
            return

        res = self.linear_pod_results

        self.linear_plots["signal_model"] = plot_linear_signal_model(
            X=res["X"], y=res["y"], X_eval=res["X_eval"], model=res["model"],
            threshold=res["threshold"], tau=res["tau"], xlog=res["xlog"],
            ylog=res["ylog"], poi_name=res["poi_col"]
        )

        # Extract the correct confidence bounds
        _check_confidence_level(res, confidence_level)
        cl_lower, cl_upper = None, None
        if "ci_bounds" in res and confidence_level in res["ci_bounds"] and res.get("n_boot", 0) > 0:
            cl_lower, cl_upper = res["ci_bounds"][confidence_level]
        else:
            cl_lower = res["curves"]["ci_lower"]
            cl_upper = res["curves"]["ci_upper"]

        # Now pass the calculated bounds into the plot!
        self.linear_plots["pod_curve"] = plot_pod_curve(
            X_eval=res["X_eval"].flatten(),
            pod_curve=res["curves"]["pod"],
            ci_lower=cl_lower,
            ci_upper=cl_upper,
            target_pod=target_pod,
            confidence_level=confidence_level,
            poi_name=res["poi_col"]
        )

        if save_path:
            self.linear_plots["signal_model"].get_figure().savefig(f"{save_path}_linear_signal.png")
            self.linear_plots["pod_curve"].get_figure().savefig(f"{save_path}_linear_pod.png")
            logger.info(f"Plots saved to {save_path}_linear_*.png")

        if show:
            try:
                import matplotlib.pyplot as plt
                plt.show()
            except ImportError:
                pass

    def plot_pod_vs_threshold(
        self,
        show: bool = True,
        save_path: str = None,
        ax: Optional[Any] = None
    ) -> Any:
        """
        Generates a plot of Probability of Detection (y-axis) vs. Detection Threshold (x-axis)
        for representative defect sizes.

        Uses the threshold spectrum of the current results (the last `pod()` call), so
        it always matches the model, parameters and slices you are looking at. Run
        `compute_pod_spectrum()` with the same settings first.

        Args:
            show (bool): If True, calls plt.show().
            save_path (str, optional): Saves the figure to this path.
            ax (matplotlib.axes.Axes, optional): Axes to draw on; a new figure is
                created if omitted.

        Returns:
            matplotlib.figure.Figure | None: The figure, or None if there is no matching
            spectrum or more than one parameter of interest.
        """
        spectrum_key = (self.pod_results or {}).get("spectrum_key")
        spec = self.threshold_spectrum_cache.get(spectrum_key) if spectrum_key is not None else None
        if spec is None:
            logger.info("No threshold spectrum found for the current results. "
                  "Please run compute_pod_spectrum() with the same settings first.")
            return None

        poi_cols = spectrum_key[1]
        poi_name = poi_cols[0] if poi_cols else "Parameter of Interest"

        if len(poi_cols) > 1:
            logger.info("Threshold sensitivity plotting is currently only supported for 1 Parameter of Interest.")
            return None

        X_eval = np.asarray(self.pod_results["X_eval"]).flatten()

        import matplotlib.pyplot as plt
        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 6))
        else:
            fig = ax.get_figure()

        from .plotting import plot_pod_vs_threshold as plot_func
        plot_func(
            X_eval=X_eval,
            thresholds=spec["thresholds"],
            pod_matrix=spec["pod_matrix"],
            poi_name=poi_name,
            ax=ax
        )

        fig.tight_layout()

        if save_path:
            fig.savefig(save_path)
            logger.info(f"Threshold sensitivity plot saved to {save_path}")

        if show:
            plt.show()

        return fig

    def plot_collinearity(self, ax: Optional[Any] = None) -> Any:
        """
        Plots a correlation matrix heatmap of the input variables to inspect collinearity.

        Args:
            ax (plt.Axes, optional): Matplotlib axes to plot on.

        Returns:
            plt.Axes: The plotted axes.
        """
        import matplotlib.pyplot as plt
        if self.clean_data.empty:
            self._validate()
            if self.clean_data.empty:
                raise ValueError("Cannot plot collinearity: No valid data available.")

        if len(self.inputs) < 2:
            if ax is None:
                fig, ax = plt.subplots(figsize=(6, 5))
            ax.text(0.5, 0.5, "Collinearity analysis requires\nat least 2 input variables.",
                    ha="center", va="center", transform=ax.transAxes, color="gray", fontsize=12)
            ax.set_title("Collinearity Analysis")
            ax.set_axis_off()
            return ax

        return plot_collinearity_matrix(self.clean_data, self.inputs, ax=ax)

