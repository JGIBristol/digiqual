"""Example: running a DigiQual YAML recipe, sweeping thresholds, and generating a script.

Run from the repository root:
    python recipe_examples/run_recipe_demo.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

from digiqual.pod import reliability_matrix
from digiqual.recipe import load_recipe, recipe_to_script, run_recipe

HERE = Path(__file__).parent
DATA_PATH = HERE / "sample_results.csv"
RECIPE_PATH = HERE / "example_recipe.yaml"


def _make_sample_csv(path: Path, seed: int = 42) -> None:
    """Create a small synthetic CSV if one does not already exist."""
    if path.exists():
        return
    rng = np.random.default_rng(seed)
    n = 60
    length = rng.uniform(0.5, 10.0, n)
    angle = rng.uniform(10.0, 80.0, n)
    noise = rng.uniform(-1.0, 1.0, n)
    signal = 2.0 * length + 0.05 * angle + 0.3 * noise + rng.normal(0, 0.5, n)
    pd.DataFrame({"Length": length, "Angle": angle, "Noise": noise, "Signal": signal}).to_csv(path, index=False)


def main() -> None:
    _make_sample_csv(DATA_PATH)

    # 1. Run the YAML recipe directly
    study = run_recipe(RECIPE_PATH)
    print("\nReliability matrix (from YAML recipe):")
    print(reliability_matrix(study.pod_results["reliability_table"], as_text=True))

    # 2. Batch sweep in Python (keep YAML single-run, compose sweeps in Python).
    # In-memory dicts don't carry the YAML file's directory, so resolve `data.path`.
    base = load_recipe(RECIPE_PATH)
    base["data"] = {**base["data"], "path": str(DATA_PATH)}
    print("\nThreshold sweep (a90/95):")
    for threshold in (8.0, 10.0, 12.0):
        cfg = {**base, "pod": {**base["pod"], "threshold": threshold, "n_boot": 50}}
        sweep_study = run_recipe(cfg, run_diagnostics=False)
        a90_95 = sweep_study.pod_results["reliability_table"].get((90, 95), float("nan"))
        print(f"  threshold={threshold:>4.1f} -> a90/95={a90_95:.3f}")

    # 3. Compile the recipe into a standalone Python script
    out_script = HERE / "generated_analysis.py"
    out_script.write_text(recipe_to_script(RECIPE_PATH), encoding="utf-8")
    print(f"\nWrote standalone script to {out_script}")


if __name__ == "__main__":
    main()
