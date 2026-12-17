import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
with (ROOT / "ENJINE Data Challenge.ipynb").open(encoding="utf-8") as file:
    NOTEBOOK = json.load(file)


def run_cell_with_prefix(prefix, namespace):
    matches = [
        "".join(cell["source"])
        for cell in NOTEBOOK["cells"]
        if cell["cell_type"] == "code" and "".join(cell["source"]).startswith(prefix)
    ]
    if len(matches) != 1:
        raise AssertionError(f"Expected one cell starting with {prefix!r}")
    exec(compile(matches[0], prefix, "exec"), namespace)


class PreprocessingTests(unittest.TestCase):
    def test_asset_estimation_excludes_rows_without_sales(self):
        frame = pd.DataFrame(
            {
                "SALES": [10.0, 20.0, np.nan],
                "TOTAL_ASSETS": [30.0, np.nan, np.nan],
            }
        )
        namespace = {"df": frame, "np": np}
        run_cell_with_prefix("# STEP1:", namespace)
        run_cell_with_prefix("# STEP 2.2:", namespace)
        result = namespace["mod_df"]
        self.assertEqual(result.index.tolist(), [0, 1])
        self.assertEqual(result.loc[1, "TOTAL_ASSETS"], 60.0)

    def test_imputation_accepts_no_missing_momentum(self):
        from sklearn.experimental import enable_iterative_imputer  # noqa: F401
        from sklearn.impute import IterativeImputer

        frame = pd.DataFrame(
            {
                "12M_MOMENTUM": [0.1, 0.2, 0.3],
                "WEEKLY_MOMENTUM": [0.01, 0.02, 0.03],
                "week_counts": [1.0, 2.0, 3.0],
            }
        )
        namespace = {"mod_df": frame, "np": np, "IterativeImputer": IterativeImputer}
        run_cell_with_prefix("# Method1:", namespace)
        run_cell_with_prefix("# Multivariate Feature Imputation", namespace)
        run_cell_with_prefix("# Plug filled %", namespace)
        pd.testing.assert_frame_equal(namespace["method1_mod_df"], frame)

    def test_method_two_does_not_mutate_input(self):
        from enjine_helpers import get_annual, get_weekly

        frame = pd.DataFrame(
            {
                "12M_MOMENTUM": [np.nan, 0.2],
                "WEEKLY_MOMENTUM": [0.01, np.nan],
            }
        )
        original = frame.copy(deep=True)
        namespace = {
            "mod_df": frame,
            "np": np,
            "get_annual": get_annual,
            "get_weekly": get_weekly,
        }
        run_cell_with_prefix("# Method 2 (Optional)", namespace)
        pd.testing.assert_frame_equal(frame, original)
        self.assertFalse(namespace["method2_mod_df"].isna().any().any())


if __name__ == "__main__":
    unittest.main()
