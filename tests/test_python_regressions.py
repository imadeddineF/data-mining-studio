import unittest
from pathlib import Path

import numpy as np
from streamlit.testing.v1 import AppTest

from src.algorithms.linear_regression import ols_multiple


class PythonRegressionTests(unittest.TestCase):
    def test_switching_datasets_selects_new_features(self):
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        app = AppTest.from_file(str(app_path), default_timeout=30).run()

        for sample in ("Iris", "Wine"):
            app.selectbox(key="pre_sample").select(sample)
            app.button(key="pre_load_sample").click().run()

            self.assertFalse(app.exception)
            self.assertEqual(app.session_state.source_name, sample)
            target = app.selectbox(key="sup_target").value
            features = app.multiselect(key="sup_features").value
            self.assertEqual(features, list(app.session_state.df.drop(columns=target).columns))
            self.assertGreaterEqual([m.label for m in app.metric].count("Accuracy"), 4)

    def test_multiple_regression_with_different_feature_scales(self):
        x = np.arange(20.0)
        X = np.column_stack((x, 1e8 * (x % 3)))
        y = 2 + 3 * x + 1e-8 * X[:, 1]

        intercept, coefficients = ols_multiple(X, y)

        np.testing.assert_allclose(intercept + X @ coefficients, y, atol=1e-6, rtol=0)
