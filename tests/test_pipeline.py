"""Unit and smoke tests for Stock Market Price Prediction pipeline and dashboard."""

from __future__ import annotations

import os
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.pipeline import (
    FEATURES,
    compute_conformal_bands,
    compute_regression_metrics,
    confidence_directional_accuracy,
    directional_accuracy_vs_prev,
    engineer_features_pure,
    run_strategy_backtest,
    run_walk_forward_backtest,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"


class TestStockPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.train_raw = pd.read_excel(DATA_DIR / "Trainset.xlsx")
        self.test_raw = pd.read_excel(DATA_DIR / "Testset.xlsx")

    def test_engineer_features_stationary_and_no_nans(self) -> None:
        tr, te, dropped, chron_warn = engineer_features_pure(self.train_raw, self.test_raw)
        self.assertGreater(dropped, 0)
        self.assertIsNone(chron_warn)
        self.assertFalse(tr[FEATURES].isna().any().any())
        self.assertFalse(te[FEATURES].isna().any().any())
        self.assertEqual(len(te), len(self.test_raw))

    def test_directional_accuracy_and_high_conf(self) -> None:
        prev = np.array([100.0, 100.0, 100.0, 100.0])
        real = np.array([102.0, 99.0, 103.0, 98.0])
        pred = np.array([101.0, 100.5, 104.0, 97.0])
        # Matches on indices 0, 2, 3 -> 75%
        self.assertAlmostEqual(directional_accuracy_vs_prev(real, pred, prev), 75.0)
        da_hi, n_hi = confidence_directional_accuracy(real, pred, prev, top_quantile=0.50)
        self.assertGreaterEqual(n_hi, 1)
        self.assertGreaterEqual(da_hi, 0.0)
        m = compute_regression_metrics(real, pred, prev)
        self.assertIn("Price_Acc", m)
        self.assertIn("DA_HighConf", m)

    def test_conformal_bands_ordering(self) -> None:
        rng = np.random.default_rng(42)
        prev_val = np.full(60, 100.0)
        vol_val = np.full(60, 0.015)
        val_pred = prev_val * (1.0 + rng.normal(0, 0.005, 60))
        val_real = prev_val * (1.0 + rng.normal(0, 0.015, 60))

        prev_te = np.full(30, 110.0)
        vol_te = np.full(30, 0.02)
        te_pred = prev_te.copy()
        band = compute_conformal_bands(
            val_real, val_pred, prev_val, vol_val, te_pred, prev_te, vol_te, alpha=0.05
        )
        self.assertTrue(np.all(band["lower"] <= te_pred))
        self.assertTrue(np.all(te_pred <= band["upper"]))
        self.assertGreater(band["avg_width"], 0.0)

    def test_walk_forward_and_strategy_backtest(self) -> None:
        wf = run_walk_forward_backtest(self.train_raw, self.test_raw, n_splits=5)
        self.assertGreater(wf["r2"], 0.95)
        self.assertGreater(wf["price_acc"], 95.0)

        prev = np.concatenate([[self.train_raw["Close"].values[-1]], self.test_raw["Close"].values[:-1]])
        real = self.test_raw["Close"].values
        df_s, curves = run_strategy_backtest(real, prev, {"Mock": prev * 1.002}, cost_bps=5.0)
        self.assertIn("Buy & Hold", curves)
        self.assertIn("Mock", curves)
        self.assertEqual(len(df_s), 2)

    def test_streamlit_app_smoke(self) -> None:
        from streamlit.testing.v1 import AppTest

        prev_cwd = os.getcwd()
        try:
            os.chdir(ROOT_DIR)
            at = AppTest.from_file(ROOT_DIR / "app.py", default_timeout=60)
            at.run()
            self.assertEqual(len(at.exception), 0)
            self.assertGreaterEqual(len(at.tabs), 5)
        finally:
            os.chdir(prev_cwd)


if __name__ == "__main__":
    unittest.main()
