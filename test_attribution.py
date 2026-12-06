"""Unit tests for v2.30 attribution and risk-contribution helpers.

Helpers are loaded from streamlit_app.py by AST so the Streamlit UI is not run.
"""
from __future__ import annotations

import ast
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


APP_PATH = Path(__file__).resolve().parent / "streamlit_app.py"

HELPER_NAMES = {
    "portfolio_vol",
    "_normalized_vol_weights",
    "risk_contributions",
    "pnl_contributions",
    "build_attribution_table",
    "attribution_plain_caption",
}


def load_helpers():
    tree = ast.parse(APP_PATH.read_text(encoding="utf-8"))
    keep = []
    found = set()
    for node in tree.body:
        names = set()
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    names.add(target.id)
        elif isinstance(node, ast.FunctionDef):
            names.add(node.name)
        if names & HELPER_NAMES:
            keep.append(node)
            found |= names & HELPER_NAMES
    missing = HELPER_NAMES - found
    if missing:
        raise RuntimeError("Missing helpers in streamlit_app.py: {0}".format(sorted(missing)))
    mod = ast.Module(body=keep, type_ignores=[])
    ast.fix_missing_locations(mod)
    ns = {"np": np, "pd": pd}
    exec(compile(mod, str(APP_PATH), "exec"), ns)
    return ns


H = load_helpers()
portfolio_vol = H["portfolio_vol"]
risk_contributions = H["risk_contributions"]
pnl_contributions = H["pnl_contributions"]
build_attribution_table = H["build_attribution_table"]
attribution_plain_caption = H["attribution_plain_caption"]


def two_asset_cov():
    # Annualized cov: vols 20% and 30%, covariance 0.01
    return pd.DataFrame([[0.04, 0.01], [0.01, 0.09]], index=["A", "B"], columns=["A", "B"])


class PnlReconcileTests(unittest.TestCase):
    def test_unreal_rows_sum_to_book_total(self):
        pos = pd.DataFrame({
            "Ticker": ["AAPL", "MSFT", "JPM", "V", "KO", "BND"],
            "Unreal $": [100.0, -20.0, 50.0, 10.0, -5.0, 2.5],
            "Market value": [7000, 8000, 7000, 7000, 7000, 14000],
            "Paper %": [14.0, 16.0, 14.0, 14.0, 14.0, 28.0],
        })
        total = 137.5
        out = pnl_contributions(pos, total, include_cash=False)
        self.assertAlmostEqual(float(out["Unreal $"].sum()), total, places=10)
        shares = float(out["Unreal share %"].sum())
        self.assertAlmostEqual(shares, 100.0, places=8)

    def test_cash_is_zero_unreal_and_does_not_break_total(self):
        pos = pd.DataFrame({
            "Ticker": ["AAPL", "BND"],
            "Unreal $": [80.0, 20.0],
            "Market value": [8000, 2000],
            "Paper %": [80.0, 20.0],
        })
        out = pnl_contributions(pos, 100.0, include_cash=True)
        self.assertIn("Cash", set(out["Ticker"]))
        cash = out[out["Ticker"] == "Cash"].iloc[0]
        self.assertEqual(float(cash["Unreal $"]), 0.0)
        self.assertAlmostEqual(float(cash["Unreal share %"]), 0.0, places=10)
        self.assertAlmostEqual(float(out["Unreal $"].sum()), 100.0, places=10)

    def test_table_total_row_uses_official_unreal(self):
        pos = pd.DataFrame({
            "Ticker": ["AAPL", "BND"],
            "Unreal $": [80.0, 20.0],
            "Market value": [40000.0, 9953.0],
            "Paper %": [80.0, 19.906],
        })
        cov = two_asset_cov().rename(index={"A": "AAPL", "B": "BND"}, columns={"A": "AAPL", "B": "BND"})
        weights = {"AAPL": 0.6, "BND": 0.4}
        table, _ = build_attribution_table(
            pos, 100.0, 50000.0, weights, cov,
            show_cash=47.0, include_cash=True, threshold_pct=0.05,
        )
        total = table[table["Ticker"] == "Total"].iloc[0]
        body = table[table["Ticker"] != "Total"]
        self.assertAlmostEqual(float(total["Unreal $"]), 100.0, places=10)
        self.assertAlmostEqual(float(body["Unreal $"].sum()), 100.0, places=10)
        self.assertAlmostEqual(float(body[body["Ticker"] == "Cash"]["Unreal $"].iloc[0]), 0.0)


class RiskContributionTests(unittest.TestCase):
    def test_contributions_sum_to_portfolio_vol(self):
        cov = two_asset_cov()
        weights = {"A": 0.5, "B": 0.5}
        rc, sigma = risk_contributions(weights, cov)
        expected = portfolio_vol(weights, cov)
        self.assertTrue(np.isfinite(sigma))
        self.assertAlmostEqual(float(sigma), float(expected), places=12)
        self.assertAlmostEqual(float(rc.sum()), float(expected), places=10)
        # Analytic check
        w = np.array([0.5, 0.5])
        mat = cov.values
        sigma_p = float(np.sqrt(w @ mat @ w))
        contrib = w * (mat @ w) / sigma_p
        np.testing.assert_allclose(rc.values, contrib, atol=1e-12)
        self.assertAlmostEqual(float(rc["A"] + rc["B"]), sigma_p, places=12)

    def test_zero_variance_asset_contributes_zero(self):
        cov = pd.DataFrame([[0.04, 0.0], [0.0, 0.0]], index=["RISKY", "FLAT"], columns=["RISKY", "FLAT"])
        weights = {"RISKY": 0.5, "FLAT": 0.5}
        rc, sigma = risk_contributions(weights, cov)
        self.assertTrue(np.isfinite(sigma))
        self.assertAlmostEqual(float(rc["FLAT"]), 0.0, places=10)
        self.assertAlmostEqual(float(rc.sum()), float(sigma), places=10)
        self.assertAlmostEqual(float(rc["RISKY"]), float(sigma), places=10)

    def test_all_zero_variance_does_not_raise(self):
        cov = pd.DataFrame([[0.0, 0.0], [0.0, 0.0]], index=["A", "B"], columns=["A", "B"])
        weights = {"A": 0.6, "B": 0.4}
        rc, sigma = risk_contributions(weights, cov)
        self.assertEqual(float(sigma), 0.0)
        self.assertTrue(np.allclose(rc.values, 0.0, atol=1e-12))

    def test_cash_omitted_from_cov_is_zero_and_sum_still_matches(self):
        cov = two_asset_cov()
        weights = {"A": 0.5, "B": 0.5, "Cash": 0.0}
        rc, sigma = risk_contributions(weights, cov)
        self.assertNotIn("Cash", rc.index)
        self.assertAlmostEqual(float(rc.sum()), float(sigma), places=10)
        pos = pd.DataFrame({
            "Ticker": ["A", "B"],
            "Unreal $": [10.0, -4.0],
            "Market value": [25000.0, 24953.0],
            "Paper %": [50.0, 49.906],
        })
        table, table_vol = build_attribution_table(
            pos, 6.0, 50000.0, {"A": 0.5, "B": 0.5}, cov,
            show_cash=47.0, include_cash=True, threshold_pct=0.05,
        )
        body = table[table["Ticker"] != "Total"]
        cash = body[body["Ticker"] == "Cash"].iloc[0]
        self.assertAlmostEqual(float(cash["Unreal $"]), 0.0, places=10)
        self.assertAlmostEqual(float(cash["Risk contrib"]), 0.0, places=10)
        names = body[body["Ticker"] != "Cash"]
        self.assertAlmostEqual(float(names["Risk contrib"].sum()), float(table_vol), places=10)
        total = table[table["Ticker"] == "Total"].iloc[0]
        self.assertAlmostEqual(float(total["Risk contrib"]), float(portfolio_vol({"A": 0.5, "B": 0.5}, cov)), places=10)

    def test_renormalized_weights_match_portfolio_vol(self):
        # Weights that do not already sum to 1 must match portfolio_vol's rescale.
        cov = two_asset_cov()
        weights = {"A": 0.2, "B": 0.2}
        rc, sigma = risk_contributions(weights, cov)
        self.assertAlmostEqual(float(sigma), float(portfolio_vol(weights, cov)), places=12)
        self.assertAlmostEqual(float(rc.sum()), float(sigma), places=10)


class DriftAndCaptionTests(unittest.TestCase):
    def test_drift_matches_current_minus_target(self):
        pos = pd.DataFrame({
            "Ticker": ["AAPL", "BND"],
            "Unreal $": [10.0, 0.0],
            "Market value": [30500.0, 21000.0],
            "Paper %": [61.0, 42.0],
        })
        cov = two_asset_cov().rename(index={"A": "AAPL", "B": "BND"}, columns={"A": "AAPL", "B": "BND"})
        weights = {"AAPL": 0.55, "BND": 0.45}
        table, _ = build_attribution_table(
            pos, 10.0, 50000.0, weights, cov, include_cash=False, threshold_pct=0.05,
        )
        aapl = table[table["Ticker"] == "AAPL"].iloc[0]
        self.assertAlmostEqual(float(aapl["Target %"]), 55.0, places=8)
        self.assertAlmostEqual(float(aapl["Weight now %"]), 61.0, places=8)
        self.assertAlmostEqual(float(aapl["Drift pts"]), 6.0, places=8)
        self.assertEqual(aapl["Past threshold"], "Yes")  # 6 pts is past the 5% Hold line
        bnd = table[table["Ticker"] == "BND"].iloc[0]
        self.assertAlmostEqual(float(bnd["Drift pts"]), 42.0 - 45.0, places=8)
        self.assertEqual(bnd["Past threshold"], "No")

    def test_caption_is_dynamic_not_hardcoded(self):
        pos = pd.DataFrame({
            "Ticker": ["KO", "BND"],
            "Unreal $": [250.0, 10.0],
            "Market value": [20000.0, 30000.0],
            "Paper %": [40.0, 60.0],
        })
        cov = pd.DataFrame([[0.09, 0.005], [0.005, 0.0025]], index=["KO", "BND"], columns=["KO", "BND"])
        weights = {"KO": 0.4, "BND": 0.6}
        table, sigma = build_attribution_table(
            pos, 260.0, 50000.0, weights, cov, include_cash=False, threshold_pct=0.05,
        )
        cap = attribution_plain_caption(table, sigma, 0.15)
        self.assertIn("KO", cap)
        self.assertIn("BND", cap)
        self.assertIn("Informational only, not a recommendation", cap)
        # Should mention the computed figures, not a canned 15% BND sentence alone
        self.assertIn("largest Unreal", cap)


if __name__ == "__main__":
    unittest.main()
