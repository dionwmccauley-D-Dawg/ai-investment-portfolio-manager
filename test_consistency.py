"""Unit tests for v2.35 consistency-check helpers.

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
    "pinned_cost_nav",
    "unreal_return_pct",
    "weights_including_cash_pct",
    "format_pin_snapshot",
    "pins_match",
    "consistency_row",
    "check_book_return_vs_unreal",
    "check_weights_sum",
    "check_pin",
    "check_tape_dates",
    "check_largest_drift",
    "largest_drift_from_table",
    "build_consistency_table",
    "CONSISTENCY_PASS",
    "CONSISTENCY_FLAG",
    "BOOK_RETURN_TOL_PTS",
    "WEIGHT_SUM_TOL_PTS",
    "total_return_pct",
    "book_value_series",
    "build_benchmark_frame",
    "first_index_on_or_after",
    "normalize_to_base",
    "blend_buy_and_hold",
    "benchmark_summary_table",
}


def load_helpers():
    tree = ast.parse(APP_PATH.read_text(encoding="utf-8"))
    keep, found = [], set()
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
    import plotly.graph_objects as go
    mod = ast.Module(body=keep, type_ignores=[])
    ast.fix_missing_locations(mod)
    ns = {"np": np, "pd": pd, "go": go}
    exec(compile(mod, str(APP_PATH), "exec"), ns)
    return ns


H = load_helpers()
pinned_cost_nav = H["pinned_cost_nav"]
unreal_return_pct = H["unreal_return_pct"]
weights_including_cash_pct = H["weights_including_cash_pct"]
format_pin_snapshot = H["format_pin_snapshot"]
pins_match = H["pins_match"]
check_book_return_vs_unreal = H["check_book_return_vs_unreal"]
check_weights_sum = H["check_weights_sum"]
check_pin = H["check_pin"]
check_tape_dates = H["check_tape_dates"]
check_largest_drift = H["check_largest_drift"]
largest_drift_from_table = H["largest_drift_from_table"]
build_consistency_table = H["build_consistency_table"]
total_return_pct = H["total_return_pct"]
build_benchmark_frame = H["build_benchmark_frame"]
PASS = H["CONSISTENCY_PASS"]
FLAG = H["CONSISTENCY_FLAG"]

LOTS = {"AAPL": 21, "MSFT": 15, "JPM": 21, "V": 20, "KO": 83, "BND": 194}
COST = {"AAPL": 337.02, "MSFT": 500.59, "JPM": 337.53, "V": 361.52, "KO": 88.09, "BND": 70.81}
CASH = 47.0
ASOF = "2026-09-23"
TICKERS = ("AAPL", "MSFT", "JPM", "V", "KO", "BND")
BASIS = sum(COST[t] * LOTS[t] for t in LOTS) + CASH


def days(n, start="2026-09-21"):
    return pd.bdate_range(start, periods=n)


def tape(n=8, start="2026-09-21"):
    idx = days(n, start)
    df = pd.DataFrame({t: [p * (1 + 0.01 * i) for i in range(n)] for t, p in COST.items()}, index=idx)
    return df


class BookReturnCheckTests(unittest.TestCase):
    def test_identity_book_return_equals_unreal_over_cost(self):
        px = tape(8)
        spy = pd.Series(np.linspace(600, 630, 8), index=px.index)
        frame, msg = build_benchmark_frame(px, spy, px["BND"], LOTS, CASH, ASOF, cost=COST)
        self.assertIsNotNone(frame, msg)
        end = sum(float(px.loc[frame.index[-1], t]) * LOTS[t] for t in LOTS) + CASH
        unreal = end - BASIS
        expected = unreal / BASIS * 100.0
        observed = total_return_pct(frame["Pinned book"])
        self.assertAlmostEqual(observed, expected, places=10)
        self.assertAlmostEqual(unreal_return_pct(unreal, BASIS), expected, places=10)
        row = check_book_return_vs_unreal(observed, unreal, BASIS)
        self.assertEqual(row["Status"], PASS)

    def test_passes_at_tolerance_edge_and_flags_just_over(self):
        expected = unreal_return_pct(1055.41, 50000.41)
        row = check_book_return_vs_unreal(expected + 0.01, 1055.41, 50000.41, tol_pts=0.01)
        self.assertEqual(row["Status"], PASS)
        row = check_book_return_vs_unreal(expected + 0.0100001, 1055.41, 50000.41, tol_pts=0.01)
        self.assertEqual(row["Status"], FLAG)
        row = check_book_return_vs_unreal(expected - 0.01, 1055.41, 50000.41, tol_pts=0.01)
        self.assertEqual(row["Status"], PASS)
        row = check_book_return_vs_unreal(expected - 0.02, 1055.41, 50000.41, tol_pts=0.01)
        self.assertEqual(row["Status"], FLAG)

    def test_missing_values_flag(self):
        self.assertEqual(check_book_return_vs_unreal(None, 1055.0, 50000.41)["Status"], FLAG)
        self.assertEqual(check_book_return_vs_unreal(2.11, None, 50000.41)["Status"], FLAG)
        self.assertEqual(check_book_return_vs_unreal(2.11, 1055.0, 0.0)["Status"], FLAG)


class WeightCheckTests(unittest.TestCase):
    def test_holdings_plus_cash_sum_to_100(self):
        pos = pd.DataFrame({
            "Ticker": ["AAPL", "MSFT", "JPM", "V", "KO", "BND"],
            "Paper %": [14.2, 13.2, 13.1, 16.9, 15.6, 26.9],
        })
        # 99.9 + 0.1 cash = 100.0
        nav = 51055.0
        cash = nav * 0.1 / 100.0
        s = weights_including_cash_pct(pos, cash, nav)
        self.assertAlmostEqual(s, 100.0, places=8)
        self.assertEqual(check_weights_sum(s)["Status"], PASS)

    def test_tolerance_edges(self):
        self.assertEqual(check_weights_sum(100.1, tol_pts=0.1)["Status"], PASS)
        self.assertEqual(check_weights_sum(99.9, tol_pts=0.1)["Status"], PASS)
        self.assertEqual(check_weights_sum(100.11, tol_pts=0.1)["Status"], FLAG)
        self.assertEqual(check_weights_sum(99.89, tol_pts=0.1)["Status"], FLAG)

    def test_missing_nav_flags(self):
        self.assertTrue(np.isnan(weights_including_cash_pct(pd.DataFrame(), 47.0, 0.0)))
        self.assertEqual(check_weights_sum(np.nan)["Status"], FLAG)


class PinCheckTests(unittest.TestCase):
    def test_canonical_pin_passes(self):
        row = check_pin(LOTS, COST, CASH, ASOF, LOTS, COST, CASH, ASOF, tickers=TICKERS)
        self.assertEqual(row["Status"], PASS)
        self.assertIn("AAPL 21 @ 337.02", row["Expected"])
        self.assertIn("BND 194 @ 70.81", row["Expected"])
        self.assertIn("cash $47", row["Expected"])
        self.assertIn("as-of 2026-09-23", row["Expected"])
        self.assertEqual(row["Expected"], row["Observed"])
        self.assertTrue(pins_match(LOTS, COST, CASH, ASOF, LOTS, COST, CASH, ASOF))

    def test_lot_change_flags(self):
        bad = dict(LOTS); bad["AAPL"] = 22
        self.assertEqual(check_pin(bad, COST, CASH, ASOF, LOTS, COST, CASH, ASOF)["Status"], FLAG)

    def test_cost_change_flags(self):
        bad = dict(COST); bad["MSFT"] = 501.00
        self.assertEqual(check_pin(LOTS, bad, CASH, ASOF, LOTS, COST, CASH, ASOF)["Status"], FLAG)

    def test_cash_or_asof_change_flags(self):
        self.assertEqual(check_pin(LOTS, COST, 0.0, ASOF, LOTS, COST, CASH, ASOF)["Status"], FLAG)
        self.assertEqual(check_pin(LOTS, COST, CASH, "2026-09-24", LOTS, COST, CASH, ASOF)["Status"], FLAG)

    def test_cost_within_half_cent_passes(self):
        almost = dict(COST); almost["KO"] = 88.094
        self.assertTrue(pins_match(LOTS, almost, CASH, ASOF, LOTS, COST, CASH, ASOF, cost_tol=0.005))


class TapeDateCheckTests(unittest.TestCase):
    def test_all_agree_passes(self):
        dates = {
            "Decision / Hold": "2026-12-04",
            "Attribution": "2026-12-04",
            "Drift gauge": "2026-12-04",
            "Benchmark": "2026-12-04",
            "Weekly report": "2026-12-04",
        }
        row = check_tape_dates(dates)
        self.assertEqual(row["Status"], PASS)
        self.assertEqual(row["Expected"], "2026-12-04")

    def test_mismatch_flags(self):
        dates = {
            "Decision / Hold": "2026-12-04",
            "Attribution": "2026-12-04",
            "Drift gauge": "2026-12-04",
            "Benchmark": "2026-12-07",
            "Weekly report": "2026-12-04",
        }
        self.assertEqual(check_tape_dates(dates)["Status"], FLAG)

    def test_missing_panel_flags(self):
        dates = {
            "Decision / Hold": "2026-12-04",
            "Attribution": "2026-12-04",
            "Drift gauge": "2026-12-04",
            "Benchmark": None,
            "Weekly report": "2026-12-04",
        }
        self.assertEqual(check_tape_dates(dates)["Status"], FLAG)


class LargestDriftCheckTests(unittest.TestCase):
    def test_pass_with_one_decimal_rounding(self):
        row = check_largest_drift("V", 2.382306, "V", 2.4)
        self.assertEqual(row["Status"], PASS)
        df = pd.DataFrame({
            "Ticker": ["AAPL", "V", "BND"],
            "Drift pts": [-0.27, 2.38, -0.56],
        })
        t, p = largest_drift_from_table(df)
        self.assertEqual(t, "V")
        self.assertAlmostEqual(p, 2.38, places=6)
        self.assertEqual(check_largest_drift(t, p, "V", 2.4)["Status"], PASS)

    def test_ticker_or_pts_mismatch_flags(self):
        self.assertEqual(check_largest_drift("KO", 1.06, "V", 2.4)["Status"], FLAG)
        self.assertEqual(check_largest_drift("V", 1.0, "V", 2.4)["Status"], FLAG)
        self.assertEqual(check_largest_drift(None, None, "V", 2.4)["Status"], FLAG)


class TableAndGuardrailTests(unittest.TestCase):
    def test_table_preserves_status(self):
        rows = [
            check_weights_sum(100.0),
            check_weights_sum(90.0),
        ]
        out = build_consistency_table(rows)
        self.assertEqual(list(out["Status"]), [PASS, FLAG])
        self.assertTrue(build_consistency_table([]).empty)

    def test_helpers_stay_display_only(self):
        src = APP_PATH.read_text(encoding="utf-8")
        tree = ast.parse(src)
        names = {
            "unreal_return_pct", "weights_including_cash_pct", "pins_match",
            "check_book_return_vs_unreal", "check_weights_sum", "check_pin",
            "check_tape_dates", "check_largest_drift", "build_consistency_table",
            "largest_drift_from_table", "format_pin_snapshot",
        }
        bad = ("record_paper_decision", "paper_ledger", "save_paper_state", "session_state")
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in names:
                text = ast.get_source_segment(src, node)
                for word in bad:
                    self.assertNotIn(word, text, "{0} references {1}".format(node.name, word))

    def test_schema_caption_and_panel(self):
        src = APP_PATH.read_text(encoding="utf-8")
        self.assertIn('"version": 6', src)
        self.assertIn('st.caption("v2.35 • consistency checks • simulation only")', src)
        self.assertIn("Consistency checks — display only", src)
        self.assertIn("Book from pinned cost", src)
        self.assertIn("Self-checks of the app's own numbers", src)
        self.assertIn("Not financial advice", src)
        self.assertIn('PINNED_SEED_LOTS = {"AAPL": 21, "MSFT": 15, "JPM": 21, "V": 20, "KO": 83, "BND": 194}', src)
        self.assertIn("nothing was changed", src)


if __name__ == "__main__":
    unittest.main()
