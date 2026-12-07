"""Unit tests for v2.34 book vs benchmark helpers.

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
    "first_index_on_or_after",
    "normalize_to_base",
    "pinned_cost_nav",
    "book_value_series",
    "blend_buy_and_hold",
    "total_return_pct",
    "max_drawdown_pct",
    "annualized_vol_pct",
    "build_benchmark_frame",
    "benchmark_summary_table",
    "build_benchmark_figure",
}


def load_helpers():
    import plotly.graph_objects as go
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
    mod = ast.Module(body=keep, type_ignores=[])
    ast.fix_missing_locations(mod)
    ns = {"np": np, "pd": pd, "go": go}
    exec(compile(mod, str(APP_PATH), "exec"), ns)
    return ns


H = load_helpers()
first_index_on_or_after = H["first_index_on_or_after"]
normalize_to_base = H["normalize_to_base"]
book_value_series = H["book_value_series"]
pinned_cost_nav = H["pinned_cost_nav"]
blend_buy_and_hold = H["blend_buy_and_hold"]
total_return_pct = H["total_return_pct"]
max_drawdown_pct = H["max_drawdown_pct"]
annualized_vol_pct = H["annualized_vol_pct"]
build_benchmark_frame = H["build_benchmark_frame"]
benchmark_summary_table = H["benchmark_summary_table"]
build_benchmark_figure = H["build_benchmark_figure"]

LOTS = {"AAPL": 21, "MSFT": 15, "JPM": 21, "V": 20, "KO": 83, "BND": 194}
COST = {"AAPL": 337.02, "MSFT": 500.59, "JPM": 337.53, "V": 361.52, "KO": 88.09, "BND": 70.81}
CASH = 47.0
BASIS = sum(COST[t] * LOTS[t] for t in LOTS) + CASH  # 50000.41


def days(n, start="2026-09-21"):
    return pd.bdate_range(start, periods=n)


def tape(n=8, start="2026-09-21"):
    idx = days(n, start)
    base = {"AAPL": 337.02, "MSFT": 500.59, "JPM": 337.53, "V": 361.52, "KO": 88.09, "BND": 70.81}
    df = pd.DataFrame({t: [p * (1 + 0.01 * i) for i in range(n)] for t, p in base.items()}, index=idx)
    return df


class NormalizeTests(unittest.TestCase):
    def test_starts_at_50k_and_keeps_returns(self):
        s = pd.Series([200.0, 210.0, 190.0], index=days(3))
        out = normalize_to_base(s, 50000.0)
        self.assertAlmostEqual(float(out.iloc[0]), 50000.0, places=8)
        self.assertAlmostEqual(float(out.iloc[1]), 52500.0, places=8)
        self.assertAlmostEqual(float(out.iloc[2]), 47500.0, places=8)

    def test_bad_input(self):
        self.assertIsNone(normalize_to_base(None))
        self.assertIsNone(normalize_to_base(pd.Series([0.0, 1.0])))
        self.assertIsNone(normalize_to_base(pd.Series([], dtype=float)))


class ReturnDrawdownVolTests(unittest.TestCase):
    def test_total_return(self):
        self.assertAlmostEqual(total_return_pct(pd.Series([50000.0, 51055.0])), 2.11, places=8)
        self.assertAlmostEqual(total_return_pct(pd.Series([100.0, 80.0])), -20.0, places=8)
        self.assertTrue(np.isnan(total_return_pct(pd.Series([100.0]))))

    def test_max_drawdown_known_series(self):
        # peak 120 -> trough 90 is -25%; later peak 130 -> 117 is only -10%
        s = pd.Series([100.0, 120.0, 90.0, 130.0, 117.0])
        self.assertAlmostEqual(max_drawdown_pct(s), -25.0, places=8)

    def test_max_drawdown_monotonic_up_is_zero(self):
        self.assertAlmostEqual(max_drawdown_pct(pd.Series([1.0, 2.0, 3.0])), 0.0, places=12)

    def test_annualized_vol_matches_manual(self):
        s = pd.Series([100.0, 101.0, 99.0, 102.0, 100.5])
        r = s.pct_change().dropna()
        expected = float(r.std(ddof=1)) * np.sqrt(252) * 100.0
        self.assertAlmostEqual(annualized_vol_pct(s), expected, places=10)

    def test_constant_series_has_zero_vol_and_short_is_nan(self):
        self.assertAlmostEqual(annualized_vol_pct(pd.Series([5.0, 5.0, 5.0, 5.0])), 0.0, places=12)
        self.assertTrue(np.isnan(annualized_vol_pct(pd.Series([1.0, 2.0]))))


class BookAndMixTests(unittest.TestCase):
    def test_pinned_cost_nav_is_50000_41(self):
        self.assertAlmostEqual(pinned_cost_nav(LOTS, CASH, COST), 50000.41, places=2)
        self.assertAlmostEqual(pinned_cost_nav(LOTS, CASH, COST), BASIS, places=10)
        self.assertIsNone(pinned_cost_nav(LOTS, CASH, {k: COST[k] for k in COST if k != "KO"}))

    def test_book_equals_lots_times_price_plus_cash(self):
        px = tape(3)
        val = book_value_series(px, LOTS, 47.0)
        row = px.iloc[1]
        expected = sum(row[t] * LOTS[t] for t in LOTS) + 47.0
        self.assertAlmostEqual(float(val.iloc[1]), expected, places=8)

    def test_day0_uses_pinned_cost_not_that_days_close(self):
        px = tape(6, "2026-09-21")
        val = book_value_series(px, LOTS, CASH, cost=COST, start_day="2026-09-23")
        pos = first_index_on_or_after(px.index, "2026-09-23")
        self.assertEqual(pd.Timestamp(val.index[pos]), pd.Timestamp("2026-09-23"))
        self.assertAlmostEqual(float(val.iloc[pos]), BASIS, places=8)
        close_nav = sum(float(px.iloc[pos][t]) * LOTS[t] for t in LOTS) + CASH
        self.assertNotAlmostEqual(close_nav, BASIS, places=2)
        nxt = pos + 1
        mark = sum(float(px.iloc[nxt][t]) * LOTS[t] for t in LOTS) + CASH
        self.assertAlmostEqual(float(val.iloc[nxt]), mark, places=8)

    def test_book_missing_name_returns_none(self):
        px = tape(3).drop(columns=["KO"])
        self.assertIsNone(book_value_series(px, LOTS, 47.0))

    def test_sixty_forty_is_buy_and_hold_no_rebalance(self):
        idx = days(3)
        spy = pd.Series([100.0, 110.0, 121.0], index=idx)
        bnd = pd.Series([50.0, 50.0, 50.0], index=idx)
        mix = blend_buy_and_hold(spy, bnd, 0.6, 50000.0)
        self.assertAlmostEqual(float(mix.iloc[0]), 50000.0, places=8)
        # 30,000 in SPY grows 21%; 20,000 in BND is flat; no rebalancing back to 60/40
        self.assertAlmostEqual(float(mix.iloc[2]), 30000.0 * 1.21 + 20000.0, places=8)
        spy_weight_end = 30000.0 * 1.21 / float(mix.iloc[2])
        self.assertGreater(spy_weight_end, 0.6)

    def test_sixty_forty_missing_leg(self):
        self.assertIsNone(blend_buy_and_hold(None, pd.Series([1.0, 2.0])))


class StartDateTests(unittest.TestCase):
    def test_exact_date(self):
        idx = pd.to_datetime(["2026-09-22", "2026-09-23", "2026-09-24"])
        self.assertEqual(first_index_on_or_after(idx, "2026-09-23"), 1)

    def test_weekend_rolls_to_monday(self):
        idx = pd.to_datetime(["2026-09-24", "2026-09-25", "2026-09-28", "2026-09-29"])
        self.assertEqual(first_index_on_or_after(idx, "2026-09-26"), 2)  # Saturday -> Monday

    def test_holiday_rolls_forward(self):
        idx = pd.to_datetime(["2026-11-25", "2026-11-27", "2026-11-30"])
        self.assertEqual(first_index_on_or_after(idx, "2026-11-26"), 1)  # Thanksgiving

    def test_after_all_data_is_none(self):
        idx = pd.to_datetime(["2026-09-22", "2026-09-23"])
        self.assertIsNone(first_index_on_or_after(idx, "2026-10-01"))

    def test_frame_starts_on_or_after_weekend_lock(self):
        px = tape(8, "2026-09-21")
        spy = pd.Series(np.linspace(600, 620, 8), index=px.index)
        frame, msg = build_benchmark_frame(px, spy, px["BND"], LOTS, 47.0, "2026-09-26", cost=COST)  # Saturday
        self.assertIsNotNone(frame, msg)
        self.assertEqual(frame.index[0], pd.Timestamp("2026-09-28"))


class FrameAndGracefulTests(unittest.TestCase):
    def _frame(self):
        px = tape(8, "2026-09-21")
        spy = pd.Series(np.linspace(600, 630, 8), index=px.index)
        frame, msg = build_benchmark_frame(px, spy, px["BND"], LOTS, 47.0, "2026-09-23", cost=COST)
        self.assertIsNotNone(frame, msg)
        return px, spy, frame

    def test_book_starts_at_pinned_cost_benchmarks_at_50k(self):
        _, _, frame = self._frame()
        self.assertEqual(frame.index[0], pd.Timestamp("2026-09-23"))
        self.assertAlmostEqual(float(frame["Pinned book"].iloc[0]), BASIS, places=6)
        self.assertAlmostEqual(float(frame["SPY buy-and-hold"].iloc[0]), 50000.0, places=6)
        self.assertAlmostEqual(float(frame["60/40 SPY/BND"].iloc[0]), 50000.0, places=6)

    def test_book_end_return_equals_unreal_over_cost_basis(self):
        px, _, frame = self._frame()
        end = sum(float(px.loc[frame.index[-1], t]) * LOTS[t] for t in LOTS) + CASH
        unreal = end - BASIS
        expected = unreal / BASIS * 100.0
        self.assertAlmostEqual(float(frame["Pinned book"].iloc[0]), BASIS, places=8)
        self.assertAlmostEqual(float(frame["Pinned book"].iloc[-1]), end, places=8)
        self.assertAlmostEqual(total_return_pct(frame["Pinned book"]), expected, places=8)

    def test_missing_spy_is_graceful(self):
        px = tape(8)
        for bad in (None, pd.Series([], dtype=float)):
            frame, msg = build_benchmark_frame(px, bad, px["BND"], LOTS, 47.0, "2026-09-23", cost=COST)
            self.assertIsNone(frame)
            self.assertIn("SPY", msg)

    def test_missing_cost_is_graceful(self):
        px = tape(8)
        spy = pd.Series(np.linspace(600, 630, 8), index=px.index)
        frame, msg = build_benchmark_frame(px, spy, px["BND"], LOTS, 47.0, "2026-09-23")
        self.assertIsNone(frame)
        self.assertIn("cost", msg.lower())

    def test_missing_pinned_name_and_no_overlap_are_graceful(self):
        px = tape(8)
        spy = pd.Series(np.linspace(600, 630, 8), index=px.index)
        frame, msg = build_benchmark_frame(px.drop(columns=["V"]), spy, px["BND"], LOTS, 47.0, "2026-09-23", cost=COST)
        self.assertIsNone(frame)
        self.assertTrue(msg)
        late = pd.Series([600.0, 601.0], index=pd.to_datetime(["2027-01-04", "2027-01-05"]))
        frame, msg = build_benchmark_frame(px, late, px["BND"], LOTS, 47.0, "2026-09-23", cost=COST)
        self.assertIsNone(frame)
        self.assertTrue(msg)

    def test_summary_table_rows_and_gaps(self):
        _, _, frame = self._frame()
        tbl = benchmark_summary_table(frame)
        self.assertEqual(list(tbl["Series"]), ["Pinned book", "SPY buy-and-hold", "60/40 SPY/BND"])
        by = tbl.set_index("Series")
        self.assertAlmostEqual(float(by.loc["Pinned book", "Gap vs book (pts)"]), 0.0, places=12)
        book_ret = float(by.loc["Pinned book", "Total return %"])
        for s in ("SPY buy-and-hold", "60/40 SPY/BND"):
            self.assertAlmostEqual(
                float(by.loc[s, "Gap vs book (pts)"]), float(by.loc[s, "Total return %"]) - book_ret, places=10
            )
        self.assertTrue((tbl["Tape end date"] == "2026-09-30").all())
        self.assertAlmostEqual(float(by.loc["Pinned book", "End value"]), float(frame["Pinned book"].iloc[-1]), places=8)

    def test_figure_has_three_lines_and_empty_is_none(self):
        _, _, frame = self._frame()
        fig = build_benchmark_figure(frame)
        self.assertEqual(len(fig.data), 3)
        self.assertIsNone(build_benchmark_figure(None))
        self.assertTrue(benchmark_summary_table(None).empty)


class GuardrailTests(unittest.TestCase):
    def test_helpers_stay_display_only(self):
        src = APP_PATH.read_text(encoding="utf-8")
        tree = ast.parse(src)
        bad = ("record_paper_decision", "paper_ledger", "save_paper_state", "session_state", "threshold")
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in HELPER_NAMES:
                text = ast.get_source_segment(src, node)
                for word in bad:
                    self.assertNotIn(word, text, "{0} references {1}".format(node.name, word))

    def test_schema_caption_and_panel(self):
        src = APP_PATH.read_text(encoding="utf-8")
        self.assertIn('"version": 6', src)
        self.assertRegex(src, r'st\.caption\("v2\.\d+ • .+ • simulation only"\)')
        self.assertIn("Book from pinned cost", src)
        self.assertIn("Book vs benchmark — display only", src)
        self.assertIn("buy-and-hold, no rebalancing", src)
        self.assertIn("Not financial advice", src)
        self.assertIn('PINNED_SEED_LOTS = {"AAPL": 21, "MSFT": 15, "JPM": 21, "V": 20, "KO": 83, "BND": 194}', src)


if __name__ == "__main__":
    unittest.main()
