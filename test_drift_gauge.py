"""Unit tests for v2.33 drift-to-threshold gauge helpers.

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
    "threshold_points",
    "drift_room_pts",
    "price_move_to_weight_line",
    "price_move_to_drift_threshold",
    "price_move_toward_drift_line",
    "build_drift_gauge_table",
    "build_drift_gauge_figure",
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
    # build_drift_gauge_figure needs plotly; import it into the namespace.
    import plotly.graph_objects as go
    mod = ast.Module(body=keep, type_ignores=[])
    ast.fix_missing_locations(mod)
    ns = {"np": np, "pd": pd, "go": go}
    exec(compile(mod, str(APP_PATH), "exec"), ns)
    return ns


H = load_helpers()
threshold_points = H["threshold_points"]
drift_room_pts = H["drift_room_pts"]
price_move_to_weight_line = H["price_move_to_weight_line"]
price_move_to_drift_threshold = H["price_move_to_drift_threshold"]
price_move_toward_drift_line = H["price_move_toward_drift_line"]
build_drift_gauge_table = H["build_drift_gauge_table"]
build_drift_gauge_figure = H["build_drift_gauge_figure"]


def plug_weight(h, T, x):
    return (h * (1.0 + x)) / (T + h * x)


class RoomMathTests(unittest.TestCase):
    def test_room_is_threshold_minus_abs_drift(self):
        self.assertAlmostEqual(drift_room_pts(2.4, 0.05), 2.6, places=10)
        self.assertAlmostEqual(drift_room_pts(-1.5, 0.05), 3.5, places=10)
        self.assertAlmostEqual(drift_room_pts(0.0, 0.05), 5.0, places=10)

    def test_room_uses_threshold_setting_not_a_hardcoded_five(self):
        self.assertAlmostEqual(drift_room_pts(1.0, 0.03), 2.0, places=10)
        self.assertAlmostEqual(threshold_points(0.03), 3.0, places=10)
        self.assertAlmostEqual(threshold_points(0.05), 5.0, places=10)

    def test_past_threshold_room_is_negative(self):
        self.assertAlmostEqual(drift_room_pts(6.0, 0.05), -1.0, places=10)
        self.assertAlmostEqual(drift_room_pts(-7.0, 0.05), -2.0, places=10)

    def test_default_threshold_when_unset(self):
        self.assertAlmostEqual(threshold_points(None), 5.0, places=10)
        self.assertAlmostEqual(threshold_points(np.nan), 5.0, places=10)
        self.assertAlmostEqual(drift_room_pts(2.0, None), 3.0, places=10)

    def test_nan_drift(self):
        self.assertTrue(np.isnan(drift_room_pts(np.nan, 0.05)))
        self.assertTrue(np.isnan(drift_room_pts(None, 0.05)))


class PriceMovePlugBackTests(unittest.TestCase):
    def _check(self, h, T, w_star, thresh, side):
        x = price_move_to_drift_threshold(h, T, w_star, thresh, side)
        self.assertIsNotNone(x)
        w_new = plug_weight(h, T, x)
        self.assertAlmostEqual(w_new - w_star, side * thresh, places=10)
        return x

    def test_positive_drift_hits_upper_line(self):
        # Current weight 22.4%, target 20%, heading toward +5 pts (25%).
        h, T, w_star, thresh = 11424.0, 51000.0, 0.20, 0.05
        x = self._check(h, T, w_star, thresh, 1.0)
        self.assertGreater(x, 0.0)
        heading = price_move_toward_drift_line(h, T, w_star, thresh, 2.4)
        self.assertAlmostEqual(heading, x, places=12)

    def test_negative_drift_hits_lower_line(self):
        # Current weight 16%, target 20%, heading toward -5 pts (15%).
        h, T, w_star, thresh = 8000.0, 50000.0, 0.20, 0.05
        x = self._check(h, T, w_star, thresh, -1.0)
        self.assertLess(x, 0.0)
        heading = price_move_toward_drift_line(h, T, w_star, thresh, -4.0)
        self.assertAlmostEqual(heading, x, places=12)
        self.assertAlmostEqual(x, (0.15 * T - h) / (h * (1.0 - 0.15)), places=12)

    def test_both_sides_on_the_same_book(self):
        h, T, w_star, thresh = 10000.0, 50000.0, 0.18, 0.05
        up = self._check(h, T, w_star, thresh, 1.0)
        down = self._check(h, T, w_star, thresh, -1.0)
        self.assertGreater(up, 0.0)
        self.assertLess(down, 0.0)

    def test_custom_threshold_plug_back(self):
        h, T, w_star, thresh = 9000.0, 50000.0, 0.20, 0.03
        self._check(h, T, w_star, thresh, 1.0)
        self._check(h, T, w_star, thresh, -1.0)


class UnreachableAndEdgeTests(unittest.TestCase):
    def test_zero_holding_is_unreachable(self):
        self.assertIsNone(price_move_to_weight_line(0.0, 50000.0, 0.25))
        self.assertIsNone(price_move_to_drift_threshold(0.0, 50000.0, 0.20, 0.05, 1.0))
        self.assertIsNone(price_move_toward_drift_line(0.0, 50000.0, 0.20, 0.05, -20.0))

    def test_upper_line_at_or_above_100_percent_unreachable(self):
        # w* + threshold >= 1
        self.assertIsNone(price_move_to_drift_threshold(40000.0, 50000.0, 0.98, 0.05, 1.0))
        self.assertIsNone(price_move_to_weight_line(40000.0, 50000.0, 1.0))
        self.assertIsNone(price_move_to_weight_line(40000.0, 50000.0, 1.03))

    def test_sole_holding_cannot_shrink_its_weight(self):
        # h == T: weight stays 1 for any x > -1, so a 95% line is unreachable.
        self.assertIsNone(price_move_to_weight_line(10000.0, 10000.0, 0.95))
        self.assertIsNone(price_move_to_drift_threshold(10000.0, 10000.0, 1.0, 0.05, -1.0))

    def test_non_finite_and_empty_book(self):
        self.assertIsNone(price_move_to_weight_line(1000.0, 0.0, 0.25))
        self.assertIsNone(price_move_to_weight_line(np.nan, 50000.0, 0.25))
        self.assertIsNone(price_move_to_weight_line(1000.0, 50000.0, np.nan))
        self.assertIsNone(price_move_to_weight_line(-100.0, 50000.0, 0.25))
        self.assertIsNone(price_move_toward_drift_line(1000.0, 50000.0, 0.20, 0.05, np.nan))


class GaugeTableTests(unittest.TestCase):
    def _book(self, extra=None):
        rows = [
            {"Ticker": "AAPL", "Market value": 7000.0, "Paper %": 14.0},
            {"Ticker": "MSFT", "Market value": 8000.0, "Paper %": 16.0},
            {"Ticker": "JPM", "Market value": 7000.0, "Paper %": 14.0},
            {"Ticker": "V", "Market value": 11200.0, "Paper %": 22.4},
            {"Ticker": "KO", "Market value": 7000.0, "Paper %": 14.0},
            {"Ticker": "BND", "Market value": 9753.0, "Paper %": 19.506},
        ]
        if extra:
            rows.extend(extra)
        pos = pd.DataFrame(rows)
        # NAV 50,000 so Paper % is market value / 50000 * 100, except BND leftover + cash.
        nav = 50000.0
        weights = {
            "AAPL": 0.15, "MSFT": 0.16, "JPM": 0.15,
            "V": 0.20, "KO": 0.14, "BND": 0.20,
        }
        return pos, nav, weights

    def test_drift_matches_weight_minus_target(self):
        pos, nav, weights = self._book()
        out = build_drift_gauge_table(pos, nav, weights, threshold_pct=0.05)
        by = out.set_index("Ticker")
        self.assertAlmostEqual(float(by.loc["V", "Drift pts"]), 2.4, places=8)
        self.assertAlmostEqual(float(by.loc["AAPL", "Drift pts"]), -1.0, places=8)
        self.assertAlmostEqual(float(by.loc["KO", "Drift pts"]), 0.0, places=8)
        self.assertAlmostEqual(float(by.loc["MSFT", "Drift pts"]), 0.0, places=8)

    def test_sorted_by_room_smallest_first(self):
        pos, nav, weights = self._book()
        out = build_drift_gauge_table(pos, nav, weights, threshold_pct=0.05)
        rooms = list(out["Room remaining pts"])
        self.assertEqual(rooms, sorted(rooms))
        # V at +2.4 has 2.6 points of room, the tightest of this book.
        self.assertEqual(out.iloc[0]["Ticker"], "V")
        self.assertAlmostEqual(float(out.iloc[0]["Room remaining pts"]), 2.6, places=8)

    def test_threshold_setting_changes_room(self):
        pos, nav, weights = self._book()
        at_five = build_drift_gauge_table(pos, nav, weights, threshold_pct=0.05)
        at_three = build_drift_gauge_table(pos, nav, weights, threshold_pct=0.03)
        v5 = float(at_five.set_index("Ticker").loc["V", "Room remaining pts"])
        v3 = float(at_three.set_index("Ticker").loc["V", "Room remaining pts"])
        self.assertAlmostEqual(v5, 2.6, places=8)
        self.assertAlmostEqual(v3, 0.6, places=8)
        # Price-move target line also shifts with the setting.
        x5 = price_move_to_drift_threshold(11200.0, 50000.0, 0.20, 0.05, 1.0)
        x3 = price_move_to_drift_threshold(11200.0, 50000.0, 0.20, 0.03, 1.0)
        self.assertAlmostEqual(
            plug_weight(11200.0, 50000.0, x5) - 0.20, 0.05, places=10
        )
        self.assertAlmostEqual(
            plug_weight(11200.0, 50000.0, x3) - 0.20, 0.03, places=10
        )
        self.assertNotAlmostEqual(x5, x3, places=6)

    def test_table_price_move_plugs_back(self):
        pos, nav, weights = self._book()
        out = build_drift_gauge_table(pos, nav, weights, threshold_pct=0.05)
        by = out.set_index("Ticker")
        row = by.loc["V"]
        h = 11200.0
        T = 50000.0
        x = float(row["Approx. price move %"]) / 100.0
        self.assertAlmostEqual(plug_weight(h, T, x) - 0.20, 0.05, places=10)
        # Heading column matches the upper-line column for a positive drift.
        self.assertAlmostEqual(
            float(row["Approx. price move %"]), float(row["Move to +thr %"]), places=10
        )

    def test_negative_drift_row(self):
        pos, nav, weights = self._book()
        out = build_drift_gauge_table(pos, nav, weights, threshold_pct=0.05)
        row = out.set_index("Ticker").loc["AAPL"]
        self.assertLess(float(row["Drift pts"]), 0.0)
        self.assertAlmostEqual(float(row["Room remaining pts"]), 4.0, places=8)
        x = float(row["Approx. price move %"]) / 100.0
        self.assertLess(x, 0.0)
        self.assertAlmostEqual(plug_weight(7000.0, 50000.0, x) - 0.15, -0.05, places=10)
        self.assertAlmostEqual(
            float(row["Approx. price move %"]), float(row["Move to −thr %"]), places=10
        )

    def test_zero_holding_shows_em_dash_price_move(self):
        pos, nav, weights = self._book()
        # Replace AAPL with a zero-value row and add a name that is in the
        # target mix but missing from the book entirely (already covered by
        # weight_map-only names). Use a fresh zero-share ticker already in map.
        pos.loc[pos["Ticker"] == "AAPL", ["Market value", "Paper %"]] = 0.0, 0.0
        out = build_drift_gauge_table(pos, nav, weights, threshold_pct=0.05)
        row = out.set_index("Ticker").loc["AAPL"]
        self.assertAlmostEqual(float(row["Weight now %"]), 0.0, places=8)
        self.assertAlmostEqual(float(row["Drift pts"]), -15.0, places=8)
        self.assertTrue(np.isnan(row["Approx. price move %"]))
        self.assertTrue(np.isnan(row["Move to +thr %"]))
        self.assertTrue(np.isnan(row["Move to −thr %"]))

    def test_cash_is_not_a_gauge_row(self):
        pos, nav, weights = self._book(extra=[
            {"Ticker": "Cash", "Market value": 47.0, "Paper %": 0.094},
        ])
        out = build_drift_gauge_table(pos, nav, weights, threshold_pct=0.05)
        self.assertNotIn("Cash", set(out["Ticker"]))
        self.assertEqual(set(out["Ticker"]), set(weights))

    def test_figure_draws_threshold_from_setting(self):
        pos, nav, weights = self._book()
        out = build_drift_gauge_table(pos, nav, weights, threshold_pct=0.03)
        fig = build_drift_gauge_figure(out, threshold_pct=0.03)
        self.assertIsNotNone(fig)
        xs = []
        for shape in fig.layout.shapes or []:
            if getattr(shape, "type", None) in (None, "line") or True:
                if shape.x0 is not None and shape.x1 is not None and shape.x0 == shape.x1:
                    xs.append(float(shape.x0))
        self.assertTrue(any(abs(x - 3.0) < 1e-9 for x in xs), xs)
        self.assertTrue(any(abs(x + 3.0) < 1e-9 for x in xs), xs)
        # First table row (least room) is first in the y data; axis is reversed
        # so that name appears at the top.
        self.assertEqual(list(fig.data[0].y)[0], out.iloc[0]["Ticker"])


class GuardrailTests(unittest.TestCase):
    def test_helpers_stay_display_only(self):
        src = APP_PATH.read_text(encoding="utf-8")
        tree = ast.parse(src)
        names = {
            "threshold_points", "drift_room_pts", "price_move_to_weight_line",
            "price_move_to_drift_threshold", "price_move_toward_drift_line",
            "build_drift_gauge_table", "build_drift_gauge_figure",
        }
        bad = ("record_paper_decision", "paper_ledger", "PINNED_SEED_LOTS", "save_paper_state")
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in names:
                text = ast.get_source_segment(src, node)
                for word in bad:
                    self.assertNotIn(word, text, "{0} references {1}".format(node.name, word))

    def test_schema_and_caption(self):
        src = APP_PATH.read_text(encoding="utf-8")
        self.assertIn('"version": 6', src)
        self.assertIn('st.caption("v2.33 • drift-to-threshold gauge • simulation only")', src)
        self.assertIn("Drift-to-threshold gauge — display only", src)
        self.assertIn("Not financial advice", src)
        self.assertIn('PINNED_SEED_LOTS = {"AAPL": 21, "MSFT": 15, "JPM": 21, "V": 20, "KO": 83, "BND": 194}', src)
        # Threshold slider default is still 5; the gauge reads it, it does not hardcode the line.
        self.assertIn('st.slider("Threshold Deviation (%)", 1, 20, 5)', src)

    def test_empty_book(self):
        out = build_drift_gauge_table(pd.DataFrame(), 0.0, {}, threshold_pct=0.05)
        self.assertTrue(out.empty)
        self.assertIsNone(build_drift_gauge_figure(out, 0.05))


if __name__ == "__main__":
    unittest.main()
