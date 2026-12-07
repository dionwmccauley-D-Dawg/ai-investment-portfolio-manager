"""Unit tests for v2.31 OOS grader and lab scoreboard helpers.

Helpers are loaded from streamlit_app.py by AST so the Streamlit UI is not run.
"""
from __future__ import annotations

import ast
import copy
import json
import unittest
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd


APP_PATH = Path(__file__).resolve().parent / "streamlit_app.py"

HELPER_NAMES = {
    "NYSE_FULL_CLOSE_DATES",
    "_as_date_str",
    "is_nyse_holiday",
    "is_nyse_trading_day",
    "next_nyse_session",
    "_close_on_date",
    "grade_oos_entry",
    "grade_oos_log",
    "wilson_interval",
    "LAB_MIN_GRADED",
    "lab_scoreboard_row",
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
    ns = {"np": np, "pd": pd, "datetime": datetime, "timedelta": timedelta}
    exec(compile(mod, str(APP_PATH), "exec"), ns)
    return ns


H = load_helpers()
next_nyse_session = H["next_nyse_session"]
grade_oos_entry = H["grade_oos_entry"]
grade_oos_log = H["grade_oos_log"]
wilson_interval = H["wilson_interval"]
lab_scoreboard_row = H["lab_scoreboard_row"]


def tape(rows):
    """rows: {date_str: close} -> Series."""
    return pd.Series(list(rows.values()), index=pd.to_datetime(list(rows.keys())), name="MSFT")


def entry(asof="2026-12-04", guess="down", **kw):
    e = {"asof": asof, "ticker": "MSFT", "guess": guess, "last_ret_pct": -3.66,
         "graded_on": None, "actual": None, "hit": None}
    e.update(kw)
    return e


class NextSessionTests(unittest.TestCase):
    def test_friday_to_monday(self):
        self.assertEqual(next_nyse_session("2026-12-04"), "2026-12-07")

    def test_midweek(self):
        self.assertEqual(next_nyse_session("2026-12-02"), "2026-12-03")

    def test_weekend_asof(self):
        self.assertEqual(next_nyse_session("2026-12-05"), "2026-12-07")

    def test_holiday_skipped(self):
        # Thanksgiving 2026-11-26 is closed; Wed 11-25 -> Fri 11-27
        self.assertEqual(next_nyse_session("2026-11-25"), "2026-11-27")

    def test_holiday_on_friday_plus_weekend(self):
        # Fri 2026-07-03 is the observed Independence Day closure
        self.assertEqual(next_nyse_session("2026-07-02"), "2026-07-06")

    def test_christmas(self):
        self.assertEqual(next_nyse_session("2026-12-24"), "2026-12-28")

    def test_bad_input(self):
        self.assertIsNone(next_nyse_session(None))
        self.assertIsNone(next_nyse_session("garbage"))


class GradeEntryTests(unittest.TestCase):
    def test_grade_down_hit(self):
        p = tape({"2026-12-04": 100.0, "2026-12-07": 98.0})
        g = grade_oos_entry(entry(guess="down"), p)
        self.assertEqual(g, {"graded_on": "2026-12-07", "actual": "down", "hit": "H"})

    def test_grade_down_miss(self):
        p = tape({"2026-12-04": 100.0, "2026-12-07": 102.0})
        g = grade_oos_entry(entry(guess="down"), p)
        self.assertEqual(g, {"graded_on": "2026-12-07", "actual": "up", "hit": "M"})

    def test_grade_up_hit_and_miss(self):
        p_up = tape({"2026-12-04": 100.0, "2026-12-07": 101.0})
        p_dn = tape({"2026-12-04": 100.0, "2026-12-07": 99.0})
        self.assertEqual(grade_oos_entry(entry(guess="up"), p_up)["hit"], "H")
        self.assertEqual(grade_oos_entry(entry(guess="up"), p_dn)["hit"], "M")

    def test_flat_is_miss_for_directional_guess(self):
        p = tape({"2026-12-04": 100.0, "2026-12-07": 100.0})
        g = grade_oos_entry(entry(guess="up"), p)
        self.assertEqual((g["actual"], g["hit"]), ("flat", "M"))

    def test_next_session_not_on_tape_stays_pending(self):
        p = tape({"2026-12-03": 99.0, "2026-12-04": 100.0})
        self.assertIsNone(grade_oos_entry(entry(), p))

    def test_later_session_does_not_grade_early(self):
        # Tape has Dec 8 but not Dec 7: the next session after asof is missing, so stay pending.
        p = tape({"2026-12-04": 100.0, "2026-12-08": 90.0})
        self.assertIsNone(grade_oos_entry(entry(), p))

    def test_missing_asof_close_stays_pending(self):
        p = tape({"2026-12-03": 99.0, "2026-12-07": 98.0})
        self.assertIsNone(grade_oos_entry(entry(), p))

    def test_weekend_skip_uses_monday(self):
        # Saturday/Sunday prints (bad data) are ignored; Monday is the graded session.
        p = tape({"2026-12-04": 100.0, "2026-12-05": 50.0, "2026-12-07": 101.0})
        g = grade_oos_entry(entry(guess="up"), p)
        self.assertEqual((g["graded_on"], g["actual"], g["hit"]), ("2026-12-07", "up", "H"))

    def test_holiday_skip(self):
        p = tape({"2026-11-25": 100.0, "2026-11-26": 80.0, "2026-11-27": 101.0})
        g = grade_oos_entry(entry(asof="2026-11-25", guess="up"), p)
        self.assertEqual((g["graded_on"], g["hit"]), ("2026-11-27", "H"))

    def test_holiday_close_not_graded_when_only_holiday_print(self):
        p = tape({"2026-11-25": 100.0, "2026-11-26": 80.0})
        self.assertIsNone(grade_oos_entry(entry(asof="2026-11-25"), p))

    def test_already_graded_never_regraded(self):
        p = tape({"2026-12-04": 100.0, "2026-12-07": 98.0})
        for e in (
            entry(graded_on="2026-12-07", actual="up", hit="M"),
            entry(hit="M"),
            entry(actual="up"),
            entry(graded_on="2026-12-07"),
        ):
            self.assertIsNone(grade_oos_entry(e, p))

    def test_bad_inputs(self):
        p = tape({"2026-12-04": 100.0, "2026-12-07": 98.0})
        self.assertIsNone(grade_oos_entry(None, p))
        self.assertIsNone(grade_oos_entry(entry(guess=None), p))
        self.assertIsNone(grade_oos_entry(entry(asof=None), p))
        self.assertIsNone(grade_oos_entry(entry(), None))
        self.assertIsNone(grade_oos_entry(entry(), pd.Series([], dtype=float)))

    def test_timezone_aware_index(self):
        idx = pd.to_datetime(["2026-12-04", "2026-12-07"]).tz_localize("America/New_York")
        p = pd.Series([100.0, 98.0], index=idx)
        self.assertEqual(grade_oos_entry(entry(), p)["hit"], "H")


class GradeLogTests(unittest.TestCase):
    def test_example_pending_entry(self):
        log = [entry()]
        p = tape({"2026-12-04": 100.0, "2026-12-07": 98.0})
        self.assertEqual(grade_oos_log(log, p, "MSFT"), 1)
        self.assertEqual(log[0]["guess"], "down")
        self.assertEqual((log[0]["actual"], log[0]["hit"], log[0]["graded_on"]), ("down", "H", "2026-12-07"))

    def test_idempotent(self):
        log = [entry()]
        p = tape({"2026-12-04": 100.0, "2026-12-07": 98.0})
        grade_oos_log(log, p)
        snap = copy.deepcopy(log)
        # a later, different tape must not change an existing grade
        p2 = tape({"2026-12-04": 100.0, "2026-12-07": 120.0})
        self.assertEqual(grade_oos_log(log, p2), 0)
        self.assertEqual(log, snap)

    def test_pending_unchanged_when_not_available(self):
        log = [entry()]
        snap = copy.deepcopy(log)
        self.assertEqual(grade_oos_log(log, tape({"2026-12-04": 100.0})), 0)
        self.assertEqual(log, snap)

    def test_other_tickers_and_junk_ignored(self):
        other = entry()
        other["ticker"] = "AAPL"
        log = [other, "junk", None, entry()]
        p = tape({"2026-12-04": 100.0, "2026-12-07": 98.0})
        self.assertEqual(grade_oos_log(log, p, "MSFT"), 1)
        self.assertIsNone(other["hit"])

    def test_multiple_entries_graded_on_own_sessions(self):
        log = [entry(asof="2026-12-03", guess="up"), entry(asof="2026-12-04", guess="down")]
        p = tape({"2026-12-03": 100.0, "2026-12-04": 101.0, "2026-12-07": 99.0})
        self.assertEqual(grade_oos_log(log, p), 2)
        self.assertEqual((log[0]["graded_on"], log[0]["hit"]), ("2026-12-04", "H"))
        self.assertEqual((log[1]["graded_on"], log[1]["hit"]), ("2026-12-07", "H"))

    def test_empty_and_none_log(self):
        self.assertEqual(grade_oos_log([], tape({"2026-12-04": 1.0})), 0)
        self.assertEqual(grade_oos_log(None, tape({"2026-12-04": 1.0})), 0)


class WilsonTests(unittest.TestCase):
    def test_zero_graded(self):
        self.assertIsNone(wilson_interval(0, 0))

    def test_all_hits(self):
        lo, hi = wilson_interval(6, 6)
        self.assertAlmostEqual(hi, 1.0, places=9)
        self.assertAlmostEqual(lo, 0.6097, places=3)

    def test_zero_hits(self):
        lo, hi = wilson_interval(0, 6)
        self.assertAlmostEqual(lo, 0.0, places=9)
        self.assertAlmostEqual(hi, 0.3903, places=3)

    def test_one_of_six(self):
        lo, hi = wilson_interval(1, 6)
        self.assertAlmostEqual(lo, 0.0301, places=3)
        self.assertAlmostEqual(hi, 0.5634, places=3)
        self.assertLess(lo, 1 / 6)
        self.assertGreater(hi, 1 / 6)

    def test_bounds_and_clamping(self):
        for n in range(1, 40):
            for h in range(0, n + 1):
                lo, hi = wilson_interval(h, n)
                self.assertGreaterEqual(lo, 0.0)
                self.assertLessEqual(hi, 1.0)
                self.assertLessEqual(lo, h / n + 1e-12)
                self.assertGreaterEqual(hi, h / n - 1e-12)
        lo, hi = wilson_interval(9, 6)
        self.assertLessEqual(hi, 1.0)

    def test_width_shrinks_with_n(self):
        a = wilson_interval(5, 10)
        b = wilson_interval(50, 100)
        self.assertGreater(a[1] - a[0], b[1] - b[0])

    def test_bad_input(self):
        self.assertIsNone(wilson_interval("x", 5))
        self.assertIsNone(wilson_interval(1, -3))


LAB_ROWS = [
    {"Guess as of": "2026-10-01", "Next session": "2026-10-02", "Ticker": t, "Guess": g, "Actual": a, "Hit": h}
    for t, g, a, h in [
        ("AAPL", "down", "up", "M"), ("MSFT", "down", "up", "M"), ("JPM", "up", "down", "M"),
        ("V", "up", "up", "H"), ("KO", "up", "down", "M"), ("BND", "up", "down", "M"),
    ]
]


class ScoreboardTests(unittest.TestCase):
    def test_direction_lab_one_of_six(self):
        r = lab_scoreboard_row("Direction lab", LAB_ROWS, "Hit", pending=0)
        self.assertEqual((r["Hits"], r["Graded"], r["Pending"]), (1, 6, 0))
        self.assertAlmostEqual(r["Hit rate %"], 100 / 6, places=6)
        self.assertTrue(r["Too few"])
        self.assertAlmostEqual(r["95% low %"], 3.01, places=1)

    def test_oos_pending_only(self):
        r = lab_scoreboard_row("OOS", [entry()], "hit", pending=1)
        self.assertEqual((r["Hits"], r["Graded"], r["Pending"]), (0, 0, 1))
        self.assertIsNone(r["Hit rate %"])
        self.assertIsNone(r["95% low %"])
        self.assertTrue(r["Too few"])

    def test_na_rows_not_counted(self):
        rows = LAB_ROWS + [{"Ticker": "X", "Hit": "n/a"}]
        self.assertEqual(lab_scoreboard_row("L", rows, "Hit")["Graded"], 6)

    def test_empty_none_and_junk(self):
        for rows in ([], None, ["junk", None]):
            r = lab_scoreboard_row("L", rows, "hit")
            self.assertEqual(r["Graded"], 0)
            self.assertTrue(r["Too few"])

    def test_enough_sessions_not_too_few(self):
        rows = [{"hit": "H" if i % 2 else "M"} for i in range(40)]
        r = lab_scoreboard_row("L", rows, "hit")
        self.assertFalse(r["Too few"])
        self.assertEqual(r["Graded"], 40)

    def test_negative_pending_clamped(self):
        self.assertEqual(lab_scoreboard_row("L", [], "hit", pending=-2)["Pending"], 0)


class BackwardCompatTests(unittest.TestCase):
    def test_old_json_roundtrip_keeps_schema_and_guess(self):
        old = {"version": 6, "paper_lab_grades": LAB_ROWS, "paper_oos_log": [entry()]}
        raw = json.dumps(old)
        loaded = json.loads(raw)
        p = tape({"2026-12-04": 100.0, "2026-12-07": 98.0})
        grade_oos_log(loaded["paper_oos_log"], p)
        out = json.loads(json.dumps(loaded))
        self.assertEqual(out["version"], 6)
        self.assertEqual(set(out["paper_oos_log"][0]), set(old["paper_oos_log"][0]))
        self.assertEqual(out["paper_oos_log"][0]["guess"], "down")
        self.assertEqual(out["paper_oos_log"][0]["hit"], "H")

    def test_old_entries_with_missing_fields(self):
        sparse = {"asof": "2026-12-04", "ticker": "MSFT", "guess": "down"}
        p = tape({"2026-12-04": 100.0, "2026-12-07": 98.0})
        self.assertEqual(grade_oos_log([sparse], p), 1)
        self.assertEqual(set(sparse), {"asof", "ticker", "guess", "graded_on", "actual", "hit"})

    def test_no_oos_log_or_grades(self):
        self.assertEqual(lab_scoreboard_row("L", None, "Hit")["Graded"], 0)
        self.assertEqual(grade_oos_log(None, None), 0)


class SourceGuardTests(unittest.TestCase):
    """Static guards: the brick must not touch tickets or the pinned seed."""

    def test_helpers_do_not_reference_tickets_or_pin(self):
        src = APP_PATH.read_text(encoding="utf-8")
        tree = ast.parse(src)
        bad = ("ledger", "ticket", "PINNED_SEED", "threshold", "record_paper_decision")
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in {
                "next_nyse_session", "_close_on_date", "grade_oos_entry", "grade_oos_log",
                "wilson_interval", "lab_scoreboard_row",
            }:
                text = ast.get_source_segment(src, node).lower()
                for word in bad:
                    self.assertNotIn(word.lower(), text, "{0} references {1}".format(node.name, word))

    def test_version_caption(self):
        src = APP_PATH.read_text(encoding="utf-8")
        self.assertRegex(src, r'st\.caption\("v2\.\d+ • .+ • simulation only"\)')
        self.assertIn("def grade_oos_entry", src)
        self.assertIn("def lab_scoreboard_row", src)


if __name__ == "__main__":
    unittest.main()
