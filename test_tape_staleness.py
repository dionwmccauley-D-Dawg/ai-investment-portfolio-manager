"""Unit tests for v2.29 NYSE trading-day and tape-staleness helpers.

Helpers are loaded from streamlit_app.py by AST so the Streamlit UI is not run.
"""
from __future__ import annotations

import ast
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo


APP_PATH = Path(__file__).resolve().parent / "streamlit_app.py"
ET = ZoneInfo("America/New_York")

HELPER_NAMES = {
    "NYSE_FULL_CLOSE_DATES",
    "NYSE_TZ",
    "NYSE_COMPLETE_CLOSE_HOUR",
    "NYSE_COMPLETE_CLOSE_MINUTE",
    "_as_date_str",
    "nyse_now",
    "is_nyse_holiday",
    "is_nyse_trading_day",
    "most_recent_completed_trading_day",
    "tape_staleness",
}


def load_helpers():
    tree = ast.parse(APP_PATH.read_text(encoding="utf-8"))
    keep = []
    for node in tree.body:
        names = set()
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    names.add(target.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        elif isinstance(node, ast.FunctionDef):
            names.add(node.name)
        if names & HELPER_NAMES:
            keep.append(node)
    missing = HELPER_NAMES - {
        n for node in keep
        for n in (
            [t.id for t in node.targets if isinstance(t, ast.Name)]
            if isinstance(node, ast.Assign)
            else [node.name] if isinstance(node, ast.FunctionDef)
            else []
        )
    }
    if missing:
        raise RuntimeError("Missing helpers in streamlit_app.py: {0}".format(sorted(missing)))
    mod = ast.Module(body=keep, type_ignores=[])
    ast.fix_missing_locations(mod)
    ns = {
        "datetime": datetime,
        "timedelta": timedelta,
        "ZoneInfo": ZoneInfo,
        "frozenset": frozenset,
    }
    exec(compile(mod, str(APP_PATH), "exec"), ns)
    return ns


H = load_helpers()
completed = H["most_recent_completed_trading_day"]
trading_day = H["is_nyse_trading_day"]
holiday = H["is_nyse_holiday"]
staleness = H["tape_staleness"]


def et(year, month, day, hour, minute=0):
    return datetime(year, month, day, hour, minute, tzinfo=ET)


class TradingDayTests(unittest.TestCase):
    def test_weekdays_are_open_when_not_holiday(self):
        self.assertTrue(trading_day("2026-11-30"))  # Monday
        self.assertTrue(trading_day("2026-11-27"))  # Friday after Thanksgiving (early close, still open)
        self.assertTrue(trading_day("2026-12-04"))  # Friday

    def test_weekend_is_not_a_trading_day(self):
        self.assertFalse(trading_day("2026-11-28"))  # Saturday
        self.assertFalse(trading_day("2026-11-29"))  # Sunday
        self.assertFalse(trading_day("2026-12-05"))  # Saturday
        self.assertFalse(trading_day("2026-12-06"))  # Sunday

    def test_2026_holidays_are_closed(self):
        for day in (
            "2026-01-01",
            "2026-01-19",
            "2026-02-16",
            "2026-04-03",
            "2026-05-25",
            "2026-06-19",
            "2026-07-03",  # Independence Day observed (July 4 is Saturday)
            "2026-09-07",
            "2026-11-26",
            "2026-12-25",
        ):
            self.assertTrue(holiday(day), day)
            self.assertFalse(trading_day(day), day)


class CompletedSessionTests(unittest.TestCase):
    def test_weekend_uses_prior_friday(self):
        self.assertEqual(completed(et(2026, 12, 5, 18, 0)), "2026-12-04")
        self.assertEqual(completed(et(2026, 12, 6, 10, 0)), "2026-12-04")

    def test_holiday_thanksgiving_uses_wednesday(self):
        # Thursday 2026-11-26 is Thanksgiving. After or during that day, last close is Wed.
        self.assertEqual(completed(et(2026, 11, 26, 10, 0)), "2026-11-25")
        self.assertEqual(completed(et(2026, 11, 26, 18, 0)), "2026-11-25")

    def test_day_after_thanksgiving_is_a_trading_day(self):
        # Friday 2026-11-27 is open (early close). Before 16:30 ET, Wed is still the last close.
        self.assertEqual(completed(et(2026, 11, 27, 10, 0)), "2026-11-25")
        self.assertEqual(completed(et(2026, 11, 27, 16, 29)), "2026-11-25")
        self.assertEqual(completed(et(2026, 11, 27, 16, 30)), "2026-11-27")

    def test_before_close_today_does_not_count(self):
        # Monday Nov 30, 2026 before 16:30 ET: last completed session is Friday Nov 27.
        self.assertEqual(completed(et(2026, 11, 30, 10, 0)), "2026-11-27")
        self.assertEqual(completed(et(2026, 11, 30, 16, 0)), "2026-11-27")
        self.assertEqual(completed(et(2026, 11, 30, 16, 29)), "2026-11-27")

    def test_at_and_after_1630_et_today_counts(self):
        self.assertEqual(completed(et(2026, 11, 30, 16, 30)), "2026-11-30")
        self.assertEqual(completed(et(2026, 11, 30, 17, 0)), "2026-11-30")

    def test_independence_day_observed_2026(self):
        # Friday July 3 closed; Saturday July 4 is the calendar holiday.
        # Before close Monday July 6, last session is Thursday July 2.
        self.assertEqual(completed(et(2026, 7, 3, 18, 0)), "2026-07-02")
        self.assertEqual(completed(et(2026, 7, 4, 18, 0)), "2026-07-02")
        self.assertEqual(completed(et(2026, 7, 6, 10, 0)), "2026-07-02")
        self.assertEqual(completed(et(2026, 7, 6, 16, 30)), "2026-07-06")

    def test_naive_datetime_is_treated_as_eastern(self):
        naive = datetime(2026, 11, 30, 16, 29)
        self.assertEqual(completed(naive), "2026-11-27")
        naive_closed = datetime(2026, 11, 30, 16, 30)
        self.assertEqual(completed(naive_closed), "2026-11-30")


class TapeStalenessTests(unittest.TestCase):
    def test_nov30_after_close_tape_stuck_at_nov27_is_stale(self):
        # The real issue: Refresh on Nov 30 after the close still showed Nov 27.
        stale, tape, expected = staleness("2026-11-27", now=et(2026, 11, 30, 17, 0))
        self.assertTrue(stale)
        self.assertEqual(tape, "2026-11-27")
        self.assertEqual(expected, "2026-11-30")

    def test_nov30_before_close_tape_at_nov27_is_current(self):
        stale, tape, expected = staleness("2026-11-27", now=et(2026, 11, 30, 10, 0))
        self.assertFalse(stale)
        self.assertEqual(tape, "2026-11-27")
        self.assertEqual(expected, "2026-11-27")

    def test_tape_matching_expected_is_not_stale(self):
        stale, tape, expected = staleness("2026-11-30", now=et(2026, 11, 30, 17, 0))
        self.assertFalse(stale)
        self.assertEqual(tape, "2026-11-30")
        self.assertEqual(expected, "2026-11-30")

    def test_weekend_tape_at_friday_is_current(self):
        stale, tape, expected = staleness("2026-12-04", now=et(2026, 12, 6, 12, 0))
        self.assertFalse(stale)
        self.assertEqual(expected, "2026-12-04")
        self.assertEqual(tape, "2026-12-04")

    def test_weekend_tape_at_thursday_is_stale(self):
        stale, tape, expected = staleness("2026-12-03", now=et(2026, 12, 6, 12, 0))
        self.assertTrue(stale)
        self.assertEqual(tape, "2026-12-03")
        self.assertEqual(expected, "2026-12-04")

    def test_unknown_tape_is_stale(self):
        stale, tape, expected = staleness("unknown", now=et(2026, 11, 30, 17, 0))
        self.assertTrue(stale)
        self.assertEqual(tape, "unknown")
        self.assertEqual(expected, "2026-11-30")


if __name__ == "__main__":
    unittest.main()
