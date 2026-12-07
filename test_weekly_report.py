"""Unit tests for v2.32 weekly report card helpers.

Helpers are loaded from streamlit_app.py by AST so the Streamlit UI is not run.
"""
from __future__ import annotations

import ast
import json
import unittest
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd


APP_PATH = Path(__file__).resolve().parent / "streamlit_app.py"

HELPER_NAMES = {
    "_as_date_str",
    "wilson_interval",
    "LAB_MIN_GRADED",
    "lab_scoreboard_row",
    "parse_decision_line",
    "iso_week_id",
    "iso_week_range",
    "format_week_label",
    "format_unreal_dollars",
    "format_drift",
    "format_tickets",
    "format_pin_held",
    "group_decisions_by_week",
    "week_table_records",
    "live_week_row",
    "lab_scoreboard_pair",
    "_md_cell",
    "_md_table",
    "format_lab_markdown_table",
    "format_week_markdown_table",
    "WEEKLY_REPORT_DISCLAIMER",
    "weekly_report_filename",
    "build_weekly_report_markdown",
    "REFRESH_REPEAT_NOTE",
    "decision_dates_with_multiple_entries",
    "refresh_repeat_note",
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
    ns = {"np": np, "pd": pd, "datetime": datetime, "timedelta": timedelta, "re": __import__("re")}
    exec(compile(mod, str(APP_PATH), "exec"), ns)
    return ns


H = load_helpers()
parse_decision_line = H["parse_decision_line"]
iso_week_id = H["iso_week_id"]
iso_week_range = H["iso_week_range"]
format_week_label = H["format_week_label"]
format_unreal_dollars = H["format_unreal_dollars"]
format_drift = H["format_drift"]
format_pin_held = H["format_pin_held"]
group_decisions_by_week = H["group_decisions_by_week"]
week_table_records = H["week_table_records"]
live_week_row = H["live_week_row"]
lab_scoreboard_pair = H["lab_scoreboard_pair"]
WEEKLY_REPORT_DISCLAIMER = H["WEEKLY_REPORT_DISCLAIMER"]
weekly_report_filename = H["weekly_report_filename"]
build_weekly_report_markdown = H["build_weekly_report_markdown"]
refresh_repeat_note = H["refresh_repeat_note"]
decision_dates_with_multiple_entries = H["decision_dates_with_multiple_entries"]
REFRESH_REPEAT_NOTE = H["REFRESH_REPEAT_NOTE"]


DEC6_LINE = (
    "Hold as of 2026-12-04. Drift inside 5 percent threshold. "
    "Largest paper drift is V at +2.4 points. Paper Unreal +1,055 dollars vs pinned cost. No tickets."
)
DEC7_LINE = DEC6_LINE
TICKETS_LINE = "Tickets: 2 affordable, 1 skipped. Paper-only. Not sent."
PIN_LOTS = {"AAPL": 21, "MSFT": 15, "JPM": 21, "V": 20, "KO": 83, "BND": 194}

LAB_ROWS = [
    {"Guess as of": "2026-10-01", "Next session": "2026-10-02", "Ticker": t,
     "Guess": g, "Actual": a, "Hit": h}
    for t, g, a, h in [
        ("AAPL", "down", "up", "M"), ("MSFT", "down", "up", "M"),
        ("JPM", "up", "down", "M"), ("V", "up", "up", "H"),
        ("KO", "up", "down", "M"), ("BND", "up", "down", "M"),
    ]
]
OOS_PENDING = [{
    "asof": "2026-12-04", "ticker": "MSFT", "guess": "down",
    "last_ret_pct": -3.66, "graded_on": None, "actual": None, "hit": None,
}]


class ParseLineTests(unittest.TestCase):
    def test_real_dec6_and_dec7_lines(self):
        for line in (DEC6_LINE, DEC7_LINE):
            p = parse_decision_line(line)
            self.assertEqual(p["decision"], "Hold")
            self.assertEqual(p["tape_date"], "2026-12-04")
            self.assertEqual(p["unreal"], 1055.0)
            self.assertEqual(p["drift_ticker"], "V")
            self.assertEqual(p["drift_pts"], 2.4)
            self.assertEqual(p["tickets"], 0)

    def test_negative_unreal_and_drift(self):
        line = (
            "Hold as of 2026-11-20. Largest paper drift is BND at -1.5 points. "
            "Paper Unreal -200 dollars vs pinned cost. No tickets."
        )
        p = parse_decision_line(line)
        self.assertEqual(p["unreal"], -200.0)
        self.assertEqual((p["drift_ticker"], p["drift_pts"]), ("BND", -1.5))

    def test_unicode_minus(self):
        line = "Hold as of 2026-12-04. Largest paper drift is V at −2.4 points. Paper Unreal −1,055 dollars. No tickets."
        p = parse_decision_line(line)
        self.assertEqual(p["unreal"], -1055.0)
        self.assertEqual(p["drift_pts"], -2.4)

    def test_tickets_rebalance_line(self):
        p = parse_decision_line(TICKETS_LINE)
        self.assertEqual(p["decision"], "rebalance")
        self.assertEqual(p["tickets"], 2)
        self.assertIsNone(p["tape_date"])
        self.assertIsNone(p["unreal"])
        self.assertIsNone(p["drift_ticker"])

    def test_snapshot_hold_and_tickets_variants(self):
        hold = "AI decision Hold as of 2026-12-04. Largest drift V +2.4 pts."
        p = parse_decision_line(hold)
        self.assertEqual((p["decision"], p["tape_date"], p["drift_ticker"], p["drift_pts"]),
                         ("Hold", "2026-12-04", "V", 2.4))
        tickets = "AI has 3 paper tickets as of 2026-12-04. Largest drift MSFT -0.8 pts."
        p = parse_decision_line(tickets)
        self.assertEqual((p["decision"], p["tickets"], p["drift_ticker"], p["drift_pts"]),
                         ("rebalance", 3, "MSFT", -0.8))

    def test_malformed_never_raises(self):
        for line in (None, "", "asdf", "Hold", 123, {"line": "x"}, "as of tomorrow"):
            p = parse_decision_line(line)
            self.assertEqual(set(p), {"decision", "tape_date", "unreal", "drift_ticker", "drift_pts", "tickets"})
            if line in (None, "", "asdf", 123, {"line": "x"}, "as of tomorrow"):
                self.assertIsNone(p["tape_date"])
                self.assertIsNone(p["unreal"])
                self.assertIsNone(p["tickets"])
        p = parse_decision_line("Hold")
        self.assertEqual(p["decision"], "Hold")
        self.assertIsNone(p["tape_date"])

    def test_partial_fields_are_dashes_later(self):
        p = parse_decision_line("Hold as of 2026-12-04.")
        self.assertEqual(p["decision"], "Hold")
        self.assertEqual(p["tape_date"], "2026-12-04")
        self.assertIsNone(p["unreal"])
        self.assertIsNone(p["drift_ticker"])
        self.assertIsNone(p["tickets"])


class WeekGroupTests(unittest.TestCase):
    def test_dec6_and_dec7_are_different_iso_weeks(self):
        self.assertEqual(iso_week_id("2026-12-06"), "2026-W49")
        self.assertEqual(iso_week_id("2026-12-07"), "2026-W50")
        self.assertEqual(iso_week_range("2026-W49"), ("2026-11-30", "2026-12-06"))
        self.assertEqual(iso_week_range("2026-W50"), ("2026-12-07", "2026-12-13"))
        self.assertEqual(format_week_label("2026-W49"), "2026-W49 (Nov 30–Dec 6)")
        self.assertEqual(format_week_label("2026-W50"), "2026-W50 (Dec 7–13)")

    def test_group_real_decisions_two_weeks(self):
        decisions = [
            {"date": "2026-12-06", "line": DEC6_LINE},
            {"date": "2026-12-07", "line": DEC7_LINE},
        ]
        rows = group_decisions_by_week(decisions)
        self.assertEqual([r["week"] for r in rows], ["2026-W50", "2026-W49"])
        self.assertEqual(rows[0]["date"], "2026-12-07")
        self.assertEqual(rows[1]["date"], "2026-12-06")
        self.assertEqual(rows[0]["decision"], "Hold")
        self.assertEqual(rows[0]["tickets"], 0)
        self.assertEqual(rows[0]["unreal"], 1055.0)

    def test_latest_entry_in_week_wins(self):
        decisions = [
            {"date": "2026-12-07", "line": DEC7_LINE},
            {"date": "2026-12-08", "line": TICKETS_LINE},
            {"date": "2026-12-08", "line": DEC7_LINE},
        ]
        rows = group_decisions_by_week(decisions)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["date"], "2026-12-08")
        self.assertEqual(rows[0]["decision"], "Hold")
        self.assertEqual(rows[0]["line"], DEC7_LINE)

    def test_skips_bad_rows(self):
        decisions = [
            None, "junk", {"date": "not-a-date", "line": DEC6_LINE},
            {"line": DEC6_LINE},
            {"date": "2026-12-07", "line": DEC7_LINE},
        ]
        rows = group_decisions_by_week(decisions)
        self.assertEqual([r["week"] for r in rows], ["2026-W50"])

    def test_empty_and_none(self):
        self.assertEqual(group_decisions_by_week([]), [])
        self.assertEqual(group_decisions_by_week(None), [])

    def test_bad_week_id(self):
        self.assertIsNone(iso_week_id(None))
        self.assertIsNone(iso_week_id("garbage"))
        self.assertEqual(iso_week_range("nope"), (None, None))
        self.assertEqual(format_week_label(None), "—")


class MarkdownTests(unittest.TestCase):
    def _md(self, **kw):
        decisions = [
            {"date": "2026-12-06", "line": DEC6_LINE},
            {"date": "2026-12-07", "line": DEC7_LINE},
        ]
        weeks = group_decisions_by_week(decisions)
        labs = lab_scoreboard_pair(LAB_ROWS, OOS_PENDING, pinned_guesses={"AAPL": "down"})
        args = dict(
            report_date="2026-12-07",
            tape_date="2026-12-04",
            decision_line=DEC7_LINE,
            unreal=1055.0,
            drift_ticker="V",
            drift_pts=2.4,
            tickets=0,
            pin_lots=PIN_LOTS,
            pin_cash=47.0,
            pin_asof="2026-09-23",
            lab_rows=labs,
            week_records=week_table_records(weeks),
            version="v2.32",
            week_id="2026-W50",
        )
        args.update(kw)
        return build_weekly_report_markdown(**args)

    def test_filename(self):
        self.assertEqual(weekly_report_filename("2026-12-07"), "weekly_report_2026-12-07.md")
        self.assertEqual(weekly_report_filename(None), "weekly_report.md")

    def test_contains_title_fields_pin_and_disclaimer(self):
        md = self._md()
        self.assertIn("# Weekly report card — v2.32", md)
        self.assertIn("Date: 2026-12-07 (America/Los_Angeles)", md)
        self.assertIn("Week: 2026-W50 (Dec 7–13)", md)
        self.assertIn("Tape date: 2026-12-04", md)
        self.assertIn("Decision line: " + DEC7_LINE, md)
        self.assertIn("Unreal: +1,055 dollars", md)
        self.assertIn("Largest drift: V +2.4", md)
        self.assertIn("Tickets: 0", md)
        self.assertIn("Pin held: AAPL 21 / MSFT 15 / JPM 21 / V 20 / KO 83 / BND 194", md)
        self.assertIn("cost locked 2026-09-23", md)
        self.assertIn("cash $47", md)
        self.assertIn("## Lab scoreboard", md)
        self.assertIn("Direction lab (graded batch in backup)", md)
        self.assertIn("MSFT OOS log", md)
        self.assertIn("## Week history", md)
        self.assertIn("2026-W50 (Dec 7–13)", md)
        self.assertIn("2026-W49 (Nov 30–Dec 6)", md)
        self.assertIn(WEEKLY_REPORT_DISCLAIMER, md)
        self.assertIn("not financial advice", md.lower())
        self.assertIn("paper simulation", md.lower())

    def test_disclaimer_survives_bad_inputs(self):
        md = build_weekly_report_markdown(None, pin_lots="bad")
        self.assertIn(WEEKLY_REPORT_DISCLAIMER, md)
        self.assertRegex(md, r"v2\.\d+")

    def test_pin_format(self):
        self.assertEqual(
            format_pin_held(PIN_LOTS, cash=47, asof="2026-09-23"),
            "AAPL 21 / MSFT 15 / JPM 21 / V 20 / KO 83 / BND 194 (cost locked 2026-09-23, cash $47)",
        )
        self.assertEqual(format_pin_held(None), "—")
        self.assertEqual(format_unreal_dollars(None), "—")
        self.assertEqual(format_drift(None, 2.4), "—")


class LiveRowTests(unittest.TestCase):
    def test_live_row_present(self):
        row = live_week_row(
            tape_date="2026-12-04", unreal=1055, drift_ticker="V",
            drift_pts=2.4, tickets=0, decision="Hold",
        )
        self.assertEqual(row["Week"], "This week (live)")
        self.assertEqual(row["Tape"], "2026-12-04")
        self.assertEqual(row["Unreal"], "+1,055 dollars")
        self.assertEqual(row["Largest drift"], "V +2.4")
        self.assertEqual(row["Tickets"], "0")
        self.assertEqual(row["Decision"], "Hold")

    def test_live_row_absent_when_no_values(self):
        self.assertIsNone(live_week_row())
        self.assertIsNone(live_week_row(tape_date="unknown"))

    def test_week_table_prepends_live(self):
        weeks = group_decisions_by_week([{"date": "2026-12-07", "line": DEC7_LINE}])
        live = live_week_row(tape_date="2026-12-04", unreal=1055, tickets=0, decision="Hold")
        recs = week_table_records(weeks, live_row=live)
        self.assertEqual(recs[0]["Week"], "This week (live)")
        self.assertEqual(recs[1]["Week"], "2026-W50 (Dec 7–13)")


class MultiRefreshTests(unittest.TestCase):
    def test_single_entry_and_one_click_is_quiet(self):
        decisions = [
            {"date": "2026-12-06", "line": DEC6_LINE},
            {"date": "2026-12-07", "line": DEC7_LINE},
        ]
        self.assertEqual(decision_dates_with_multiple_entries(decisions), [])
        self.assertIsNone(refresh_repeat_note(decisions, session_clicks=1))
        self.assertIsNone(refresh_repeat_note(decisions, session_clicks=0))
        self.assertIsNone(refresh_repeat_note([], session_clicks=1))
        self.assertIsNone(refresh_repeat_note(None, session_clicks=None))

    def test_session_counter_triggers_note(self):
        decisions = [{"date": "2026-12-07", "line": DEC7_LINE}]
        note = refresh_repeat_note(decisions, session_clicks=2)
        self.assertEqual(note, REFRESH_REPEAT_NOTE)
        self.assertIn("one Refresh per Monday", note)
        self.assertIn("reminder", note.lower())

    def test_duplicate_dates_trigger_note(self):
        decisions = [
            {"date": "2026-12-07", "line": DEC7_LINE},
            {"date": "2026-12-07", "line": TICKETS_LINE},
        ]
        self.assertEqual(decision_dates_with_multiple_entries(decisions), ["2026-12-07"])
        self.assertEqual(refresh_repeat_note(decisions, session_clicks=0), REFRESH_REPEAT_NOTE)

    def test_bad_clicks_do_not_raise(self):
        self.assertIsNone(refresh_repeat_note([], session_clicks="nope"))


class BackwardCompatAndGuardTests(unittest.TestCase):
    def test_old_json_roundtrip_unchanged(self):
        path = Path("/workspace/handoff/paper_state_2026-12-07.json")
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw)
        self.assertEqual(data["version"], 6)
        rows = group_decisions_by_week(data["paper_decisions"])
        self.assertEqual(len(rows), 2)
        out = json.dumps(data)
        again = json.loads(out)
        self.assertEqual(again["version"], 6)
        self.assertEqual(again["paper_decisions"], data["paper_decisions"])

    def test_helpers_do_not_reference_tickets_or_pin_math(self):
        src = APP_PATH.read_text(encoding="utf-8")
        tree = ast.parse(src)
        # These helpers must stay display-only: no ledger writes or threshold changes.
        names = {
            "parse_decision_line", "group_decisions_by_week", "build_weekly_report_markdown",
            "refresh_repeat_note", "live_week_row", "lab_scoreboard_pair",
        }
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in names:
                text = ast.get_source_segment(src, node)
                for word in ("record_paper_decision", "paper_ledger", "PINNED_SEED_LOTS", "threshold_pct"):
                    self.assertNotIn(word, text, "{0} references {1}".format(node.name, word))

    def test_version_caption_and_no_schema_bump(self):
        src = APP_PATH.read_text(encoding="utf-8")
        self.assertRegex(src, r'st\.caption\("v2\.\d+ • .+ • simulation only"\)')
        self.assertIn('refresh_clicks_this_session', src)
        self.assertNotIn('"refresh_clicks_this_session"', src.split("paper_state_blob")[1][:2000] if "paper_state_blob" in src else src)
        # schema stays v6: blob still writes version 6 if present
        self.assertRegex(src, r'page_title="AI Portfolio Manager v2\.\d+"')


if __name__ == "__main__":
    unittest.main()
