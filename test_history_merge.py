"""Unit tests for v2.36 history-merge helpers (merge from backups, persistence status).

Helpers are loaded from streamlit_app.py by AST so the Streamlit UI is not run.
Uses the real paper_state backups from /workspace/pm-backups/json/ when present.
"""
from __future__ import annotations

import ast
import copy
import json
import unittest
from datetime import datetime, timedelta
from pathlib import Path


APP_PATH = Path(__file__).resolve().parent / "streamlit_app.py"
BACKUP_DIR = Path("/workspace/pm-backups/json")

HELPER_NAMES = {
    "oos_entry_is_graded",
    "_oos_merge_key",
    "merge_oos_logs",
    "merge_decisions",
    "_lab_row_key",
    "merge_lab_grades",
    "merge_history_from_backup",
    "_missing_nyse_sessions",
    "persistence_status",
    "DECISION_HISTORY_CAP",
    "_as_date_str",
    "is_nyse_trading_day",
    "is_nyse_holiday",
    "NYSE_FULL_CLOSE_DATES",
    "NYSE_HOLIDAYS",
    "NYSE_EARLY_CLOSE",
    "parse_paper_state",
    "validate_paper_backup",
    "PAPER_BACKUP_SIGNAL_KEYS",
    "PAPER_BACKUP_LIST_KEYS",
    "PAPER_BACKUP_DICT_KEYS",
    "_json_num",
}


def load_helpers():
    src = APP_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)
    body = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in HELPER_NAMES:
            body.append(node)
        elif isinstance(node, ast.Assign):
            names = {t.id for t in node.targets if isinstance(t, ast.Name)}
            if names & HELPER_NAMES:
                body.append(node)
    ns = {"json": json, "datetime": datetime, "timedelta": timedelta}
    import numpy as np
    ns["np"] = np
    exec(compile(ast.Module(body=body, type_ignores=[]), str(APP_PATH), "exec"), ns)
    return ns


H = load_helpers()


def backup(name):
    path = BACKUP_DIR / name
    if not path.exists():
        raise unittest.SkipTest("backup {0} not on this machine".format(name))
    return json.loads(path.read_text(encoding="utf-8"))


DEC09 = "paper_state_2026-12-09_0650PT.json"
DEC11 = "paper_state_2026-12-11_0929PT.json"
DEC14 = "paper_state_2026-12-14_0747PT.json"

PIN_KEYS = (
    "paper_ledger", "paper_ticket_seq", "paper_seed_cost", "paper_cost_fp",
    "paper_seed_lots", "paper_seed_cash", "paper_seed_asof", "version",
)


def oos_summary(rows):
    return [(e["asof"], e["guess"], e.get("hit")) for e in rows]


class GradedFlagTests(unittest.TestCase):
    def test_graded_detection(self):
        f = H["oos_entry_is_graded"]
        self.assertTrue(f({"hit": "H"}))
        self.assertTrue(f({"hit": "M"}))
        self.assertTrue(f({"graded_on": "2026-12-08"}))
        self.assertFalse(f({"hit": None, "graded_on": None}))
        self.assertFalse(f({}))
        self.assertFalse(f(None))
        self.assertFalse(f("x"))


class RealBackupMergeTests(unittest.TestCase):
    def test_dec09_into_dec14(self):
        cur, b = backup(DEC14), backup(DEC09)
        new, s = H["merge_history_from_backup"](cur, b)
        self.assertEqual(
            oos_summary(new["paper_oos_log"]),
            [("2026-12-04", "down", "M"), ("2026-12-07", "up", "H"),
             ("2026-12-08", "up", None), ("2026-12-11", "down", None)],
        )
        self.assertEqual(
            [d["date"] for d in new["paper_decisions"]],
            ["2026-12-07", "2026-12-08", "2026-12-09", "2026-12-12", "2026-12-14"],
        )
        self.assertEqual(s["oos_added"], 3)
        self.assertEqual(s["oos_graded"], 2)
        self.assertEqual(s["decisions_added"], 3)
        self.assertEqual(len(new["paper_lab_grades"]), 6)
        self.assertTrue(s["changed"])

    def test_then_dec11(self):
        new, _ = H["merge_history_from_backup"](backup(DEC14), backup(DEC09))
        new2, s2 = H["merge_history_from_backup"](new, backup(DEC11))
        self.assertEqual(
            [e["asof"] for e in new2["paper_oos_log"]],
            ["2026-12-04", "2026-12-07", "2026-12-08", "2026-12-10", "2026-12-11"],
        )
        self.assertEqual(
            [d["date"] for d in new2["paper_decisions"]],
            ["2026-12-07", "2026-12-08", "2026-12-09", "2026-12-11", "2026-12-12", "2026-12-14"],
        )
        self.assertEqual(s2["oos_added"], 1)
        self.assertEqual(s2["decisions_added"], 1)

    def test_order_independent(self):
        a, _ = H["merge_history_from_backup"](backup(DEC14), backup(DEC09))
        a, _ = H["merge_history_from_backup"](a, backup(DEC11))
        b, _ = H["merge_history_from_backup"](backup(DEC14), backup(DEC11))
        b, _ = H["merge_history_from_backup"](b, backup(DEC09))
        c, _ = H["merge_history_from_backup"](backup(DEC09), backup(DEC11))
        c, _ = H["merge_history_from_backup"](c, backup(DEC14))
        for key in ("paper_oos_log", "paper_decisions", "paper_lab_grades"):
            self.assertEqual(a[key], b[key], key)
            self.assertEqual(a[key], c[key], key)

    def test_merge_same_file_twice_is_noop(self):
        cur = backup(DEC14)
        once, _ = H["merge_history_from_backup"](cur, backup(DEC09))
        twice, s = H["merge_history_from_backup"](once, backup(DEC09))
        self.assertEqual(once, twice)
        self.assertFalse(s["changed"])
        self_merge, s2 = H["merge_history_from_backup"](cur, cur)
        self.assertEqual(self_merge, cur)
        self.assertFalse(s2["changed"])

    def test_pin_cash_costs_ledger_unchanged(self):
        cur = backup(DEC14)
        before = copy.deepcopy(cur)
        b = backup(DEC09)
        b["paper_seed_lots"] = {"AAPL": 1}
        b["paper_seed_cash"] = 999.0
        b["paper_seed_cost"] = {"AAPL": 1.0}
        b["paper_ledger"] = [{"ID": "P0001"}]
        b["paper_ticket_seq"] = 9
        new, _ = H["merge_history_from_backup"](cur, b)
        for key in PIN_KEYS:
            self.assertEqual(new.get(key), before.get(key), key)
        self.assertEqual(cur, before, "input state must not be mutated")

    def test_schema_stays_v6(self):
        new, _ = H["merge_history_from_backup"](backup(DEC14), backup(DEC09))
        self.assertEqual(new["version"], 6)
        self.assertEqual(set(new.keys()), set(backup(DEC14).keys()))

    def test_persistence_status_before_and_after(self):
        cur = backup(DEC14)
        ps = H["persistence_status"](cur["paper_oos_log"], cur["paper_decisions"])
        self.assertEqual(ps["since"], "2026-12-11")
        self.assertEqual(ps["graded_n"], 0)
        self.assertEqual(ps["oos_n"], 1)
        new, _ = H["merge_history_from_backup"](cur, backup(DEC09))
        new, _ = H["merge_history_from_backup"](new, backup(DEC11))
        ps2 = H["persistence_status"](new["paper_oos_log"], new["paper_decisions"])
        self.assertEqual(ps2["since"], "2026-12-04")
        self.assertEqual(ps2["oos_n"], 5)
        self.assertEqual(ps2["graded_n"], 2)
        self.assertEqual((ps2["hits"], ps2["misses"]), (1, 1))
        self.assertEqual(ps2["pending_n"], 3)
        self.assertEqual(ps2["decisions_n"], 6)
        # Dec 9 session has no stored guess in any surviving backup.
        self.assertEqual(ps2["missing_sessions"], ["2026-12-09"])


class MergeRuleTests(unittest.TestCase):
    def _p(self, asof, guess="up", hit=None, graded_on=None):
        return {"asof": asof, "ticker": "MSFT", "guess": guess, "last_ret_pct": 0.0,
                "graded_on": graded_on, "actual": None, "hit": hit}

    def test_graded_beats_pending_incoming(self):
        out, s = H["merge_oos_logs"]([self._p("2026-12-08")], [self._p("2026-12-08", hit="H", graded_on="2026-12-09")])
        self.assertEqual(out[0]["hit"], "H")
        self.assertEqual(s["upgraded"], 1)

    def test_graded_beats_pending_current(self):
        out, s = H["merge_oos_logs"]([self._p("2026-12-08", hit="M", graded_on="2026-12-09")], [self._p("2026-12-08")])
        self.assertEqual(out[0]["hit"], "M")
        self.assertEqual(s["upgraded"], 0)

    def test_two_graded_keep_current(self):
        cur = self._p("2026-12-08", hit="M", graded_on="2026-12-09")
        inc = self._p("2026-12-08", hit="H", graded_on="2026-12-10")
        out, _ = H["merge_oos_logs"]([cur], [inc])
        self.assertEqual(out[0]["graded_on"], "2026-12-09")

    def test_guess_conflict_keeps_current(self):
        out, s = H["merge_oos_logs"](
            [self._p("2026-12-08", guess="down")],
            [self._p("2026-12-08", guess="up", hit="H", graded_on="2026-12-09")],
        )
        self.assertEqual(out[0]["guess"], "down")
        self.assertIsNone(out[0]["hit"])
        self.assertEqual(s["conflicts"], 1)

    def test_ticker_case_and_key(self):
        a = self._p("2026-12-08")
        b = dict(self._p("2026-12-08"), ticker="msft")
        out, s = H["merge_oos_logs"]([a], [b])
        self.assertEqual(len(out), 1)
        self.assertEqual(s["added"], 0)

    def test_malformed_rows_skipped(self):
        out, s = H["merge_oos_logs"](
            [None, "x", {"ticker": "MSFT"}, self._p("2026-12-08")],
            [42, {"asof": "2026-12-09"}, self._p("2026-12-09")],
        )
        self.assertEqual([e["asof"] for e in out], ["2026-12-08", "2026-12-09"])
        self.assertEqual(s["skipped"], 5)
        new, _ = H["merge_history_from_backup"](
            {"paper_oos_log": "bad", "paper_decisions": None, "paper_lab_grades": {}},
            {"paper_oos_log": None, "paper_decisions": "bad", "paper_lab_grades": None},
        )
        self.assertEqual(new["paper_oos_log"], [])
        self.assertEqual(new["paper_decisions"], [])
        self.assertEqual(new["paper_lab_grades"], [])
        self.assertEqual(H["merge_history_from_backup"](None, None)[0]["paper_oos_log"], [])

    def test_decision_dedupe_exact(self):
        cur = [{"date": "2026-12-12", "line": "Hold A"}]
        inc = [{"date": "2026-12-12", "line": "Hold A"}, {"date": "2026-12-12", "line": "Hold B"},
               {"date": "2026-12-11", "line": "Hold C"}, "bad", {"date": "", "line": ""}]
        out, added = H["merge_decisions"](cur, inc)
        self.assertEqual([(d["date"], d["line"]) for d in out],
                         [("2026-12-11", "Hold C"), ("2026-12-12", "Hold A"), ("2026-12-12", "Hold B")])
        self.assertEqual(added, 2)

    def test_decision_cap_60(self):
        self.assertEqual(H["DECISION_HISTORY_CAP"], 60)
        cur = [{"date": "2026-{0:02d}-{1:02d}".format(1 + i // 28, 1 + i % 28), "line": "L{0}".format(i)}
               for i in range(50)]
        inc = [{"date": "2025-01-{0:02d}".format(1 + i), "line": "OLD{0}".format(i)} for i in range(20)]
        new, s = H["merge_history_from_backup"]({"paper_decisions": cur}, {"paper_decisions": inc})
        self.assertEqual(len(new["paper_decisions"]), 60)
        self.assertEqual(s["decisions_trimmed"], 10)
        self.assertEqual(new["paper_decisions"][-1]["line"], "L49")

    def test_lab_grades_dedupe_full_row(self):
        a = {"Ticker": "AAPL", "Hit": "M"}
        b = {"Ticker": "AAPL", "Hit": "H"}
        out, added = H["merge_lab_grades"]([a], [{"Hit": "M", "Ticker": "AAPL"}, b, None])
        self.assertEqual(out, [a, b])
        self.assertEqual(added, 1)

    def test_persistence_status_empty(self):
        ps = H["persistence_status"]([], [])
        self.assertIsNone(ps["since"])
        self.assertEqual((ps["oos_n"], ps["graded_n"], ps["decisions_n"]), (0, 0, 0))
        self.assertEqual(ps["missing_sessions"], [])
        ps2 = H["persistence_status"](None, None)
        self.assertEqual(ps2["oos_n"], 0)

    def test_missing_sessions_skip_weekend(self):
        # Fri 2026-12-04 to Mon 2026-12-07: no sessions between.
        self.assertEqual(H["_missing_nyse_sessions"](["2026-12-04", "2026-12-07"]), [])
        self.assertEqual(H["_missing_nyse_sessions"](["2026-12-07", "2026-12-10"]), ["2026-12-08", "2026-12-09"])


class SourceTests(unittest.TestCase):
    def test_caption_no_trailing_newline_and_schema(self):
        raw = APP_PATH.read_bytes()
        self.assertFalse(raw.endswith(b"\n"))
        src = raw.decode("utf-8")
        self.assertIn('st.caption("v2.37 • backup clarity • simulation only")', src)
        self.assertIn('"version": 6', src)
        self.assertIn('PINNED_SEED_LOTS = {"AAPL": 21, "MSFT": 15, "JPM": 21, "V": 20, "KO": 83, "BND": 194}', src)
        self.assertIn("hist[-DECISION_HISTORY_CAP:]", src)
        self.assertNotIn("hist[-14:]", src)

    def test_merge_ui_present_and_gated(self):
        src = APP_PATH.read_text(encoding="utf-8")
        self.assertIn('"Merge history from backup"', src)
        self.assertIn('key="paper_backup_merge_confirm"', src)
        self.assertIn("disabled=(not confirm_merge or not _msum[\"changed\"])", src)
        self.assertIn("if do_merge and confirm_merge and _msum[\"changed\"]:", src)
        self.assertIn('"Confirm restore (replace)"', src)
        self.assertIn("**Persistence status — display only**", src)
        self.assertIn("It never changes the pinned seed, ", src)

    def test_helpers_are_pure(self):
        src = APP_PATH.read_text(encoding="utf-8")
        tree = ast.parse(src)
        names = {"oos_entry_is_graded", "merge_oos_logs", "merge_decisions", "merge_lab_grades",
                 "merge_history_from_backup", "persistence_status"}
        bad = ("session_state", "paper_ledger.append", "save_paper_state", "st.")
        found = set()
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in names:
                found.add(node.name)
                text = ast.get_source_segment(src, node)
                for word in bad:
                    self.assertNotIn(word, text, "{0} references {1}".format(node.name, word))
        self.assertEqual(found, names)

    def test_merge_block_never_writes_pin_or_ledger(self):
        src = APP_PATH.read_text(encoding="utf-8")
        start = src.index("if do_merge and confirm_merge")
        block = src[start:src.index("st.rerun()", start)]
        for word in ("paper_seed", "paper_cash", "paper_ledger", "paper_ticket_seq", "apply_pinned_seed"):
            self.assertNotIn(word, block)


if __name__ == "__main__":
    unittest.main()
