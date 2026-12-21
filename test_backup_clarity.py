"""Unit tests for v2.37 backup-clarity helpers (download names, merge guidance).

Helpers are loaded from streamlit_app.py by AST so the Streamlit UI is not run.
"""
from __future__ import annotations

import ast
import copy
import unittest
from datetime import datetime
from pathlib import Path


APP_PATH = Path(__file__).resolve().parent / "streamlit_app.py"

HELPER_NAMES = {
    "oos_log_entry_count",
    "paper_state_backup_filename",
    "backup_saved_at_matches",
    "backup_history_matches",
    "uploaded_backup_looks_like_self",
    "merge_guidance",
    "BACKUP_FILENAME_TZ_LABEL",
    "DIRECT_SPACE_URL",
    "SELF_UPLOAD_WARNING",
    "_backup_saved_at_text",
    "_backup_history_lists",
    "oos_entry_is_graded",
    "_oos_merge_key",
    "merge_oos_logs",
    "merge_decisions",
    "_lab_row_key",
    "merge_lab_grades",
    "merge_history_from_backup",
    "DECISION_HISTORY_CAP",
    "_as_date_str",
}


def load_helpers():
    src = APP_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)
    body = []
    found = set()
    for node in tree.body:
        names = set()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            names = {t.id for t in node.targets if isinstance(t, ast.Name)}
        keep = names & HELPER_NAMES
        if keep:
            body.append(node)
            found |= keep
    missing = HELPER_NAMES - found
    if missing:
        raise RuntimeError("Missing helpers in streamlit_app.py: {0}".format(sorted(missing)))
    ns = {"json": __import__("json"), "datetime": datetime}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(APP_PATH), "exec"), ns)
    return ns


H = load_helpers()


def _oos(asof, guess="up", hit=None):
    return {
        "asof": asof, "ticker": "MSFT", "guess": guess, "last_ret_pct": 0.0,
        "graded_on": None, "actual": None, "hit": hit,
    }


def _state(saved_at, oos=None, decisions=None, labs=None):
    return {
        "saved_at": saved_at,
        "paper_oos_log": list(oos or []),
        "paper_decisions": list(decisions or []),
        "paper_lab_grades": list(labs or []),
    }


class FilenameTests(unittest.TestCase):
    def test_example_name(self):
        when = datetime(2026, 12, 21, 8, 17)
        name = H["paper_state_backup_filename"](6, when)
        self.assertEqual(name, "paper_state_backup_2026-12-21_0817_oos6.json")
        self.assertTrue(name.endswith(".json"))

    def test_same_day_downloads_differ_by_time_and_oos_count(self):
        morning = H["paper_state_backup_filename"](2, datetime(2026, 12, 14, 7, 47))
        later = H["paper_state_backup_filename"](6, datetime(2026, 12, 14, 8, 45))
        self.assertEqual(morning, "paper_state_backup_2026-12-14_0747_oos2.json")
        self.assertEqual(later, "paper_state_backup_2026-12-14_0845_oos6.json")
        self.assertNotEqual(morning, later)

    def test_oos_count_from_log(self):
        self.assertEqual(H["oos_log_entry_count"]({"paper_oos_log": [_oos("2026-12-18")] * 6}), 6)
        self.assertEqual(H["oos_log_entry_count"]({}), 0)
        self.assertEqual(H["oos_log_entry_count"](None), 0)
        self.assertEqual(H["oos_log_entry_count"]({"paper_oos_log": "bad"}), 0)

    def test_bad_oos_count_falls_back_to_zero(self):
        when = datetime(2026, 12, 21, 8, 17)
        self.assertEqual(
            H["paper_state_backup_filename"]("nope", when),
            "paper_state_backup_2026-12-21_0817_oos0.json",
        )
        self.assertEqual(
            H["paper_state_backup_filename"](-3, when),
            "paper_state_backup_2026-12-21_0817_oos0.json",
        )

    def test_pacific_label(self):
        self.assertIn("Pacific", H["BACKUP_FILENAME_TZ_LABEL"])
        self.assertIn("America/Los_Angeles", H["BACKUP_FILENAME_TZ_LABEL"])


class MergeGuidanceTests(unittest.TestCase):
    def test_plain_adds_text(self):
        cur = _state("2026-12-21 16:10:00", oos=[_oos("2026-12-18")])
        older = _state(
            "2026-12-14 15:47:51",
            oos=[_oos("2026-12-11", guess="down"), _oos("2026-12-18")],
            decisions=[{"date": "2026-12-14", "line": "Hold"}],
        )
        _merged, summary = H["merge_history_from_backup"](cur, older)
        guide = H["merge_guidance"](cur, older, summary)
        self.assertTrue(summary["changed"])
        self.assertTrue(guide["adds"])
        self.assertEqual(guide["adds_text"], "This uploaded backup adds history.")
        self.assertFalse(guide["self_upload"])
        self.assertIsNone(guide["warning"])

    def test_plain_nothing_to_add_text(self):
        cur = _state("2026-12-21 16:16:54", oos=[_oos("2026-12-18")])
        older_subset = _state("2026-12-14 15:47:51", oos=[_oos("2026-12-18")])
        _merged, summary = H["merge_history_from_backup"](cur, older_subset)
        guide = H["merge_guidance"](cur, older_subset, summary)
        self.assertFalse(summary["changed"])
        self.assertFalse(guide["adds"])
        self.assertEqual(guide["adds_text"], "This uploaded backup does not add anything.")

    def test_same_saved_at_warns_self_upload(self):
        cur = _state("2026-12-21 16:16:54", oos=[_oos("2026-12-18")])
        uploaded = copy.deepcopy(cur)
        uploaded["paper_oos_log"].append(_oos("2026-12-11", guess="down"))
        _merged, summary = H["merge_history_from_backup"](cur, uploaded)
        guide = H["merge_guidance"](cur, uploaded, summary)
        self.assertTrue(H["backup_saved_at_matches"](cur, uploaded))
        self.assertTrue(guide["self_upload"])
        self.assertEqual(guide["warning"], H["SELF_UPLOAD_WARNING"])
        self.assertIn("latest full-history backup", guide["warning"])

    def test_same_history_and_nothing_to_add_warns_self_upload(self):
        cur = _state(
            "2026-12-21 16:16:54",
            oos=[_oos("2026-12-18")],
            decisions=[{"date": "2026-12-21", "line": "Hold"}],
            labs=[{"Ticker": "AAPL", "Hit": "M"}],
        )
        uploaded = _state(
            "2026-12-21 16:10:00",
            oos=[_oos("2026-12-18")],
            decisions=[{"date": "2026-12-21", "line": "Hold"}],
            labs=[{"Ticker": "AAPL", "Hit": "M"}],
        )
        _merged, summary = H["merge_history_from_backup"](cur, uploaded)
        guide = H["merge_guidance"](cur, uploaded, summary)
        self.assertFalse(summary["changed"])
        self.assertTrue(H["backup_history_matches"](cur, uploaded))
        self.assertFalse(H["backup_saved_at_matches"](cur, uploaded))
        self.assertTrue(guide["self_upload"])
        self.assertEqual(guide["adds_text"], "This uploaded backup does not add anything.")
        self.assertIn("current state uploaded back into itself", guide["warning"])

    def test_partial_history_is_not_self_upload(self):
        current = _state(
            "2026-12-21 16:10:00",
            oos=[_oos("2026-12-11", guess="down"), _oos("2026-12-18")],
        )
        full = _state(
            "2026-12-21 16:16:54",
            oos=[
                _oos("2026-12-04", guess="down", hit="M"),
                _oos("2026-12-11", guess="down"),
                _oos("2026-12-18"),
            ],
        )
        _merged, summary = H["merge_history_from_backup"](current, full)
        guide = H["merge_guidance"](current, full, summary)
        self.assertTrue(summary["changed"])
        self.assertFalse(guide["self_upload"])
        self.assertIsNone(guide["warning"])

    def test_blank_saved_at_does_not_match(self):
        self.assertFalse(H["backup_saved_at_matches"]({"saved_at": ""}, {"saved_at": ""}))
        self.assertFalse(H["backup_saved_at_matches"]({"saved_at": "—"}, {"saved_at": "—"}))
        self.assertFalse(H["backup_saved_at_matches"]({}, {}))


class SourceTests(unittest.TestCase):
    def test_caption_version_filename_and_no_trailing_newline(self):
        raw = APP_PATH.read_bytes()
        self.assertFalse(raw.endswith(b"\n"))
        src = raw.decode("utf-8")
        self.assertIn('st.caption("v2.37 • backup clarity • simulation only")', src)
        self.assertIn('page_title="AI Portfolio Manager v2.37"', src)
        self.assertIn("AI Investment Portfolio Manager v2.37", src)
        self.assertIn("paper_state_backup_filename(oos_log_entry_count(_backup_blob), pacific_now())", src)
        self.assertNotIn('paper_state_backup_{0}.json".format(datetime.now().strftime("%Y-%m-%d"))', src)
        self.assertIn('"version": 6', src)
        self.assertIn('PINNED_SEED_LOTS = {"AAPL": 21, "MSFT": 15, "JPM": 21, "V": 20, "KO": 83, "BND": 194}', src)
        self.assertIn("Educational simulation only — not financial advice.", src)

    def test_merge_guidance_and_direct_link_in_expander(self):
        src = APP_PATH.read_text(encoding="utf-8")
        self.assertIn("merge_guidance(current_backup_snapshot(), data, _msum)", src)
        self.assertIn('st.write(_guide["adds_text"])', src)
        self.assertIn('st.warning(_guide["warning"])', src)
        self.assertIn(H["DIRECT_SPACE_URL"], src)
        self.assertIn("uploads inside the ", src)
        self.assertIn("huggingface.co page can fail with a 403 in Safari.", src)
        self.assertIn('key="paper_backup_merge_confirm"', src)
        self.assertIn("disabled=(not confirm_merge or not _msum[\"changed\"])", src)
        self.assertIn("if do_merge and confirm_merge and _msum[\"changed\"]:", src)
        self.assertIn('"Confirm restore (replace)"', src)

    def test_helpers_are_pure(self):
        src = APP_PATH.read_text(encoding="utf-8")
        tree = ast.parse(src)
        names = {
            "oos_log_entry_count", "paper_state_backup_filename",
            "backup_saved_at_matches", "backup_history_matches",
            "uploaded_backup_looks_like_self", "merge_guidance",
        }
        bad = ("session_state", "save_paper_state", "st.", "paper_ledger.append")
        found = set()
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in names:
                found.add(node.name)
                text = ast.get_source_segment(src, node)
                for word in bad:
                    self.assertNotIn(word, text, "{0} references {1}".format(node.name, word))
        self.assertEqual(found, names)


if __name__ == "__main__":
    unittest.main()
