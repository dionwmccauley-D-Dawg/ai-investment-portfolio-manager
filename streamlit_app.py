import streamlit as st
import pandas as pd
import numpy as np
import json
import re
import yfinance as yf
from pypfopt import EfficientFrontier, risk_models, expected_returns, objective_functions
from pypfopt.discrete_allocation import DiscreteAllocation, get_latest_prices
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from pathlib import Path
import plotly.graph_objects as go
import warnings
import joblib
import time

warnings.filterwarnings("ignore")

st.set_page_config(page_title="AI Portfolio Manager v2.37", layout="wide", page_icon="🤖")
st.title("🤖 AI Investment Portfolio Manager v2.37")
st.markdown("""
**Educational simulation only — not financial advice.**  
This app does **not** place trades. Past performance does not guarantee future results.  
Consult a licensed advisor before investing.
""")

if "prices" not in st.session_state:
    st.session_state.prices = None
    st.session_state.benchmark = None
    st.session_state.last_tickers = None
    st.session_state.last_backtest_years = None
    st.session_state.last_force_demo = None
    st.session_state.data_source = "None"
    st.session_state.load_message = ""
    st.session_state.status_shown = False
    st.session_state.benchmark_source = "None"
    st.session_state.dropped_tickers = []
if "force_demo" not in st.session_state:
    st.session_state.force_demo = False
if "use_override" not in st.session_state:
    st.session_state.use_override = False
if "paper_ledger" not in st.session_state:
    st.session_state.paper_ledger = []
if "paper_ticket_seq" not in st.session_state:
    st.session_state.paper_ticket_seq = 1
if "paper_cash" not in st.session_state:
    st.session_state.paper_cash = None
if "paper_seed_cost" not in st.session_state:
    st.session_state.paper_seed_cost = {}
if "paper_cost_fp" not in st.session_state:
    st.session_state.paper_cost_fp = None
if "paper_state_loaded" not in st.session_state:
    st.session_state.paper_state_loaded = False
if "paper_seed_lots" not in st.session_state:
    st.session_state.paper_seed_lots = {}
if "paper_seed_cash" not in st.session_state:
    st.session_state.paper_seed_cash = None
if "paper_decisions" not in st.session_state:
    st.session_state.paper_decisions = []
if "paper_seed_asof" not in st.session_state:
    st.session_state.paper_seed_asof = None
if "paper_lab_grades" not in st.session_state:
    st.session_state.paper_lab_grades = []
if "paper_oos_log" not in st.session_state:
    st.session_state.paper_oos_log = []
if "refresh_done_this_session" not in st.session_state:
    st.session_state.refresh_done_this_session = False
if "backup_downloaded_this_session" not in st.session_state:
    st.session_state.backup_downloaded_this_session = False
if "last_refresh_at" not in st.session_state:
    st.session_state.last_refresh_at = None
if "refresh_clicks_this_session" not in st.session_state:
    st.session_state.refresh_clicks_this_session = 0


PAPER_STATE_PATH = Path(__file__).resolve().parent / "paper_state.json"


def _json_num(v):
    if v is None:
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return None if not np.isfinite(x) else x


def paper_state_blob():
    ledger = []
    for row in st.session_state.get("paper_ledger") or []:
        item = dict(row)
        item["Fill px"] = _json_num(item.get("Fill px"))
        item["Notional $"] = _json_num(item.get("Notional $"))
        item["Shares"] = int(item.get("Shares") or 0)
        ledger.append(item)
    cost = {}
    for k, v in (st.session_state.get("paper_seed_cost") or {}).items():
        n = _json_num(v)
        if n is not None:
            cost[str(k)] = n
    lots = {str(k): int(v) for k, v in (st.session_state.get("paper_seed_lots") or {}).items()}
    seed_cash = _json_num(st.session_state.get("paper_seed_cash"))
    blob = {
        "version": 6,
        "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "paper_ledger": ledger,
        "paper_ticket_seq": int(st.session_state.get("paper_ticket_seq") or 1),
        "paper_seed_cost": cost,
        "paper_cost_fp": st.session_state.get("paper_cost_fp"),
        "paper_seed_lots": lots,
        "paper_seed_cash": seed_cash,
        "paper_seed_asof": st.session_state.get("paper_seed_asof"),
        "paper_decisions": list(st.session_state.get("paper_decisions") or []),
        "paper_lab_grades": list(st.session_state.get("paper_lab_grades") or []),
        "paper_oos_log": list(st.session_state.get("paper_oos_log") or []),
    }
    last_refresh_at = st.session_state.get("last_refresh_at")
    if last_refresh_at:
        blob["last_refresh_at"] = str(last_refresh_at)
    return blob


def save_paper_state():
    try:
        PAPER_STATE_PATH.write_text(json.dumps(paper_state_blob(), default=list), encoding="utf-8")
        return True
    except Exception:
        return False


def parse_paper_state(raw):
    if isinstance(raw, (bytes, bytearray)):
        data = json.loads(raw.decode("utf-8"))
    elif isinstance(raw, str):
        data = json.loads(raw)
    elif isinstance(raw, dict):
        data = raw
    else:
        return None
    if not isinstance(data, dict):
        return None
    ledger = []
    for row in data.get("paper_ledger") or []:
        if not isinstance(row, dict):
            continue
        px = _json_num(row.get("Fill px"))
        ledger.append({
            "ID": str(row.get("ID") or ""),
            "Time": str(row.get("Time") or ""),
            "Side": str(row.get("Side") or ""),
            "Ticker": str(row.get("Ticker") or ""),
            "Shares": int(row.get("Shares") or 0),
            "Notional $": _json_num(row.get("Notional $")) or 0.0,
            "Fill px": np.nan if px is None else px,
            "Status": str(row.get("Status") or "RECORDED — paper"),
        })
    cost = {}
    for k, v in (data.get("paper_seed_cost") or {}).items():
        n = _json_num(v)
        if n is not None:
            cost[str(k)] = n
    fp = data.get("paper_cost_fp")
    if isinstance(fp, list):
        fp = tuple(tuple(x) if isinstance(x, list) else x for x in fp)
    seq = int(data.get("paper_ticket_seq") or 1)
    lots = {}
    for k, v in (data.get("paper_seed_lots") or {}).items():
        try:
            lots[str(k)] = int(v)
        except (TypeError, ValueError):
            continue
    seed_cash = _json_num(data.get("paper_seed_cash"))
    decisions = []
    for row in data.get("paper_decisions") or []:
        if not isinstance(row, dict):
            continue
        day = str(row.get("date") or "")
        line = str(row.get("line") or "")
        if day or line:
            decisions.append({"date": day, "line": line})
    asof = data.get("paper_seed_asof")
    asof = str(asof) if asof else None
    grades = []
    for row in data.get("paper_lab_grades") or []:
        if isinstance(row, dict):
            grades.append(row)
    oos_log = []
    for row in data.get("paper_oos_log") or []:
        if isinstance(row, dict):
            oos_log.append(row)
    return ledger, max(seq, 1), cost, fp, lots, seed_cash, decisions, asof, grades, oos_log


def apply_paper_state(parsed, replace_all=False, protect_pin=False):
    if not parsed:
        return False
    ledger = parsed[0]
    seq = parsed[1]
    cost = parsed[2]
    fp = parsed[3]
    lots = parsed[4] if len(parsed) > 4 else {}
    seed_cash = parsed[5] if len(parsed) > 5 else None
    decisions = parsed[6] if len(parsed) > 6 else []
    asof = parsed[7] if len(parsed) > 7 else None
    grades = parsed[8] if len(parsed) > 8 else []
    oos_log = parsed[9] if len(parsed) > 9 else []
    st.session_state.paper_ledger = ledger
    st.session_state.paper_ticket_seq = seq
    if not protect_pin:
        if cost:
            st.session_state.paper_seed_cost = cost
        if fp is not None:
            st.session_state.paper_cost_fp = fp
        if lots:
            st.session_state.paper_seed_lots = lots
        if seed_cash is not None:
            st.session_state.paper_seed_cash = seed_cash
        if asof:
            st.session_state.paper_seed_asof = asof
    if decisions or replace_all:
        st.session_state.paper_decisions = decisions
    if grades or replace_all:
        st.session_state.paper_lab_grades = grades
    if oos_log or replace_all:
        st.session_state.paper_oos_log = oos_log
    return True



def _norm_fp(fp):
    if fp is None:
        return None
    if isinstance(fp, list):
        return tuple(_norm_fp(x) if isinstance(x, (list, tuple)) else x for x in fp)
    if isinstance(fp, tuple):
        return tuple(_norm_fp(x) if isinstance(x, (list, tuple)) else x for x in fp)
    return fp


def load_paper_state_from_disk():
    try:
        if not PAPER_STATE_PATH.exists():
            return None
        return parse_paper_state(PAPER_STATE_PATH.read_text(encoding="utf-8"))
    except Exception:
        return None


PAPER_BACKUP_SIGNAL_KEYS = (
    "paper_ledger", "paper_decisions", "paper_lab_grades",
    "paper_oos_log", "paper_seed_lots", "paper_ticket_seq",
)
PAPER_BACKUP_LIST_KEYS = (
    "paper_ledger", "paper_decisions", "paper_lab_grades", "paper_oos_log",
)
PAPER_BACKUP_DICT_KEYS = ("paper_seed_cost", "paper_seed_lots")


def load_backup_saved_at():
    try:
        if not PAPER_STATE_PATH.exists():
            return None
        data = json.loads(PAPER_STATE_PATH.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            ts = data.get("saved_at")
            if ts:
                return str(ts)
    except Exception:
        return None
    return None


def backup_counts(data):
    data = data or {}
    ledger = data.get("paper_ledger") or []
    decisions = data.get("paper_decisions") or []
    grades = data.get("paper_lab_grades") or []
    oos = data.get("paper_oos_log") or []
    graded = [e for e in oos if isinstance(e, dict) and e.get("hit") in ("H", "M")]
    lots = data.get("paper_seed_lots") or {}
    if isinstance(lots, dict) and lots:
        lots_txt = ", ".join("{0} {1}".format(k, lots[k]) for k in lots)
    else:
        lots_txt = "—"
    return {
        "saved_at": str(data.get("saved_at") or "—"),
        "version": data.get("version", "—"),
        "ledger_n": len(ledger) if isinstance(ledger, list) else 0,
        "decisions_n": len(decisions) if isinstance(decisions, list) else 0,
        "grades_n": len(grades) if isinstance(grades, list) else 0,
        "oos_n": len(oos) if isinstance(oos, list) else 0,
        "oos_graded_n": len(graded),
        "lots_txt": lots_txt,
        "seed_asof": str(data.get("paper_seed_asof") or "—"),
        "seed_cash": data.get("paper_seed_cash"),
        "ticket_seq": data.get("paper_ticket_seq"),
    }


def current_backup_snapshot():
    blob = paper_state_blob()
    disk_ts = load_backup_saved_at()
    if disk_ts:
        blob["saved_at"] = disk_ts
    return blob


def validate_paper_backup(raw):
    errors = []
    data = None
    try:
        if isinstance(raw, (bytes, bytearray)):
            data = json.loads(raw.decode("utf-8"))
        elif isinstance(raw, str):
            data = json.loads(raw)
        elif isinstance(raw, dict):
            data = raw
        else:
            errors.append("File is not JSON text.")
            return False, errors, None, None
    except Exception:
        return False, ["File is not valid JSON."], None, None
    if not isinstance(data, dict):
        return False, ["Backup must be a JSON object."], None, None
    if not any(k in data for k in PAPER_BACKUP_SIGNAL_KEYS):
        errors.append("This JSON is not a paper book backup (missing paper_ledger / history keys).")
    for k in PAPER_BACKUP_LIST_KEYS:
        if k in data and data[k] is not None and not isinstance(data[k], list):
            errors.append("{0} must be a list.".format(k))
    for k in PAPER_BACKUP_DICT_KEYS:
        if k in data and data[k] is not None and not isinstance(data[k], dict):
            errors.append("{0} must be an object.".format(k))
    if "version" in data and data["version"] is not None:
        try:
            int(data["version"])
        except (TypeError, ValueError):
            errors.append("version must be a number.")
    if "paper_ticket_seq" in data and data["paper_ticket_seq"] is not None:
        try:
            int(data["paper_ticket_seq"])
        except (TypeError, ValueError):
            errors.append("paper_ticket_seq must be a number.")
    if errors:
        return False, errors, data, None
    parsed = parse_paper_state(data)
    if parsed is None:
        return False, ["Backup could not be parsed."], data, None
    return True, [], data, parsed


VOL_TARGETS = {"Low": 0.10, "Medium": 0.15, "High": 0.25}
L2_GAMMA = 0.5
BND_BOUNDS = {"Low": (0.40, 0.80), "Medium": (0.15, 0.40), "High": (0.00, 0.15)}
OTHER_BOUNDS = {"Low": (0.00, 0.30), "Medium": (0.00, 0.40), "High": (0.00, 0.55)}
CONC_WARN = 0.35

PINNED_SEED_TICKERS = ("AAPL", "MSFT", "JPM", "V", "KO", "BND")
PINNED_SEED_LOTS = {"AAPL": 21, "MSFT": 15, "JPM": 21, "V": 20, "KO": 83, "BND": 194}
PINNED_SEED_COST = {
    "AAPL": 337.02, "MSFT": 500.59, "JPM": 337.53,
    "V": 361.52, "KO": 88.09, "BND": 70.81,
}
PINNED_SEED_CASH = 47.0
PINNED_SEED_ASOF = "2026-09-23"
PINNED_SEED_CAPITAL = 50000.0
PINNED_SEED_RISK = "Medium"

PINNED_LAB_ASOF = "2026-10-01"
PINNED_LAB_GUESSES = {
    "AAPL": "down", "MSFT": "down", "JPM": "up",
    "V": "up", "KO": "up", "BND": "up",
}
PINNED_LAB_SCORE = [
    {"Call": 1, "Guess as of": "2026-09-29", "Graded on": "2026-10-01", "Window": "two-session", "Hits": 3, "Misses": 3},
    {"Call": 2, "Guess as of": "2026-10-01", "Graded on": "2026-10-02", "Window": "next session", "Hits": 1, "Misses": 5},
]




def pin_applies(risk, esg, use_override, capital, ticker_list):
    if use_override or bool(esg):
        return False
    if str(risk) != PINNED_SEED_RISK:
        return False
    if abs(float(capital) - PINNED_SEED_CAPITAL) > 0.5:
        return False
    got = tuple(str(t).upper() for t in ticker_list)
    return got == PINNED_SEED_TICKERS


def apply_pinned_seed():
    st.session_state.paper_seed_lots = dict(PINNED_SEED_LOTS)
    st.session_state.paper_seed_cost = dict(PINNED_SEED_COST)
    st.session_state.paper_seed_cash = float(PINNED_SEED_CASH)
    st.session_state.paper_seed_asof = PINNED_SEED_ASOF



def apply_optional_backup_fields(data):
    if not isinstance(data, dict):
        return
    ts = data.get("last_refresh_at")
    if isinstance(ts, str) and ts.strip():
        st.session_state.last_refresh_at = ts.strip()


# v2.36: history merge from backups. Pure helpers; only add OOS log, decision history and
# lab grades (all scored-only / display-only). Never touch the pin, cash, costs, ledger or tickets.
DECISION_HISTORY_CAP = 60


def oos_entry_is_graded(e):
    """True when an OOS log entry already carries a grade (hit H/M or graded_on set)."""
    if not isinstance(e, dict):
        return False
    return e.get("hit") in ("H", "M") or bool(e.get("graded_on"))


def _oos_merge_key(e):
    if not isinstance(e, dict):
        return None
    asof = _as_date_str(e.get("asof"))
    ticker = str(e.get("ticker") or "").strip().upper()
    if not asof or not ticker:
        return None
    return (asof, ticker)


def merge_oos_logs(current, incoming):
    """Union two OOS logs, deduped by (asof, ticker).

    A graded copy wins over a pending one. If both are graded, or both pending, the current
    copy is kept. If the stored guesses differ for the same key, the current copy is kept and
    the key is counted as a conflict (a guess is never rewritten). Malformed rows are skipped.
    Returns (merged_sorted_by_asof, stats). Inputs are not mutated.
    """
    stats = {"added": 0, "upgraded": 0, "conflicts": 0, "skipped": 0}
    merged = {}
    order = []
    for e in current if isinstance(current, list) else []:
        key = _oos_merge_key(e)
        if key is None:
            stats["skipped"] += 1
            continue
        if key not in merged:
            merged[key] = dict(e)
            order.append(key)
    for e in incoming if isinstance(incoming, list) else []:
        key = _oos_merge_key(e)
        if key is None:
            stats["skipped"] += 1
            continue
        if key not in merged:
            merged[key] = dict(e)
            order.append(key)
            stats["added"] += 1
            continue
        cur = merged[key]
        if str(cur.get("guess") or "") != str(e.get("guess") or ""):
            stats["conflicts"] += 1
            continue
        if not oos_entry_is_graded(cur) and oos_entry_is_graded(e):
            merged[key] = dict(e)
            stats["upgraded"] += 1
    out = [merged[k] for k in sorted(order, key=lambda k: (k[0], k[1]))]
    return out, stats


def merge_decisions(current, incoming):
    """Union two decision histories, deduped by exact (date, line). Sorted by date, stable.

    Returns (merged, added_count). Inputs are not mutated.
    """
    seen = set()
    out = []
    added = 0
    for source, rows in (("cur", current), ("inc", incoming)):
        for row in rows if isinstance(rows, list) else []:
            if not isinstance(row, dict):
                continue
            day = str(row.get("date") or "")
            line = str(row.get("line") or "")
            if not day and not line:
                continue
            key = (day, line)
            if key in seen:
                continue
            seen.add(key)
            out.append({"date": day, "line": line})
            if source == "inc":
                added += 1
    out = sorted(out, key=lambda r: r["date"])
    return out, added


def _lab_row_key(row):
    try:
        return json.dumps(row, sort_keys=True, default=str)
    except Exception:
        return repr(sorted((str(k), str(v)) for k, v in row.items()))


def merge_lab_grades(current, incoming):
    """Union two scored-only lab grade lists, deduped on the full row. Returns (merged, added)."""
    seen = set()
    out = []
    added = 0
    for source, rows in (("cur", current), ("inc", incoming)):
        for row in rows if isinstance(rows, list) else []:
            if not isinstance(row, dict):
                continue
            key = _lab_row_key(row)
            if key in seen:
                continue
            seen.add(key)
            out.append(dict(row))
            if source == "inc":
                added += 1
    return out, added


def merge_history_from_backup(current, backup):
    """Merge history lists from a backup into the current state view.

    Only paper_oos_log, paper_decisions and paper_lab_grades change. Ledger, seed lots, seed
    cost, cash, cost fingerprint, seed as-of and ticket sequence are copied through unchanged.
    Decision history is trimmed to the newest DECISION_HISTORY_CAP entries.
    Returns (new_state, summary).
    """
    current = current if isinstance(current, dict) else {}
    backup = backup if isinstance(backup, dict) else {}
    oos, oos_stats = merge_oos_logs(current.get("paper_oos_log"), backup.get("paper_oos_log"))
    decisions, dec_added = merge_decisions(current.get("paper_decisions"), backup.get("paper_decisions"))
    trimmed = max(0, len(decisions) - DECISION_HISTORY_CAP)
    decisions = decisions[-DECISION_HISTORY_CAP:]
    labs, lab_added = merge_lab_grades(current.get("paper_lab_grades"), backup.get("paper_lab_grades"))
    new_state = dict(current)
    new_state["paper_oos_log"] = oos
    new_state["paper_decisions"] = decisions
    new_state["paper_lab_grades"] = labs
    graded = [e for e in oos if oos_entry_is_graded(e)]
    summary = {
        "oos_added": oos_stats["added"],
        "oos_upgraded": oos_stats["upgraded"],
        "oos_conflicts": oos_stats["conflicts"],
        "oos_total": len(oos),
        "oos_graded": len(graded),
        "decisions_added": dec_added,
        "decisions_total": len(decisions),
        "decisions_trimmed": trimmed,
        "lab_added": lab_added,
        "lab_total": len(labs),
    }
    summary["changed"] = bool(
        oos_stats["added"] or oos_stats["upgraded"] or dec_added or lab_added
    )
    return new_state, summary


def _missing_nyse_sessions(asofs):
    """NYSE sessions strictly between the first and last stored asof that have no stored guess."""
    days = sorted({d for d in (_as_date_str(a) for a in asofs) if d})
    if len(days) < 2:
        return []
    have = set(days)
    try:
        cursor = datetime.strptime(days[0], "%Y-%m-%d")
        end = datetime.strptime(days[-1], "%Y-%m-%d")
    except (TypeError, ValueError):
        return []
    missing = []
    guard = 0
    cursor = cursor + timedelta(days=1)
    while cursor < end and guard < 4000:
        label = cursor.strftime("%Y-%m-%d")
        if is_nyse_trading_day(cursor) and label not in have:
            missing.append(label)
        cursor = cursor + timedelta(days=1)
        guard += 1
    return missing


def persistence_status(oos_log, decisions):
    """Display-only summary of how much history the current state holds."""
    oos = [e for e in (oos_log if isinstance(oos_log, list) else []) if _oos_merge_key(e) is not None]
    dec = [d for d in (decisions if isinstance(decisions, list) else []) if isinstance(d, dict)]
    oos_days = sorted(_as_date_str(e.get("asof")) for e in oos)
    dec_days = sorted(str(d.get("date")) for d in dec if d.get("date"))
    starts = [d for d in ([oos_days[0]] if oos_days else []) + ([dec_days[0]] if dec_days else []) if d]
    graded = [e for e in oos if oos_entry_is_graded(e)]
    hits = sum(1 for e in graded if e.get("hit") == "H")
    misses = sum(1 for e in graded if e.get("hit") == "M")
    return {
        "since": min(starts) if starts else None,
        "oos_since": oos_days[0] if oos_days else None,
        "decisions_since": dec_days[0] if dec_days else None,
        "oos_n": len(oos),
        "graded_n": len(graded),
        "pending_n": len(oos) - len(graded),
        "hits": hits,
        "misses": misses,
        "decisions_n": len(dec),
        "missing_sessions": _missing_nyse_sessions(oos_days),
    }


# v2.37: backup clarity. Display-only helpers for download names and merge guidance.
# Never change merge, restore, or save semantics.
BACKUP_FILENAME_TZ_LABEL = "Pacific time (America/Los_Angeles)"
DIRECT_SPACE_URL = "https://dion-portfolio-v3-portfolio-manager-v1.hf.space"
SELF_UPLOAD_WARNING = (
    "This uploaded file looks like the current state uploaded back into itself. "
    "Use the latest full-history backup instead."
)


def oos_log_entry_count(data):
    """Number of MSFT OOS log entries in a paper-state dict. Display-only."""
    data = data if isinstance(data, dict) else {}
    oos = data.get("paper_oos_log") or []
    return len(oos) if isinstance(oos, list) else 0


def paper_state_backup_filename(oos_n=0, when=None):
    """Distinct download name: date, HHMM, and OOS count. Pass Pacific `when` from the UI.

    Example: paper_state_backup_2026-12-21_0817_oos6.json
    """
    try:
        n = int(oos_n)
    except (TypeError, ValueError):
        n = 0
    if n < 0:
        n = 0
    stamp = when if when is not None else datetime.now()
    try:
        day = stamp.strftime("%Y-%m-%d")
        hm = stamp.strftime("%H%M")
    except Exception:
        day = "unknown"
        hm = "0000"
    return "paper_state_backup_{0}_{1}_oos{2}.json".format(day, hm, n)


def _backup_saved_at_text(data):
    data = data if isinstance(data, dict) else {}
    ts = str(data.get("saved_at") or "").strip()
    if not ts or ts == "—":
        return ""
    return ts


def _backup_history_lists(data):
    data = data if isinstance(data, dict) else {}
    oos = data.get("paper_oos_log") if isinstance(data.get("paper_oos_log"), list) else []
    decisions = data.get("paper_decisions") if isinstance(data.get("paper_decisions"), list) else []
    labs = data.get("paper_lab_grades") if isinstance(data.get("paper_lab_grades"), list) else []
    return list(oos), list(decisions), list(labs)


def backup_saved_at_matches(current, backup):
    """True when both sides have the same non-empty saved_at stamp."""
    left = _backup_saved_at_text(current)
    right = _backup_saved_at_text(backup)
    return bool(left and right and left == right)


def backup_history_matches(current, backup):
    """True when OOS log, decision history, and lab grades are the same lists."""
    return _backup_history_lists(current) == _backup_history_lists(backup)


def uploaded_backup_looks_like_self(current, backup, merge_summary=None):
    """True when the upload looks like the current state written back into itself."""
    if backup_saved_at_matches(current, backup):
        return True
    changed = bool((merge_summary or {}).get("changed"))
    return backup_history_matches(current, backup) and not changed


def merge_guidance(current, backup, merge_summary=None):
    """Plain merge guidance for the backup expander. Display-only."""
    adds = bool((merge_summary or {}).get("changed"))
    self_upload = uploaded_backup_looks_like_self(current, backup, merge_summary)
    if adds:
        adds_text = "This uploaded backup adds history."
    else:
        adds_text = "This uploaded backup does not add anything."
    warning = SELF_UPLOAD_WARNING if self_upload else None
    return {
        "adds": adds,
        "adds_text": adds_text,
        "self_upload": self_upload,
        "warning": warning,
    }


if not st.session_state.paper_state_loaded:
    parsed = load_paper_state_from_disk()
    if parsed:
        apply_paper_state(parsed)
        try:
            if PAPER_STATE_PATH.exists():
                raw = json.loads(PAPER_STATE_PATH.read_text(encoding="utf-8"))
                apply_optional_backup_fields(raw)
        except Exception:
            pass
    st.session_state.paper_state_loaded = True

with st.sidebar:
    st.header("Portfolio Setup")
    initial_capital = st.number_input("Initial Capital ($)", min_value=1000, value=50000, step=1000)
    risk_level = st.select_slider("Risk Tolerance", ["Low", "Medium", "High"], "Medium")
    esg_toggle = st.checkbox("ESG Focus (exclude non-sustainable)", False)
    force_demo = st.checkbox("Force Demo Mode", value=st.session_state.force_demo, key="force_demo_cb")
    st.session_state.force_demo = force_demo
    tickers_input = st.text_input("Tickers (comma-separated)", "AAPL,MSFT,JPM,V,KO,BND")
    tickers = [t.strip().upper() for t in tickers_input.split(",") if t.strip()]
    backtest_years = st.slider("Backtest Years", 1, 10, 3)
    trans_cost_pct = st.slider("Transaction Cost (%)", 0.0, 0.5, 0.20) / 100
    rebalance_mode = st.selectbox("Rebalance Mode", ["Quarterly", "Threshold", "Hybrid"], index=2)
    threshold_pct = st.slider("Threshold Deviation (%)", 1, 20, 5) / 100 if rebalance_mode != "Quarterly" else 0.05
    dd_alert_pct = st.slider("Drawdown alert (%)", 5, 25, 8)
    stop_loss_pct = st.slider("Paper stop-loss (%)", 8, 30, 15)
    st.markdown("---")
    if st.button("🔄 Refresh / Clear Cache", use_container_width=True):
        st.session_state.prices = None
        st.session_state.benchmark = None
        st.session_state.data_source = "None"
        st.session_state.last_force_demo = None
        st.session_state.load_message = ""
        st.session_state.status_shown = False
        st.session_state.dropped_tickers = []
        st.session_state.refresh_done_this_session = True
        st.session_state.refresh_clicks_this_session = int(
            st.session_state.get("refresh_clicks_this_session") or 0
        ) + 1
        st.session_state.backup_downloaded_this_session = False
        try:
            st.session_state.last_refresh_at = datetime.now(
                ZoneInfo("America/Los_Angeles")
            ).strftime("%Y-%m-%d %H:%M:%S %Z")
        except Exception:
            st.session_state.last_refresh_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        save_paper_state()
        st.cache_data.clear()
        st.rerun()
    st.caption("Low: 40–80% BND. High: BND cap 15%.")
    _saved_at = load_backup_saved_at()
    if _saved_at:
        st.caption("Paper state last saved: {0}.".format(_saved_at))
    else:
        st.caption("No paper_state.json on this Space yet.")
    st.caption("Download your backup after each Refresh. The Space disk is temporary and can wipe this file on restart.")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Build Portfolio", "Backtest", "Sensitivity Analysis", "Live Insights", "Monitoring & Safeguards"
])

def risk_bounds(ticker_list, risk):
    if "BND" not in ticker_list:
        return (0.0, 1.0)
    lo_b, hi_b = BND_BOUNDS[risk]
    lo_o, hi_o = OTHER_BOUNDS[risk]
    return {t: ((lo_b, hi_b) if t == "BND" else (lo_o, hi_o)) for t in ticker_list}

def portfolio_vol(weight_map, cov):
    cols = list(cov.columns)
    w = pd.Series(weight_map).reindex(cols).fillna(0.0).astype(float)
    if w.sum() <= 0:
        return np.nan
    w = w / w.sum()
    try:
        mat = cov.loc[cols, cols].values
        vol = float(np.sqrt(max(float(w.values @ mat @ w.values), 0.0)))
        if not np.isfinite(vol) or vol > 1.5:
            return np.nan
        return vol
    except Exception:
        return np.nan


def _normalized_vol_weights(weight_map, cov):
    """Same weight normalization as portfolio_vol: cov columns only, then rescale to 1."""
    cols = list(cov.columns)
    w = pd.Series(weight_map).reindex(cols).fillna(0.0).astype(float)
    if w.sum() <= 0:
        return w, False
    return w / w.sum(), True


def risk_contributions(weight_map, cov):
    """Euler risk contributions in the same units as estimated book vol.

    RC_i = w_i * (Sigma w)_i / sigma_p, where w and Sigma are those used by
    portfolio_vol (target/optimizer mix, covariance already annualized).
    Sum of RC_i equals sigma_p when sigma_p is finite and positive.
    Cash is not in the covariance, so it is omitted here (contribution 0).
    A zero-variance name contributes 0 when (Sigma w)_i is 0. If book vol
    itself is 0, contributions are 0 when every marginal is 0, otherwise NaN.
    """
    sigma_p = portfolio_vol(weight_map, cov)
    cols = list(cov.columns)
    w, ok = _normalized_vol_weights(weight_map, cov)
    empty = pd.Series(np.nan, index=cols)
    if (not ok) or (sigma_p is None) or (not np.isfinite(sigma_p)):
        return empty, sigma_p
    try:
        mat = np.asarray(cov.loc[cols, cols].astype(float).values, dtype=float)
        sigma_w = mat @ w.values
        raw = w.values * sigma_w
        if sigma_p <= 1e-12:
            if np.allclose(raw, 0.0, atol=1e-12):
                return pd.Series(0.0, index=cols), float(sigma_p)
            return empty, sigma_p
        contrib = raw / sigma_p
        return pd.Series(contrib, index=cols), float(sigma_p)
    except Exception:
        return empty, sigma_p


def pnl_contributions(pos_df, paper_unreal, include_cash=False):
    """Per-holding Unreal P&L taken from the existing paper book.

    Uses pos_df['Unreal $'] so the total matches the app's Unreal P&L
    (shares x (last price - average cost); average cost is the pinned
    cost when there are no fills). Cash contributes 0.
    """
    rows = []
    if pos_df is not None and not getattr(pos_df, "empty", True) and "Ticker" in pos_df.columns:
        for _, row in pos_df.iterrows():
            u = row.get("Unreal $")
            u = float(u) if u is not None and np.isfinite(u) else np.nan
            rows.append({"Ticker": str(row["Ticker"]), "Unreal $": u})
    if include_cash:
        rows.append({"Ticker": "Cash", "Unreal $": 0.0})
    if not rows:
        return pd.DataFrame(columns=["Ticker", "Unreal $", "Unreal share %"])
    out = pd.DataFrame(rows)
    total = float(paper_unreal) if paper_unreal is not None and np.isfinite(paper_unreal) else np.nan
    if np.isfinite(total) and abs(total) > 1e-12:
        out["Unreal share %"] = [
            (float(x) / total * 100.0) if np.isfinite(x) else np.nan
            for x in out["Unreal $"]
        ]
    else:
        out["Unreal share %"] = np.nan
    return out


def build_attribution_table(
    pos_df,
    paper_unreal,
    paper_nav,
    weight_map,
    cov,
    show_cash=0.0,
    include_cash=False,
    threshold_pct=0.05,
):
    """Weight, drift, Unreal P&L, and risk contribution by holding.

    Drift is the same as paper_plan_from_book: current % of paper NAV
    minus target % from weight_map. Risk contributions use the same
    target/optimizer weights and covariance as estimated book vol, so
    they sum to that displayed figure (not to a second, drifted-book vol).
    """
    nav = float(paper_nav) if paper_nav is not None and np.isfinite(paper_nav) else 0.0
    rc, sigma_p = risk_contributions(weight_map, cov)
    pnl = pnl_contributions(pos_df, paper_unreal, include_cash=include_cash)

    names = []
    pos_map = {}
    if pos_df is not None and not getattr(pos_df, "empty", True) and "Ticker" in pos_df.columns:
        for _, row in pos_df.iterrows():
            t = str(row["Ticker"])
            if t not in pos_map:
                names.append(t)
            pos_map[t] = row
    for t, w in (weight_map or {}).items():
        if float(w) > 0 and str(t) not in pos_map and str(t) not in names:
            names.append(str(t))
    if include_cash and "Cash" not in names:
        names.append("Cash")

    pnl_map = {}
    if pnl is not None and not pnl.empty:
        for _, row in pnl.iterrows():
            pnl_map[str(row["Ticker"])] = row

    thresh = float(threshold_pct) if threshold_pct is not None and np.isfinite(threshold_pct) else 0.05
    rows = []
    for t in names:
        if t == "Cash":
            cur = (float(show_cash) / nav * 100.0) if nav > 0 else 0.0
            named_tgt = sum(float(w) * 100.0 for w in (weight_map or {}).values() if float(w) > 0)
            tgt = max(0.0, 100.0 - named_tgt)
            drift = cur - tgt
            unreal = 0.0
            if paper_unreal is not None and np.isfinite(paper_unreal) and abs(paper_unreal) > 1e-12:
                unreal_share = 0.0
            else:
                unreal_share = np.nan
            rc_val = 0.0 if (sigma_p is not None and np.isfinite(sigma_p)) else np.nan
            rc_share = 0.0 if (sigma_p is not None and np.isfinite(sigma_p)) else np.nan
        else:
            pos = pos_map.get(t)
            mv = 0.0
            if pos is not None:
                raw_mv = pos.get("Market value")
                if raw_mv is not None and np.isfinite(raw_mv):
                    mv = float(raw_mv)
                if "Paper %" in pos and pos["Paper %"] is not None and np.isfinite(pos["Paper %"]):
                    cur = float(pos["Paper %"])
                else:
                    cur = (mv / nav * 100.0) if nav > 0 else 0.0
            else:
                cur = 0.0
            tgt = float((weight_map or {}).get(t, 0.0) or 0.0) * 100.0
            drift = cur - tgt
            urow = pnl_map.get(t)
            if urow is not None and np.isfinite(urow.get("Unreal $", np.nan)):
                unreal = float(urow["Unreal $"])
            elif pos is not None and pos.get("Unreal $") is not None and np.isfinite(pos["Unreal $"]):
                unreal = float(pos["Unreal $"])
            else:
                unreal = np.nan
            if paper_unreal is not None and np.isfinite(paper_unreal) and abs(paper_unreal) > 1e-12 and np.isfinite(unreal):
                unreal_share = unreal / float(paper_unreal) * 100.0
            else:
                unreal_share = np.nan
            if t in rc.index and np.isfinite(rc[t]):
                rc_val = float(rc[t])
                rc_share = (rc_val / float(sigma_p) * 100.0) if (sigma_p is not None and np.isfinite(sigma_p) and sigma_p > 1e-12) else (0.0 if (sigma_p is not None and np.isfinite(sigma_p)) else np.nan)
            else:
                rc_val = np.nan
                rc_share = np.nan
        past = "Yes" if (np.isfinite(drift) and abs(drift) >= thresh * 100.0) else "No"
        rows.append({
            "Ticker": t,
            "Weight now %": cur,
            "Target %": tgt,
            "Drift pts": drift,
            "Past threshold": past,
            "Unreal $": unreal,
            "Unreal share %": unreal_share,
            "Risk contrib": rc_val,
            "Risk share %": rc_share,
        })

    body = pd.DataFrame(rows)
    if body.empty:
        body = pd.DataFrame(columns=[
            "Ticker", "Weight now %", "Target %", "Drift pts", "Past threshold",
            "Unreal $", "Unreal share %", "Risk contrib", "Risk share %",
        ])
        return body, sigma_p

    weight_sum = float(pd.to_numeric(body["Weight now %"], errors="coerce").sum())
    target_sum = float(pd.to_numeric(body["Target %"], errors="coerce").sum())
    official_unreal = float(paper_unreal) if paper_unreal is not None and np.isfinite(paper_unreal) else float(
        pd.to_numeric(body["Unreal $"], errors="coerce").sum()
    )
    if np.isfinite(official_unreal) and abs(official_unreal) > 1e-12:
        unreal_share_total = 100.0
    else:
        unreal_share_total = np.nan
    if sigma_p is not None and np.isfinite(sigma_p):
        rc_total = float(sigma_p)
        rc_share_total = 100.0
    else:
        rc_total = np.nan
        rc_share_total = np.nan
    total = {
        "Ticker": "Total",
        "Weight now %": weight_sum,
        "Target %": target_sum,
        "Drift pts": np.nan,
        "Past threshold": "",
        "Unreal $": official_unreal,
        "Unreal share %": unreal_share_total,
        "Risk contrib": rc_total,
        "Risk share %": rc_share_total,
    }
    out = pd.concat([body, pd.DataFrame([total])], ignore_index=True)
    return out, sigma_p


def attribution_plain_caption(attr_df, book_vol, target_vol):
    """Plain-language note from the table. Names and figures are computed, not hardcoded."""
    if attr_df is None or getattr(attr_df, "empty", True) or "Ticker" not in attr_df.columns:
        return "Attribution of Unreal P&L and estimated book vol by holding. Informational only, not a recommendation."
    work = attr_df[attr_df["Ticker"] != "Total"].copy()
    if work.empty:
        return "No holdings to attribute yet. Informational only, not a recommendation."
    bits = []
    if "Unreal $" in work.columns and work["Unreal $"].notna().any():
        row = work.loc[work["Unreal $"].abs().idxmax()]
        share = row.get("Unreal share %")
        share_bit = ""
        if share is not None and np.isfinite(share):
            share_bit = " ({0:+.1f} percent of book Unreal)".format(float(share))
        bits.append(
            "{0} is the largest Unreal P&L contributor at {1:+,.0f} dollars{2}.".format(
                row["Ticker"], float(row["Unreal $"]), share_bit
            )
        )
    if "Risk share %" in work.columns and "Target %" in work.columns:
        tmp = work.dropna(subset=["Risk share %", "Target %"]).copy()
        if not tmp.empty:
            tmp = tmp[tmp["Ticker"] != "Cash"]
        if not tmp.empty:
            tmp["_gap"] = tmp["Risk share %"] - tmp["Target %"]
            diversifier = tmp.loc[tmp["_gap"].idxmin()]
            if float(diversifier["_gap"]) < -1.0:
                vol_bit = ""
                if book_vol is not None and np.isfinite(book_vol) and target_vol is not None and np.isfinite(target_vol):
                    vol_bit = " That is why estimated book vol is {0:.0%} versus the {1:.0%} target.".format(
                        float(book_vol), float(target_vol)
                    )
                rc_pts = float(diversifier["Risk contrib"]) * 100.0 if np.isfinite(diversifier.get("Risk contrib", np.nan)) else np.nan
                def _plain_pct(x):
                    ax = abs(float(x))
                    if ax < 1:
                        return "{0:.1f} percent".format(float(x))
                    return "{0:.0f} percent".format(float(x))
                pts_bit = ""
                if np.isfinite(rc_pts):
                    pts_fmt = "{0:.2f}" if abs(rc_pts) < 0.1 else "{0:.1f}"
                    pts_bit = " ({0} vol points)".format(pts_fmt.format(rc_pts))
                bits.append(
                    "{0} is {1} of the target mix but only {2} of estimated book vol{3}.{4}".format(
                        diversifier["Ticker"],
                        _plain_pct(diversifier["Target %"]),
                        _plain_pct(diversifier["Risk share %"]),
                        pts_bit,
                        vol_bit,
                    )
                )
    if not bits:
        return "Attribution of Unreal P&L and estimated book vol by holding. Informational only, not a recommendation."
    return " ".join(bits) + " Informational only, not a recommendation."


def get_demo_prices(tickers_list, years=3):
    periods = years * 252
    dates = pd.date_range(end=datetime.today(), periods=periods, freq="B")
    np.random.seed(42)
    n = len(tickers_list)
    corr = np.eye(n) * 0.3 + 0.7
    try:
        L = np.linalg.cholesky(corr)
    except np.linalg.LinAlgError:
        L = np.eye(n)
    noise = np.random.normal(0, 1, (len(dates), n))
    prices = pd.DataFrame(np.exp(np.cumsum(0.0003 + 0.015 * (noise @ L.T), axis=0)), index=dates, columns=tickers_list)
    prices *= np.linspace(80, 250, n)
    if "BND" in prices.columns:
        prices["BND"] = 80 * np.exp(np.cumsum(0.00008 + 0.003 * np.random.normal(0, 1, len(dates))))
    return prices.clip(lower=5.0)

def get_demo_benchmark(years=3):
    dates = pd.date_range(end=datetime.today(), periods=years * 252, freq="B")
    np.random.seed(7)
    rets = 0.00028 + 0.010 * np.random.normal(0, 1, len(dates))
    return pd.Series(4200 * np.exp(np.cumsum(rets)), index=dates, name="S&P 500").clip(lower=100.0)

def to_1d_series(obj, name="S&P 500"):
    if obj is None:
        return None
    if isinstance(obj, pd.DataFrame):
        obj = obj.iloc[:, 0]
    s = obj.copy() if isinstance(obj, pd.Series) else pd.Series(obj)
    s = pd.to_numeric(s, errors="coerce").dropna()
    s.name = name
    return s

def scalar(x):
    arr = np.asarray(x).flatten()
    arr = arr[~pd.isna(arr)]
    if len(arr) == 0:
        return np.nan
    try:
        return float(arr[-1])
    except Exception:
        return np.nan

def period_return(series, lookback):
    s = to_1d_series(series)
    if s is None or len(s) <= lookback:
        return np.nan
    start = scalar(s.iloc[-(lookback + 1)])
    end = scalar(s.iloc[-1])
    if not np.isfinite(start) or not np.isfinite(end) or start == 0:
        return np.nan
    return (end / start - 1.0) * 100.0

def fmt_pct(val):
    if val is None or not np.isfinite(val):
        return "n/a"
    return f"{val:+.2f}%"

def color_pnl(val):
    if pd.isna(val):
        return ""
    if val > 0:
        return "color: #14833b; font-weight: 600"
    if val < 0:
        return "color: #c62828; font-weight: 600"
    return "color: #444444"

def weighted_period_return(price_df, weight_map, lookback):
    w = pd.Series(weight_map).reindex(price_df.columns).fillna(0.0)
    if w.sum() <= 0:
        return np.nan
    w = w / w.sum()
    return float((price_df.apply(lambda s: period_return(s, lookback)) * w).sum())

def portfolio_drawdown(price_df, weight_map):
    w = pd.Series(weight_map).reindex(price_df.columns).fillna(0.0)
    if w.sum() <= 0 or price_df.empty:
        return np.nan, np.nan, None
    w = w / w.sum()
    port = (price_df.ffill() * w).sum(axis=1).dropna()
    if port.empty:
        return np.nan, np.nan, None
    dd = (port.cummax() - port) / port.cummax()
    return float(dd.iloc[-1]), float(dd.max()), dd

def seed_target_lots(weight_map, price_df, capital):
    last = price_df.iloc[-1].astype(float)
    try:
        latest = get_latest_prices(price_df)
        da = DiscreteAllocation(weight_map, latest, total_portfolio_value=float(capital))
        shares, leftover = da.lp_portfolio()
        return {str(k): int(v) for k, v in shares.items()}, float(leftover)
    except Exception:
        lots, used = {}, 0.0
        for t, w in weight_map.items():
            if w <= 0 or t not in last.index:
                continue
            px = float(last[t])
            if not np.isfinite(px) or px <= 0:
                continue
            n = int(round(float(w) * float(capital) / px))
            if n:
                lots[t] = n
                used += n * px
        return lots, max(float(capital) - used, 0.0)

def paper_book(weight_map, price_df, capital, ledger, seed_cost_px=None, seed_lots=None, seed_cash_locked=None):
    last = price_df.iloc[-1].astype(float)
    if seed_lots:
        seed = {str(k): int(v) for k, v in seed_lots.items() if int(v)}
        if seed_cash_locked is not None and np.isfinite(seed_cash_locked):
            seed_cash = float(seed_cash_locked)
        else:
            used = 0.0
            for t, n in seed.items():
                if t in last.index and np.isfinite(last[t]):
                    used += float(n) * float(last[t])
            seed_cash = max(float(capital) - used, 0.0)
    else:
        seed, seed_cash = seed_target_lots(weight_map, price_df, capital)
    lots = dict(seed)
    cash = float(seed_cash)
    cost_tot = {}
    for t, n in seed.items():
        px0 = None
        if seed_cost_px and t in seed_cost_px and np.isfinite(seed_cost_px[t]):
            px0 = float(seed_cost_px[t])
        elif t in last.index and np.isfinite(last[t]):
            px0 = float(last[t])
        cost_tot[t] = (float(n) * px0) if (px0 is not None and n) else 0.0
    realized = 0.0
    for row in ledger:
        if row.get("Status") != "FILLED — paper":
            continue
        t = row.get("Ticker")
        sh = int(row.get("Shares") or 0)
        fill_px = row.get("Fill px")
        px = float(fill_px) if fill_px is not None and np.isfinite(fill_px) else np.nan
        if not np.isfinite(px) and sh != 0:
            notion = float(row.get("Notional $") or 0.0)
            px = notion / float(sh)
        prev_sh = int(lots.get(t, 0))
        prev_cost = float(cost_tot.get(t, 0.0))
        avg = (prev_cost / prev_sh) if prev_sh else np.nan
        lots[t] = prev_sh + sh
        if np.isfinite(px):
            cash -= float(sh) * px
        else:
            cash -= float(row.get("Notional $") or 0.0)
        if sh > 0 and np.isfinite(px):
            cost_tot[t] = prev_cost + float(sh) * px
        elif sh < 0:
            sold = abs(sh)
            if np.isfinite(avg) and np.isfinite(px):
                realized += (px - avg) * sold
            remain = lots[t]
            cost_tot[t] = (avg * remain) if (remain > 0 and np.isfinite(avg)) else 0.0
        if lots[t] == 0:
            cost_tot[t] = 0.0
    rows, mv_total, unreal_total = [], 0.0, 0.0
    for t, sh in lots.items():
        if sh == 0:
            continue
        px = float(last[t]) if t in last.index and np.isfinite(last[t]) else np.nan
        mv = float(sh) * px if np.isfinite(px) else np.nan
        avg = (float(cost_tot.get(t, 0.0)) / float(sh)) if sh else np.nan
        u_pnl = (px - avg) * float(sh) if (np.isfinite(px) and np.isfinite(avg)) else np.nan
        u_pct = ((px / avg) - 1.0) * 100.0 if (np.isfinite(px) and np.isfinite(avg) and avg != 0) else np.nan
        if np.isfinite(mv):
            mv_total += mv
        if np.isfinite(u_pnl):
            unreal_total += u_pnl
        rows.append({
            "Ticker": t, "Seed": int(seed.get(t, 0)), "Fills": int(sh - seed.get(t, 0)),
            "Net shares": int(sh), "Avg cost": avg, "Last px": px,
            "Market value": mv, "Unreal $": u_pnl, "Unreal %": u_pct,
        })
    nav = cash + mv_total
    for r in rows:
        mv = r["Market value"]
        r["Paper %"] = (float(mv) / nav * 100.0) if np.isfinite(mv) and nav else np.nan
    cols = ["Ticker", "Seed", "Fills", "Net shares", "Avg cost", "Last px",
            "Market value", "Unreal $", "Unreal %", "Paper %"]
    pos = pd.DataFrame(rows).sort_values("Ticker") if rows else pd.DataFrame(columns=cols)
    return pos, cash, mv_total, nav, float(unreal_total), float(realized)


def fill_cash_preview(weight_map, price_df, capital, ledger):
    book = paper_book(
        weight_map, price_df, capital, ledger,
        seed_cost_px=st.session_state.get("paper_seed_cost") or None,
        seed_lots=st.session_state.get("paper_seed_lots") or None,
        seed_cash_locked=st.session_state.get("paper_seed_cash"),
    )
    cash = book[1]
    last = price_df.iloc[-1].astype(float)
    proj = float(cash)
    for row in ledger:
        if row.get("Status") != "RECORDED — paper":
            continue
        t = row.get("Ticker")
        sh = int(row.get("Shares") or 0)
        px = float(last[t]) if t in last.index and np.isfinite(last[t]) else np.nan
        if not np.isfinite(px):
            return float(cash), np.nan, np.nan
        proj -= float(sh) * px
    shortfall = abs(proj) if np.isfinite(proj) and proj < -0.5 else 0.0
    return float(cash), float(proj), float(shortfall)




def affordable_tickets(tickets_df, last_px, start_cash):
    empty = tickets_df.iloc[0:0] if tickets_df is not None else pd.DataFrame()
    if tickets_df is None or getattr(tickets_df, "empty", True):
        return empty, empty, float(start_cash)
    work = tickets_df.copy()
    sells = work[work["Trade shares"].astype(int) < 0]
    buys = work[work["Trade shares"].astype(int) > 0]
    cash = float(start_cash)
    keep, skip = [], []
    for _, row in sells.iterrows():
        t = str(row["Ticker"])
        sh = int(row["Trade shares"])
        px = float(last_px[t]) if t in last_px.index and np.isfinite(last_px[t]) else np.nan
        rec = row.copy()
        if np.isfinite(px):
            cash -= float(sh) * px
            rec["Trade $"] = float(sh) * px
        keep.append(rec)
    for _, row in buys.iterrows():
        t = str(row["Ticker"])
        sh = int(row["Trade shares"])
        px = float(last_px[t]) if t in last_px.index and np.isfinite(last_px[t]) else np.nan
        cost = float(sh) * px if np.isfinite(px) else np.inf
        rec = row.copy()
        if np.isfinite(cost):
            rec["Trade $"] = cost
        if np.isfinite(cost) and cost <= cash + 0.5:
            cash -= cost
            keep.append(rec)
        else:
            skip.append(rec)
    keep_df = pd.DataFrame(keep) if keep else empty
    skip_df = pd.DataFrame(skip) if skip else empty
    return keep_df, skip_df, cash



def explain_ticket(row, kind, risk, has_keep=True):
    t = str(row.get("Ticker") or "")
    sh = int(row.get("Trade shares") or 0)
    cur = float(row["Current %"]) if "Current %" in row and np.isfinite(row["Current %"]) else np.nan
    tgt = float(row["Target %"]) if "Target %" in row and np.isfinite(row["Target %"]) else np.nan
    drift = float(row["Drift pts"]) if "Drift pts" in row and np.isfinite(row["Drift pts"]) else np.nan
    notion = float(row["Trade $"]) if "Trade $" in row and np.isfinite(row["Trade $"]) else np.nan
    sleeve = "the {0} bond sleeve".format(risk) if t == "BND" else "the target mix"
    if kind == "skip":
        pay = "{:,.0f} dollars".format(abs(notion)) if np.isfinite(notion) else "the buy"
        if has_keep:
            return (
                "Skip {0}: leftover cash cannot pay {1} after higher-priority tickets. "
                "Not sent.".format(t, pay)
            )
        return (
            "Skip {0}: leftover cash cannot pay {1}. "
            "No other tickets were kept. Not sent.".format(t, pay)
        )
    if sh < 0:
        bits = ["Sell {0} {1}".format(abs(sh), t)]
        if np.isfinite(cur) and np.isfinite(tgt):
            bits.append(
                "it is {0:.1f} percent of the paper book vs a {1:.1f} percent target".format(cur, tgt)
            )
        if np.isfinite(drift):
            bits.append("overweight by {0:.1f} points".format(abs(drift)))
        bits.append("Selling trims the overweight. Simulation only.")
        return ": ".join([bits[0], "; ".join(bits[1:-1]) + ". " + bits[-1]]) if len(bits) > 2 else " ".join(bits)
    bits = ["Buy {0} {1}".format(abs(sh), t)]
    if np.isfinite(cur) and np.isfinite(tgt):
        bits.append(
            "it is {0:.1f} percent of the paper book vs a {1:.1f} percent target".format(cur, tgt)
        )
    if t == "BND":
        bits.append("this tops up {0}".format(sleeve))
    else:
        bits.append("this adds toward {0}".format(sleeve))
    bits.append("Simulation only. Not sent.")
    return ": ".join([bits[0], "; ".join(bits[1:-1]) + ". " + bits[-1]]) if len(bits) > 2 else " ".join(bits)



def paper_plan_from_book(pos_df, paper_nav, weight_map, last_px, threshold=None):
    rows = []
    nav = float(paper_nav) if paper_nav and np.isfinite(paper_nav) else 0.0
    thresh = threshold
    for t, w in weight_map.items():
        if float(w) <= 0:
            continue
        net = 0
        mv = 0.0
        if pos_df is not None and not getattr(pos_df, "empty", True):
            hit = pos_df[pos_df["Ticker"].astype(str) == str(t)]
            if not hit.empty:
                net = int(hit.iloc[0].get("Net shares") or 0)
                raw_mv = hit.iloc[0].get("Market value")
                mv = float(raw_mv) if raw_mv is not None and np.isfinite(raw_mv) else 0.0
        tgt = float(w) * 100.0
        cur = (mv / nav * 100.0) if nav > 0 else 0.0
        drift = cur - tgt
        px = float(last_px[t]) if t in last_px.index and np.isfinite(last_px[t]) else np.nan
        target_val = float(w) * nav
        dollar = target_val - mv
        sh = int(round(dollar / px)) if np.isfinite(px) and px > 0 else 0
        if sh < 0:
            sh = max(sh, -max(net, 0))
        if abs(sh) < 1:
            action, sh, notion = "Hold", 0, 0.0
        elif thresh is not None and np.isfinite(thresh) and abs(drift) < (float(thresh) * 100.0):
            action, sh, notion = "Hold", 0, 0.0
        elif sh > 0:
            action = "Buy {0}".format(sh)
            notion = float(sh) * px if np.isfinite(px) else float(dollar)
        else:
            action = "Sell {0}".format(abs(sh))
            notion = float(sh) * px if np.isfinite(px) else float(dollar)
        rows.append({
            "Ticker": str(t), "Target %": tgt, "Current %": cur, "Drift pts": drift,
            "Trade $": notion, "Trade shares": int(sh), "Action": action,
        })
    if not rows:
        return pd.DataFrame(columns=["Ticker", "Target %", "Current %", "Drift pts", "Trade $", "Trade shares", "Action"])
    plan = pd.DataFrame(rows)
    plan["_abs"] = plan["Drift pts"].abs()
    return plan.sort_values("_abs", ascending=False).drop(columns=["_abs"]).reset_index(drop=True)


def threshold_points(threshold_pct):
    """Sidebar threshold as points (0.05 -> 5.0). Defaults to 5 when unset."""
    if threshold_pct is None or not np.isfinite(threshold_pct):
        return 5.0
    return float(threshold_pct) * 100.0


def drift_room_pts(drift_pts, threshold_pct):
    """Points of room left before |drift| reaches the rebalance line."""
    thresh = threshold_points(threshold_pct)
    if drift_pts is None or not np.isfinite(drift_pts):
        return np.nan
    return thresh - abs(float(drift_pts))


def price_move_to_weight_line(h, T, w_line):
    """Fractional price move x of this holding alone so its weight becomes w_line.

    Solves (h(1+x))/(T + h*x) = w_line, with other prices unchanged.
    Returns None when unreachable or undefined (zero holding, non-finite
    inputs, or a line this holding cannot reach).
    """
    try:
        h = float(h)
        T = float(T)
        w_line = float(w_line)
    except (TypeError, ValueError):
        return None
    if not (np.isfinite(h) and np.isfinite(T) and np.isfinite(w_line)):
        return None
    if h <= 0 or T <= 0:
        return None
    # With other prices fixed, weight lives in (0, 1) as x goes from -1 to +inf,
    # except when h == T (the holding is the whole book and weight stays 1).
    if (T - h) <= 1e-12 * max(T, 1.0):
        return None
    if w_line <= 0 or w_line >= 1:
        return None
    denom = h * (1.0 - w_line)
    if abs(denom) < 1e-18:
        return None
    x = (w_line * T - h) / denom
    if not np.isfinite(x) or x <= -1.0 + 1e-12:
        return None
    return float(x)


def price_move_to_drift_threshold(h, T, w_star, threshold_pct, side):
    """Fractional price move that sets drift to +threshold or -threshold.

    side >= 0 selects the upper (overweight) line; side < 0 the lower line.
    """
    try:
        w_star = float(w_star)
        thresh = float(threshold_pct) if threshold_pct is not None and np.isfinite(threshold_pct) else 0.05
        s = 1.0 if float(side) >= 0 else -1.0
    except (TypeError, ValueError):
        return None
    if not np.isfinite(w_star) or not np.isfinite(thresh):
        return None
    return price_move_to_weight_line(h, T, w_star + s * thresh)


def price_move_toward_drift_line(h, T, w_star, threshold_pct, drift_pts):
    """Price move in the direction current drift is heading.

    Positive or zero drift heads toward the upper line; negative toward the lower.
    """
    if drift_pts is None or not np.isfinite(drift_pts):
        return None
    side = 1.0 if float(drift_pts) >= 0 else -1.0
    return price_move_to_drift_threshold(h, T, w_star, threshold_pct, side)


def build_drift_gauge_table(pos_df, paper_nav, weight_map, threshold_pct=0.05):
    """Per-holding drift, room to the threshold, and approximate price move.

    Drift is the same as paper_plan_from_book / attribution: current % of
    paper NAV minus target %. Room is threshold points minus |drift|.
    The approximate price move is the percent change in this holding alone
    that would push drift to the same-sign threshold line. Sorted by room
    remaining, smallest first. Display only — no tickets.
    """
    cols = [
        "Ticker", "Weight now %", "Target %", "Drift pts",
        "Room remaining pts", "Approx. price move %",
        "Move to +thr %", "Move to −thr %",
    ]
    nav = float(paper_nav) if paper_nav is not None and np.isfinite(paper_nav) else 0.0
    thresh = float(threshold_pct) if threshold_pct is not None and np.isfinite(threshold_pct) else 0.05
    names = []
    pos_map = {}
    if pos_df is not None and not getattr(pos_df, "empty", True) and "Ticker" in pos_df.columns:
        for _, row in pos_df.iterrows():
            t = str(row["Ticker"])
            if t == "Cash":
                continue
            if t not in pos_map:
                names.append(t)
            pos_map[t] = row
    for t, w in (weight_map or {}).items():
        if float(w) > 0 and str(t) not in pos_map and str(t) not in names:
            names.append(str(t))
    rows = []
    for t in names:
        pos = pos_map.get(t)
        mv = 0.0
        if pos is not None:
            raw_mv = pos.get("Market value")
            if raw_mv is not None and np.isfinite(raw_mv):
                mv = float(raw_mv)
            if "Paper %" in pos and pos["Paper %"] is not None and np.isfinite(pos["Paper %"]):
                cur = float(pos["Paper %"])
            else:
                cur = (mv / nav * 100.0) if nav > 0 else 0.0
        else:
            cur = 0.0
        w_star = float((weight_map or {}).get(t, 0.0) or 0.0)
        tgt = w_star * 100.0
        drift = cur - tgt
        room = drift_room_pts(drift, thresh)
        move = price_move_toward_drift_line(mv, nav, w_star, thresh, drift)
        move_up = price_move_to_drift_threshold(mv, nav, w_star, thresh, 1.0)
        move_dn = price_move_to_drift_threshold(mv, nav, w_star, thresh, -1.0)
        rows.append({
            "Ticker": t,
            "Weight now %": cur,
            "Target %": tgt,
            "Drift pts": drift,
            "Room remaining pts": room,
            "Approx. price move %": (move * 100.0) if move is not None else np.nan,
            "Move to +thr %": (move_up * 100.0) if move_up is not None else np.nan,
            "Move to −thr %": (move_dn * 100.0) if move_dn is not None else np.nan,
        })
    if not rows:
        return pd.DataFrame(columns=cols)
    out = pd.DataFrame(rows, columns=cols)
    out["_room"] = pd.to_numeric(out["Room remaining pts"], errors="coerce")
    out["_abs"] = pd.to_numeric(out["Drift pts"], errors="coerce").abs()
    out = out.sort_values(["_room", "_abs", "Ticker"], ascending=[True, False, True], na_position="last")
    return out.drop(columns=["_room", "_abs"]).reset_index(drop=True)


def build_drift_gauge_figure(gauge_df, threshold_pct=0.05):
    """Horizontal bars of drift vs the ±threshold lines. Closest (least room) at the top."""
    if gauge_df is None or getattr(gauge_df, "empty", True) or "Ticker" not in gauge_df.columns:
        return None
    work = gauge_df.copy()
    if "Drift pts" not in work.columns:
        return None
    thresh_pts = threshold_points(threshold_pct)
    tickers = [str(t) for t in work["Ticker"].tolist()]
    drifts = pd.to_numeric(work["Drift pts"], errors="coerce").tolist()
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=drifts,
        y=tickers,
        orientation="h",
        marker_color="#4C78A8",
        name="Drift (pts)",
        hovertemplate="%{y}: %{x:+.2f} pts<extra></extra>",
    ))
    fig.add_vline(
        x=float(thresh_pts),
        line_dash="dash",
        line_color="#C44E52",
        annotation_text="+{0:.0f} pts".format(thresh_pts),
        annotation_position="top right",
    )
    fig.add_vline(
        x=float(-thresh_pts),
        line_dash="dash",
        line_color="#C44E52",
        annotation_text="−{0:.0f} pts".format(thresh_pts),
        annotation_position="top left",
    )
    fig.update_layout(
        title="Drift vs rebalance threshold",
        xaxis_title="Drift (points)",
        yaxis_title="",
        height=max(220, 40 * len(tickers) + 80),
        margin=dict(t=50, b=40, l=60, r=20),
        showlegend=False,
        bargap=0.25,
    )
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(zeroline=True, zerolinecolor="#888")
    return fig


def first_index_on_or_after(index, start_day):
    """Position of the first date on or after start_day (weekend/holiday safe). None if none."""
    try:
        idx = pd.to_datetime(index)
        start = pd.Timestamp(start_day).normalize()
        hits = np.where(idx.normalize() >= start)[0]
        return int(hits[0]) if len(hits) else None
    except Exception:
        return None


def normalize_to_base(series, base=50000.0):
    """Scale a value or price series so its first point equals base."""
    if series is None or getattr(series, "empty", True):
        return None
    s = pd.to_numeric(series, errors="coerce").dropna()
    if s.empty or not np.isfinite(s.iloc[0]) or float(s.iloc[0]) == 0:
        return None
    return s * (float(base) / float(s.iloc[0]))


def pinned_cost_nav(lots, cash, cost):
    """Lots times pinned cost plus cash. None if any name is missing or non-finite."""
    if not lots or cost is None:
        return None
    try:
        total = float(cash or 0.0)
        for t, sh in lots.items():
            if t not in cost:
                return None
            px = float(cost[t])
            if not np.isfinite(px):
                return None
            total += float(sh) * px
        if not np.isfinite(total):
            return None
        return float(total)
    except (TypeError, ValueError, KeyError):
        return None


def book_value_series(price_df, lots, cash, cost=None, start_day=None):
    """Pinned book value by day: lots x close + cash.

    When cost and start_day are given, the first date on or after start_day
    is lots x pinned cost + cash (the cost-lock basis), not that day's close.
    Later dates stay at lots x close + cash. None if any lot name is missing.
    """
    if price_df is None or getattr(price_df, "empty", True) or not lots:
        return None
    names = [str(t) for t in lots]
    if any(t not in price_df.columns for t in names):
        return None
    px = price_df[names].apply(pd.to_numeric, errors="coerce")
    val = sum(px[t] * float(lots[t]) for t in names) + float(cash or 0.0)
    val = val.dropna()
    if val.empty:
        return None
    if cost is None or start_day is None:
        return val
    basis = pinned_cost_nav(lots, cash, cost)
    if basis is None:
        return None
    pos = first_index_on_or_after(val.index, start_day)
    if pos is None:
        return None
    val = val.copy()
    val.iloc[pos] = basis
    return val


def blend_buy_and_hold(spy, bnd, w_spy=0.6, base=50000.0):
    """Buy-and-hold mix: shares are bought once at the first date and never rebalanced."""
    if spy is None or bnd is None:
        return None
    both = pd.concat([spy.rename("spy"), bnd.rename("bnd")], axis=1).dropna()
    if both.empty:
        return None
    s0 = float(both["spy"].iloc[0]); b0 = float(both["bnd"].iloc[0])
    if s0 <= 0 or b0 <= 0:
        return None
    sh_spy = float(base) * float(w_spy) / s0
    sh_bnd = float(base) * (1.0 - float(w_spy)) / b0
    return sh_spy * both["spy"] + sh_bnd * both["bnd"]


def total_return_pct(series):
    if series is None or len(series) < 2:
        return np.nan
    a = float(series.iloc[0]); b = float(series.iloc[-1])
    if a == 0 or not np.isfinite(a) or not np.isfinite(b):
        return np.nan
    return (b / a - 1.0) * 100.0


def max_drawdown_pct(series):
    """Worst peak-to-trough fall as a negative percent (0.0 if never below a prior peak)."""
    if series is None or len(series) < 2:
        return np.nan
    s = pd.to_numeric(series, errors="coerce").dropna()
    if len(s) < 2:
        return np.nan
    dd = s / s.cummax() - 1.0
    return float(dd.min()) * 100.0


def annualized_vol_pct(series, periods=252):
    """Std of daily simple returns (ddof=1) x sqrt(periods), in percent."""
    if series is None or len(series) < 3:
        return np.nan
    r = pd.to_numeric(series, errors="coerce").pct_change().dropna()
    if len(r) < 2:
        return np.nan
    return float(r.std(ddof=1)) * float(np.sqrt(periods)) * 100.0


def build_benchmark_frame(price_df, spy, bnd, lots, cash, start_day, base=50000.0, cost=None):
    """Book, SPY, and 60/40 on shared dates from the first close on or after start_day.

    The book starts at lots x pinned cost + cash on that date, then marks to
    close. SPY and the 60/40 mix are scaled to base at the start. Returns
    (frame, message). The frame is None, with a plain message, when anything
    needed is missing. Never raises.
    """
    try:
        if spy is None or getattr(spy, "empty", True):
            return None, "SPY data is not available right now."
        if bnd is None or getattr(bnd, "empty", True):
            return None, "BND data is not available right now."
        if cost is None:
            return None, "The pinned cost basis is not available."
        book = book_value_series(price_df, lots, cash, cost=cost, start_day=start_day)
        if book is None or book.empty:
            return None, "The pinned book names are not all on the price tape."
        book.index = pd.to_datetime(book.index)
        spy = pd.to_numeric(spy, errors="coerce").dropna(); spy.index = pd.to_datetime(spy.index)
        bnd = pd.to_numeric(bnd, errors="coerce").dropna(); bnd.index = pd.to_datetime(bnd.index)
        common = book.index.intersection(spy.index).intersection(bnd.index).sort_values()
        pos = first_index_on_or_after(common, start_day)
        if pos is None or len(common) - pos < 2:
            return None, "Not enough shared history on or after {0}.".format(start_day)
        common = common[pos:]
        book = book.loc[common]; spy = spy.loc[common]; bnd = bnd.loc[common]
        mix = blend_buy_and_hold(spy, bnd, 0.6, base)
        frame = pd.DataFrame({
            "Pinned book": book,
            "SPY buy-and-hold": normalize_to_base(spy, base),
            "60/40 SPY/BND": mix,
        })
        if frame.isna().any().any():
            return None, "Benchmark series could not be aligned."
        return frame, ""
    except Exception:
        return None, "Benchmark comparison could not be built."


def benchmark_summary_table(frame, book_col="Pinned book"):
    """One row per series: end value, total return, gap vs book, max drawdown, vol, tape end date."""
    cols = ["Series", "End value", "Total return %", "Gap vs book (pts)",
            "Max drawdown %", "Annualized vol %", "Tape end date"]
    if frame is None or getattr(frame, "empty", True) or book_col not in frame.columns:
        return pd.DataFrame(columns=cols)
    book_ret = total_return_pct(frame[book_col])
    end_day = pd.Timestamp(frame.index[-1]).strftime("%Y-%m-%d")
    rows = []
    for c in frame.columns:
        ret = total_return_pct(frame[c])
        rows.append({
            "Series": c,
            "End value": float(frame[c].iloc[-1]),
            "Total return %": ret,
            "Gap vs book (pts)": 0.0 if c == book_col else ret - book_ret,
            "Max drawdown %": max_drawdown_pct(frame[c]),
            "Annualized vol %": annualized_vol_pct(frame[c]),
            "Tape end date": end_day,
        })
    return pd.DataFrame(rows, columns=cols)


def build_benchmark_figure(frame):
    if frame is None or getattr(frame, "empty", True):
        return None
    fig = go.Figure()
    for c in frame.columns:
        fig.add_trace(go.Scatter(
            x=list(frame.index), y=[float(v) for v in frame[c]], mode="lines", name=str(c),
            hovertemplate="%{x|%Y-%m-%d}: $%{y:,.0f}<extra>" + str(c) + "</extra>",
        ))
    fig.update_layout(
        title="Value from the cost lock",
        yaxis_title="Value ($)", xaxis_title="",
        height=360, margin=dict(t=50, b=40, l=60, r=20),
        legend=dict(orientation="h", y=-0.2),
    )
    return fig


CONSISTENCY_PASS = "✅ pass"
CONSISTENCY_FLAG = "⚠️ flag"
BOOK_RETURN_TOL_PTS = 0.01
WEIGHT_SUM_TOL_PTS = 0.1


def unreal_return_pct(unreal, cost_nav):
    """Unreal P&L as a percent of the pinned cost basis."""
    try:
        u = float(unreal); c = float(cost_nav)
    except (TypeError, ValueError):
        return np.nan
    if not np.isfinite(u) or not np.isfinite(c) or c == 0:
        return np.nan
    return (u / c) * 100.0


def weights_including_cash_pct(pos_df, cash, nav):
    """Sum of holding Paper % plus cash as a percent of paper NAV."""
    if nav is None:
        return np.nan
    try:
        nav = float(nav)
    except (TypeError, ValueError):
        return np.nan
    if not np.isfinite(nav) or nav == 0:
        return np.nan
    total = 0.0
    if pos_df is not None and not getattr(pos_df, "empty", True) and "Paper %" in pos_df.columns:
        total += float(pd.to_numeric(pos_df["Paper %"], errors="coerce").fillna(0.0).sum())
    if cash is not None:
        try:
            c = float(cash)
        except (TypeError, ValueError):
            c = np.nan
        if np.isfinite(c):
            total += c / nav * 100.0
    return float(total)


def format_pin_snapshot(lots, costs, cash, asof, tickers=None):
    """Compact pin line, e.g. AAPL 21 @ 337.02 / ... / cash $47 / as-of 2026-09-23."""
    order = list(tickers) if tickers else (list(lots.keys()) if lots else [])
    parts = []
    for t in order:
        sh = None if not lots else lots.get(t)
        px = None if not costs else costs.get(t)
        try:
            sh_txt = str(int(sh)) if sh is not None else "—"
        except (TypeError, ValueError):
            sh_txt = "—"
        try:
            px_txt = "{0:.2f}".format(float(px)) if px is not None and np.isfinite(float(px)) else "—"
        except (TypeError, ValueError):
            px_txt = "—"
        parts.append("{0} {1} @ {2}".format(t, sh_txt, px_txt))
    try:
        cash_bit = "cash ${0:.0f}".format(float(cash)) if cash is not None and np.isfinite(float(cash)) else "cash —"
    except (TypeError, ValueError):
        cash_bit = "cash —"
    asof_bit = "as-of {0}".format(asof or "—")
    return " / ".join(parts + [cash_bit, asof_bit]) if parts else "—"


def pins_match(lots, costs, cash, asof, canon_lots, canon_costs, canon_cash, canon_asof, cost_tol=0.005):
    """True when session lots, costs, cash, and as-of match the canonical pin."""
    try:
        if not lots or not costs or not canon_lots or not canon_costs:
            return False
        lot_keys = set(str(k) for k in lots)
        canon_lot_keys = set(str(k) for k in canon_lots)
        if lot_keys != canon_lot_keys:
            return False
        for t in canon_lot_keys:
            if int(lots[t]) != int(canon_lots[t]):
                return False
        cost_keys = set(str(k) for k in costs)
        canon_cost_keys = set(str(k) for k in canon_costs)
        if cost_keys != canon_cost_keys:
            return False
        for t in canon_cost_keys:
            if abs(float(costs[t]) - float(canon_costs[t])) > float(cost_tol):
                return False
        if cash is None or canon_cash is None or abs(float(cash) - float(canon_cash)) > float(cost_tol):
            return False
        if str(asof or "").strip() != str(canon_asof or "").strip():
            return False
        return True
    except (TypeError, ValueError, KeyError):
        return False


def consistency_row(name, expected, observed, passed):
    return {
        "Check": name,
        "Expected": expected,
        "Observed": observed,
        "Status": CONSISTENCY_PASS if passed else CONSISTENCY_FLAG,
    }


def check_book_return_vs_unreal(book_ret, unreal, cost_nav, tol_pts=BOOK_RETURN_TOL_PTS):
    expected = unreal_return_pct(unreal, cost_nav)
    try:
        obs = float(book_ret)
    except (TypeError, ValueError):
        obs = np.nan
    ok = bool(np.isfinite(obs) and np.isfinite(expected) and abs(obs - expected) <= float(tol_pts))
    exp_txt = "{0:.2f}%".format(expected) if np.isfinite(expected) else "—"
    obs_txt = "{0:.2f}%".format(obs) if np.isfinite(obs) else "—"
    return consistency_row("Book return vs Unreal / cost", exp_txt, obs_txt, ok)


def check_weights_sum(sum_pct, target=100.0, tol_pts=WEIGHT_SUM_TOL_PTS):
    try:
        obs = float(sum_pct)
    except (TypeError, ValueError):
        obs = np.nan
    ok = bool(np.isfinite(obs) and abs(obs - float(target)) <= float(tol_pts))
    return consistency_row(
        "Weights including cash sum to 100%",
        "{0:.1f}% ± {1:.1f}".format(float(target), float(tol_pts)),
        "{0:.2f}%".format(obs) if np.isfinite(obs) else "—",
        ok,
    )


def check_pin(lots, costs, cash, asof, canon_lots, canon_costs, canon_cash, canon_asof, tickers=None):
    expected = format_pin_snapshot(canon_lots, canon_costs, canon_cash, canon_asof, tickers=tickers)
    observed = format_pin_snapshot(lots, costs, cash, asof, tickers=tickers or (list(canon_lots.keys()) if canon_lots else None))
    ok = pins_match(lots, costs, cash, asof, canon_lots, canon_costs, canon_cash, canon_asof)
    return consistency_row("Pinned lots and costs", expected, observed, ok)


def check_tape_dates(dates):
    """Pass when every listed panel has a date and they all agree."""
    dates = dates or {}
    present = {}
    missing = []
    for k, v in dates.items():
        s = None if v is None else str(v).strip()
        if not s or s in ("—", "unknown", "None"):
            missing.append(k)
        else:
            present[k] = s
    uniq = sorted(set(present.values()))
    ok = (not missing) and (len(uniq) == 1)
    expected = uniq[0] if len(uniq) == 1 else "same tape date on every panel"
    bits = ["{0} {1}".format(k, present[k] if k in present else "—") for k in dates]
    return consistency_row("Tape end date", expected, "; ".join(bits) if bits else "—", ok)


def check_largest_drift(gauge_ticker, gauge_pts, decision_ticker, decision_pts, pts_tol=0.051):
    """Pass when the gauge's largest-|drift| name matches the decision line, to 0.1 pt."""
    g_t = ("" if gauge_ticker is None else str(gauge_ticker)).strip().upper()
    d_t = ("" if decision_ticker is None else str(decision_ticker)).strip().upper()
    try:
        g_p = float(gauge_pts)
    except (TypeError, ValueError):
        g_p = np.nan
    try:
        d_p = float(decision_pts)
    except (TypeError, ValueError):
        d_p = np.nan
    t_ok = bool(g_t) and g_t == d_t
    p_ok = bool(np.isfinite(g_p) and np.isfinite(d_p) and (
        abs(round(g_p, 1) - round(d_p, 1)) < 1e-9 or abs(g_p - d_p) <= float(pts_tol)
    ))
    ok = t_ok and p_ok
    exp = "{0} {1:+.1f}".format(d_t, d_p) if d_t and np.isfinite(d_p) else "—"
    obs = "{0} {1:+.2f}".format(g_t, g_p) if g_t and np.isfinite(g_p) else "—"
    return consistency_row("Largest drift matches decision", exp, obs, ok)


def largest_drift_from_table(df, col="Drift pts"):
    """(ticker, drift pts) for the max absolute drift, or (None, None)."""
    if df is None or getattr(df, "empty", True) or "Ticker" not in df.columns or col not in df.columns:
        return None, None
    work = df.copy()
    work["_abs"] = pd.to_numeric(work[col], errors="coerce").abs()
    work = work.dropna(subset=["_abs"])
    if work.empty:
        return None, None
    row = work.loc[work["_abs"].idxmax()]
    try:
        pts = float(row[col])
    except (TypeError, ValueError):
        pts = np.nan
    return str(row["Ticker"]), (pts if np.isfinite(pts) else None)


def build_consistency_table(rows):
    cols = ["Check", "Expected", "Observed", "Status"]
    if not rows:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame(list(rows), columns=cols)


def next_session_day(price_df, start_day):
    try:
        idx = pd.to_datetime(price_df.index)
        start = pd.Timestamp(start_day)
        after = idx[idx.normalize() > start.normalize()]
        if len(after) == 0:
            return None
        return pd.Timestamp(after.min()).strftime("%Y-%m-%d")
    except Exception:
        return None


def session_move_sign(series, start_day, end_day):
    if series is None:
        return None
    s = pd.to_numeric(series, errors="coerce").dropna()
    if s.empty:
        return None
    idx = pd.to_datetime(s.index)
    s = pd.Series(s.values, index=idx).sort_index()
    try:
        start = pd.Timestamp(start_day)
        end = pd.Timestamp(end_day)
    except Exception:
        return None
    before = s[s.index <= start]
    after = s[s.index <= end]
    if before.empty or after.empty:
        return None
    a = float(before.iloc[-1]); b = float(after.iloc[-1])
    if a == 0 or not np.isfinite(a) or not np.isfinite(b) or a == b:
        return 0.0
    return float(np.sign(b / a - 1.0))


def hit_log_matrix(price_df, names, n=20):
    cols = [c for c in names if c in price_df.columns]
    if not cols:
        return None
    rets = price_df[cols].apply(pd.to_numeric, errors="coerce").pct_change()
    pred = np.sign(rets.shift(1))
    actual = np.sign(rets)
    hit = (pred == actual) & (pred != 0) & (actual != 0)
    hit = hit.dropna(how="all")
    if hit.empty:
        return None
    tail = hit.iloc[-int(n):].copy()
    out = tail.replace({True: "H", False: "M"})
    out.index = pd.to_datetime(out.index).strftime("%Y-%m-%d")
    out.index.name = "Session"
    return out


def direction_lab(price_s, lookback=60):
    s = pd.to_numeric(price_s, errors="coerce").dropna()
    if len(s) < 10:
        return None
    r = s.pct_change().dropna()
    r = r.iloc[-int(lookback):]
    if len(r) < 8:
        return None
    pred = np.sign(r.shift(1))
    actual = np.sign(r)
    ok = (pred != 0) & (actual != 0)
    if int(ok.sum()) < 5:
        return None
    hits = float((pred[ok] == actual[ok]).mean())
    nxt = float(np.sign(r.iloc[-1]))
    last_ret = float(r.iloc[-1])
    return hits, nxt, last_ret, int(ok.sum())


def mean_reversion_lab(price_s, lookback=60, window=5):
    s = pd.to_numeric(price_s, errors="coerce").dropna()
    if len(s) < window + 10:
        return None
    r = s.pct_change().dropna()
    trail = (1.0 + r).rolling(int(window)).apply(np.prod, raw=True) - 1.0
    pred = -np.sign(trail.shift(1))
    actual = np.sign(r)
    frame = pd.DataFrame({"pred": pred, "actual": actual}).dropna()
    frame = frame.iloc[-int(lookback):]
    ok = (frame["pred"] != 0) & (frame["actual"] != 0)
    if int(ok.sum()) < 5:
        return None
    hits = float((frame.loc[ok, "pred"] == frame.loc[ok, "actual"]).mean())
    trail_now = float(trail.dropna().iloc[-1]) if not trail.dropna().empty else 0.0
    nxt = -float(np.sign(trail_now))
    return hits, nxt, trail_now, int(ok.sum())
    s = pd.to_numeric(price_s, errors="coerce").dropna()
    if len(s) < 10:
        return None
    r = s.pct_change().dropna()
    r = r.iloc[-int(lookback):]
    if len(r) < 8:
        return None
    pred = np.sign(r.shift(1))
    actual = np.sign(r)
    ok = (pred != 0) & (actual != 0)
    if int(ok.sum()) < 5:
        return None
    hits = float((pred[ok] == actual[ok]).mean())
    nxt = float(np.sign(r.iloc[-1]))
    last_ret = float(r.iloc[-1])
    return hits, nxt, last_ret, int(ok.sum())


def unreal_bit_from_book(book):
    if not book or len(book) < 5:
        return ""
    u = book[4]
    if u is None or not np.isfinite(u):
        return ""
    return " Paper Unreal {0:+,.0f} dollars vs pinned cost.".format(float(u))


def window_pct(series, start_day, end_day):
    if series is None or getattr(series, "empty", True):
        return None
    try:
        s = pd.to_numeric(series, errors="coerce").dropna()
        if s.empty:
            return None
        idx = pd.to_datetime(s.index)
        s = pd.Series(s.values, index=idx).sort_index()
        start = pd.Timestamp(start_day)
        end = pd.Timestamp(end_day)
        before = s[s.index <= start]
        after = s[s.index <= end]
        if before.empty or after.empty:
            return None
        a = float(before.iloc[-1])
        b = float(after.iloc[-1])
        if a == 0 or not np.isfinite(a) or not np.isfinite(b):
            return None
        return (b / a) - 1.0
    except Exception:
        return None


def last_close_label(price_df):
    try:
        return pd.Timestamp(price_df.index[-1]).strftime("%Y-%m-%d")
    except Exception:
        return "unknown"


# Major NYSE full-session closures (observed dates). Early-close days still count as trading days.
NYSE_FULL_CLOSE_DATES = frozenset({
    "2025-01-01", "2025-01-20", "2025-02-17", "2025-04-18", "2025-05-26",
    "2025-06-19", "2025-07-04", "2025-09-01", "2025-11-27", "2025-12-25",
    "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25",
    "2026-06-19", "2026-07-03", "2026-09-07", "2026-11-26", "2026-12-25",
    "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31",
    "2027-06-18", "2027-07-05", "2027-09-06", "2027-11-25", "2027-12-24",
})
NYSE_TZ = "America/New_York"
NYSE_COMPLETE_CLOSE_HOUR = 16
NYSE_COMPLETE_CLOSE_MINUTE = 30


def _as_date_str(day):
    if day is None:
        return None
    if hasattr(day, "strftime"):
        return day.strftime("%Y-%m-%d")
    text = str(day).strip()
    return text[:10] if text else None


def nyse_now(now=None):
    tz = ZoneInfo(NYSE_TZ)
    if now is None:
        return datetime.now(tz)
    if now.tzinfo is None:
        return now.replace(tzinfo=tz)
    return now.astimezone(tz)


def is_nyse_holiday(day):
    label = _as_date_str(day)
    return bool(label) and label in NYSE_FULL_CLOSE_DATES


def is_nyse_trading_day(day):
    label = _as_date_str(day)
    if not label:
        return False
    try:
        ts = datetime.strptime(label, "%Y-%m-%d")
    except (TypeError, ValueError):
        return False
    if ts.weekday() >= 5:
        return False
    return not is_nyse_holiday(ts)


def most_recent_completed_trading_day(now=None):
    """Latest NYSE session that has already closed.

    Regular session close is 16:00 ET. Before about 16:30 ET, today does not
    count yet, even when today is a trading day.
    """
    now_et = nyse_now(now)
    cutoff = now_et.replace(
        hour=NYSE_COMPLETE_CLOSE_HOUR,
        minute=NYSE_COMPLETE_CLOSE_MINUTE,
        second=0,
        microsecond=0,
    )
    cursor = now_et.date() if now_et >= cutoff else (now_et.date() - timedelta(days=1))
    for _ in range(14):
        if is_nyse_trading_day(cursor):
            return cursor.strftime("%Y-%m-%d")
        cursor = cursor - timedelta(days=1)
    return cursor.strftime("%Y-%m-%d")


def tape_staleness(tape_date, now=None):
    """Return (is_stale, tape_label, expected_date).

    Stale when the latest tape date lags the most recent completed NYSE
    session by one or more trading days.
    """
    expected = most_recent_completed_trading_day(now)
    if tape_date in (None, "", "unknown"):
        return True, "unknown", expected
    tape_label = _as_date_str(tape_date)
    try:
        datetime.strptime(tape_label, "%Y-%m-%d")
    except (TypeError, ValueError):
        return True, str(tape_date), expected
    return tape_label < expected, tape_label, expected


def next_nyse_session(day):
    """Next NYSE session date (YYYY-MM-DD) strictly after `day`; skips weekends and full-close holidays."""
    label = _as_date_str(day)
    if not label:
        return None
    try:
        cursor = datetime.strptime(label, "%Y-%m-%d")
    except (TypeError, ValueError):
        return None
    for _ in range(14):
        cursor = cursor + timedelta(days=1)
        if is_nyse_trading_day(cursor):
            return cursor.strftime("%Y-%m-%d")
    return None


def _close_on_date(series, day):
    """Close on exactly `day` (YYYY-MM-DD) from a price series, or None when the tape has no print that day."""
    if series is None or not day:
        return None
    try:
        s = pd.to_numeric(series, errors="coerce").dropna()
        if s.empty:
            return None
        idx = pd.to_datetime(s.index)
        if getattr(idx, "tz", None) is not None:
            idx = idx.tz_localize(None)
        labels = idx.strftime("%Y-%m-%d")
        hit = s[labels == day]
        if hit.empty:
            return None
        val = float(hit.iloc[-1])
        return val if np.isfinite(val) and val > 0 else None
    except Exception:
        return None


def grade_oos_entry(entry, price_s):
    """Pure grade for one OOS log entry.

    Returns None (stay pending) when the entry already has a grade, is malformed,
    or the tape does not yet hold both the asof close and the close of the next
    NYSE session after asof. Otherwise returns {"graded_on", "actual", "hit"}.
    The guess is never read back into the result and never altered.
    """
    if not isinstance(entry, dict):
        return None
    if entry.get("graded_on") or entry.get("hit") in ("H", "M") or entry.get("actual"):
        return None
    guess = entry.get("guess")
    if guess not in ("up", "down", "flat"):
        return None
    asof = _as_date_str(entry.get("asof"))
    nxt = next_nyse_session(asof)
    if not asof or not nxt:
        return None
    base = _close_on_date(price_s, asof)
    after = _close_on_date(price_s, nxt)
    if base is None or after is None:
        return None
    actual = "up" if after > base else ("down" if after < base else "flat")
    return {"graded_on": nxt, "actual": actual, "hit": "H" if guess == actual else "M"}


def grade_oos_log(log, price_s, ticker="MSFT"):
    """Fill grade fields on pending entries for `ticker` in place. Returns how many were newly graded."""
    n = 0
    for entry in log or []:
        if not isinstance(entry, dict) or entry.get("ticker") != ticker:
            continue
        g = grade_oos_entry(entry, price_s)
        if g:
            entry["graded_on"] = g["graded_on"]
            entry["actual"] = g["actual"]
            entry["hit"] = g["hit"]
            n += 1
    return n


def wilson_interval(hits, n, z=1.96):
    """Wilson score interval for a hit rate, as (low, high) fractions. None when n is 0."""
    try:
        n = int(n); hits = int(hits)
    except (TypeError, ValueError):
        return None
    if n <= 0:
        return None
    hits = max(0, min(hits, n))
    p = hits / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denom
    half = z * ((p * (1.0 - p) / n + z * z / (4.0 * n * n)) ** 0.5) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


LAB_MIN_GRADED = 30


def lab_scoreboard_row(label, rows, key, pending=0, min_graded=LAB_MIN_GRADED):
    """One scoreboard row from graded rows. `key` is the hit field ("Hit" or "hit"); only H/M count."""
    hits = 0
    graded = 0
    for r in rows or []:
        if isinstance(r, dict) and r.get(key) in ("H", "M"):
            graded += 1
            if r.get(key) == "H":
                hits += 1
    band = wilson_interval(hits, graded)
    return {
        "Lab": label,
        "Hits": hits,
        "Graded": graded,
        "Pending": int(max(pending, 0)),
        "Hit rate %": (100.0 * hits / graded) if graded else None,
        "95% low %": (100.0 * band[0]) if band else None,
        "95% high %": (100.0 * band[1]) if band else None,
        "Too few": graded < min_graded,
    }


def parse_decision_line(line):
    """Pull decision, tape date, Unreal, largest drift, and tickets out of a stored line.

    Missing or unparsable fields are None (shown as "—"). Never raises on bad input.
    """
    out = {
        "decision": None,
        "tape_date": None,
        "unreal": None,
        "drift_ticker": None,
        "drift_pts": None,
        "tickets": None,
    }
    try:
        text = str(line or "").strip()
    except Exception:
        return out
    if not text:
        return out
    try:
        if re.search(r"\bNo tickets\b", text, re.I):
            out["tickets"] = 0
        else:
            m = re.search(
                r"Tickets:\s*(\d+)\s+affordable(?:\s*,\s*(\d+)\s+skipped)?",
                text, re.I,
            )
            if m:
                out["tickets"] = int(m.group(1))
            else:
                m = re.search(r"\b(?:AI has\s+)?(\d+)\s+paper tickets\b", text, re.I)
                if m:
                    out["tickets"] = int(m.group(1))
        is_hold = bool(re.search(r"\bHold\b", text, re.I))
        is_rebalance = bool(
            re.search(r"^\s*Tickets\b|\brebalance\b|\bpaper tickets\b", text, re.I)
        )
        if is_hold and not (is_rebalance and not re.search(r"\bNo tickets\b", text, re.I)):
            out["decision"] = "Hold"
        elif is_rebalance:
            out["decision"] = "rebalance"
        m = re.search(r"\bas of\s+(\d{4}-\d{2}-\d{2})\b", text, re.I)
        if m:
            out["tape_date"] = m.group(1)
        m = re.search(
            r"(?:Paper\s+)?Unreal(?:ized)?(?:\s+P(?:&|&amp;)?L)?\s+([+\-−]?\d{1,3}(?:,\d{3})*(?:\.\d+)?)\s+dollars",
            text, re.I,
        )
        if m:
            out["unreal"] = float(m.group(1).replace(",", "").replace("−", "-"))
        m = re.search(
            r"Largest(?:\s+paper)?\s+drift\s+(?:is\s+)?([A-Za-z]{1,5})\s+(?:at\s+)?([+\-−]?\d+(?:\.\d+)?)\s*(?:points|pts\.?)",
            text, re.I,
        )
        if m:
            out["drift_ticker"] = m.group(1).upper()
            out["drift_pts"] = float(m.group(2).replace("−", "-"))
    except Exception:
        return out
    return out


def iso_week_id(day):
    """Return 'YYYY-Www' for a recorded date, or None when the date is unusable."""
    label = _as_date_str(day)
    if not label:
        return None
    try:
        iso = datetime.strptime(label, "%Y-%m-%d").isocalendar()
        return "{0}-W{1:02d}".format(int(iso[0]), int(iso[1]))
    except (TypeError, ValueError):
        return None


def iso_week_range(week_id):
    """Monday and Sunday (YYYY-MM-DD) of an ISO week id such as '2026-W50'."""
    try:
        m = re.match(r"^(\d{4})-W(\d{2})$", str(week_id or ""))
        if not m:
            return None, None
        start = datetime.fromisocalendar(int(m.group(1)), int(m.group(2)), 1)
        end = start + timedelta(days=6)
        return start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")
    except Exception:
        return None, None


def format_week_label(week_id):
    """'2026-W50 (Dec 7–13)' — never raises."""
    start, end = iso_week_range(week_id)
    if not start or not end:
        return week_id or "—"
    try:
        a = datetime.strptime(start, "%Y-%m-%d")
        b = datetime.strptime(end, "%Y-%m-%d")
        if a.year != b.year:
            span = "{0} {1}, {2}–{3} {4}, {5}".format(
                a.strftime("%b"), a.day, a.year, b.strftime("%b"), b.day, b.year
            )
        elif a.month == b.month:
            span = "{0} {1}–{2}".format(a.strftime("%b"), a.day, b.day)
        else:
            span = "{0} {1}–{2} {3}".format(a.strftime("%b"), a.day, b.strftime("%b"), b.day)
        return "{0} ({1})".format(week_id, span)
    except Exception:
        return week_id or "—"


def format_unreal_dollars(value):
    if value is None or value == "—":
        return "—"
    try:
        return "{0:+,.0f} dollars".format(float(value))
    except (TypeError, ValueError):
        return "—"


def format_drift(ticker, pts):
    if not ticker or ticker == "—" or pts is None or pts == "—":
        return "—"
    try:
        return "{0} {1:+.1f}".format(str(ticker), float(pts))
    except (TypeError, ValueError):
        return "—"


def format_tickets(value):
    if value is None or value == "—":
        return "—"
    try:
        return str(int(value))
    except (TypeError, ValueError):
        return "—"


def format_pin_held(lots, cash=None, asof=None):
    """AAPL 21 / MSFT 15 / …, optional cash and cost-lock date. Never raises."""
    try:
        if not lots or not isinstance(lots, dict):
            return "—"
        order = ("AAPL", "MSFT", "JPM", "V", "KO", "BND")
        keys = [k for k in order if k in lots] + [k for k in lots if k not in order]
        bits = []
        for k in keys:
            try:
                bits.append("{0} {1:.0f}".format(k, float(lots[k])))
            except (TypeError, ValueError):
                continue
        if not bits:
            return "—"
        text = " / ".join(bits)
        extras = []
        if asof:
            extras.append("cost locked {0}".format(asof))
        if cash is not None:
            try:
                extras.append("cash ${0:,.0f}".format(float(cash)))
            except (TypeError, ValueError):
                pass
        if extras:
            text = "{0} ({1})".format(text, ", ".join(extras))
        return text
    except Exception:
        return "—"


def group_decisions_by_week(decisions):
    """One row per ISO week of the recorded date, using the latest entry in that week.

    Latest means the highest recorded date, then the later list position. Bad rows are skipped.
    """
    buckets = {}
    for i, row in enumerate(decisions or []):
        if not isinstance(row, dict):
            continue
        day = _as_date_str(row.get("date"))
        week = iso_week_id(day)
        if not week:
            continue
        prev = buckets.get(week)
        if prev is None or day > prev["date"] or (day == prev["date"] and i > prev["_i"]):
            parsed = parse_decision_line(row.get("line"))
            buckets[week] = {
                "week": week,
                "week_label": format_week_label(week),
                "date": day,
                "line": str(row.get("line") or "").strip() or "—",
                "decision": parsed["decision"] or "—",
                "tape_date": parsed["tape_date"] or "—",
                "unreal": parsed["unreal"],
                "drift_ticker": parsed["drift_ticker"] or "—",
                "drift_pts": parsed["drift_pts"],
                "tickets": parsed["tickets"],
                "_i": i,
            }
    rows = [buckets[k] for k in sorted(buckets, reverse=True)]
    for r in rows:
        r.pop("_i", None)
    return rows


def week_table_records(week_rows, live_row=None):
    """Display records for the weekly table; live_row is prepended when given."""
    records = []
    if live_row:
        records.append(live_row)
    for r in week_rows or []:
        records.append({
            "Week": r.get("week_label") or r.get("week") or "—",
            "Recorded": r.get("date") or "—",
            "Decision": r.get("decision") or "—",
            "Tape": r.get("tape_date") or "—",
            "Unreal": format_unreal_dollars(r.get("unreal")),
            "Largest drift": format_drift(r.get("drift_ticker"), r.get("drift_pts")),
            "Tickets": format_tickets(r.get("tickets")),
        })
    return records


def live_week_row(tape_date=None, unreal=None, drift_ticker=None, drift_pts=None, tickets=None, decision=None):
    """Display row labeled 'This week (live)'. Missing fields are '—'."""
    has_live = False
    tape = None
    try:
        tape = _as_date_str(tape_date)
        if tape and tape != "unknown":
            has_live = True
        else:
            tape = None
    except Exception:
        tape = None
    try:
        if unreal is not None and unreal != "—" and np.isfinite(float(unreal)):
            has_live = True
        else:
            unreal = None
    except (TypeError, ValueError):
        unreal = None
    try:
        if drift_ticker and drift_pts is not None and drift_pts != "—":
            float(drift_pts)
            has_live = True
        else:
            drift_ticker, drift_pts = None, None
    except (TypeError, ValueError):
        drift_ticker, drift_pts = None, None
    if not has_live:
        return None
    return {
        "Week": "This week (live)",
        "Recorded": "—",
        "Decision": decision or "—",
        "Tape": tape or "—",
        "Unreal": format_unreal_dollars(unreal),
        "Largest drift": format_drift(drift_ticker, drift_pts),
        "Tickets": format_tickets(tickets),
    }


def lab_scoreboard_pair(lab_grades, oos_log, pinned_guesses=None):
    """Direction-lab and MSFT OOS scoreboard rows, reusing lab_scoreboard_row."""
    lab_rows = [r for r in (lab_grades or []) if isinstance(r, dict)]
    guesses = pinned_guesses or {}
    graded_keys = {str(r.get("Ticker")) for r in lab_rows if r.get("Hit") in ("H", "M")}
    lab_pending = len([t for t in guesses if t not in graded_keys]) if guesses else 0
    oos_rows = [r for r in (oos_log or []) if isinstance(r, dict)]
    oos_pending = len([r for r in oos_rows if r.get("hit") not in ("H", "M")])
    return [
        lab_scoreboard_row("Direction lab (graded batch in backup)", lab_rows, "Hit", pending=lab_pending),
        lab_scoreboard_row("MSFT OOS log", oos_rows, "hit", pending=oos_pending),
    ]


def _md_cell(value):
    text = "—" if value is None else str(value)
    return text.replace("|", "\\|").replace("\n", " ")


def _md_table(headers, rows):
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_md_cell(c) for c in row) + " |")
    return "\n".join(lines)


def format_lab_markdown_table(lab_rows):
    headers = ["Lab", "Hits", "Graded", "Pending", "Hit rate %", "95% low %", "95% high %"]
    body = []
    for r in lab_rows or []:
        rate = r.get("Hit rate %")
        lo = r.get("95% low %")
        hi = r.get("95% high %")
        body.append([
            r.get("Lab") or "—",
            r.get("Hits", "—"),
            r.get("Graded", "—"),
            r.get("Pending", "—"),
            "—" if rate is None else "{0:.0f}".format(rate),
            "—" if lo is None else "{0:.0f}".format(lo),
            "—" if hi is None else "{0:.0f}".format(hi),
        ])
    if not body:
        body.append(["—", "—", "—", "—", "—", "—", "—"])
    return _md_table(headers, body)


def format_week_markdown_table(records):
    headers = ["Week", "Recorded", "Decision", "Tape", "Unreal", "Largest drift", "Tickets"]
    keys = headers
    body = [[r.get(k, "—") for k in keys] for r in (records or [])]
    if not body:
        body.append(["—"] * len(headers))
    return _md_table(headers, body)


WEEKLY_REPORT_DISCLAIMER = (
    "Educational simulation only — not financial advice. This is a paper simulation. "
    "No trades are sent. Past performance does not guarantee future results."
)


def weekly_report_filename(day=None):
    label = _as_date_str(day)
    if not label:
        return "weekly_report.md"
    return "weekly_report_{0}.md".format(label)


def build_weekly_report_markdown(
    report_date,
    tape_date=None,
    decision_line=None,
    unreal=None,
    drift_ticker=None,
    drift_pts=None,
    tickets=None,
    pin_lots=None,
    pin_cash=None,
    pin_asof=None,
    lab_rows=None,
    week_records=None,
    version="v2.37",
    week_id=None,
):
    """Clean Markdown for the current week. Always includes the disclaimer. Never raises."""
    try:
        day = _as_date_str(report_date) or "—"
        week_bit = format_week_label(week_id) if week_id else (iso_week_id(day) and format_week_label(iso_week_id(day)))
        tape = _as_date_str(tape_date) or (tape_date if tape_date and tape_date != "unknown" else None) or "—"
        line = str(decision_line).strip() if decision_line else "—"
        pin = format_pin_held(pin_lots, cash=pin_cash, asof=pin_asof)
        parts = [
            "# Weekly report card — {0}".format(version or "v2.37"),
            "",
            "- Date: {0} (America/Los_Angeles)".format(day),
        ]
        if week_bit:
            parts.append("- Week: {0}".format(week_bit))
        parts.extend([
            "- Tape date: {0}".format(tape),
            "- Decision line: {0}".format(line),
            "- Unreal: {0}".format(format_unreal_dollars(unreal)),
            "- Largest drift: {0}".format(format_drift(drift_ticker, drift_pts)),
            "- Tickets: {0}".format(format_tickets(tickets)),
            "- Pin held: {0}".format(pin),
            "",
            "## Lab scoreboard",
            "",
            "Scored only, never wired to tickets. Informational, not a recommendation.",
            "",
            format_lab_markdown_table(lab_rows),
            "",
            "## Week history",
            "",
            format_week_markdown_table(week_records),
            "",
            "---",
            "",
            WEEKLY_REPORT_DISCLAIMER,
        ])
        return "\n".join(parts)
    except Exception:
        return "# Weekly report card — v2.32\n\n{0}".format(WEEKLY_REPORT_DISCLAIMER)


REFRESH_REPEAT_NOTE = (
    "Refresh was pressed more than once today. The standing rule is one Refresh per Monday. "
    "This is a reminder only. It does not change Hold, the pin, or tickets."
)


def decision_dates_with_multiple_entries(decisions):
    """Recorded dates that appear more than once in paper_decisions."""
    counts = {}
    for row in decisions or []:
        if not isinstance(row, dict):
            continue
        day = _as_date_str(row.get("date"))
        if day:
            counts[day] = counts.get(day, 0) + 1
    return sorted(d for d, n in counts.items() if n > 1)


def refresh_repeat_note(decisions, session_clicks=0):
    """Gentle reminder text, or None when Refresh does not look repeated."""
    try:
        clicks = int(session_clicks or 0)
    except (TypeError, ValueError):
        clicks = 0
    if clicks > 1 or decision_dates_with_multiple_entries(decisions):
        return REFRESH_REPEAT_NOTE
    return None


def pacific_now():
    try:
        return datetime.now(ZoneInfo("America/Los_Angeles"))
    except Exception:
        return datetime.now()


def pacific_today():
    return pacific_now().strftime("%Y-%m-%d")


def record_paper_decision(line):
    text = str(line or "").strip()
    if not text:
        return False
    day = pacific_today()
    hist = list(st.session_state.get("paper_decisions") or [])
    entry = {"date": day, "line": text}
    if hist and hist[-1].get("date") == day:
        if hist[-1].get("line") == text:
            return False
        hist[-1] = entry
    else:
        hist.append(entry)
    st.session_state.paper_decisions = hist[-DECISION_HISTORY_CAP:]
    save_paper_state()
    return True


def pack_already_on_ledger(tickets_df, ledger):
    if tickets_df is None or getattr(tickets_df, "empty", True) or not ledger:
        return False
    want = {(str(r["Ticker"]), int(r["Trade shares"])) for _, r in tickets_df.iterrows()}
    if not want:
        return False
    have = {
        (str(r.get("Ticker")), int(r.get("Shares") or 0))
        for r in ledger
        if r.get("Status") in ("RECORDED — paper", "FILLED — paper")
    }
    return want.issubset(have)


def build_rebalance_plan(price_df, weight_map, capital, cost_pct, threshold, lookback):
    cols = list(price_df.columns)
    w = pd.Series(weight_map).reindex(cols).fillna(0.0).astype(float)
    if w.sum() <= 0 or len(price_df) < max(lookback + 1, 3):
        return None
    w = w / w.sum()
    start_px = price_df.iloc[-(lookback + 1)].astype(float).replace(0, np.nan)
    last_px = price_df.iloc[-1].astype(float).replace(0, np.nan)
    shares = ((w * float(capital)) / start_px).fillna(0.0)
    current_value = (shares * last_px).fillna(0.0)
    nav = float(current_value.sum())
    if nav <= 0:
        return None
    current_w = current_value / nav
    target_value = w * nav
    dollar_trade = target_value - current_value
    share_trade = (dollar_trade / last_px).replace([np.inf, -np.inf], 0.0).fillna(0.0)
    drift = current_w - w
    action, shs, dols = [], [], []
    for t in cols:
        sh = float(share_trade[t])
        if abs(sh) < 0.5:
            action.append("Hold"); shs.append(0); dols.append(0.0)
        elif sh > 0:
            action.append(f"Buy {int(round(sh))}"); shs.append(int(round(sh))); dols.append(float(dollar_trade[t]))
        else:
            action.append(f"Sell {int(round(abs(sh)))}"); shs.append(-int(round(abs(sh)))); dols.append(float(dollar_trade[t]))
    plan = pd.DataFrame({"Ticker": cols, "Target %": (w * 100).values, "Current %": (current_w * 100).values,
                         "Drift pts": (drift * 100).values, "Past threshold": np.where(drift.abs() >= threshold, "Yes", "No"),
                         "Trade $": dols, "Trade shares": shs, "Action": action})
    plan["_abs_drift"] = plan["Drift pts"].abs()
    plan = plan.sort_values("_abs_drift", ascending=False).drop(columns=["_abs_drift"]).reset_index(drop=True)
    turnover = 0.5 * float(np.abs(dols).sum())
    return {"plan": plan, "nav": nav, "turnover_pct": turnover / nav if nav else 0.0,
            "est_cost": float(np.abs(dols).sum()) * float(cost_pct),
            "needs_rebalance": bool((drift.abs() >= threshold).any()), "max_drift": float(drift.abs().max()),
            "as_of": price_df.index[-1], "from": price_df.index[-(lookback + 1)]}

def run_daily_backtest(price_df, weight_map, capital, mode, threshold, cost_pct):
    cols = list(price_df.columns)
    w_tgt = pd.Series(weight_map).reindex(cols).fillna(0.0).astype(float)
    if w_tgt.sum() <= 0 or len(price_df) < 10:
        return None
    w_tgt = w_tgt / w_tgt.sum()
    px = price_df[cols].ffill().dropna(how="all")
    rets = px.pct_change().replace([np.inf, -np.inf], 0.0).clip(-0.4, 0.4).fillna(0.0)
    n = len(px)
    port = np.zeros(n); bh = np.zeros(n)
    port[0] = float(capital); bh[0] = float(capital)
    w_cur = w_tgt.copy(); w_bh = w_tgt.copy()
    days_since = 0; reb_count = 0; cost_paid = 0.0
    for i in range(1, n):
        r = rets.iloc[i].reindex(cols).fillna(0.0)
        port[i] = port[i - 1] * (1.0 + float((w_cur * r).sum()))
        bh[i] = bh[i - 1] * (1.0 + float((w_bh * r).sum()))
        w_cur = w_cur * (1.0 + r)
        if w_cur.sum() > 0:
            w_cur = w_cur / w_cur.sum()
        w_bh = w_bh * (1.0 + r)
        if w_bh.sum() > 0:
            w_bh = w_bh / w_bh.sum()
        days_since += 1
        do_reb = False
        if mode in ("Quarterly", "Hybrid") and days_since >= 63:
            do_reb = True
        if mode in ("Threshold", "Hybrid") and float((w_cur - w_tgt).abs().max()) >= threshold:
            do_reb = True
        if do_reb:
            traded = float((w_cur - w_tgt).abs().sum())
            fee = float(port[i]) * float(cost_pct) * traded
            port[i] = max(port[i] - fee, 1.0)
            cost_paid += fee
            w_cur = w_tgt.copy()
            days_since = 0
            reb_count += 1
    pv = pd.Series(port, index=px.index, name="Portfolio")
    bhv = pd.Series(bh, index=px.index, name="Buy & Hold")
    daily = pv.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    years = max((px.index[-1] - px.index[0]).days / 365.25, 1.0 / 252)
    final = float(pv.iloc[-1])
    ann_ret = (final / float(capital)) ** (1.0 / years) - 1.0 if final > 0 else np.nan
    ann_vol = float(daily.std() * np.sqrt(252)) if len(daily) > 2 else np.nan
    sharpe = float(ann_ret / ann_vol) if np.isfinite(ann_vol) and ann_vol > 1e-8 else np.nan
    dd = (pv.cummax() - pv) / pv.cummax()
    return {"pv": pv, "bh": bhv, "final": final, "ann_ret": ann_ret, "ann_vol": ann_vol,
            "sharpe": sharpe, "max_dd": float(dd.max()) if len(dd) else np.nan,
            "reb_count": reb_count, "cost_paid": cost_paid, "days": n}

def extract_close(data, ticker=None):
    if data is None or getattr(data, "empty", True):
        return None
    if isinstance(data.columns, pd.MultiIndex):
        close = data["Close"].copy() if "Close" in data.columns.get_level_values(0) else data.iloc[:, [0]].copy()
    elif "Close" in data.columns:
        close = data[["Close"]].copy()
    else:
        close = data.iloc[:, [0]].copy()
    if isinstance(close, pd.Series):
        close = close.to_frame()
    close.columns = [str(c).upper() for c in close.columns]
    if ticker and close.shape[1] == 1:
        close.columns = [ticker]
    return close

@st.cache_data(ttl=3600, show_spinner=False)
def fetch_one_ticker(ticker, years):
    end = datetime.today(); start = end - timedelta(days=years * 365 + 30)
    try:
        data = yf.download(ticker, start=start.strftime("%Y-%m-%d"), end=end.strftime("%Y-%m-%d"), auto_adjust=True, progress=False, threads=False)
        close = extract_close(data, ticker)
        if close is None or close.empty:
            return None
        close = close.ffill().bfill()
        return close if close.iloc[:, 0].notna().sum() >= 50 else None
    except Exception:
        return None

@st.cache_data(ttl=3600, show_spinner=False)
def fetch_yfinance_prices(tickers_tuple, years):
    tickers_list = [str(t).upper() for t in tickers_tuple]
    end = datetime.today(); start = end - timedelta(days=years * 365 + 30)
    dropped = []
    try:
        data = yf.download(tickers_list, start=start.strftime("%Y-%m-%d"), end=end.strftime("%Y-%m-%d"), auto_adjust=True, progress=False, threads=False)
        prices = extract_close(data)
        prices = pd.DataFrame() if prices is None else prices.dropna(how="all")
        if not prices.empty:
            keep = [c for c in prices.columns if prices[c].notna().sum() > 50]
            prices = prices[keep].ffill().bfill() if keep else pd.DataFrame()
        for t in [x for x in tickers_list if x not in list(prices.columns)]:
            one = fetch_one_ticker(t, years)
            if one is not None:
                prices = one.join(prices, how="outer") if not prices.empty else one.copy()
            else:
                dropped.append(t)
        if prices.empty:
            return None, False, "yfinance returned empty data", dropped
        prices = prices.ffill().bfill()[[t for t in tickers_list if t in prices.columns]]
        if len(prices) < 100:
            return None, False, f"Too few rows ({len(prices)})", dropped
        msg = f"Loaded {len(prices)} trading days for {list(prices.columns)}"
        if dropped:
            msg += f" | still missing: {dropped}"
        return prices, True, msg, dropped
    except Exception as e:
        return None, False, f"yfinance error: {str(e)[:120]}", tickers_list

@st.cache_data(ttl=3600, show_spinner=False)
def fetch_sp500(years):
    end = datetime.today(); start = end - timedelta(days=years * 365 + 30)
    try:
        data = yf.download("^GSPC", start=start.strftime("%Y-%m-%d"), end=end.strftime("%Y-%m-%d"), auto_adjust=True, progress=False, threads=False)
        series = to_1d_series(extract_close(data, "S&P 500"), "S&P 500")
        if series is None or len(series) < 100:
            return None, False, "S&P 500 too short"
        return series, True, f"Loaded {len(series)} S&P 500 days"
    except Exception as e:
        return None, False, f"S&P 500 error: {str(e)[:120]}"

def load_prices(tickers, years, force_demo_flag):
    if force_demo_flag:
        return get_demo_prices(tickers, years), get_demo_benchmark(years), "Demo (forced)", "Demo S&P 500", "Force Demo Mode is ON — using synthetic data.", []
    prices, success, msg, dropped = fetch_yfinance_prices(tuple(tickers), years)
    bench, b_ok, b_msg = fetch_sp500(years)
    if not success or prices is None:
        prices = get_demo_prices(tickers, years)
        source, message, dropped = "Demo (fallback)", f"Live fetch failed → {msg}. Switched to synthetic data.", []
    else:
        source, message = "Live (yfinance)", msg
    if not (b_ok and bench is not None):
        bench = get_demo_benchmark(years)
        bench_source = f"Demo S&P 500 ({b_msg})"
    else:
        bench_source = "Live S&P 500 (^GSPC)"
    return prices, to_1d_series(bench, "S&P 500"), source, bench_source, message, dropped

def optimize_weights(mu, S, tickers_list, risk):
    bounds = risk_bounds(tickers_list, risk)
    target_vol = VOL_TARGETS[risk]
    sleeve = BND_BOUNDS[risk]
    method = f"target vol {target_vol:.0%} + BND sleeve {sleeve[0]:.0%}-{sleeve[1]:.0%}"
    try:
        ef = EfficientFrontier(mu, S, weight_bounds=bounds)
        ef.add_objective(objective_functions.L2_reg, gamma=L2_GAMMA)
        ef.efficient_risk(target_vol)
        return ef.clean_weights(cutoff=0.02), method
    except Exception:
        try:
            ef = EfficientFrontier(mu, S, weight_bounds=bounds)
            ef.add_objective(objective_functions.L2_reg, gamma=L2_GAMMA)
            ef.max_sharpe(risk_free_rate=0.03)
            return ef.clean_weights(cutoff=0.02), method + " (max Sharpe inside sleeve)"
        except Exception:
            lo, hi = sleeve
            bnd = (lo + hi) / 2 if "BND" in tickers_list else 0.0
            rest = [t for t in tickers_list if t != "BND"]
            w = {t: ((1 - bnd) / len(rest) if rest else 0.0) for t in rest}
            if "BND" in tickers_list:
                w["BND"] = bnd
            return w, method + " (sleeve fallback)"

need_reload = (
    st.session_state.prices is None or st.session_state.last_tickers != tickers
    or st.session_state.last_backtest_years != backtest_years or st.session_state.last_force_demo != force_demo
)
if need_reload:
    with st.spinner("Loading market data..."):
        prices, bench, source, bench_source, message, dropped = load_prices(tickers, backtest_years, force_demo)
        st.session_state.prices = prices
        st.session_state.benchmark = bench
        st.session_state.data_source = source
        st.session_state.benchmark_source = bench_source
        st.session_state.load_message = message
        st.session_state.dropped_tickers = dropped
        st.session_state.status_shown = False
        st.session_state.last_tickers = tickers
        st.session_state.last_backtest_years = backtest_years
        st.session_state.last_force_demo = force_demo

if st.session_state.load_message and not st.session_state.status_shown:
    (st.success if "Live" in st.session_state.data_source else st.info)(st.session_state.load_message)
    if st.session_state.dropped_tickers:
        st.warning(f"Live fetch could not load: {st.session_state.dropped_tickers}")
    st.session_state.status_shown = True

prices = st.session_state.prices
if prices is not None:
    stale, tape_label, expected_day = tape_staleness(last_close_label(prices))
    if stale:
        st.warning(
            "Tape is behind the market. Latest close in the data is {0}. "
            "The most recent completed NYSE session is {1}. "
            "The data provider may be delayed. Try Refresh after the 16:00 ET close "
            "(allow until about 16:30 ET), or check again later. "
            "Simulation only — not financial advice.".format(tape_label, expected_day)
        )
if st.session_state.get("refresh_done_this_session"):
    if st.session_state.get("backup_downloaded_this_session"):
        backup_status = "Backup downloaded this session ✓"
    else:
        backup_status = "Not yet downloaded this session"
    st.info(
        "After Refresh, download paper_state.json from the "
        "**Paper state backup — download after Refresh** expander at the bottom of this page. "
        "The Space disk is temporary and can wipe this file on restart. "
        "{0}. Simulation only — not financial advice.".format(backup_status)
    )
benchmark = to_1d_series(st.session_state.benchmark, "S&P 500")
non_esg = ["JPM"] if esg_toggle else []
active_tickers = [t for t in prices.columns if t not in non_esg] or list(prices.columns)
prices = prices[active_tickers]
returns = prices.pct_change().replace([np.inf, -np.inf], np.nan).clip(-0.5, 0.5)
returns = returns.dropna(thresh=max(1, int(len(returns.columns) * 0.5))).dropna(how="all", axis=1)
if returns.empty:
    st.error("No usable returns after cleaning.")
    st.stop()

mu = expected_returns.mean_historical_return(prices).fillna(0.0).clip(-0.3, 0.3)
if mu.max() <= 0.03:
    mu = mu + 0.06
try:
    S = risk_models.CovarianceShrinkage(prices).ledoit_wolf()
except Exception:
    S = risk_models.sample_cov(prices)
S = pd.DataFrame(np.nan_to_num(np.asarray(S), nan=0.0, posinf=1.0, neginf=-1.0),
                 index=list(prices.columns), columns=list(prices.columns))
S = (S + S.T) / 2
S.values[np.diag_indices_from(S)] += 1e-6

target_vol = VOL_TARGETS[risk_level]
model_weights, opt_method = optimize_weights(mu, S, list(prices.columns), risk_level)

if pin_applies(
    risk_level, esg_toggle, bool(st.session_state.get("use_override")),
    initial_capital, tickers,
):
    apply_pinned_seed()

with tab1:
    st.subheader("Optimized Portfolio")
    st.markdown("Risk sets a BND sleeve, then the optimizer fills the rest. Simulation only.")
    st.caption(f"Data source: **{st.session_state.data_source}**")
    use_override = st.checkbox("Use my weights instead of the optimizer", value=st.session_state.use_override)
    st.session_state.use_override = use_override
    if use_override:
        cols = st.columns(min(6, len(active_tickers)))
        raw_override = {}
        for i, t in enumerate(active_tickers):
            raw_override[t] = cols[i % len(cols)].slider(t, 0, 100, int(round(model_weights.get(t, 0) * 100)), key=f"ow_{t}")
        total_raw = sum(raw_override.values())
        weights = dict(model_weights) if total_raw <= 0 else {t: raw_override[t] / total_raw for t in active_tickers}
        weight_source = "Optimizer (override empty)" if total_raw <= 0 else "User override"
    else:
        weights = dict(model_weights); weight_source = "Optimizer"

    excluded = [t for t, w in weights.items() if w <= 0]
    cur_dd, peak_dd, dd_series = portfolio_drawdown(prices, weights)
    rb_lookback = {"Quarterly": 63, "Threshold": 21, "Hybrid": 42}.get(rebalance_mode, 21)
    rb = build_rebalance_plan(prices, weights, initial_capital, trans_cost_pct, threshold_pct, rb_lookback)
    bnd_w = float(weights.get("BND", 0.0))
    lo_b, hi_b = BND_BOUNDS[risk_level] if "BND" in active_tickers else (0, 0)
    book_vol = portfolio_vol(weights, S)
    stop_hit = np.isfinite(cur_dd) and cur_dd >= stop_loss_pct / 100.0

    v1, v2, v3 = st.columns(3)
    v1.metric("Risk setting", risk_level)
    v2.metric("Target vol", f"{target_vol:.0%}")
    v3.metric("Estimated book vol", f"{book_vol:.0%}" if np.isfinite(book_vol) else "n/a")
    why = (f"Risk **{risk_level}** → target **{target_vol:.0%}** vol, BND sleeve **{lo_b:.0%}–{hi_b:.0%}**. "
           f"Actual BND **{bnd_w:.0%}**. Estimated book vol **{book_vol:.0%}**. Method: **{opt_method}**.")
    if excluded:
        why += f" Cutoff: **{', '.join(excluded)}**."
    st.info(why)
    try:
        last_px_b = prices.iloc[-1].astype(float)
        book_b = paper_book(
            weights, prices, initial_capital, st.session_state.paper_ledger,
            seed_cost_px=st.session_state.get("paper_seed_cost") or None,
            seed_lots=st.session_state.get("paper_seed_lots") or None,
            seed_cash_locked=st.session_state.get("paper_seed_cash"),
        )
        plan_b = paper_plan_from_book(book_b[0], float(book_b[3]), weights, last_px_b, threshold=threshold_pct)
        if plan_b is not None and not plan_b.empty and "Drift pts" in plan_b.columns:
            top_b = plan_b.iloc[plan_b["Drift pts"].abs().idxmax()]
            n_act = int((plan_b["Action"] != "Hold").sum())
            if n_act == 0:
                st.success(
                    "AI decision: Hold as of {0}. Paper drift inside the {1:.0f} percent threshold. "
                    "Largest drift {2} {3:+.1f} points.{4} Monitoring has tickets and history. Simulation only.".format(
                        last_close_label(prices), threshold_pct * 100.0, str(top_b["Ticker"]),
                        float(top_b["Drift pts"]), unreal_bit_from_book(book_b)
                    )
                )
            else:
                st.warning(
                    "AI decision: {0} paper tickets vs the book. "
                    "Largest drift {1} {2:+.1f} points. Open Monitoring to record. Simulation only. Not sent.".format(
                        n_act, str(top_b["Ticker"]), float(top_b["Drift pts"])
                    )
                )
    except Exception:
        pass
    df = pd.DataFrame(list(weights.items()), columns=["Ticker", "Weight"]).sort_values("Weight", ascending=False).reset_index(drop=True)
    left, right = st.columns([1.1, 1])
    with left:
        st.dataframe(df.style.format({"Weight": "{:.1%}"}), use_container_width=True, hide_index=True)
        st.caption(f"Weight source: **{weight_source}**")
    with right:
        pie_df = df[df["Weight"] > 0].copy()
        fig_pie = go.Figure(data=[go.Pie(labels=pie_df["Ticker"], values=pie_df["Weight"], hole=0.35, textinfo="label+percent")])
        fig_pie.update_layout(title="Target Allocation", height=320, margin=dict(t=40, b=10, l=10, r=10))
        st.plotly_chart(fig_pie, use_container_width=True)
    try:
        latest = get_latest_prices(prices)
        da = DiscreteAllocation(weights, latest, total_portfolio_value=initial_capital)
        shares, leftover = da.lp_portfolio()
        st.write("**Suggested whole-share allocation**")
        st.dataframe(pd.DataFrame(list(shares.items()), columns=["Ticker", "Shares"]), use_container_width=True, hide_index=True)
        st.metric("Cash Leftover", f"${leftover:,.2f}")
    except Exception as e:
        st.warning(f"Share allocation skipped: {str(e)[:120]}")
    st.info("Simulated target only. Not a trade recommendation.")

with tab2:
    st.subheader("Backtest Results")
    st.caption("Daily path. Simulation only.")
    if st.button("Run Full Backtest", type="primary"):
        with st.spinner("Walking the daily path..."):
            bt = run_daily_backtest(prices, weights, initial_capital, rebalance_mode, threshold_pct, trans_cost_pct)
        if bt is None:
            st.error("Not enough data to backtest.")
        else:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=bt["pv"].index, y=bt["pv"], name="Portfolio (rebalanced)", line=dict(width=2)))
            fig.add_trace(go.Scatter(x=bt["bh"].index, y=bt["bh"], name="Buy & Hold (same start weights)"))
            fig.update_layout(title="Cumulative Portfolio Value (daily)", yaxis_title="Value ($)", height=450)
            st.plotly_chart(fig, use_container_width=True)
            c = st.columns(4)
            c[0].metric("Final Value", f"${bt['final']:,.0f}")
            c[1].metric("Annualized Return", f"{bt['ann_ret']:.1%}" if np.isfinite(bt["ann_ret"]) else "n/a")
            c[2].metric("Sharpe Ratio", f"{bt['sharpe']:.2f}" if np.isfinite(bt["sharpe"]) else "n/a")
            c[3].metric("Max Drawdown", f"-{bt['max_dd']:.1%}" if np.isfinite(bt["max_dd"]) else "n/a")

with tab3:
    st.subheader("Sensitivity Analysis")
    if st.button("Run Full Sensitivity Sweep", type="primary"):
        with st.spinner("Running 18 parallel backtests..."):
            def run_scenario(r, th, c):
                w, _ = optimize_weights(mu, S, list(prices.columns), r)
                bt = run_daily_backtest(prices, w, initial_capital, "Hybrid", th, c)
                if bt is None:
                    return {"Risk": r, "Threshold (%)": th * 100, "Cost (%)": c * 100, "Sharpe": np.nan}
                return {"Risk": r, "BND %": w.get("BND", 0) * 100, "Threshold (%)": th * 100,
                        "Cost (%)": c * 100, "Annual Return": bt["ann_ret"], "Sharpe": bt["sharpe"],
                        "Max Drawdown": bt["max_dd"], "Final Value": bt["final"]}
            start_time = time.time()
            scenarios = joblib.Parallel(n_jobs=-1)(joblib.delayed(run_scenario)(r, th, c) for r in ["Low", "Medium", "High"] for th in [0.03, 0.05, 0.10] for c in [0.001, 0.005])
            st.success(f"Completed 18 scenarios in {time.time() - start_time:.1f} seconds")
            sens = pd.DataFrame(scenarios).sort_values("Sharpe", ascending=False).reset_index(drop=True)
            st.caption("Same live window. Hybrid path. Simulation only — not a forecast.")
            st.dataframe(
                sens.style.format({
                    "BND %": "{:.1f}%",
                    "Threshold (%)": "{:.0f}%",
                    "Cost (%)": "{:.1f}%",
                    "Annual Return": "{:.1%}",
                    "Sharpe": "{:.2f}",
                    "Max Drawdown": "{:.1%}",
                    "Final Value": "${:,.0f}",
                }, na_rep="n/a"),
                use_container_width=True,
                hide_index=True,
            )

with tab4:
    st.subheader("Live Insights")
    st.caption(f"**{st.session_state.data_source}** • {weight_source}")
    try:
        last_px_i = prices.iloc[-1].astype(float)
        book_i = paper_book(
            weights, prices, initial_capital, st.session_state.paper_ledger,
            seed_cost_px=st.session_state.get("paper_seed_cost") or None,
            seed_lots=st.session_state.get("paper_seed_lots") or None,
            seed_cash_locked=st.session_state.get("paper_seed_cash"),
        )
        plan_i = paper_plan_from_book(book_i[0], float(book_i[3]), weights, last_px_i, threshold=threshold_pct)
        if plan_i is not None and not plan_i.empty and "Drift pts" in plan_i.columns:
            top_i = plan_i.iloc[plan_i["Drift pts"].abs().idxmax()]
            n_act = int((plan_i["Action"] != "Hold").sum())
            if n_act == 0:
                st.success(
                    "AI decision: Hold as of {0}. Paper drift inside the {1:.0f} percent threshold. "
                    "Largest drift {2} {3:+.1f} points.{4} Tape below is prices only. Simulation only.".format(
                        last_close_label(prices), threshold_pct * 100.0, str(top_i["Ticker"]),
                        float(top_i["Drift pts"]), unreal_bit_from_book(book_i)
                    )
                )
            else:
                st.warning(
                    "AI decision: {0} paper tickets. Largest drift {1} {2:+.1f} points. "
                    "Open Monitoring to record. Simulation only. Not sent.".format(
                        n_act, str(top_i["Ticker"]), float(top_i["Drift pts"])
                    )
                )
    except Exception:
        pass
    try:
        latest_prices = prices.iloc[-1]; prev_prices = prices.iloc[-2]
        daily_pct = ((latest_prices / prev_prices) - 1) * 100
        five_day_pct = prices.apply(lambda s: period_return(s, 5))
        one_month_pct = prices.apply(lambda s: period_return(s, 21))
        sp_1d = period_return(benchmark, 1); sp_5d = period_return(benchmark, 5); sp_1m = period_return(benchmark, 21)
        insight_df = pd.DataFrame({"Latest Price": latest_prices.astype(float), "1-Day %": daily_pct.astype(float),
                                  "5-Day %": five_day_pct.astype(float), "1-Month %": one_month_pct.astype(float),
                                  "vs S&P 1-Day": (daily_pct - sp_1d).astype(float),
                                  "vs S&P 5-Day": (five_day_pct - sp_5d).astype(float),
                                  "vs S&P 1-Month": (one_month_pct - sp_1m).astype(float)})
        insight_df.index.name = "Ticker"
        pct_cols = ["1-Day %", "5-Day %", "1-Month %", "vs S&P 1-Day", "vs S&P 5-Day", "vs S&P 1-Month"]
        st.dataframe(insight_df.style.format({"Latest Price": "${:.2f}", "1-Day %": "{:+.2f}%", "5-Day %": "{:+.2f}%",
                    "1-Month %": "{:+.2f}%", "vs S&P 1-Day": "{:+.2f}%", "vs S&P 5-Day": "{:+.2f}%",
                    "vs S&P 1-Month": "{:+.2f}%"}).map(color_pnl, subset=pct_cols), use_container_width=True)
    except Exception as e:
        st.exception(e)
    st.info("Not an investment recommendation.")

with tab5:
    st.subheader("Monitoring & Safeguards")
    issues = []
    if np.isfinite(cur_dd) and cur_dd >= dd_alert_pct / 100.0:
        issues.append(f"drawdown {cur_dd:.1%} ≥ {dd_alert_pct}% alert")
    if stop_hit:
        issues.append(f"paper stop-loss {stop_loss_pct}% would halt new tickets")
    if rb is not None and rb["needs_rebalance"]:
        issues.append(f"drift {rb['max_drift']:.1%} past {threshold_pct:.0%} threshold")
    if issues:
        st.warning("Status: Watch — " + "; ".join(issues) + ". No trade was placed.")
    else:
        st.success("Status: OK — drawdown under alert and stop. Simulation only.")

    if stop_hit:
        st.error("Paper stop-loss hit. Current drawdown is at or above the stop. No trade was placed.")
    elif np.isfinite(cur_dd):
        st.success("Paper stop-loss is below the stop. Tickets still paper-only.")

    last_px_log = prices.iloc[-1].astype(float)
    book_log = paper_book(
        weights, prices, initial_capital, st.session_state.paper_ledger,
        seed_cost_px=st.session_state.get("paper_seed_cost") or None,
        seed_lots=st.session_state.get("paper_seed_lots") or None,
        seed_cash_locked=st.session_state.get("paper_seed_cash"),
    )
    plan_log = paper_plan_from_book(book_log[0], float(book_log[3]), weights, last_px_log, threshold=threshold_pct)
    raw_log = plan_log[plan_log["Action"] != "Hold"].copy() if not plan_log.empty else plan_log
    keep_log, skip_log, _ = affordable_tickets(raw_log, last_px_log, float(book_log[1]))
    n_tickets = 0 if keep_log is None or keep_log.empty else int(len(keep_log))
    n_skipped = 0 if skip_log is None or skip_log.empty else int(len(skip_log))
    n_filled = sum(1 for r in st.session_state.paper_ledger if r.get("Status") == "FILLED — paper")
    log_lines = [
        "Paper book is **seeded from target whole shares**, then filled tickets are deltas.",
        f"Risk **{risk_level}**, BND **{bnd_w:.0%}**, data **{st.session_state.data_source}**.",
        f"Affordable paper tickets: **{n_tickets}**. Skipped (cannot pay): **{n_skipped}**. Filled (paper): **{n_filled}**.",
        "AI decision: **Hold** (paper drift inside threshold)." if n_tickets == 0 and n_skipped == 0 else "AI decision: tickets listed below. Still paper-only.",
        "Tickets include a plain-language **why**. Action: **list / record / paper-fill only**. No orders sent.",
    ]
    st.markdown("**Decision log (simulation)**")
    st.info("\n\n".join(f"- {line}" for line in log_lines))

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Data source", st.session_state.data_source)
    m2.metric("BND weight", f"{bnd_w:.0%}")
    m3.metric("Paper stop-loss", f"{stop_loss_pct}%")
    m4.metric("Estimated book vol", f"{book_vol:.0%}" if np.isfinite(book_vol) else "n/a")
    d1, d2, d3 = st.columns(3)
    d1.metric("Current drawdown", f"-{cur_dd:.1%}" if np.isfinite(cur_dd) else "n/a")
    d2.metric("Peak drawdown", f"-{peak_dd:.1%}" if np.isfinite(peak_dd) else "n/a")
    d3.metric("Alert level", f"{dd_alert_pct}%")
    if dd_series is not None and len(dd_series) > 5:
        fig_dd = go.Figure()
        fig_dd.add_trace(go.Scatter(x=dd_series.index, y=(-dd_series * 100), name="Drawdown %", fill="tozeroy"))
        fig_dd.add_hline(y=-dd_alert_pct, line_dash="dash", line_color="orange", annotation_text="Alert")
        fig_dd.add_hline(y=-stop_loss_pct, line_dash="dot", line_color="red", annotation_text="Stop")
        fig_dd.update_layout(height=280, margin=dict(t=20, b=20), yaxis_title="Drawdown (%)")
        st.plotly_chart(fig_dd, use_container_width=True)

    tickets = pd.DataFrame()
    last_px = prices.iloc[-1].astype(float)
    with st.expander("Model book (not paper lots) — open to compare", expanded=False):
        st.caption(
            "This table is the simulated model book. "
            "It can show a different NAV and different tickets than your paper lots. "
            "Record uses the paper tickets, not this table. Simulation only."
        )
        show_holds = st.checkbox("Show Hold rows", value=False)
        if rb is None:
            st.warning("Not enough history to build a rebalance plan.")
        else:
            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Simulated NAV", f"${rb['nav']:,.0f}")
            r2.metric("Max drift", f"{rb['max_drift']:.1%}")
            r3.metric("Turnover", f"{rb['turnover_pct']:.1%}")
            r4.metric("Est. cost", f"${rb['est_cost']:,.2f}")
            plan_view = rb["plan"].copy()
            if not show_holds:
                plan_view = plan_view[plan_view["Action"] != "Hold"]
            if plan_view.empty:
                st.success("No simulated buys or sells. Everything is Hold.")
            else:
                st.dataframe(plan_view.style.format({
                    "Target %": "{:.1f}%", "Current %": "{:.1f}%", "Drift pts": "{:+.2f}",
                    "Trade shares": "{:.0f}", "Trade $": "${:+,.0f}",
                }), use_container_width=True, hide_index=True)
    if rb is None:
        st.warning("Not enough history to build a rebalance plan.")
    else:
        st.markdown("**AI tickets (paper book, not sent)**")
        book_now = paper_book(
            weights, prices, initial_capital, st.session_state.paper_ledger,
            seed_cost_px=st.session_state.get("paper_seed_cost") or None,
            seed_lots=st.session_state.get("paper_seed_lots") or None,
            seed_cash_locked=st.session_state.get("paper_seed_cash"),
        )
        pos_now, start_cash, _, paper_nav_now = book_now[0], float(book_now[1]), book_now[2], float(book_now[3])
        paper_plan = paper_plan_from_book(pos_now, paper_nav_now, weights, last_px, threshold=threshold_pct)
        raw_tickets = paper_plan[paper_plan["Action"] != "Hold"].copy() if not paper_plan.empty else paper_plan
        tickets, skipped, leftover_after = affordable_tickets(raw_tickets, last_px, start_cash)
        if stop_hit:
            st.caption("Paper stop-loss is ON. Record is blocked.")
        if raw_tickets.empty:
            drift_bit = ""
            if paper_plan is not None and not getattr(paper_plan, "empty", True) and "Drift pts" in paper_plan.columns:
                top = paper_plan.iloc[paper_plan["Drift pts"].abs().idxmax()]
                drift_bit = " Largest paper drift is {0} at {1:+.1f} points.".format(
                    str(top["Ticker"]), float(top["Drift pts"])
                )
            unreal_now = book_now[4] if len(book_now) > 4 else None
            if unreal_now is not None and np.isfinite(unreal_now):
                mark_bit = " Paper Unreal {0:+,.0f} dollars vs pinned cost.".format(float(unreal_now))
            else:
                mark_bit = ""
            hold_line = (
                "Hold as of {0}. Drift inside {1:.0f} percent threshold.{2}{3} No tickets.".format(
                    last_close_label(prices), threshold_pct * 100.0, drift_bit, mark_bit
                )
            )
            st.info(
                "AI decision: Hold as of {0}. Paper-book drift is inside the {1:.0f} percent threshold.{2}{3} "
                "No tickets. Simulation only. Not sent.".format(
                    last_close_label(prices), threshold_pct * 100.0, drift_bit, mark_bit
                )
            )
            record_paper_decision(hold_line)
        else:
            st.caption(
                "Tickets are vs your paper lots, not the simulated planner NAV. "
                "Sells first, then buys leftover cash can pay. Simulation only."
            )
            blotter = tickets[["Ticker", "Action", "Trade shares", "Trade $"]].rename(
                columns={"Trade shares": "Shares", "Trade $": "Notional $"}
            ) if not tickets.empty else pd.DataFrame(columns=["Ticker", "Action", "Shares", "Notional $"])
            if not blotter.empty:
                blotter.insert(0, "Side", blotter["Action"].str.split().str[0])
                blotter["Status"] = "HALTED — paper stop" if stop_hit else "PAPER — not sent"
                st.dataframe(blotter.style.format({"Shares": "{:.0f}", "Notional $": "${:+,.0f}"}),
                             use_container_width=True, hide_index=True)
                if not skipped.empty:
                    skip_view = skipped[["Ticker", "Action", "Trade shares", "Trade $"]].rename(
                        columns={"Trade shares": "Shares", "Trade $": "Notional $"}
                    )
                    skip_view.insert(0, "Side", skip_view["Action"].str.split().str[0])
                    skip_view["Status"] = "SKIPPED — cannot pay"
                    st.caption("Dropped (leftover cash cannot pay these buys):")
                    st.dataframe(skip_view.style.format({"Shares": "{:.0f}", "Notional $": "${:+,.0f}"}),
                                 use_container_width=True, hide_index=True)
            else:
                st.caption("No affordable tickets. Why-box below is the full list. Simulation only.")
            why = []
            if not tickets.empty:
                for _, row in tickets.iterrows():
                    why.append(explain_ticket(row, "keep", risk_level))
            if not skipped.empty:
                has_keep = not tickets.empty
                for _, row in skipped.iterrows():
                    why.append(explain_ticket(row, "skip", risk_level, has_keep=has_keep))
            if why:
                st.markdown("**Why these tickets (simulation)**")
                st.info('\n\n'.join("- " + line for line in why))
            n_keep = 0 if tickets is None or tickets.empty else int(len(tickets))
            n_skip = 0 if skipped is None or skipped.empty else int(len(skipped))
            record_paper_decision(
                "Tickets: {0} affordable, {1} skipped. Paper-only. Not sent.".format(n_keep, n_skip)
            )

        with st.expander("Phase 11 drift dry run — still your click", expanded=True):
            st.caption(
                "This is a dry run. A name past the 5 percent line would be a paper ticket. "
                "Nothing is sent. Fill still needs your click. Simulation only."
            )
            if raw_tickets is None or getattr(raw_tickets, "empty", True):
                st.caption("No dry-run tickets. Nothing is past 5 percent. Hold stays Hold.")
            else:
                dry_rows = []
                for _, row in raw_tickets.iterrows():
                    d = float(row["Drift pts"]) if "Drift pts" in row and np.isfinite(row["Drift pts"]) else np.nan
                    side = "overweight" if (np.isfinite(d) and d > 0) else "underweight"
                    dry_rows.append({
                        "Ticker": str(row["Ticker"]),
                        "Action": str(row["Action"]),
                        "Drift pts": d,
                        "Why": "{0} is {1} by {2:.1f} points. Past the Hold line. Dry run only. Still your click.".format(
                            str(row["Ticker"]), side, abs(d) if np.isfinite(d) else 0.0
                        ),
                    })
                dry_df = pd.DataFrame(dry_rows)
                st.dataframe(
                    dry_df.style.format({"Drift pts": "{:+.1f}"}),
                    use_container_width=True,
                    hide_index=True,
                )
                st.caption("Dry run only. Record and Fill are still below, and still your click. Not sent.")

        with st.expander("Phase 8 watch list — not a ticket", expanded=True):
            st.caption(
                "A name past 3 points of drift, and still inside the 5 percent Hold line, is a watch. "
                "Plain why only. No Record. No Fill. Hold stays Hold. Simulation only."
            )
            watches = []
            if paper_plan is not None and not getattr(paper_plan, "empty", True) and "Drift pts" in paper_plan.columns:
                for _, row in paper_plan.iterrows():
                    d = float(row["Drift pts"]) if np.isfinite(row["Drift pts"]) else 0.0
                    if 3.0 <= abs(d) < (threshold_pct * 100.0):
                        side = "overweight" if d > 0 else "underweight"
                        watches.append({
                            "Ticker": str(row["Ticker"]),
                            "Drift pts": d,
                            "Why": "{0} is {1} by {2:.1f} points. Inside the Hold line. Watch only.".format(
                                str(row["Ticker"]), side, abs(d)
                            ),
                        })
            if not watches:
                st.caption("No watches. Nothing is past 3 points and still inside 5. Not a ticket.")
            else:
                watch_df = pd.DataFrame(watches)
                st.dataframe(
                    watch_df.style.format({"Drift pts": "{:+.1f}"}),
                    use_container_width=True,
                    hide_index=True,
                )
                st.caption("Watch only. This does not list a ticket and does not change Hold.")

        with st.expander("Phase 10 book stress — not a ticket", expanded=True):
            st.caption(
                "If a name drops 10 percent from the last close, Unreal is the mark vs pinned cost. "
                "All-six is every name down 10 percent. No Record. No Fill. Hold stays Hold. Simulation only."
            )
            stress_rows = []
            if pos_now is not None and not getattr(pos_now, "empty", True):
                for _, row in pos_now.iterrows():
                    sh = float(row.get("Net shares") or 0)
                    avg = float(row.get("Avg cost") or np.nan)
                    px = float(row.get("Last px") or np.nan)
                    now_u = float(row.get("Unreal $") or np.nan)
                    if not (sh and np.isfinite(avg) and np.isfinite(px)):
                        continue
                    stressed_px = px * 0.9
                    stressed_u = (stressed_px - avg) * sh
                    stress_rows.append({
                        "Ticker": str(row["Ticker"]),
                        "Last px": px,
                        "Unreal now $": now_u,
                        "Unreal if -10% $": stressed_u,
                    })
            if not stress_rows:
                st.caption("Not enough book data for a stress. Not a ticket.")
            else:
                stress_df = pd.DataFrame(stress_rows)
                st.dataframe(
                    stress_df.style.format({
                        "Last px": "${:,.2f}",
                        "Unreal now $": "${:+,.0f}",
                        "Unreal if -10% $": "${:+,.0f}",
                    }),
                    use_container_width=True,
                    hide_index=True,
                )
                now_sum = float(stress_df["Unreal now $"].sum())
                hit_sum = float(stress_df["Unreal if -10% $"].sum())
                st.caption(
                    "Book Unreal now {0:+,.0f} dollars. If all six drop 10 percent, Unreal is {1:+,.0f} dollars. "
                    "Not a ticket. Simulation only.".format(now_sum, hit_sum)
                )

        with st.expander("Phase 7 direction scorecard — CLOSED, not a ticket", expanded=False):
            st.caption(
                "CLOSED. Naive last-close rule. Graded calls are 4 of 12. In-sample hit rate is a coin flip. "
                "A new rule must beat 55 percent in-sample before it gets a graded call. This does not list tickets or change Hold."
            )
            names = [t for t in PINNED_SEED_TICKERS if t in prices.columns]
            if not names:
                names = [str(c) for c in prices.columns]
            rows = []
            for nm in names:
                lab = direction_lab(prices[nm])
                if lab is None:
                    rows.append({"Ticker": nm, "Last session %": np.nan, "Next guess": "n/a", "Hit rate %": np.nan, "Days": 0})
                    continue
                hits, nxt, last_ret, n_ok = lab
                guess = "up" if nxt > 0 else ("down" if nxt < 0 else "flat")
                rows.append({
                    "Ticker": nm,
                    "Last session %": last_ret * 100.0,
                    "Next guess": guess,
                    "Hit rate %": hits * 100.0,
                    "Days": n_ok,
                })
            score = pd.DataFrame(rows)
            if score.empty:
                st.caption("Not enough history for the direction lab.")
            else:
                st.dataframe(
                    score.style.format({"Last session %": "{:+.2f}", "Hit rate %": "{:.0f}", "Days": "{:.0f}"}, na_rep="n/a"),
                    use_container_width=True,
                    hide_index=True,
                )
                good = score["Hit rate %"].dropna()
                if len(good):
                    st.caption(
                        "Average hit rate {0:.0f} percent across {1} names. Coin flip is 50. Simulation only. Not a ticket.".format(
                            float(good.mean()), int(len(good))
                        )
                    )
                log = hit_log_matrix(prices, names, n=20)
                if log is not None and not log.empty:
                    st.caption("Last 20 sessions. H = hit, M = miss. Does not list tickets.")
                    st.dataframe(log, use_container_width=True)
                tape_day = last_close_label(prices)
                pending_asof = PINNED_LAB_ASOF
                next_day = next_session_day(prices, pending_asof)
                guess_txt = ", ".join("{0} {1}".format(k, v) for k, v in PINNED_LAB_GUESSES.items())
                score_df = pd.DataFrame(PINNED_LAB_SCORE)
                hits = int(score_df["Hits"].sum()) if not score_df.empty else 0
                misses = int(score_df["Misses"].sum()) if not score_df.empty else 0
                calls = hits + misses
                rate = (100.0 * hits / calls) if calls else 0.0
                st.caption(
                    "Running score: {0} hits of {1} graded calls ({2:.0f} percent). Coin flip is 50. Not a ticket.".format(
                        hits, calls, rate
                    )
                )
                st.dataframe(score_df, use_container_width=True, hide_index=True)
                if next_day and tape_day and tape_day != "unknown" and tape_day >= next_day:
                    grade_rows = []
                    for nm, guess in PINNED_LAB_GUESSES.items():
                        if nm not in prices.columns:
                            continue
                        sig = session_move_sign(prices[nm], pending_asof, next_day)
                        if sig is None:
                            actual = "n/a"; hit = "n/a"
                        elif sig > 0:
                            actual = "up"; hit = "H" if guess == "up" else "M"
                        elif sig < 0:
                            actual = "down"; hit = "H" if guess == "down" else "M"
                        else:
                            actual = "flat"; hit = "M"
                        grade_rows.append({
                            "Guess as of": pending_asof,
                            "Next session": next_day,
                            "Ticker": nm,
                            "Guess": guess,
                            "Actual": actual,
                            "Hit": hit,
                        })
                    if grade_rows:
                        st.caption(
                            "Pinned lab calls from {0}, graded on next session {1} only. Still not tickets.".format(
                                pending_asof, next_day
                            )
                        )
                        st.dataframe(pd.DataFrame(grade_rows), use_container_width=True, hide_index=True)
                        st.session_state.paper_lab_grades = grade_rows
                        save_paper_state()
                else:
                    st.caption(
                        "Stored lab guesses as of {0}: {1}. They grade on the next session only. Not tickets.".format(
                            pending_asof, guess_txt
                        )
                    )

        with st.expander("MSFT direction OOS log — scored only", expanded=False):
            st.caption(
                "Continuous out-of-sample log for the naive momentum heuristic on MSFT. "
                "Guess is stored on Refresh; graded only after the next session prints. "
                "In-sample window rate is shown separately. Simulation only. Not a ticket."
            )
            if "MSFT" in prices.columns:
                lab = direction_lab(prices["MSFT"])
                if lab is not None:
                    hits, nxt, last_ret, n_ok = lab
                    current_guess = "up" if nxt > 0 else ("down" if nxt < 0 else "flat")
                    tape_day = last_close_label(prices)
                    log = list(st.session_state.get("paper_oos_log") or [])
                    # v2.31: grade pending entries only when the next NYSE session close is on the tape.
                    # Idempotent, never alters a guess, skipped on synthetic (Demo) tapes.
                    if not str(st.session_state.get("data_source") or "").startswith("Demo"):
                        if grade_oos_log(log, prices["MSFT"], "MSFT"):
                            st.session_state.paper_oos_log = log
                            save_paper_state()
                    # Store today's guess if tape is new and not already stored for this tape
                    already = any(e.get("asof") == tape_day and e.get("ticker") == "MSFT" for e in log)
                    if tape_day and tape_day != "unknown" and not already:
                        log.append({
                            "asof": tape_day,
                            "ticker": "MSFT",
                            "guess": current_guess,
                            "last_ret_pct": last_ret * 100.0,
                            "graded_on": None,
                            "actual": None,
                            "hit": None,
                        })
                        st.session_state.paper_oos_log = log
                        save_paper_state()
                    # Display
                    st.write(f"Current in-sample hit rate: {hits*100:.0f}% over {n_ok} days. Next guess: {current_guess} (last session {last_ret*100:+.2f}%).")
                    graded = [e for e in log if e.get("hit") in ("H", "M")]
                    if graded:
                        h = sum(1 for e in graded if e.get("hit") == "H")
                        rate = h / len(graded) * 100.0 if graded else 0
                        st.write(f"Running OOS hit rate: {rate:.0f}% ({h} H / {len(graded)-h} M over {len(graded)} graded sessions).")
                    else:
                        st.write("No graded OOS sessions yet. First grade appears on the next Refresh after a stored guess.")
                    if log:
                        show = pd.DataFrame(log[-20:])
                        st.dataframe(show, use_container_width=True, hide_index=True)
                else:
                    st.caption("Not enough history for MSFT direction lab.")
            else:
                st.caption("MSFT not in current prices.")

        with st.expander("Lab scoreboard — scored only", expanded=False):
            st.caption("Scored only, never wired to tickets. Informational, not a recommendation.")
            _lab_rows = [r for r in (st.session_state.get("paper_lab_grades") or []) if isinstance(r, dict)]
            _lab_graded_keys = {str(r.get("Ticker")) for r in _lab_rows if r.get("Hit") in ("H", "M")}
            _lab_pending = len([t for t in PINNED_LAB_GUESSES if t not in _lab_graded_keys])
            _oos_rows = [r for r in (st.session_state.get("paper_oos_log") or []) if isinstance(r, dict)]
            _oos_pending = len([r for r in _oos_rows if r.get("hit") not in ("H", "M")])
            _sb = [
                lab_scoreboard_row("Direction lab (graded batch in backup)", _lab_rows, "Hit", pending=_lab_pending),
                lab_scoreboard_row("MSFT OOS log", _oos_rows, "hit", pending=_oos_pending),
            ]
            _sb_df = pd.DataFrame([{k: v for k, v in r.items() if k != "Too few"} for r in _sb])
            st.dataframe(
                _sb_df.style.format(
                    {"Hit rate %": "{:.0f}", "95% low %": "{:.0f}", "95% high %": "{:.0f}"}, na_rep="n/a"
                ),
                use_container_width=True,
                hide_index=True,
            )
            for _r in _sb:
                if _r["Graded"] == 0:
                    st.caption("{0}: no graded sessions yet — too few sessions to judge.".format(_r["Lab"]))
                elif _r["Too few"]:
                    st.caption(
                        "{0}: {1} of {2} graded ({3:.0f} to {4:.0f} percent, Wilson 95 percent band) — "
                        "too few sessions to judge. Coin flip is 50.".format(
                            _r["Lab"], _r["Hits"], _r["Graded"], _r["95% low %"], _r["95% high %"]
                        )
                    )
                else:
                    st.caption(
                        "{0}: {1} of {2} graded ({3:.0f} to {4:.0f} percent, Wilson 95 percent band). Coin flip is 50.".format(
                            _r["Lab"], _r["Hits"], _r["Graded"], _r["95% low %"], _r["95% high %"]
                        )
                    )
            st.caption(
                "Pending = guesses stored but not yet graded. Graded fewer than {0} sessions is treated as too few to judge. "
                "Simulation only. Not financial advice.".format(LAB_MIN_GRADED)
            )

        with st.expander("Phase 7 mean-reversion lab — CLOSED, not a ticket", expanded=False):
            st.caption(
                "CLOSED. Five-day opposite rule. In-sample hit rate is a coin flip. Below 55 percent, so no graded call. "
                "A new rule must beat 55 percent in-sample before it gets a graded call. This does not list tickets or change Hold."
            )
            names = [t for t in PINNED_SEED_TICKERS if t in prices.columns]
            if not names:
                names = [str(c) for c in prices.columns]
            rows = []
            for nm in names:
                lab = mean_reversion_lab(prices[nm])
                if lab is None:
                    rows.append({"Ticker": nm, "5-day %": np.nan, "Next guess": "n/a", "Hit rate %": np.nan, "Days": 0})
                    continue
                hits, nxt, trail_now, n_ok = lab
                guess = "up" if nxt > 0 else ("down" if nxt < 0 else "flat")
                rows.append({
                    "Ticker": nm,
                    "5-day %": trail_now * 100.0,
                    "Next guess": guess,
                    "Hit rate %": hits * 100.0,
                    "Days": n_ok,
                })
            score = pd.DataFrame(rows)
            if score.empty:
                st.caption("Not enough history for the mean-reversion lab.")
            else:
                st.dataframe(
                    score.style.format({"5-day %": "{:+.2f}", "Hit rate %": "{:.0f}", "Days": "{:.0f}"}, na_rep="n/a"),
                    use_container_width=True,
                    hide_index=True,
                )
                good = score["Hit rate %"].dropna()
                if len(good):
                    avg = float(good.mean())
                    st.caption(
                        "Average hit rate {0:.0f} percent across {1} names. Coin flip is 50. Simulation only. Not a ticket.".format(
                            avg, int(len(good))
                        )
                    )
                    if avg < 55.0:
                        st.caption("Below 55 percent. This rule has not earned a graded call. Still not a ticket.")
                    else:
                        st.caption("At or above 55 percent. Worth a graded call later. Still not a ticket.")

        hist = list(st.session_state.get("paper_decisions") or [])
        if hist:
            st.markdown("**AI decision history (simulation)**")
            lines = ["{0} — {1}".format(h.get("date") or "—", h.get("line") or "") for h in hist[-10:]]
            st.caption("Newest last. Stored with the paper book backup. Simulation only.")
            st.info("\n\n".join("- " + x for x in lines))
        with st.expander("Weekly report card — display only", expanded=False):
            st.caption("Display only. Informational, not a recommendation. Not financial advice.")
            try:
                _hist = [h for h in hist if isinstance(h, dict)]
                _week_rows = group_decisions_by_week(_hist)
                _lab_rows = lab_scoreboard_pair(
                    st.session_state.get("paper_lab_grades"),
                    st.session_state.get("paper_oos_log"),
                    pinned_guesses=PINNED_LAB_GUESSES,
                )
                _live_tape = last_close_label(prices)
                _live_unreal = None
                try:
                    _u = book_now[4] if book_now is not None and len(book_now) > 4 else None
                    if _u is not None and np.isfinite(_u):
                        _live_unreal = float(_u)
                except Exception:
                    _live_unreal = None
                _live_drift_t, _live_drift_p = None, None
                _live_tickets, _live_decision = None, None
                try:
                    if paper_plan is not None and not getattr(paper_plan, "empty", True) and "Drift pts" in paper_plan.columns:
                        _top = paper_plan.iloc[paper_plan["Drift pts"].abs().idxmax()]
                        _live_drift_t = str(_top["Ticker"])
                        _live_drift_p = float(_top["Drift pts"])
                    if raw_tickets is None or getattr(raw_tickets, "empty", True):
                        _live_tickets = 0
                        _live_decision = "Hold"
                    else:
                        _live_tickets = int(len(raw_tickets))
                        _live_decision = "rebalance"
                except Exception:
                    _live_drift_t, _live_drift_p, _live_tickets, _live_decision = None, None, None, None
                _live_row = live_week_row(
                    tape_date=_live_tape,
                    unreal=_live_unreal,
                    drift_ticker=_live_drift_t,
                    drift_pts=_live_drift_p,
                    tickets=_live_tickets,
                    decision=_live_decision,
                )
                _week_records = week_table_records(_week_rows, live_row=_live_row)
                if _week_records:
                    st.dataframe(pd.DataFrame(_week_records), use_container_width=True, hide_index=True)
                else:
                    st.caption("No stored weekly decisions yet.")
                if _live_row:
                    st.caption(
                        "This week (live): tape {0}, Unreal {1}, largest drift {2}, tickets {3}. "
                        "Live values come from this session's book, not a stored decision.".format(
                            _live_row["Tape"], _live_row["Unreal"],
                            _live_row["Largest drift"], _live_row["Tickets"],
                        )
                    )
                _lab_df = pd.DataFrame([{k: v for k, v in r.items() if k != "Too few"} for r in _lab_rows])
                st.caption("Lab scoreboard (scored only, never wired to tickets).")
                st.dataframe(
                    _lab_df.style.format(
                        {"Hit rate %": "{:.0f}", "95% low %": "{:.0f}", "95% high %": "{:.0f}"},
                        na_rep="n/a",
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
                _note = refresh_repeat_note(
                    _hist,
                    session_clicks=st.session_state.get("refresh_clicks_this_session") or 0,
                )
                if _note:
                    st.caption(_note)
                _today = pacific_today()
                _this_week = iso_week_id(_today)
                _week_match = next((r for r in _week_rows if r.get("week") == _this_week), None)
                _md_line = (_week_match or {}).get("line") or (
                    "{0} as of {1}.".format(_live_decision, _live_tape)
                    if _live_decision and _live_tape else None
                )
                _md_unreal = (_week_match or {}).get("unreal")
                if _md_unreal is None:
                    _md_unreal = _live_unreal
                _md_drift_t = (_week_match or {}).get("drift_ticker")
                _md_drift_p = (_week_match or {}).get("drift_pts")
                if not _md_drift_t or _md_drift_t == "—":
                    _md_drift_t, _md_drift_p = _live_drift_t, _live_drift_p
                _md_tickets = (_week_match or {}).get("tickets")
                if _md_tickets is None:
                    _md_tickets = _live_tickets
                _md_tape = (_week_match or {}).get("tape_date")
                if not _md_tape or _md_tape == "—":
                    _md_tape = _live_tape
                _md = build_weekly_report_markdown(
                    _today,
                    tape_date=_md_tape,
                    decision_line=_md_line,
                    unreal=_md_unreal,
                    drift_ticker=_md_drift_t,
                    drift_pts=_md_drift_p,
                    tickets=_md_tickets,
                    pin_lots=PINNED_SEED_LOTS,
                    pin_cash=PINNED_SEED_CASH,
                    pin_asof=PINNED_SEED_ASOF,
                    lab_rows=_lab_rows,
                    week_records=_week_records,
                    version="v2.37",
                    week_id=_this_week,
                )
                st.download_button(
                    "Download weekly report (Markdown)",
                    data=_md.encode("utf-8"),
                    file_name=weekly_report_filename(_today),
                    mime="text/markdown",
                    key="weekly_report_md",
                )
            except Exception:
                st.caption("Weekly report card could not be built from the current book. Simulation only.")
        tight = paper_plan_from_book(pos_now, paper_nav_now, weights, last_px, threshold=0.01)
        n_tight = 0 if tight is None or tight.empty else int((tight["Action"] != "Hold").sum())
        n_now = 0 if raw_tickets is None or raw_tickets.empty else int(len(raw_tickets))
        st.caption(
            "Threshold preview as of {0}: at 1 percent the AI would list {1} paper tickets. "
            "At your {2:.0f} percent setting it lists {3}. Simulation only. Not sent.".format(
                last_close_label(prices), n_tight, threshold_pct * 100.0, n_now
            )
        )

        has_recorded = any(r.get("Status") == "RECORDED — paper" for r in st.session_state.paper_ledger)
        pack_on_ledger = pack_already_on_ledger(tickets, st.session_state.paper_ledger)
        _, proj_cash, fill_short = fill_cash_preview(
            weights, prices, initial_capital, st.session_state.paper_ledger
        )
        cash_blocks_fill = bool(has_recorded) and (not np.isfinite(proj_cash) or proj_cash < -0.5)
        b1, b2, b3, b4 = st.columns(4)
        with b1:
            record = st.button(
                "Record these tickets",
                type="primary",
                disabled=(tickets.empty or stop_hit or pack_on_ledger),
            )
        with b2:
            fill = st.button("Fill recorded (paper)", disabled=(not has_recorded or cash_blocks_fill))
        with b3:
            clear = st.button("Clear paper ledger")
        with b4:
            restore = st.button("Restore saved book")
        if pack_on_ledger and not tickets.empty and not stop_hit:
            st.caption("This pack is already on the paper ledger. Clear before recording it again.")
        if cash_blocks_fill:
            if not np.isfinite(proj_cash):
                st.warning("Fill blocked. A recorded ticket has no last close. Simulation only.")
            else:
                st.warning(
                    "Fill blocked. These tickets would overspend leftover cash by {:,.0f} dollars. "
                    "Recorded tickets stay recorded. Simulation only.".format(fill_short)
                )
        if record and not tickets.empty and not stop_hit and not pack_on_ledger:
            now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            for _, row in tickets.iterrows():
                st.session_state.paper_ledger.append({
                    "ID": f"P{st.session_state.paper_ticket_seq:04d}",
                    "Time": now,
                    "Side": str(row["Action"]).split()[0],
                    "Ticker": row["Ticker"],
                    "Shares": int(row["Trade shares"]),
                    "Notional $": float(row["Trade $"]),
                    "Fill px": np.nan,
                    "Status": "RECORDED — paper",
                })
                st.session_state.paper_ticket_seq += 1
            save_paper_state()
            st.success("Recorded paper tickets. Not sent.")
            st.rerun()
        if fill and not cash_blocks_fill:
            for row in st.session_state.paper_ledger:
                if row.get("Status") != "RECORDED — paper":
                    continue
                t = row["Ticker"]
                px = float(last_px[t]) if t in last_px.index and np.isfinite(last_px[t]) else np.nan
                row["Fill px"] = px
                if np.isfinite(px) and int(row["Shares"]) != 0:
                    row["Notional $"] = float(row["Shares"]) * px
                row["Status"] = "FILLED — paper"
            save_paper_state()
            st.success("Paper-filled tickets at last close. Not sent.")
            st.rerun()
        if clear:
            st.session_state.paper_ledger = []
            st.session_state.paper_cash = None
            st.info("Paper ledger cleared. Seed lots remain. Saved book on disk is unchanged.")
            st.rerun()
        if restore:
            parsed = load_paper_state_from_disk()
            if apply_paper_state(parsed) and parsed and parsed[0]:
                st.success("Restored the last saved paper book. Simulation only.")
            else:
                st.warning("No saved paper book on this Space yet. Record and Fill first.")
            st.rerun()
        if pin_applies(
            risk_level, esg_toggle, bool(st.session_state.get("use_override")),
            initial_capital, tickers,
        ):
            st.caption(
                "Pinned Medium seed lives in the app. Backup JSON is optional on this book. Simulation only."
            )
        else:
            st.caption(
                "This setup is not the pinned Medium book. A Files rebuild can wipe the Space disk. Simulation only."
            )
        up_col, load_col = st.columns([3, 1])
        with up_col:
            up_file = st.file_uploader("Upload paper book backup", type=["json"], key="paper_json_up")
        with load_col:
            load_up = st.button("Load uploaded backup")
        if load_up:
            if up_file is None:
                st.warning("Choose a backup JSON first. Use Download paper book backup.")
            else:
                parsed = parse_paper_state(up_file.getvalue())
                if apply_paper_state(parsed):
                    save_paper_state()
                    st.success("Loaded paper book from backup file. Simulation only.")
                    st.rerun()
                else:
                    st.warning("That file is not a paper book backup.")

    st.markdown("**Paper ledger**")
    if not st.session_state.paper_ledger:
        st.caption("Empty. Seed lots still show below.")
    else:
        led = pd.DataFrame(st.session_state.paper_ledger)
        def _px(v):
            return "—" if pd.isna(v) else f"${v:,.2f}"
        st.dataframe(led.style.format({"Shares": "{:.0f}", "Notional $": "${:+,.0f}", "Fill px": _px}),
                     use_container_width=True, hide_index=True)

    override_fp = None
    if st.session_state.get("use_override"):
        override_fp = tuple(sorted((str(k), round(float(v), 4)) for k, v in weights.items()))
    cost_fp = (
        str(risk_level),
        bool(esg_toggle),
        bool(st.session_state.get("use_override")),
        float(initial_capital),
        tuple(tickers),
        override_fp,
    )
    last_px_now = prices.iloc[-1].astype(float)
    use_pin = pin_applies(
        risk_level, esg_toggle, bool(st.session_state.get("use_override")),
        initial_capital, tickers,
    )
    if use_pin:
        apply_pinned_seed()
        st.session_state.paper_cost_fp = cost_fp
        save_paper_state()
        st.caption(
            "Pinned Medium simulation seed. Cost locked as of {}. "
            "Last close marks P and L. Sleep cannot remint this book. Simulation only.".format(
                PINNED_SEED_ASOF
            )
        )
    else:
        if not st.session_state.get("paper_seed_lots"):
            parsed_lock = load_paper_state_from_disk()
            if parsed_lock:
                apply_paper_state(parsed_lock)
        fp_now = _norm_fp(cost_fp)
        fp_saved = _norm_fp(st.session_state.get("paper_cost_fp"))
        have_lots = bool(st.session_state.get("paper_seed_lots"))
        setup_changed = fp_saved is not None and fp_saved != fp_now
        first_book = (not have_lots) and (fp_saved is None)
        if setup_changed or first_book:
            fresh_seed, fresh_cash = seed_target_lots(weights, prices, initial_capital)
            st.session_state.paper_seed_lots = dict(fresh_seed)
            st.session_state.paper_seed_cash = float(fresh_cash)
            st.session_state.paper_seed_cost = {
                str(t): float(last_px_now[t])
                for t in prices.columns
                if t in last_px_now.index and np.isfinite(last_px_now[t])
            }
            st.session_state.paper_cost_fp = cost_fp
            st.session_state.paper_seed_asof = last_close_label(prices)
            save_paper_state()
            st.caption(
                "Seed rebuilt as of {}. Setup is not the pinned Medium book. Simulation only.".format(
                    st.session_state.paper_seed_asof
                )
            )
        else:
            if fp_saved is None:
                st.session_state.paper_cost_fp = cost_fp
            if not st.session_state.get("paper_seed_asof"):
                st.session_state.paper_seed_asof = last_close_label(prices)
            save_paper_state()
            st.caption(
                "Seed lock held. Cost locked as of {}. Last close marks P and L. Simulation only.".format(
                    st.session_state.get("paper_seed_asof") or "—"
                )
            )
    pos_df, paper_cash, paper_mv, paper_nav, paper_unreal, paper_realized = paper_book(
        weights, prices, initial_capital, st.session_state.paper_ledger,
        seed_cost_px=st.session_state.paper_seed_cost,
        seed_lots=st.session_state.paper_seed_lots,
        seed_cash_locked=st.session_state.paper_seed_cash,
    )
    st.session_state.paper_cash = paper_cash
    overspent = paper_cash < -0.5
    show_cash = 0.0 if overspent else paper_cash
    st.markdown("**Paper positions (seed + filled deltas)**")
    st.caption(
        "Seed lots and seed cost lock when this book is opened. "
        "They reset only if you change capital, tickers, risk, ESG, or override sliders. "
        "A new last close marks P and L. It does not rebuild seed shares. "
        "Clear ledger does not reset seed. Not a live book."
    )
    if overspent:
        shortfall = abs(paper_cash)
        st.warning(
            "Paper cash would be negative by {:,.0f} dollars. "
            "Fills used more cash than leftover. "
            "Cash on screen is shown as 0 dollars. Simulation only.".format(shortfall)
        )
    p1, p2, p3, p4, p5 = st.columns(5)
    p1.metric("Paper cash", f"${show_cash:,.0f}")
    p2.metric("Paper holdings", f"${paper_mv:,.0f}")
    p3.metric("Paper NAV", f"${paper_nav:,.0f}")
    p4.metric("Unrealized P&L", f"${paper_unreal:+,.0f}" if np.isfinite(paper_unreal) else "n/a")
    p5.metric("Realized P&L", f"${paper_realized:+,.0f}" if np.isfinite(paper_realized) else "n/a")
    unreal_txt = "{:+,.0f} dollars".format(paper_unreal) if np.isfinite(paper_unreal) else "n/a"
    top_txt = "no names yet"
    if (not pos_df.empty) and ("Paper %" in pos_df.columns) and pos_df["Paper %"].notna().any():
        top_row = pos_df.loc[pos_df["Paper %"].idxmax()]
        top_txt = "{} at {:.1f} percent of paper NAV".format(top_row["Ticker"], float(top_row["Paper %"]))
    snap_ai = "AI decision Hold."
    snap_plan = paper_plan_from_book(pos_df, paper_nav, weights, last_px, threshold=threshold_pct)
    if snap_plan is not None and not getattr(snap_plan, "empty", True) and "Drift pts" in snap_plan.columns:
        top_d = snap_plan.iloc[snap_plan["Drift pts"].abs().idxmax()]
        raw_n = int((snap_plan["Action"] != "Hold").sum()) if "Action" in snap_plan.columns else 0
        if raw_n == 0:
            snap_ai = "AI decision Hold as of {0}. Largest drift {1} {2:+.1f} pts.".format(
                last_close_label(prices), str(top_d["Ticker"]), float(top_d["Drift pts"])
            )
        else:
            snap_ai = "AI has {0} paper tickets as of {1}. Largest drift {2} {3:+.1f} pts.".format(
                raw_n, last_close_label(prices), str(top_d["Ticker"]), float(top_d["Drift pts"])
            )
    lock_day = st.session_state.get("paper_seed_asof") or "—"
    tape_day = last_close_label(prices)
    dates_bit = "Cost locked as of {0}. Tape {1}.".format(lock_day, tape_day)
    vs_sp = ""
    if lock_day and lock_day != "—" and tape_day and tape_day != "unknown":
        sp_pct = window_pct(benchmark, lock_day, tape_day)
        book_pct = None
        cost_nav = float(paper_nav) - float(paper_unreal) if np.isfinite(paper_nav) and np.isfinite(paper_unreal) else None
        if cost_nav is not None and cost_nav > 0 and np.isfinite(paper_unreal):
            book_pct = float(paper_unreal) / cost_nav
        if sp_pct is not None and book_pct is not None:
            vs_sp = " Book {0:+.2f} percent vs S&P {1:+.2f} percent since pin. ".format(
                book_pct * 100.0, sp_pct * 100.0
            )
    st.info(
        "Daily snapshot: paper cash {0:,.0f} dollars. Unrealized {1}. Largest name {2}. {3} {4}{5}Simulation only.".format(
            show_cash, unreal_txt, top_txt, snap_ai, dates_bit, vs_sp
        )
    )
    if pos_df.empty:
        st.caption("No seed lots.")
    else:
        fmt_pos = pos_df.style.format({
            "Seed": "{:.0f}", "Fills": "{:+.0f}", "Net shares": "{:.0f}",
            "Avg cost": "${:,.2f}", "Last px": "${:,.2f}", "Market value": "${:,.0f}",
            "Unreal $": "${:+,.0f}", "Unreal %": "{:+.2f}%", "Paper %": "{:.1f}%",
        })
        if "Unreal $" in pos_df.columns:
            fmt_pos = fmt_pos.map(color_pnl, subset=["Unreal $", "Unreal %"])
        st.dataframe(fmt_pos, use_container_width=True, hide_index=True)
        if "Paper %" in pos_df.columns and pos_df["Paper %"].notna().any():
            top = pos_df.loc[pos_df["Paper %"].idxmax()]
            top_pct = float(top["Paper %"])
            if top_pct >= CONC_WARN * 100:
                st.warning(
                    "Largest paper name is {} at {:.1f} percent of paper NAV. "
                    "Watch only. No trade was placed.".format(top["Ticker"], top_pct)
                )
            else:
                st.caption("Largest paper name is {} at {:.1f} percent of paper NAV.".format(top["Ticker"], top_pct))
        pie_hold = pos_df.dropna(subset=["Market value"]).copy()
        pie_hold = pie_hold[pie_hold["Market value"] > 0]
        pie_labels = list(pie_hold["Ticker"].astype(str))
        pie_vals = [float(v) for v in pie_hold["Market value"].tolist()]
        cash_share = (float(show_cash) / float(paper_nav)) if (np.isfinite(paper_nav) and paper_nav > 0) else 0.0
        if show_cash > 0.5 and cash_share >= 0.005:
            pie_labels.append("Cash")
            pie_vals.append(float(show_cash))
        if pie_vals:
            fig_paper = go.Figure(data=[go.Pie(
                labels=pie_labels,
                values=pie_vals,
                hole=0.35,
                textinfo="label+percent",
            )])
            fig_paper.update_layout(
                title="Paper book (NAV)",
                height=360,
                margin=dict(t=40, b=10, l=10, r=10),
            )
            st.plotly_chart(fig_paper, use_container_width=True)
            st.caption("Holdings by market value. Cash slice hidden under 0.5 percent of paper NAV.")
        else:
            st.caption("No positive market values for a pie.")

    with st.expander("Attribution & risk contribution", expanded=False):
        st.caption(
            "How each holding adds to Unrealized P&L and to the estimated book vol already shown "
            "in this tab. Risk contributions use the same target mix and the same covariance "
            "as Estimated book vol (Ledoit-Wolf, annualized; sample covariance if shrinkage fails), "
            "so they add up to that figure — not to a second vol based on drifted paper weights. "
            "Weight now and drift use the paper book versus that same target, consistent with the "
            "5 percent Hold line. Informational only, not a recommendation. Simulation only — not financial advice."
        )
        cash_share_attr = (float(show_cash) / float(paper_nav)) if (np.isfinite(paper_nav) and paper_nav > 0) else 0.0
        include_cash_attr = bool(show_cash > 0.5 and cash_share_attr >= 0.005)
        attr_df, attr_vol = build_attribution_table(
            pos_df, paper_unreal, paper_nav, weights, S,
            show_cash=show_cash, include_cash=include_cash_attr,
            threshold_pct=threshold_pct,
        )
        if attr_df is None or getattr(attr_df, "empty", True):
            st.caption("No holdings to attribute yet. Simulation only.")
        else:
            fmt_attr = attr_df.style.format({
                "Weight now %": "{:.1f}%",
                "Target %": "{:.1f}%",
                "Drift pts": "{:+.2f}",
                "Unreal $": "${:+,.0f}",
                "Unreal share %": "{:+.1f}%",
                "Risk contrib": "{:.2%}",
                "Risk share %": "{:.1f}%",
            }, na_rep="—")
            if "Unreal $" in attr_df.columns:
                fmt_attr = fmt_attr.map(color_pnl, subset=["Unreal $", "Unreal share %"])
            st.dataframe(fmt_attr, use_container_width=True, hide_index=True)
            st.caption(attribution_plain_caption(attr_df, book_vol, target_vol))
            chart_src = attr_df[attr_df["Ticker"] != "Total"].copy()
            if not chart_src.empty:
                c1, c2 = st.columns(2)
                with c1:
                    pnl_chart = chart_src.set_index("Ticker")[["Unreal $"]].rename(columns={"Unreal $": "Unreal P&L ($)"})
                    st.bar_chart(pnl_chart)
                    st.caption("Unreal P&L by holding, in dollars. Simulation only.")
                with c2:
                    risk_chart = chart_src.set_index("Ticker")[["Risk contrib"]].copy()
                    risk_chart["Risk contrib"] = risk_chart["Risk contrib"] * 100.0
                    risk_chart = risk_chart.rename(columns={"Risk contrib": "Risk contrib (vol pts)"})
                    st.bar_chart(risk_chart)
                    st.caption(
                        "Risk contribution in annualized vol points (same units as Estimated book vol). "
                        "Simulation only."
                    )
            st.caption("Informational only, not a recommendation.")

    with st.expander("Drift-to-threshold gauge — display only", expanded=False):
        st.caption(
            "Display only. Approximate, assumes other prices unchanged. "
            "Informational, not a recommendation. Not financial advice."
        )
        gauge_df = build_drift_gauge_table(pos_df, paper_nav, weights, threshold_pct=threshold_pct)
        if gauge_df is None or getattr(gauge_df, "empty", True):
            st.caption("No holdings to gauge yet. Simulation only.")
        else:
            gauge_fig = build_drift_gauge_figure(gauge_df, threshold_pct)
            if gauge_fig is not None:
                st.plotly_chart(gauge_fig, use_container_width=True)
            show_cols = [
                "Ticker", "Weight now %", "Target %", "Drift pts",
                "Room remaining pts", "Approx. price move %",
            ]
            show_df = gauge_df[show_cols].copy() if all(c in gauge_df.columns for c in show_cols) else gauge_df
            fmt_g = show_df.style.format({
                "Weight now %": "{:.1f}%",
                "Target %": "{:.1f}%",
                "Drift pts": "{:+.2f}",
                "Room remaining pts": "{:.2f}",
                "Approx. price move %": "{:+.1f}%",
            }, na_rep="—")
            st.dataframe(fmt_g, use_container_width=True, hide_index=True)
            st.caption(
                "Approx. price move is the change in that holding alone that would "
                "push its drift to the {0:.0f}-point line in the direction the drift "
                "is heading. Display only.".format(threshold_points(threshold_pct))
            )

    bm_frame, bm_tbl, bm_note = None, None, None
    with st.expander("Book vs benchmark — display only", expanded=False):
        st.caption(
            "Display only. Benchmarks are buy-and-hold from the {0} cost lock. "
            "Past performance does not predict future results. "
            "Informational, not a recommendation. Not financial advice.".format(PINNED_SEED_ASOF)
        )
        if str(st.session_state.get("data_source", "")).startswith("Demo"):
            st.info("Synthetic demo prices are loaded, so the benchmark comparison is skipped. Simulation only.")
        elif not use_pin:
            st.info("This panel compares the pinned Medium book only. Simulation only.")
        else:
            try:
                bm_px, bm_ok, bm_msg, _bm_dropped = fetch_yfinance_prices(("SPY", "BND"), backtest_years)
            except Exception:
                bm_px, bm_ok = None, False
            bm_spy = bm_px["SPY"] if (bm_ok and bm_px is not None and "SPY" in bm_px.columns) else None
            bm_bnd = prices["BND"] if "BND" in prices.columns else (
                bm_px["BND"] if (bm_ok and bm_px is not None and "BND" in bm_px.columns) else None
            )
            bm_frame, bm_note = build_benchmark_frame(
                prices, bm_spy, bm_bnd, PINNED_SEED_LOTS, PINNED_SEED_CASH, PINNED_SEED_ASOF,
                cost=PINNED_SEED_COST,
            )
            if bm_frame is None:
                st.info("{0} The rest of the app is unaffected. Simulation only.".format(bm_note or "Benchmark data is not available."))
            else:
                bm_fig = build_benchmark_figure(bm_frame)
                if bm_fig is not None:
                    st.plotly_chart(bm_fig, use_container_width=True)
                bm_tbl = benchmark_summary_table(bm_frame)
                st.dataframe(bm_tbl.style.format({
                    "End value": "${:,.0f}",
                    "Total return %": "{:+.2f}%",
                    "Gap vs book (pts)": "{:+.2f}",
                    "Max drawdown %": "{:.2f}%",
                    "Annualized vol %": "{:.1f}%",
                }, na_rep="—"), use_container_width=True, hide_index=True)
                st.caption(
                    "Book from pinned cost; benchmarks from the {0} close (scaled to $50,000). "
                    "The 60/40 mix is buy-and-hold, no rebalancing (60 percent SPY, 40 percent BND at the start). "
                    "Gap vs book is the series return minus the book return, in percentage points; "
                    "a negative gap means the series trails the book. "
                    "Volatility uses daily returns times the square root of 252. "
                    "SPY is dividend-adjusted, so it can differ a little from the S&P 500 index figure in the Daily snapshot.".format(PINNED_SEED_ASOF)
                )

    with st.expander("Consistency checks — display only", expanded=False):
        st.caption(
            "Display only. Self-checks of the app's own numbers. "
            "Informational, not a recommendation. Not financial advice."
        )
        _cost_nav = pinned_cost_nav(PINNED_SEED_LOTS, PINNED_SEED_CASH, PINNED_SEED_COST)
        _book_ret = None
        _bm_date = None
        if bm_tbl is not None and not getattr(bm_tbl, "empty", True) and "Series" in bm_tbl.columns:
            _hit = bm_tbl[bm_tbl["Series"].astype(str) == "Pinned book"]
            if not _hit.empty and "Total return %" in _hit.columns:
                try:
                    _book_ret = float(_hit.iloc[0]["Total return %"])
                except (TypeError, ValueError):
                    _book_ret = None
            if "Tape end date" in bm_tbl.columns:
                _bm_date = str(bm_tbl.iloc[0]["Tape end date"])
        _tape = last_close_label(prices)
        _wsum = weights_including_cash_pct(pos_df, show_cash, paper_nav)
        _gauge = build_drift_gauge_table(pos_df, paper_nav, weights, threshold_pct=threshold_pct)
        _g_t, _g_p = largest_drift_from_table(_gauge)
        _d_t, _d_p = None, None
        _plan_c = paper_plan_from_book(pos_df, paper_nav, weights, last_px, threshold=threshold_pct)
        if _plan_c is not None and not getattr(_plan_c, "empty", True) and "Drift pts" in _plan_c.columns:
            _d_t, _d_p = largest_drift_from_table(_plan_c)
        _cons_rows = [
            check_book_return_vs_unreal(_book_ret, paper_unreal, _cost_nav),
            check_weights_sum(_wsum),
            check_pin(
                st.session_state.get("paper_seed_lots"),
                st.session_state.get("paper_seed_cost"),
                st.session_state.get("paper_seed_cash"),
                st.session_state.get("paper_seed_asof"),
                PINNED_SEED_LOTS, PINNED_SEED_COST, PINNED_SEED_CASH, PINNED_SEED_ASOF,
                tickers=PINNED_SEED_TICKERS,
            ),
            check_tape_dates({
                "Decision / Hold": _tape,
                "Attribution": _tape,
                "Drift gauge": _tape,
                "Benchmark": _bm_date,
                "Weekly report": _tape,
            }),
            check_largest_drift(_g_t, _g_p, _d_t, _d_p),
        ]
        _cons_df = build_consistency_table(_cons_rows)
        st.dataframe(_cons_df, use_container_width=True, hide_index=True)
        _n_flag = int((_cons_df["Status"] == CONSISTENCY_FLAG).sum()) if not _cons_df.empty else 0
        if _n_flag:
            st.warning(
                "{0} self-check(s) flagged. Display only; nothing was changed. Not a ticket.".format(_n_flag)
            )
        else:
            st.success("All self-checks passed. Display only.")

    dl1, dl2, dl3, dl4 = st.columns(4)
    with dl1:
        snap = pd.DataFrame({"Ticker": list(weights.keys()), "Weight": list(weights.values())})
        snap["Risk"] = risk_level
        snap["As of"] = datetime.now().strftime("%Y-%m-%d %H:%M")
        st.download_button("Download weights (CSV)", data=snap.to_csv(index=False).encode("utf-8"),
                           file_name="portfolio_weights.csv", mime="text/csv")
    with dl2:
        led_csv = pd.DataFrame(st.session_state.paper_ledger) if st.session_state.paper_ledger else pd.DataFrame(
            columns=["ID", "Time", "Side", "Ticker", "Shares", "Notional $", "Fill px", "Status"]
        )
        st.download_button("Download paper ledger (CSV)", data=led_csv.to_csv(index=False).encode("utf-8"),
                           file_name="paper_ledger.csv", mime="text/csv")
    with dl3:
        st.download_button("Download paper positions (CSV)", data=pos_df.to_csv(index=False).encode("utf-8"),
                           file_name="paper_positions.csv", mime="text/csv")
    with dl4:
        st.download_button(
            "Download paper book backup",
            data=json.dumps(paper_state_blob(), default=list).encode("utf-8"),
            file_name="paper_book_backup.json",
            mime="application/json",
        )
    hist_df = pd.DataFrame(st.session_state.get("paper_decisions") or [])
    if hist_df.empty:
        hist_df = pd.DataFrame(columns=["date", "line"])
    st.download_button(
        "Download AI decision history (CSV)",
        data=hist_df.to_csv(index=False).encode("utf-8"),
        file_name="ai_decision_history.csv",
        mime="text/csv",
    )
    st.caption("Informational only. No trades are sent. Backup is a simulation file, not a broker account.")

with st.expander("Paper state backup — download after Refresh", expanded=False):
    st.caption(
        "Download your backup after each Refresh. paper_state.json lives on this Space's temporary disk "
        "and can be wiped on restart. Restore never changes the pinned seed and never places tickets. "
        "Simulation only."
    )
    _merge_notice = st.session_state.pop("paper_merge_notice", None)
    if _merge_notice:
        st.success(_merge_notice)
    st.markdown("**Persistence status — display only**")
    try:
        _ps = persistence_status(
            st.session_state.get("paper_oos_log"),
            st.session_state.get("paper_decisions"),
        )
        st.write(
            "History since {0}: {1} OOS entries, {2} graded ({3} H / {4} M), {5} pending, "
            "{6} decision lines.".format(
                _ps["since"] or "—", _ps["oos_n"], _ps["graded_n"], _ps["hits"], _ps["misses"],
                _ps["pending_n"], _ps["decisions_n"],
            )
        )
        if _ps["missing_sessions"]:
            st.caption(
                "No stored MSFT guess for {0} session(s) between the first and last stored guess: {1}. "
                "A Space restart can drop history; merge a backup below to add it back.".format(
                    len(_ps["missing_sessions"]), ", ".join(_ps["missing_sessions"][:12])
                )
            )
        if not _ps["graded_n"]:
            st.caption(
                "No graded OOS sessions in the current state. If a backup holds graded sessions, "
                "merge it below."
            )
    except Exception:
        st.caption("Persistence status could not be built from the current state.")
    st.caption("After a Space restart, merge your latest backup here. Merging only adds history.")
    st.caption(
        "Merge only adds OOS log and decision history. It never changes the pinned seed, "
        "never creates tickets, and labs stay scored only. Simulation only. Not financial advice."
    )
    st.caption(
        "Uploads should be done on the direct link {0}, because uploads inside the "
        "huggingface.co page can fail with a 403 in Safari.".format(DIRECT_SPACE_URL)
    )
    cur = backup_counts(current_backup_snapshot())
    disk_ts = load_backup_saved_at()
    st.write("Last saved on this Space: **{0}**".format(disk_ts or "none yet"))
    st.write(
        "Current session: ledger {0}, decision history {1}, lab grades {2}, "
        "OOS log {3} ({4} graded). Seed lots: {5}.".format(
            cur["ledger_n"], cur["decisions_n"], cur["grades_n"],
            cur["oos_n"], cur["oos_graded_n"], cur["lots_txt"],
        )
    )
    _backup_blob = paper_state_blob()
    downloaded = st.download_button(
        "Download paper_state backup (JSON)",
        data=json.dumps(_backup_blob, default=list, indent=2).encode("utf-8"),
        file_name=paper_state_backup_filename(oos_log_entry_count(_backup_blob), pacific_now()),
        mime="application/json",
        key="paper_backup_download",
    )
    st.caption(
        "Download names include {0} and the MSFT OOS log count, "
        "for example paper_state_backup_2026-12-21_0817_oos6.json.".format(BACKUP_FILENAME_TZ_LABEL)
    )
    if downloaded:
        st.session_state.backup_downloaded_this_session = True
    if st.session_state.get("backup_downloaded_this_session"):
        st.caption("Backup downloaded this session ✓")
    elif st.session_state.get("refresh_done_this_session"):
        st.caption("Not yet downloaded this session")
    up_backup = st.file_uploader(
        "Upload a paper_state backup to restore",
        type=["json"],
        key="paper_backup_up",
    )
    if up_backup is not None:
        ok, errors, data, parsed = validate_paper_backup(up_backup.getvalue())
        if not ok:
            for err in errors:
                st.warning(err)
        else:
            inc = backup_counts(data)
            st.markdown("**Preview — replace: this will replace the current paper state**")
            preview_df = pd.DataFrame({
                "Field": [
                    "Last saved",
                    "Schema version",
                    "Paper tickets (ledger)",
                    "AI decision history",
                    "Lab grades",
                    "MSFT OOS log",
                    "OOS graded",
                    "Seed lots in file",
                    "Seed as of in file",
                ],
                "Current": [
                    cur["saved_at"],
                    cur["version"],
                    cur["ledger_n"],
                    cur["decisions_n"],
                    cur["grades_n"],
                    cur["oos_n"],
                    cur["oos_graded_n"],
                    cur["lots_txt"],
                    cur["seed_asof"],
                ],
                "Incoming backup": [
                    inc["saved_at"],
                    inc["version"],
                    inc["ledger_n"],
                    inc["decisions_n"],
                    inc["grades_n"],
                    inc["oos_n"],
                    inc["oos_graded_n"],
                    inc["lots_txt"],
                    inc["seed_asof"],
                ],
            })
            st.dataframe(preview_df, use_container_width=True, hide_index=True)
            st.caption(
                "The pinned seed (AAPL 21 / MSFT 15 / JPM 21 / V 20 / KO 83 / BND 194 as of 2026-09-23) "
                "will be kept if this is still the Medium pin book. Restore does not create tickets. "
                "Labs stay scored only. Simulation only."
            )
            confirm_restore = st.checkbox(
                "I understand this will replace the current ledger, decision history, lab grades, and MSFT OOS log.",
                key="paper_backup_confirm",
            )
            do_restore = st.button(
                "Confirm restore (replace)",
                type="primary",
                disabled=(not confirm_restore),
                key="paper_backup_restore_btn",
            )
            if do_restore and confirm_restore:
                keep_pin = pin_applies(
                    risk_level, esg_toggle, bool(st.session_state.get("use_override")),
                    initial_capital, tickers,
                )
                apply_paper_state(parsed, replace_all=True, protect_pin=keep_pin)
                apply_optional_backup_fields(data)
                if keep_pin:
                    apply_pinned_seed()
                save_paper_state()
                st.success(
                    "Restored paper state from backup. Pinned seed unchanged. "
                    "No tickets were created. Simulation only."
                )
                st.rerun()

            st.markdown("---")
            st.markdown("**Merge history from this backup (adds only)**")
            _cur_view = {
                "paper_oos_log": list(st.session_state.get("paper_oos_log") or []),
                "paper_decisions": list(st.session_state.get("paper_decisions") or []),
                "paper_lab_grades": list(st.session_state.get("paper_lab_grades") or []),
            }
            _merged_view, _msum = merge_history_from_backup(_cur_view, data)
            _guide = merge_guidance(current_backup_snapshot(), data, _msum)
            st.write(_guide["adds_text"])
            if _guide["warning"]:
                st.warning(_guide["warning"])
            st.write(
                "Merge preview: adds {0} OOS entries and upgrades {1} pending to graded "
                "(after merge: {2} OOS entries, {3} graded); adds {4} decision lines "
                "(after merge: {5}); adds {6} lab grade rows (after merge: {7}).".format(
                    _msum["oos_added"], _msum["oos_upgraded"], _msum["oos_total"], _msum["oos_graded"],
                    _msum["decisions_added"], _msum["decisions_total"],
                    _msum["lab_added"], _msum["lab_total"],
                )
            )
            if _msum["oos_conflicts"]:
                st.caption(
                    "{0} OOS entries share a date with a different guess. The current guess is kept.".format(
                        _msum["oos_conflicts"]
                    )
                )
            if _msum["decisions_trimmed"]:
                st.caption(
                    "{0} oldest decision lines would be trimmed to keep the newest {1}.".format(
                        _msum["decisions_trimmed"], DECISION_HISTORY_CAP
                    )
                )
            if not _msum["changed"]:
                st.caption("Nothing new to merge from this backup.")
            confirm_merge = st.checkbox(
                "I understand merge only adds OOS log, decision history, and lab grades. "
                "It does not replace anything and does not change the pin, cash, or costs.",
                key="paper_backup_merge_confirm",
            )
            do_merge = st.button(
                "Merge history from backup",
                disabled=(not confirm_merge or not _msum["changed"]),
                key="paper_backup_merge_btn",
            )
            if do_merge and confirm_merge and _msum["changed"]:
                st.session_state.paper_oos_log = _merged_view["paper_oos_log"]
                st.session_state.paper_decisions = _merged_view["paper_decisions"]
                st.session_state.paper_lab_grades = _merged_view["paper_lab_grades"]
                save_paper_state()
                st.session_state.paper_merge_notice = (
                    "Merged history from backup: +{0} OOS entries, {1} upgraded to graded, "
                    "+{2} decision lines, +{3} lab grade rows. Pin, cash, and costs unchanged. "
                    "No tickets were created. Simulation only.".format(
                        _msum["oos_added"], _msum["oos_upgraded"],
                        _msum["decisions_added"], _msum["lab_added"],
                    )
                )
                st.rerun()

with st.expander("📊 Data & Model Info", expanded=False):
    st.write(f"• Source: `{st.session_state.data_source}`")
    st.write(f"• Optimizer: `{opt_method}`")
    st.caption("Educational tool only. Not financial advice.")

st.caption("v2.37 • backup clarity • simulation only")