"""
On-disk layout of recordings:

    data/<subject>/<session>/session.json
    data/<subject>/<session>/<epoch_ms>_<session>_<gesture>_set<n>_emg.csv

session.json holds the session's condition (baseline / attack_*), so the
pipeline needs no per-subject table of folder names: a session is labelled
once, when it is recorded. CSV columns are config.CSV_COLUMNS, raw values as
the armband sent them (EMG in microvolts, board timestamps in unix seconds).
"""
import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

_SAFE = re.compile(r"[^A-Za-z0-9._-]+")
_FILENAME_RE = re.compile(
    r"^(\d+)_.*_(" + "|".join(config.GESTURES) + r")_set(\d+)_emg\.csv$")


def safe_name(value: str) -> str:
    return _SAFE.sub("_", str(value)).strip("_")[:80]


@dataclass(frozen=True)
class Recording:
    path: Path
    subject: str
    session: str
    condition: str
    gesture: str
    set_num: int


def session_dir(subject: str, session: str) -> Path:
    return config.DATA_ROOT / safe_name(subject) / safe_name(session)


def read_session_info(path: Path) -> dict:
    f = path / "session.json"
    return json.loads(f.read_text()) if f.exists() else {}


def ensure_session(subject: str, session: str, condition: str, notes: str = "") -> Path:
    """Create the session folder and session.json, or check an existing one
    has the same condition (a session never mixes conditions)."""
    if condition not in config.CONDITIONS and not condition.startswith("attack_"):
        raise ValueError(f"Condition must be one of {config.CONDITIONS} or start with 'attack_'")
    d = session_dir(subject, session)
    info = read_session_info(d)
    if info and info.get("condition") != condition:
        raise ValueError(f"Session '{session}' was recorded as '{info.get('condition')}', "
                         f"not '{condition}'. Use a new session name.")
    if not info:
        d.mkdir(parents=True, exist_ok=True)
        info = {"subject": safe_name(subject), "session": safe_name(session),
                "condition": condition, "created": datetime.now().isoformat(timespec="seconds"),
                "notes": notes, "sample_rate_hz": config.SAMPLE_RATE_HZ,
                "device": "MindRove armband (MINDROVE_WIFI_BOARD)",
                "columns": config.CSV_COLUMNS}
        (d / "session.json").write_text(json.dumps(info, indent=2))
    elif notes and notes != info.get("notes"):
        info["notes"] = notes
        (d / "session.json").write_text(json.dumps(info, indent=2))
    return d


def save_recording(subject, session, condition, gesture, set_num, rows: np.ndarray,
                   notes="") -> Path:
    """rows: (n_samples, len(config.CSV_COLUMNS))."""
    if gesture not in config.GESTURES:
        raise ValueError(f"Unknown gesture '{gesture}'")
    d = ensure_session(subject, session, condition, notes)
    epoch = int(datetime.now().timestamp() * 1000)
    path = d / f"{epoch}_{safe_name(session)}_{gesture}_set{int(set_num)}_emg.csv"
    df = pd.DataFrame(rows, columns=config.CSV_COLUMNS)
    df["Package"] = df["Package"].astype(np.int64)
    df.to_csv(path, index=False, float_format="%.6f")
    return path


def load_emg(path: Path) -> np.ndarray:
    """(NUM_EMG, T) raw microvolts."""
    return pd.read_csv(path, usecols=config.EMG_COLUMNS)[config.EMG_COLUMNS].to_numpy(np.float32).T


def subjects():
    if not config.DATA_ROOT.exists():
        return []
    return sorted(p.name for p in config.DATA_ROOT.iterdir() if p.is_dir())


def list_sessions(subject: str = None):
    """[{subject, session, condition, recordings, created, notes}] for every
    session folder (of one subject, or all)."""
    out = []
    for subj in ([safe_name(subject)] if subject else subjects()):
        sdir = config.DATA_ROOT / subj
        if not sdir.is_dir():
            continue
        for d in sorted(p for p in sdir.iterdir() if p.is_dir()):
            info = read_session_info(d)
            out.append({"subject": subj, "session": d.name,
                        "condition": info.get("condition", "unknown"),
                        "recordings": sum(1 for f in d.glob("*_emg.csv") if _FILENAME_RE.match(f.name)),
                        "created": info.get("created", ""), "notes": info.get("notes", "")})
    return out


def next_set_number(subject, session, gesture) -> int:
    d = session_dir(subject, session)
    nums = [int(m.group(3)) for f in d.glob("*_emg.csv")
            if (m := _FILENAME_RE.match(f.name)) and m.group(2) == gesture] if d.exists() else []
    return max(nums, default=0) + 1


def recordings(subject: str, sessions=None):
    """Every recording of a subject (optionally only the named sessions).
    Session folders without session.json are skipped with a warning."""
    out = []
    for s in list_sessions(subject):
        if sessions is not None and s["session"] not in sessions:
            continue
        if s["condition"] == "unknown":
            print(f"  skipping {subject}/{s['session']}: no session.json")
            continue
        for f in sorted(session_dir(subject, s["session"]).glob("*_emg.csv")):
            m = _FILENAME_RE.match(f.name)
            if m:
                out.append(Recording(f, subject, s["session"], s["condition"],
                                     m.group(2), int(m.group(3))))
    return out


def gesture_of(path) -> str:
    m = _FILENAME_RE.match(Path(path).name)
    return m.group(2) if m else None
