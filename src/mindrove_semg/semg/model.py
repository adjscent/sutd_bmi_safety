"""
Feature extraction over recordings, the classical-model search, and the
per-subject model bundle used live.

Splits and CV are always by whole recording file, never by window: windows
from one 2-3 s recording are highly correlated, and splitting them across
train/test leaks (the same rule as the testbed's new_ml_code pipeline).
"""
import hashlib
import json
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.model_selection import GroupKFold, RandomizedSearchCV, cross_val_predict

from . import config, storage
from .features import window_features, windows

_CACHE = config.OUTPUT_ROOT / "cache" / hashlib.sha1(
    json.dumps(config.pipeline_signature() | {"stride": config.WINDOW_STRIDE,
                                              "trim": config.TRIM_START}, sort_keys=True)
    .encode()).hexdigest()[:10]


def recording_features(path) -> np.ndarray:
    """(num_windows, NUM_FEATURES) for one recording, cached per file."""
    rel = path.resolve().relative_to(config.DATA_ROOT.resolve()) \
        if path.resolve().is_relative_to(config.DATA_ROOT.resolve()) else path.name
    cache = (_CACHE / rel).with_suffix(".npy")
    if cache.exists() and cache.stat().st_mtime >= path.stat().st_mtime:
        return np.load(cache)
    w = windows(storage.load_emg(path))
    X = np.stack([window_features(x) for x in w]) if len(w) else \
        np.empty((0, config.NUM_FEATURES), np.float32)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, X)
    return X


def build(recs):
    """recordings -> X (windows, features), y (gesture index), meta (one row
    per window: path/session/condition/gesture)."""
    g2i = {g: i for i, g in enumerate(config.GESTURES)}
    X, y, meta = [], [], []
    for r in recs:
        f = recording_features(r.path)
        X.append(f)
        y += [g2i[r.gesture]] * len(f)
        meta += [{"path": str(r.path), "session": r.session, "condition": r.condition,
                  "gesture": r.gesture}] * len(f)
    if not meta:
        return np.empty((0, config.NUM_FEATURES), np.float32), np.empty(0, int), pd.DataFrame(
            columns=["path", "session", "condition", "gesture"])
    return np.concatenate(X), np.array(y), pd.DataFrame(meta)


def new_extratrees(params=None):
    return ExtraTreesClassifier(random_state=config.RANDOM_SEED, n_jobs=-1,
                                **(params or config.LIVE_PARAMS))


_SEARCH = {
    "RandomForest": RandomForestClassifier,
    "ExtraTrees": ExtraTreesClassifier,
}
_SPACE = {
    "n_estimators": [300, 500, 800],
    "max_depth": [None, 15, 25, 40],
    "min_samples_leaf": [1, 2, 4, 8],
    "max_features": ["sqrt", "log2", 0.3, 0.5],
    "class_weight": [None, "balanced"],
}


def search_best(X, y, groups, log=print):
    """Randomised hyperparameter search for RandomForest and ExtraTrees, scored
    by grouped (by recording file) CV. Returns (name, fitted best model, results)."""
    folds = list(GroupKFold(n_splits=min(config.CV_SPLITS, len(set(groups)))).split(X, y, groups))
    results, best = {}, (None, None, -1.0)
    for name, cls in _SEARCH.items():
        s = RandomizedSearchCV(cls(random_state=config.RANDOM_SEED, n_jobs=-1), _SPACE,
                               n_iter=config.SEARCH_ITER, cv=folds, scoring="accuracy",
                               random_state=config.RANDOM_SEED, refit=True)
        s.fit(X, y)
        params = {k: (v.item() if hasattr(v, "item") else v) for k, v in s.best_params_.items()}
        results[name] = {"cv_accuracy": float(s.best_score_), "params": params}
        log(f"  {name:13s} grouped-CV accuracy {s.best_score_:.4f}  {params}")
        if s.best_score_ > best[2]:
            best = (name, s.best_estimator_, s.best_score_)
    log(f"  -> {best[0]}")
    return best[0], best[1], results


def grouped_cv(X, y, groups, params=None):
    """How well a model from these recordings generalises to recordings it has
    not seen: window accuracy and per-recording majority-vote accuracy."""
    n = min(config.CV_SPLITS, len(set(groups)))
    pred = cross_val_predict(new_extratrees(params), X, y, groups=groups, cv=GroupKFold(n_splits=n))
    df = pd.DataFrame({"g": groups, "y": y, "p": pred})
    per_file = df.groupby("g").agg(y=("y", "first"), p=("p", lambda s: s.mode().iloc[0]))
    return {"window_acc": float((pred == y).mean()),
            "recording_acc": float((per_file.y == per_file.p).mean()),
            "n_recordings": int(len(per_file))}


# ---------------------------------------------------------------------------
# Per-subject model bundle (live prediction)
# ---------------------------------------------------------------------------
def model_path(name):
    return config.MODEL_DIR / f"{storage.safe_name(name)}.joblib"


def available_models():
    return sorted(p.stem for p in config.MODEL_DIR.glob("*.joblib")) if config.MODEL_DIR.exists() else []


def empty_corrections():
    return (np.empty((0, config.NUM_FEATURES), np.float32), np.empty(0, int), np.empty(0))


def train_bundle(name, subject, sessions, params=None, corrections=None, log=print):
    """Fit an ExtraTrees model on the named sessions of `subject` (plus any
    labelled correction windows, weighted up) and save it as `name`."""
    recs = storage.recordings(subject, sessions)
    if not recs:
        raise ValueError(f"No recordings for {subject} in {sessions}")
    log(f"Extracting features from {len(recs)} recordings...")
    X, y, meta = build(recs)
    corrections = corrections if corrections is not None else empty_corrections()
    Xc, yc, wc = corrections
    model = new_extratrees(params).fit(
        np.concatenate([X, Xc]), np.concatenate([y, yc]),
        sample_weight=np.concatenate([np.ones(len(y)), wc]))
    model.set_params(n_jobs=1)  # live scores one window at a time
    bundle = {"name": storage.safe_name(name), "model": model, "subject": subject,
              "sessions": list(sessions), "params": params or config.LIVE_PARAMS,
              "gestures": list(config.GESTURES), "n_recordings": len(recs), "n_windows": int(len(y)),
              "corrections": corrections, "created": datetime.now().isoformat(timespec="seconds"),
              "pipeline": config.pipeline_signature()}
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path(name))
    log(f"Saved {model_path(name).name} ({len(y)} windows)")
    return bundle, (X, y, meta["path"].to_numpy())


def load_bundle(name):
    b = joblib.load(model_path(name))
    if b["pipeline"] != config.pipeline_signature():
        raise ValueError(f"'{name}' was trained with {b['pipeline']}; "
                         f"current settings are {config.pipeline_signature()}")
    return b


def add_corrections(bundle, new, log=print):
    """Retrain `bundle` on its sessions plus all corrections so far plus `new`,
    a list of (feature windows, gesture). Saved under the same name."""
    Xc, yc, wc = bundle["corrections"]
    for X_new, gesture in new:
        Xc = np.concatenate([Xc, X_new])
        yc = np.concatenate([yc, np.full(len(X_new), config.GESTURES.index(gesture))])
        wc = np.concatenate([wc, np.full(len(X_new), config.CORRECTION_WEIGHT)])
    b, _ = train_bundle(bundle["name"], bundle["subject"], bundle["sessions"],
                        params=bundle["params"], corrections=(Xc, yc, wc), log=log)
    return b
