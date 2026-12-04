"""
Live gesture prediction, and the command-line way to calibrate a per-subject
model (the web app's Live tab does the same thing).

    python -m semg.live train --subject sri --name sri_29oct --eval baseline1 baseline2 ...
    python -m semg.live train --subject sri --name sri_29oct --all-baseline --eval
    python -m semg.live list

Each live prediction filters the last config.LIVE_BUFFER_S of raw signal with
the same zero-phase filter used offline and scores the window that ends
config.LIVE_EDGE_SAMPLES before "now" (the filter's edge region is skipped),
so live windows are built the way training windows were.
"""
import argparse
import threading
import time
from collections import deque

import numpy as np

from . import config, model, storage
from .features import preprocess, window_features


class LivePredictor:
    def __init__(self):
        self._lock = threading.Lock()
        self.buf = deque(maxlen=int(config.LIVE_BUFFER_S * config.SAMPLE_RATE_HZ))
        self.recent = deque()  # (t, proba, features)
        self.bundle = self._cols = None

    def set_bundle(self, bundle):
        with self._lock:
            self.bundle = bundle
            self._cols = np.asarray(bundle["model"].classes_, dtype=int)
            self.recent.clear()

    def push(self, emg_rows):
        """emg_rows: (n, NUM_EMG) raw microvolts."""
        with self._lock:
            self.buf.extend(emg_rows)

    def predict(self):
        with self._lock:
            need = config.WINDOW_SIZE + config.LIVE_EDGE_SAMPLES
            if self.bundle is None or len(self.buf) < need:
                return None
            sig = preprocess(np.asarray(self.buf, np.float32).T)
            window = sig[:, -need:-config.LIVE_EDGE_SAMPLES]
            feats = window_features(window)
            proba = np.zeros(len(config.GESTURES))
            proba[self._cols] = self.bundle["model"].predict_proba(feats[None])[0]
            now = time.monotonic()
            self.recent.append((now, proba, feats))
            while self.recent and now - self.recent[0][0] > max(config.LIVE_SMOOTH_S, 1.0):
                self.recent.popleft()
            smoothed = np.mean([p for t, p, _ in self.recent if now - t <= config.LIVE_SMOOTH_S], axis=0)
        best = int(smoothed.argmax())
        return {"gesture": config.GESTURES[best], "confidence": float(smoothed[best]),
                "raw_gesture": config.GESTURES[int(proba.argmax())],
                "probs": dict(zip(config.GESTURES, smoothed.round(3).tolist()))}

    def recent_features(self, seconds=1.0):
        """Feature vectors scored in the last `seconds` -- what a correction labels."""
        with self._lock:
            if not self.recent:
                return np.empty((0, config.NUM_FEATURES), np.float32)
            now = self.recent[-1][0]
            return np.stack([f for t, _, f in self.recent if now - t <= seconds])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="calibrate a model from a subject's baseline sessions")
    t.add_argument("--subject", required=True)
    t.add_argument("--name", required=True)
    t.add_argument("--all-baseline", action="store_true", help="use every baseline session")
    t.add_argument("--eval", action="store_true", help="also report grouped-CV accuracy")
    t.add_argument("sessions", nargs="*")
    sub.add_parser("list", help="list saved models")
    args = ap.parse_args()

    if args.cmd == "list":
        for n in model.available_models():
            b = model.joblib.load(model.model_path(n))
            print(f"{n:24s} {b['subject']:12s} {b['n_recordings']:4d} recordings  {b['created']}")
        return
    sessions = args.sessions
    if args.all_baseline:
        sessions = [s["session"] for s in storage.list_sessions(args.subject) if s["condition"] == "baseline"]
    if not sessions:
        ap.error("name some sessions or pass --all-baseline")
    t0 = time.time()
    _, (X, y, groups) = model.train_bundle(args.name, args.subject, sessions)
    if args.eval:
        r = model.grouped_cv(X, y, groups)
        print(f"grouped CV over {r['n_recordings']} recordings: window {r['window_acc']:.3f}, "
              f"recording {r['recording_acc']:.3f}")
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
