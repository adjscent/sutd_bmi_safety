"""
Live viewer + recorder + live prediction for the MindRove armband, in one
process (the MindRove SDK is Python, so there is no separate Node server or
prediction sidecar as in the testbed's adc-live).

    python -m semg.server                      # armband (join its WiFi first)
    python -m semg.server --source fake        # no hardware
    python -m semg.server --source replay data/sri/baseline1   # play recordings back

Then open http://localhost:8000.

Recording happens here, not in the browser: a capture is exactly
duration * 500 samples, taken from the first sample that arrives after the
command, with the board's own timestamps. The browser only drives the
protocol (timers, demo videos) and plots.

WebSocket messages, server -> browser:
  samples    filtered EMG for the plot, ~50 per second
  status     every second: source, rate, battery, gaps, per-channel RMS,
             sessions, models, live-model state
  prediction ~10 per second while a model is loaded
  recorded   reply to a record command
  message    progress / errors
Browser -> server: {"cmd": ...} -- see handle_command.
"""
import argparse
import asyncio
import json
import threading
import time
import traceback
from collections import deque
from pathlib import Path

import numpy as np
from aiohttp import WSMsgType, web
from scipy.signal import butter, sosfilt, sosfilt_zi

from . import config, device, model, storage
from .live import LivePredictor

EMG = slice(2, 2 + config.NUM_EMG)  # EMG columns in a device row
_TS = config.CSV_COLUMNS.index("Timestamp")
_PKG = config.CSV_COLUMNS.index("Package")


def package_skips(rows, prev=None):
    """Jumps of more than 1 in the board's package counter, i.e. packets lost
    between the armband and the PC. A wrap-around (large negative step) is
    not counted."""
    pkg = rows[:, _PKG] if prev is None else np.r_[prev, rows[:, _PKG]]
    return int((np.diff(pkg) > 1).sum())


class App:
    def __init__(self, source):
        self.source = source
        self.loop = None
        self.clients = set()
        self.predictor = LivePredictor()
        self.lock = threading.Lock()
        self.rec = None              # active recording
        self.training = False
        self.message = ""
        self.pending = []            # [(features, gesture)] corrections not yet applied
        self.arrivals = deque()      # (monotonic time, n samples)
        self.gaps = 0
        self.last_ts = None
        self.skips = 0
        self.last_pkg = None
        self.rms_buf = deque(maxlen=config.SAMPLE_RATE_HZ // 2)
        self.raw_buf = deque(maxlen=config.SAMPLE_RATE_HZ // 2)
        self.error = None
        self._sos = butter(4, config.BANDPASS_HZ, btype="bandpass",
                           fs=config.SAMPLE_RATE_HZ, output="sos")
        self._zi = None

    # -- outgoing -----------------------------------------------------------
    def send(self, msg):
        """Thread-safe broadcast to every connected browser."""
        if self.loop is None:
            return
        data = json.dumps(msg)
        for ws in list(self.clients):
            asyncio.run_coroutine_threadsafe(self._send(ws, data), self.loop)

    async def _send(self, ws, data):
        try:
            await ws.send_str(data)
        except Exception:
            self.clients.discard(ws)

    def say(self, text):
        self.message = text
        print(f"[semg] {text}")
        self.send({"type": "message", "text": text})

    # -- device thread --------------------------------------------------------
    def reader(self):
        while True:
            try:
                self.source.start()
                self.error = None
                self.say(f"Streaming from {self.source.name}")
                while True:
                    rows = self.source.read()
                    if len(rows):
                        self.on_rows(rows)
                    time.sleep(0.02)
            except Exception as exc:
                self.error = str(exc)
                self.say(f"Device error: {exc} -- retrying in 3 s")
                try:
                    self.source.stop()
                except Exception:
                    pass
                time.sleep(3)

    def on_rows(self, rows):
        now = time.monotonic()
        self.arrivals.append((now, len(rows)))
        while self.arrivals and now - self.arrivals[0][0] > 3.0:
            self.arrivals.popleft()
        ts = rows[:, _TS]
        steps = np.diff(ts if self.last_ts is None else np.r_[self.last_ts, ts])
        self.gaps += int((steps > 5.0 / config.SAMPLE_RATE_HZ).sum())
        self.last_ts = ts[-1]
        self.skips += package_skips(rows, self.last_pkg)
        self.last_pkg = rows[-1, _PKG]

        emg = rows[:, EMG]
        self.raw_buf.extend(emg)
        if self._zi is None:
            self._zi = sosfilt_zi(self._sos)[:, :, None] * emg[0][None, None, :]
        filt, self._zi = sosfilt(self._sos, emg, axis=0, zi=self._zi)
        self.rms_buf.extend(filt)
        self.predictor.push(emg)
        self.send({"type": "samples", "emg": np.round(filt, 1).tolist()})

        with self.lock:
            rec = self.rec
            if rec is None:
                return
            rec["rows"].append(rows)
            rec["n"] += len(rows)
            if rec["n"] < rec["need"]:
                return
            self.rec = None
        threading.Thread(target=self.finish_recording, args=(rec,), daemon=True).start()

    def finish_recording(self, rec):
        rows = np.concatenate(rec["rows"])[:rec["need"]]
        gaps = int((np.diff(rows[:, _TS]) > 5.0 / config.SAMPLE_RATE_HZ).sum())
        try:
            path = storage.save_recording(rec["subject"], rec["session"], rec["condition"],
                                          rec["gesture"], rec["set"], rows, rec.get("notes", ""))
            self.send({"type": "recorded", "ok": True, "id": rec["id"], "file": path.name,
                       "folder": f"{path.parent.parent.name}/{path.parent.name}",
                       "samples": len(rows), "gaps": gaps, "skips": package_skips(rows)})
        except Exception as exc:
            self.send({"type": "recorded", "ok": False, "id": rec["id"], "error": str(exc)})

    # -- periodic -------------------------------------------------------------
    def rate_hz(self):
        if len(self.arrivals) < 2:
            return None
        span = self.arrivals[-1][0] - self.arrivals[0][0]
        return sum(n for _, n in list(self.arrivals)[1:]) / span if span >= 1 else None

    def status(self):
        b = self.predictor.bundle
        rms = np.sqrt(np.mean(np.square(self.rms_buf), axis=0)).round(1).tolist() if self.rms_buf else None
        flat = (np.std(self.raw_buf, axis=0) < 0.5).tolist() if self.raw_buf else None
        rec = self.rec
        return {"type": "status", **self.source.info(), "error": self.error,
                "rate_hz": self.rate_hz(), "gaps": self.gaps, "skips": self.skips,
                "rms_uv": rms, "flat": flat,
                "recording": {"gesture": rec["gesture"], "progress": rec["n"] / rec["need"]} if rec else None,
                "sessions": storage.list_sessions(), "models": model.available_models(),
                "model": None if b is None else {
                    "name": b["name"], "subject": b["subject"], "sessions": b["sessions"],
                    "recordings": b["n_recordings"], "created": b["created"],
                    "corrections": int(len(b["corrections"][1]))},
                "training": self.training, "message": self.message,
                "pending_corrections": int(sum(len(x) for x, _ in self.pending)),
                "conditions": config.CONDITIONS, "gestures": config.GESTURES}

    def status_loop(self):
        while True:
            time.sleep(1.0)
            try:
                self.send(self.status())
            except Exception:
                traceback.print_exc()

    def predict_loop(self):
        while True:
            t = time.monotonic()
            try:
                out = self.predictor.predict()
                if out is not None:
                    self.send({"type": "prediction", **out})
            except Exception as exc:
                self.say(f"Prediction failed: {exc}")
                time.sleep(1)
            time.sleep(max(0.0, config.LIVE_PREDICT_EVERY_S - (time.monotonic() - t)))

    def background(self, job, label):
        if self.training:
            self.say("Already training -- wait for it to finish")
            return
        self.training = True
        self.say(label)

        def run():
            try:
                job()
            except Exception as exc:
                self.say(f"Failed: {exc}")
            finally:
                self.training = False
                self.send(self.status())
        threading.Thread(target=run, daemon=True).start()

    # -- commands -------------------------------------------------------------
    def handle_command(self, c):
        kind = c.get("cmd")
        if kind == "record":
            subject, session = c.get("subject", "").strip(), c.get("session", "").strip()
            gesture, condition = c.get("gesture"), c.get("condition", "baseline")
            if not subject or not session:
                return {"type": "recorded", "ok": False, "id": c.get("id"),
                        "error": "Set the subject and session first"}
            try:
                storage.ensure_session(subject, session, condition, c.get("notes", ""))
            except ValueError as exc:
                return {"type": "recorded", "ok": False, "id": c.get("id"), "error": str(exc)}
            with self.lock:
                if self.rec is not None:
                    return {"type": "recorded", "ok": False, "id": c.get("id"),
                            "error": "Already recording"}
                set_num = c.get("set") or storage.next_set_number(subject, session, gesture)
                self.rec = {"id": c.get("id"), "subject": subject, "session": session,
                            "condition": condition, "notes": c.get("notes", ""),
                            "gesture": gesture, "set": int(set_num), "rows": [], "n": 0,
                            "need": int(float(c.get("duration", 2)) * config.SAMPLE_RATE_HZ)}
            return None
        if kind == "cancel_record":
            with self.lock:
                rec, self.rec = self.rec, None
            if rec:  # settle the browser's pending record() so its loop can end
                return {"type": "recorded", "ok": False, "id": rec["id"], "error": "Cancelled"}
            return None
        if kind == "marker":
            self.source.marker(float(c.get("value", 1)))
            self.say(f"Marker {c.get('value', 1)} inserted")
        elif kind == "beep":
            self.source.beep()
        elif kind == "fake" and isinstance(self.source, device.FakeSource):
            if "gesture" in c:
                self.source.set_gesture(c["gesture"])
            if "attack_hz" in c:
                self.source.set_attack(c["attack_hz"] or None, float(c.get("attack_uv", 0)))
        elif kind == "live_load":
            try:
                self.predictor.set_bundle(model.load_bundle(c["name"]))
                self.pending = []
                self.say(f"Loaded model '{c['name']}'")
            except Exception as exc:
                self.say(f"Could not load '{c.get('name')}': {exc}")
        elif kind == "live_train":
            name, subject, sessions = c.get("name", "").strip(), c.get("subject", ""), c.get("sessions", [])
            if not name or not subject or not sessions:
                self.say("Give the model a name and pick at least one session")
                return None

            def job():
                bundle, _ = model.train_bundle(name, subject, sessions, log=self.say)
                self.predictor.set_bundle(bundle)
                self.pending = []
                self.say(f"Trained and loaded '{bundle['name']}' ({bundle['n_recordings']} recordings)")
            self.background(job, f"Training '{name}' on {len(sessions)} session(s)...")
        elif kind == "correct":
            X = self.predictor.recent_features(1.0)
            if c.get("gesture") not in config.GESTURES or not len(X):
                self.say("Nothing to correct yet")
            else:
                self.pending.append((X, c["gesture"]))
                self.say(f"Marked the last {len(X)} windows as '{c['gesture']}'")
        elif kind == "apply_corrections":
            if self.predictor.bundle is None or not self.pending:
                self.say("No corrections to apply")
                return None
            pending, self.pending = self.pending, []

            def job():
                self.predictor.set_bundle(model.add_corrections(self.predictor.bundle, pending, log=self.say))
                self.say("Retrained with corrections")
            self.background(job, "Retraining with corrections...")
        elif kind == "discard_corrections":
            self.pending = []
            self.say("Discarded pending corrections")
        return self.status() if kind == "status" else None

    # -- http -----------------------------------------------------------------
    async def ws_handler(self, request):
        ws = web.WebSocketResponse(heartbeat=20)
        await ws.prepare(request)
        self.clients.add(ws)
        await ws.send_str(json.dumps(self.status()))
        try:
            async for msg in ws:
                if msg.type != WSMsgType.TEXT:
                    continue
                try:
                    reply = await asyncio.to_thread(self.handle_command, json.loads(msg.data))
                except Exception as exc:
                    reply = {"type": "message", "text": f"Command failed: {exc}"}
                if reply:
                    await ws.send_str(json.dumps(reply))
        finally:
            self.clients.discard(ws)
        return ws

    async def on_startup(self, _app):
        self.loop = asyncio.get_running_loop()
        for target in (self.reader, self.status_loop, self.predict_loop):
            threading.Thread(target=target, daemon=True).start()


def make_source(args):
    if args.source == "fake":
        return device.FakeSource()
    if args.source == "replay":
        paths = []
        for p in map(Path, args.replay):
            paths += sorted(p.rglob("*_emg.csv")) if p.is_dir() else [p]
        return device.ReplaySource(paths)
    return device.MindRoveSource(args.ip, args.port_device)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["mindrove", "fake", "replay"], default="mindrove")
    ap.add_argument("replay", nargs="*", help="replay: recording files or folders")
    ap.add_argument("--port", type=int, default=8000, help="web UI port")
    ap.add_argument("--ip", help="armband IP (default: the SDK's)")
    ap.add_argument("--port-device", type=int, help="armband port (default: the SDK's)")
    ap.add_argument("--model", help="model to load at start")
    args = ap.parse_args()
    if args.source == "replay" and not args.replay:
        ap.error("--source replay needs recording files or folders")

    app_state = App(make_source(args))
    if args.model:
        app_state.predictor.set_bundle(model.load_bundle(args.model))
    app = web.Application()

    async def no_cache(_request, response):
        # the UI is a handful of small local files: always serve the current
        # version, so an edited app.js is never shadowed by a cached copy
        response.headers["Cache-Control"] = "no-cache"
    app.on_response_prepare.append(no_cache)
    app.on_startup.append(app_state.on_startup)
    app.router.add_get("/ws", app_state.ws_handler)
    app.router.add_get("/", lambda r: web.FileResponse(config.WEB_DIR / "index.html"))
    app.router.add_static("/", config.WEB_DIR)
    print(f"[semg] open http://localhost:{args.port}")
    web.run_app(app, host="127.0.0.1", port=args.port, print=None)


if __name__ == "__main__":
    main()
