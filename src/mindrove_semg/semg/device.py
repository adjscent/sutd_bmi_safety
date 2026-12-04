"""
Signal sources. Each returns new samples from read() as an array of shape
(n, len(config.CSV_COLUMNS)) -- the CSV column order -- so the server and the
recorder never care where the data came from.

  MindRoveSource  the armband, over its own WiFi (join the MindRove_ARB_xxxx
                  network first; the SDK's default address works).
  FakeSource      no hardware: gesture-dependent synthetic EMG at 500 Hz, with
                  an optional injected sinusoid to mimic an interference attack.
  ReplaySource    plays recorded CSVs back at 500 Hz, looping, and reports the
                  gesture being played (to score live prediction offline).
"""
import time

import numpy as np
from scipy.signal import butter, sosfilt

from . import config, storage

NCOLS = len(config.CSV_COLUMNS)
_COL = {c: i for i, c in enumerate(config.CSV_COLUMNS)}


class MindRoveSource:
    name = "mindrove"

    def __init__(self, ip_address=None, ip_port=None):
        from mindrove.board_shim import BoardIds, BoardShim, MindRoveInputParams
        self._BoardShim = BoardShim
        self.board_id = BoardIds.MINDROVE_WIFI_BOARD
        params = MindRoveInputParams()
        if ip_address:
            params.ip_address = ip_address
        if ip_port:
            params.ip_port = int(ip_port)
        BoardShim.disable_board_logger()
        self.board = BoardShim(self.board_id, params)
        d = BoardShim.get_board_descr(self.board_id)
        rate = d["sampling_rate"]
        if rate != config.SAMPLE_RATE_HZ or len(d["emg_channels"]) != config.NUM_EMG:
            raise RuntimeError(f"SDK reports {len(d['emg_channels'])} EMG channels at {rate} Hz; "
                               f"config expects {config.NUM_EMG} at {config.SAMPLE_RATE_HZ}")
        # SDK row index for each CSV column
        self._rows = [d["timestamp_channel"], d["package_num_channel"], *d["emg_channels"],
                      *d["accel_channels"], *d["gyro_channels"], d["marker_channel"]]
        self._battery_row = d.get("battery_channel")
        self.battery = None

    def start(self):
        self.board.prepare_session()
        self.board.start_stream()

    def read(self):
        data = self.board.get_board_data()  # drains the SDK's ring buffer
        if data.shape[1] == 0:
            return np.empty((0, NCOLS))
        if self._battery_row is not None:
            self.battery = float(data[self._battery_row, -1])
        return data[self._rows].T

    def marker(self, value: float):
        """Written into the Marker column of the next sample (e.g. attack on/off)."""
        self.board.insert_marker(float(value))

    def beep(self):
        from mindrove.board_shim import MindroveConfigMode
        self.board.config_board(MindroveConfigMode.BEEP)

    def stop(self):
        try:
            self.board.stop_stream()
        finally:
            self.board.release_session()

    def info(self):
        return {"source": self.name, "battery": self.battery}


class FakeSource:
    """Synthetic EMG: band-limited noise whose per-channel amplitude depends on
    the selected gesture, on top of a DC offset like the armband's."""
    name = "fake"

    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)
        self.profiles = {g: rng.uniform(8, 60, config.NUM_EMG) for g in config.GESTURES}
        self.profiles["nothing"] = np.full(config.NUM_EMG, 3.0)
        self.offset = rng.uniform(-2000, 2000, config.NUM_EMG)
        self.rng = rng
        self.gesture = "nothing"
        self.attack_hz, self.attack_uv = None, 0.0
        self._sos = butter(4, (30, 150), btype="bandpass", fs=config.SAMPLE_RATE_HZ, output="sos")
        self._zi = np.zeros((len(self._sos), 2, config.NUM_EMG))
        self._n = 0
        self._marker = 0.0

    def start(self):
        self._t0 = time.monotonic()
        self._wall0 = time.time()
        self._n = 0

    def set_gesture(self, gesture):
        self.gesture = gesture

    def set_attack(self, hz=None, uv=0.0):
        self.attack_hz, self.attack_uv = hz, uv

    def generate(self, n):
        """The next n samples, timestamped as if streaming continuously since
        start() (also used to build fake datasets)."""
        noise = self.rng.standard_normal((n, config.NUM_EMG))
        filt, self._zi = sosfilt(self._sos, noise, axis=0, zi=self._zi)
        amp = self.profiles[self.gesture] * (1 + 0.15 * self.rng.standard_normal())
        idx = self._n + np.arange(n)
        t = idx / config.SAMPLE_RATE_HZ
        emg = self.offset + filt * amp * 3 + 2.0 * np.sin(2 * np.pi * 50 * t)[:, None]
        if self.attack_hz:
            emg += self.attack_uv * np.sin(2 * np.pi * self.attack_hz * t)[:, None]
        rows = np.zeros((n, NCOLS))
        rows[:, _COL["Timestamp"]] = self._wall0 + t
        rows[:, _COL["Package"]] = idx
        rows[:, 2:2 + config.NUM_EMG] = emg
        rows[:, _COL["AccZ"]] = 1.0
        if n:
            rows[0, _COL["Marker"]], self._marker = self._marker, 0.0
        self._n += n
        return rows

    def read(self):
        due = int((time.monotonic() - self._t0) * config.SAMPLE_RATE_HZ) - self._n
        return self.generate(due) if due > 0 else np.empty((0, NCOLS))

    def marker(self, value):
        self._marker = float(value)

    def beep(self):
        pass

    def stop(self):
        pass

    def info(self):
        return {"source": self.name, "fake_gesture": self.gesture,
                "fake_attack_hz": self.attack_hz, "battery": None}


class ReplaySource:
    """Plays recordings back to back at the device rate, looping. `truth` is
    the gesture of the recording currently playing."""
    name = "replay"

    def __init__(self, paths):
        import pandas as pd
        self.recs = []
        for p in paths:
            g = storage.gesture_of(p)
            if g:
                df = pd.read_csv(p)
                self.recs.append((p, g, df[config.CSV_COLUMNS].to_numpy(float)))
        if not self.recs:
            raise ValueError("Replay: no *_<gesture>_set<n>_emg.csv files found")
        self.idx, self.pos, self.truth, self.file = 0, 0, None, None

    def start(self):
        self._t0 = time.monotonic()
        self._wall0 = time.time()
        self._sent = 0
        self._begin()

    def _begin(self):
        p, g, _ = self.recs[self.idx]
        self.truth, self.file, self.pos = g, p.name, 0
        self.started = time.monotonic()

    def read(self):
        due = int((time.monotonic() - self._t0) * config.SAMPLE_RATE_HZ) - self._sent
        out = []
        while due > 0:
            data = self.recs[self.idx][2]
            take = min(due, len(data) - self.pos)
            chunk = data[self.pos:self.pos + take].copy()
            # recorded times are long past: restamp as one continuous stream
            chunk[:, _COL["Timestamp"]] = self._wall0 + (self._sent + np.arange(take)) / config.SAMPLE_RATE_HZ
            out.append(chunk)
            self.pos += take
            due -= take
            self._sent += take
            if self.pos >= len(data):
                self.idx = (self.idx + 1) % len(self.recs)
                self._begin()
        return np.concatenate(out) if out else np.empty((0, NCOLS))

    def marker(self, value):
        pass

    def beep(self):
        pass

    def stop(self):
        pass

    def info(self):
        return {"source": self.name, "replay_truth": self.truth, "replay_file": self.file,
                "replay_started": self.started, "battery": None}
