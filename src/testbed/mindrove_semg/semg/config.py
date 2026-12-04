"""
All tunable constants live here. The other modules never hardcode a path,
rate, window size or hyperparameter.

Most settings can be overridden with an environment variable (named next to
each one) so an experiment variant does not need a code change; variants that
change the preprocessing also write to their own output folder.
"""
import os as _os
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = Path(_os.environ.get("SEMG_DATA_ROOT", PROJECT_ROOT / "data"))
MODEL_DIR = PROJECT_ROOT / "models"
OUTPUT_ROOT = PROJECT_ROOT / "outputs"
WEB_DIR = PROJECT_ROOT / "web"

# ---------------------------------------------------------------------------
# Device: MindRove armband (BoardIds.MINDROVE_WIFI_BOARD).
# Layout as reported by BoardShim.get_board_descr(0) with mindrove 5.x:
# EMG rows 0-7 (microvolts), accel 20-22 (g), gyro 23-25 (deg/s),
# package counter 26, timestamp 27 (unix seconds), marker 28, 500 Hz.
# device.py reads the row indices from the SDK at run time rather than
# trusting these, but the rate and channel count must match.
# ---------------------------------------------------------------------------
SAMPLE_RATE_HZ = 500
NUM_EMG = 8
EMG_COLUMNS = [f"EMG{i}" for i in range(NUM_EMG)]
IMU_COLUMNS = ["AccX", "AccY", "AccZ", "GyrX", "GyrY", "GyrZ"]
# Column order of every recording CSV, and of the arrays device.py returns.
CSV_COLUMNS = ["Timestamp", "Package", *EMG_COLUMNS, *IMU_COLUMNS, "Marker"]

GESTURES = [
    "nothing", "grasp", "flexion", "extension",
    "pronation", "supination", "open", "left", "right",
]

# Condition written into each session's session.json when it is recorded.
# Anything starting with "attack_" is accepted; these are the ones offered
# in the recording UI and the order results are reported in.
CONDITIONS = ["baseline", "attack_30hz", "attack_50hz", "attack_laser", "attack_5g"]

# ---------------------------------------------------------------------------
# Preprocessing.
#
# Recordings are always saved RAW (as the armband sends them); filtering is
# applied when windows are built, identically offline and live, so it can be
# changed later without re-recording.
#
# Band-pass 20-200 Hz removes motion artefact / electrode drift below and
# keeps the usual sEMG band (Nyquist is 250 Hz).
#
# The mains notch is OFF by default on purpose: a 50 Hz notch also removes
# most of a 50 Hz injection attack, so whether the classifier's front end has
# one is an experimental variable, not a cleanup step. Run both ways
# (SEMG_NOTCH_HZ=50) and report both.
# ---------------------------------------------------------------------------
BANDPASS_HZ = (
    float(_os.environ.get("SEMG_BP_LOW", 20.0)),
    float(_os.environ.get("SEMG_BP_HIGH", 200.0)),
)
BANDPASS_ORDER = 4
NOTCH_HZ = float(_os.environ["SEMG_NOTCH_HZ"]) if _os.environ.get("SEMG_NOTCH_HZ") else None
NOTCH_Q = 30.0

# ---------------------------------------------------------------------------
# Windowing. 250 ms windows are standard for real-time sEMG control (long
# enough for stable features, short enough for acceptable latency). Stride is
# the step between windows offline and roughly the live prediction period.
# ---------------------------------------------------------------------------
WINDOW_MS = int(_os.environ.get("SEMG_WINDOW_MS", 250))
STRIDE_MS = int(_os.environ.get("SEMG_STRIDE_MS", 25))
WINDOW_SIZE = WINDOW_MS * SAMPLE_RATE_HZ // 1000
WINDOW_STRIDE = max(1, STRIDE_MS * SAMPLE_RATE_HZ // 1000)
# Samples dropped at the start of each recording: the protocol starts the
# capture from rest and the participant moves into the gesture 0.5-1 s in,
# then holds it to the end. On 1007675's three 23 Nov baselines (train on
# two, test on the third) 1000 ms gave 76% window accuracy vs 68% at 250 ms.
TRIM_START_MS = int(_os.environ.get("SEMG_TRIM_START_MS", 1000))
TRIM_START = TRIM_START_MS * SAMPLE_RATE_HZ // 1000

# ---------------------------------------------------------------------------
# Hand-crafted features, per EMG channel per window: the same 12 as the
# testbed's new_ml_code pipeline (8 time-domain + 4 frequency-domain).
# Thresholds are in microvolts (the old pipeline's were in raw ADC units).
# ---------------------------------------------------------------------------
TD_FEATURES = ["MAV", "RMS", "WL", "VAR", "ZC", "SSC", "WAMP", "IEMG",
               "MNF", "MDF", "SPEC_ENTROPY", "PEAK_FREQ"]
ZC_THRESHOLD_UV = 2.0     # ignore sign changes / slope changes smaller than this
WAMP_THRESHOLD_UV = 10.0
NUM_FEATURES = len(TD_FEATURES) * NUM_EMG

# ---------------------------------------------------------------------------
# Splits and models
# ---------------------------------------------------------------------------
TEST_FRACTION = 0.2
RANDOM_SEED = 42
CV_SPLITS = 3
SEARCH_ITER = 10

# Fixed ExtraTrees parameters for live calibration (seconds, not minutes);
# the same values the testbed's live.py settled on.
LIVE_PARAMS = {"n_estimators": 500, "max_depth": 25, "min_samples_leaf": 4,
               "max_features": 0.5, "class_weight": "balanced"}

# Live prediction
LIVE_BUFFER_S = 1.0        # raw signal filtered per prediction
LIVE_EDGE_SAMPLES = 25     # filter edge effects: window ends this far before "now"
LIVE_PREDICT_EVERY_S = 0.1
LIVE_SMOOTH_S = 0.5        # probabilities averaged over this long
CORRECTION_WEIGHT = 5.0


def variant_suffix() -> str:
    """Output-folder suffix for preprocessing that differs from the default,
    so runs with a different front end never overwrite each other."""
    parts = []
    if NOTCH_HZ:
        parts.append(f"notch{NOTCH_HZ:g}")
    if BANDPASS_HZ != (20.0, 200.0):
        parts.append(f"bp{BANDPASS_HZ[0]:g}-{BANDPASS_HZ[1]:g}")
    if WINDOW_MS != 250 or STRIDE_MS != 25:
        parts.append(f"w{WINDOW_MS}s{STRIDE_MS}")
    return ("_" + "_".join(parts)) if parts else ""


def pipeline_signature() -> dict:
    """Saved with every model; a model is refused if the current settings differ."""
    return {"rate": SAMPLE_RATE_HZ, "window": WINDOW_SIZE, "bandpass": list(BANDPASS_HZ),
            "notch": NOTCH_HZ, "features": TD_FEATURES,
            "zc_uv": ZC_THRESHOLD_UV, "wamp_uv": WAMP_THRESHOLD_UV}
