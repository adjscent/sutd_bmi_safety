"""
Preprocessing (band-pass, optional notch) and the per-window feature vector.
Used unchanged by the offline pipeline and by live prediction, so a live
window is built exactly like a training window.
"""
import numpy as np
from scipy.signal import butter, iirnotch, sosfiltfilt, tf2sos

from . import config

_SOS = butter(config.BANDPASS_ORDER, config.BANDPASS_HZ, btype="bandpass",
              fs=config.SAMPLE_RATE_HZ, output="sos")
if config.NOTCH_HZ:
    _SOS = np.vstack([_SOS, tf2sos(*iirnotch(config.NOTCH_HZ, config.NOTCH_Q,
                                              fs=config.SAMPLE_RATE_HZ))])


def preprocess(emg: np.ndarray) -> np.ndarray:
    """emg: (channels, T) raw microvolts -> zero-phase filtered (channels, T).
    Each channel's mean is removed first: the armband's raw output carries a
    large DC offset, which would otherwise ring through the filter."""
    emg = emg - emg.mean(axis=1, keepdims=True)
    padlen = min(emg.shape[1] - 1, 3 * (2 * len(_SOS) + 1))
    return sosfiltfilt(_SOS, emg, axis=1, padlen=padlen).astype(np.float32)


def windows(emg: np.ndarray, trim_start: int = config.TRIM_START) -> np.ndarray:
    """One recording's raw (channels, T) -> (num_windows, channels, WINDOW_SIZE),
    filtered over the whole recording first so windows carry no edge effects."""
    sig = preprocess(emg)[:, trim_start:]
    starts = range(0, sig.shape[1] - config.WINDOW_SIZE + 1, config.WINDOW_STRIDE)
    if not len(starts):
        return np.empty((0, emg.shape[0], config.WINDOW_SIZE), np.float32)
    return np.stack([sig[:, s:s + config.WINDOW_SIZE] for s in starts])


def _mav(x): return np.mean(np.abs(x))
def _rms(x): return np.sqrt(np.mean(x ** 2))
def _wl(x): return np.sum(np.abs(np.diff(x)))
def _var(x): return np.var(x)
def _iemg(x): return np.sum(np.abs(x))
def _wamp(x): return np.sum(np.abs(np.diff(x)) > config.WAMP_THRESHOLD_UV)


def _zc(x):
    t = config.ZC_THRESHOLD_UV
    return np.sum(((x[:-1] * x[1:]) < 0) & (np.abs(x[:-1] - x[1:]) >= t))


def _ssc(x):
    t = config.ZC_THRESHOLD_UV
    d1, d2 = x[1:-1] - x[:-2], x[1:-1] - x[2:]
    return np.sum((d1 * d2 > 0) & ((np.abs(d1) >= t) | (np.abs(d2) >= t)))


_FREQS = np.fft.rfftfreq(config.WINDOW_SIZE, d=1.0 / config.SAMPLE_RATE_HZ)[1:]


def _spectral(x):
    """Mean frequency, median frequency, spectral entropy and peak frequency
    from one power spectrum (DC bin dropped)."""
    power = (np.abs(np.fft.rfft(x)) ** 2)[1:]
    freqs = _FREQS if len(power) == len(_FREQS) else \
        np.fft.rfftfreq(len(x), d=1.0 / config.SAMPLE_RATE_HZ)[1:]
    total = power.sum()
    if total <= 0:
        return 0.0, 0.0, 0.0, 0.0
    p = power / total
    mnf = float(np.sum(freqs * p))
    mdf = float(freqs[min(np.searchsorted(np.cumsum(p), 0.5), len(freqs) - 1)])
    nz = p[p > 0]
    entropy = float(-np.sum(nz * np.log2(nz)))
    return mnf, mdf, entropy, float(freqs[np.argmax(power)])


_TIME_FUNCS = {"MAV": _mav, "RMS": _rms, "WL": _wl, "VAR": _var, "ZC": _zc,
               "SSC": _ssc, "WAMP": _wamp, "IEMG": _iemg}
_SPECTRAL_INDEX = {"MNF": 0, "MDF": 1, "SPEC_ENTROPY": 2, "PEAK_FREQ": 3}


def window_features(window: np.ndarray) -> np.ndarray:
    """(channels, WINDOW_SIZE) filtered -> (channels * len(TD_FEATURES),),
    channel-major: all of EMG0's features, then EMG1's, ..."""
    out = np.empty(window.shape[0] * len(config.TD_FEATURES), np.float32)
    i = 0
    for x in window:
        spectral = None
        for name in config.TD_FEATURES:
            if name in _TIME_FUNCS:
                out[i] = _TIME_FUNCS[name](x)
            else:
                spectral = spectral or _spectral(x)
                out[i] = spectral[_SPECTRAL_INDEX[name]]
            i += 1
    return out


def feature_names():
    return [f"{c}_{f}" for c in config.EMG_COLUMNS for f in config.TD_FEATURES]
