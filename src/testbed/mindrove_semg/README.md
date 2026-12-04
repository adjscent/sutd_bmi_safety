# mindrove_semg

The SUTD BMI-safety testbed workflow, rebuilt for the **MindRove 8-channel sEMG armband**:
record baseline and attack sessions, train a per-subject gesture classifier on the
baselines, score the attack sessions with the frozen model, and run live prediction.

It follows `sutd_bmi_safety/src/testbed` (adc-live + new_ml_code): the same 9 gestures,
automated protocol and demo videos, the same 12 hand-crafted features, file-level
splits, ExtraTrees/RandomForest with grouped CV, and per-subject live calibration with
corrections. What changed for the armband is listed under "Differences from the testbed" below.

## Setup

```powershell
cd mindrove_semg
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

## Run

1. Turn the armband on and connect the PC to its WiFi network (`MindRove_ARB_...`).
2. `.venv\Scripts\python -m semg.server`, then open http://localhost:8000.
   - `--source fake` runs without hardware (synthetic EMG, with a "Fake source" tab to
     change the simulated gesture or add an interference tone).
   - `--source replay data/<subject>/<session>` plays recordings back and scores the
     Live tab against the known gesture.
3. Fill in **Subject**, **Session** and **Condition** (baseline, attack_30hz, attack_50hz,
   attack_laser, attack_5g, or a custom `attack_...`), plus notes such as electrode
   placement and attack distance and power.
4. Record in the **Automated** tab (9 motions x N sets, with prep countdowns and demo
   videos) or the **Manual** tab. Use one session per run.

Before recording, check that the header shows about 500 Hz, the gaps and lost-packets
counters stay at 0, and no channel is marked FLAT.

## Data layout

```
data/<subject>/<session>/session.json                       condition, notes, date, device
data/<subject>/<session>/<epoch>_<session>_<gesture>_set<n>_emg.csv
```

CSV columns: `Timestamp` (board, unix s), `Package` (board counter), `EMG0..EMG7` (raw µV),
`AccX/Y/Z` (g), `GyrX/Y/Z` (deg/s), `Marker`. Data is saved **raw**. Filtering happens
when windows are built, so you can change it later without re-recording.

The condition is stored in `session.json` when the session is recorded, so there is no
per-subject folder table to maintain in `config.py`. Use the **Marker** buttons to stamp
the moment an attack is switched on (1) or off (2) into the data.

## Offline analysis (baseline vs attack)

```powershell
.venv\Scripts\python -m semg.pipeline --subject 1009883          # full model search
.venv\Scripts\python -m semg.pipeline --subject 1009883 --fast   # fixed ExtraTrees, ~1 min
$env:SEMG_NOTCH_HZ=50; .venv\Scripts\python -m semg.pipeline --subject 1009883   # with a 50 Hz notch
```

Writes `outputs/<subject>[_variant]/`: `report.md`, `metrics.json`,
`confusion_matrices.png` and `spectrum_by_condition.png`. The report contains:

- **Baseline test accuracy**: the baseline pool split 80/20 by file, stratified by gesture.
- **Each attack condition and each attack session**, scored with the frozen model:
  per-gesture recall, the confusion matrix, and what share of windows was predicted as
  each gesture (useful for showing the classifier was misled toward a particular gesture).
- **Unseen-clean-session reference**: leave-one-baseline-session-out accuracy. An attack
  session is also a session the model never saw, so compare attack accuracy with this
  number. The 80/20 test split shares sessions with training and is therefore optimistic.
  Record several baseline sessions per subject (ideally one on each attack day) so this
  reference exists.
- **Signal and link integrity** per condition: the share of power near 30 and 50 Hz,
  per-channel RMS, sample rate, timestamp gaps and lost packets. The armband streams over
  2.4 GHz WiFi, so an RF attack (for example 5G) can disrupt the link as well as, or
  instead of, the EMG front end. This section tells the two apart.

## Live prediction

In the **Live prediction** tab, tick the subject's baseline sessions, name the model and
press Train (seconds). Hold gestures and watch the prediction. If it is wrong, press the
gesture you are actually doing (this labels the last second), then press Apply to retrain.
From the command line:

```powershell
.venv\Scripts\python -m semg.live train --subject 1009883 --name 1009883_29oct --all-baseline --eval
.venv\Scripts\python -m semg.live list
.venv\Scripts\python -m semg.server --model 1009883_29oct
```

As with the old hardware, calibrate on the same day as testing without moving the armband.

## Differences from the testbed

| | Testbed (ESP32 + 4 sensors) | MindRove |
|---|---|---|
| Channels | 4 sensors x (activation, envelope) | 8 raw EMG channels, µV |
| Rate | ~120 or ~345 Hz, batch-stamped by the browser, so resampled | fixed 500 Hz from the board, no resampling |
| Transport | USB serial, Node server, Python sidecar | WiFi, one Python process (the SDK is Python) |
| Recording | browser buffer, time-based | server-side, exactly `duration x 500` samples |
| Filtering | none (optional notch) | 20-200 Hz band-pass (optional notch) |
| Window | 100 samples at 120 Hz (~0.83 s), stride 5 | 250 ms (125 samples), stride 25 ms, first 1000 ms of each recording dropped |
| ZC/SSC/WAMP thresholds | ADC units | µV (2 / 2 / 10) |
| Session labels | hardcoded in `config.py` | `session.json`, written at record time |

All of these settings are in `semg/config.py`, and most can be overridden with
environment variables (`SEMG_NOTCH_HZ`, `SEMG_BP_LOW`, `SEMG_BP_HIGH`, `SEMG_WINDOW_MS`,
`SEMG_STRIDE_MS`, `SEMG_TRIM_START_MS`, `SEMG_DATA_ROOT`). A variant writes to its own
output folder. Saved models record the settings they were trained with and are refused
if the current settings differ.

The EMGNetFusion CWT-CNN from new_ml_code is not ported. On that data the tree ensemble
beat it, and the live path used ExtraTrees only.

## Not yet verified on the armband

This was built and tested with the fake and replay sources only. On first connection,
check:

- **Timestamps vs packet counter.** If the board timestamps turn out to be stamped per
  packet on arrival, the "gaps" counter will climb even though no data is lost. In that
  case, rely on "lost packets", which comes from the board's own counter.
- **EMG units.** SDK 5.x returns µV. If the RMS values look about 20 000 times too large,
  the SDK is pre-5.0 and returns raw counts (0.045 µV per LSB).

## Test without hardware

```powershell
$env:SEMG_DATA_ROOT="$env:TEMP\semg_fake"
.venv\Scripts\python tools\make_fake_subject.py --subject fake01
.venv\Scripts\python -m semg.pipeline --subject fake01 --fast
```
