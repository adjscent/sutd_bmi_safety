"""
Offline baseline-vs-attack analysis for ONE subject (subjects are never pooled).

  1. Baseline recordings (every session whose session.json says "baseline")
     form one pool, split 80/20 by FILE, stratified by gesture. The 20% test
     split is the headline baseline accuracy.
  2. RandomForest / ExtraTrees hyperparameter search by grouped (by file) CV
     on the 80% train split only. The winner is refit on all of it and frozen.
  3. Every attack condition is scored once with the frozen model, overall and
     per session, including what each gesture is mistaken for.
  4. Session-shift reference: leave-one-baseline-session-out accuracy, i.e.
     how well a model does on a CLEAN session it never saw. An attack session
     is also a session the model never saw, so its accuracy should be compared
     with this number, not only with the 80/20 test split (which shares
     sessions with training and is therefore optimistic).
  5. Signal + link report per condition: per-channel RMS, power near 30 and
     50 Hz, measured sample rate and gaps in the board's timestamps (the
     armband streams over 2.4 GHz WiFi, so an RF attack can also drop packets
     rather than corrupt the EMG itself -- this tells the two apart).

    python -m semg.pipeline --subject sri
    SEMG_NOTCH_HZ=50 python -m semg.pipeline --subject sri     # with a mains notch
    python -m semg.pipeline --subject sri --fast                # skip the search

Outputs go to outputs/<subject>[_variant]/: metrics.json, report.md,
confusion_matrices.png, spectrum_by_condition.png.
"""
import argparse
import json
import time
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.signal import welch
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

from . import config, model, storage

G = config.GESTURES


def split_baseline(recs):
    pool = [r for r in recs if r.condition == "baseline"]
    labels = [r.gesture for r in pool]
    try:
        train, test = train_test_split(pool, test_size=config.TEST_FRACTION,
                                       random_state=config.RANDOM_SEED, stratify=labels)
    except ValueError:  # too few files of some gesture to stratify
        train, test = train_test_split(pool, test_size=config.TEST_FRACTION,
                                       random_state=config.RANDOM_SEED)
    return train, test


def score(clf, X, y, meta):
    """Window accuracy, per-file majority-vote accuracy, per-gesture recall,
    confusion matrix and the share of windows predicted as each gesture."""
    if not len(y):
        return None
    pred = clf.predict(X)
    df = pd.DataFrame({"path": meta["path"].values, "y": y, "p": pred})
    per_file = df.groupby("path").agg(y=("y", "first"), p=("p", lambda s: s.mode().iloc[0]))
    recall = {G[g]: float((pred[y == g] == g).mean()) for g in sorted(set(y))}
    cm = confusion_matrix(y, pred, labels=range(len(G)))
    return {"window_acc": float((pred == y).mean()),
            "file_acc": float((per_file.y == per_file.p).mean()),
            "n_files": int(len(per_file)), "n_windows": int(len(y)),
            "per_gesture_recall": recall,
            "predicted_share": {G[i]: float((pred == i).mean()) for i in range(len(G))},
            "confusion": cm.tolist()}


def loso_reference(recs, log):
    """Leave-one-baseline-session-out accuracy with the fixed live parameters."""
    base = [r for r in recs if r.condition == "baseline"]
    sessions = sorted({r.session for r in base})
    if len(sessions) < 2:
        log("  only one baseline session: no session-shift reference")
        return None
    out = {}
    for s in sessions:
        Xtr, ytr, _ = model.build([r for r in base if r.session != s])
        Xte, yte, mte = model.build([r for r in base if r.session == s])
        clf = model.new_extratrees().fit(Xtr, ytr)
        out[s] = score(clf, Xte, yte, mte)
        log(f"  held out {s:28s} window {out[s]['window_acc']:.3f}  file {out[s]['file_acc']:.3f}")
    accs = [v["window_acc"] for v in out.values()]
    facc = [v["file_acc"] for v in out.values()]
    return {"per_session": out, "window_acc_mean": float(np.mean(accs)),
            "window_acc_std": float(np.std(accs)), "file_acc_mean": float(np.mean(facc))}


def signal_report(recs):
    """Per condition: median per-channel RMS (filtered), fraction of raw power
    within +-2 Hz of 30 and 50 Hz, measured rate, timestamp gaps."""
    from .features import preprocess
    rows, spectra = defaultdict(list), defaultdict(list)
    for r in recs:
        df = pd.read_csv(r.path)
        emg = df[config.EMG_COLUMNS].to_numpy(np.float32).T
        if emg.shape[1] < config.SAMPLE_RATE_HZ // 2:
            continue
        f, p = welch(emg - emg.mean(axis=1, keepdims=True), fs=config.SAMPLE_RATE_HZ,
                     nperseg=min(512, emg.shape[1]), axis=1)
        p = p.mean(axis=0)
        total = p[f >= 5].sum()
        band = lambda hz: float(p[np.abs(f - hz) <= 2].sum() / total) if total > 0 else 0.0
        ts = df["Timestamp"].to_numpy()
        dt = np.diff(ts)
        span = ts[-1] - ts[0]
        rows[r.condition].append({
            "rms": np.sqrt((preprocess(emg) ** 2).mean(axis=1)),
            "p30": band(30), "p50": band(50),
            "rate": (len(ts) - 1) / span if span > 0 else np.nan,
            "gaps": int((dt > 5.0 / config.SAMPLE_RATE_HZ).sum()),
            "skips": int((np.diff(df["Package"].to_numpy()) > 1).sum()),
            "flat": int((emg.std(axis=1) < 0.5).sum()),
        })
        spectra[r.condition].append((f, p))
    out = {}
    for cond, items in rows.items():
        out[cond] = {
            "files": len(items),
            "rms_uv_per_channel": np.median([i["rms"] for i in items], axis=0).round(2).tolist(),
            "power_frac_30hz": float(np.median([i["p30"] for i in items])),
            "power_frac_50hz": float(np.median([i["p50"] for i in items])),
            "rate_hz_median": float(np.nanmedian([i["rate"] for i in items])),
            "files_with_timestamp_gaps": int(sum(i["gaps"] > 0 for i in items)),
            "files_with_lost_packets": int(sum(i["skips"] > 0 for i in items)),
            "flat_channel_files": int(sum(i["flat"] > 0 for i in items)),
        }
    return out, spectra


def plot_spectra(spectra, path):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for cond in sorted(spectra, key=lambda c: (c != "baseline", c)):
        f = spectra[cond][0][0]
        same = [p for ff, p in spectra[cond] if len(ff) == len(f)]
        ax.semilogy(f, np.median(same, axis=0), label=f"{cond} ({len(same)} files)",
                    lw=2 if cond == "baseline" else 1.2)
    for hz in (30, 50):
        ax.axvline(hz, color="grey", ls=":", lw=1)
    ax.set(xlabel="Frequency (Hz)", ylabel="Median PSD (uV^2/Hz)", xlim=(0, 250),
           title="Raw EMG spectrum by condition (channel mean)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_confusions(results, path):
    names = [n for n, r in results.items() if r]
    fig, axes = plt.subplots(1, len(names), figsize=(4.6 * len(names), 4.4), squeeze=False)
    for ax, n in zip(axes[0], names):
        cm = np.array(results[n]["confusion"], float)
        cm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        sns.heatmap(cm, ax=ax, vmin=0, vmax=1, cmap="Blues", cbar=False, square=True,
                    xticklabels=G, yticklabels=G, annot=False)
        ax.set_title(f"{n}\nwindow acc {results[n]['window_acc']:.2f}", fontsize=10)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write_report(path, subject, m):
    L = [f"# {subject}: baseline vs attack", "",
         f"Run {m['run_at']}, preprocessing {json.dumps(m['pipeline'])}", "",
         f"Classifier: **{m['classifier']}** (grouped-CV search on the baseline train split).", "",
         "| Split | Files | Window acc | File (majority) acc |", "|---|---|---|---|"]
    for name, r in m["results"].items():
        if r:
            L.append(f"| {name} | {r['n_files']} | {r['window_acc']:.3f} | {r['file_acc']:.3f} |")
    ref = m.get("session_shift_reference")
    if ref:
        L += ["", f"**Unseen clean session reference** (leave-one-baseline-session-out): "
                  f"window acc {ref['window_acc_mean']:.3f} +- {ref['window_acc_std']:.3f}, "
                  f"file acc {ref['file_acc_mean']:.3f}. Compare attack sessions with this: "
                  f"the drop beyond it is what the attack adds on top of an ordinary new session."]
    L += ["", "## Per attack session", "", "| Session | Condition | Window acc | File acc |",
          "|---|---|---|---|"]
    for s, r in m["per_attack_session"].items():
        L.append(f"| {s} | {r['condition']} | {r['window_acc']:.3f} | {r['file_acc']:.3f} |")
    L += ["", "## Per-gesture recall", "",
          "| Split | " + " | ".join(G) + " |", "|---" * (len(G) + 1) + "|"]
    for name, r in m["results"].items():
        if r:
            L.append(f"| {name} | " + " | ".join(
                f"{r['per_gesture_recall'][g]:.2f}" if g in r["per_gesture_recall"] else "-" for g in G) + " |")
    L += ["", "## Signal and link integrity", "",
          "| Condition | Files | 30 Hz power | 50 Hz power | Rate (Hz) | Files w/ gaps | Files w/ lost packets | Flat-channel files | RMS uV per channel |",
          "|---|---|---|---|---|---|---|---|---|"]
    for c, s in m["signal"].items():
        L.append(f"| {c} | {s['files']} | {s['power_frac_30hz']:.3f} | {s['power_frac_50hz']:.3f} | "
                 f"{s['rate_hz_median']:.1f} | {s['files_with_timestamp_gaps']} | "
                 f"{s['files_with_lost_packets']} | {s['flat_channel_files']} | "
                 f"{', '.join(f'{v:g}' for v in s['rms_uv_per_channel'])} |")
    L += ["", "Power columns are the fraction of raw signal power (>= 5 Hz) within +-2 Hz of that "
              "frequency. A gap is a step between board timestamps longer than 5 samples; a lost "
              "packet is a jump of more than 1 in the board's package counter."]
    path.write_text("\n".join(L) + "\n")


def run(subject, fast=False, log=print):
    t0 = time.time()
    out_dir = config.OUTPUT_ROOT / f"{storage.safe_name(subject)}{config.variant_suffix()}"
    out_dir.mkdir(parents=True, exist_ok=True)
    recs = storage.recordings(subject)
    conds = sorted({r.condition for r in recs})
    log(f"{subject}: {len(recs)} recordings, conditions {conds}")
    if "baseline" not in conds:
        raise SystemExit("No baseline sessions -- record (or label) at least one baseline session.")

    train, test = split_baseline(recs)
    log(f"baseline: {len(train)} train files, {len(test)} test files")
    Xtr, ytr, mtr = model.build(train)
    if fast:
        name, clf, search = "ExtraTrees (fixed params)", model.new_extratrees().fit(Xtr, ytr), None
    else:
        log("model search (grouped CV by file):")
        name, clf, search = model.search_best(Xtr, ytr, mtr["path"].to_numpy(), log=log)

    results, per_session = {}, {}
    results["baseline_test"] = score(clf, *model.build(test))
    attack_conds = [c for c in config.CONDITIONS[1:] if c in conds] + \
                   sorted(c for c in conds if c not in config.CONDITIONS)
    for c in attack_conds:
        cr = [r for r in recs if r.condition == c]
        results[c] = score(clf, *model.build(cr))
        for s in sorted({r.session for r in cr}):
            res = score(clf, *model.build([r for r in cr if r.session == s]))
            if res:
                per_session[s] = {"condition": c, **res}
    for n, r in results.items():
        if r:
            log(f"  {n:20s} window {r['window_acc']:.3f}  file {r['file_acc']:.3f}  ({r['n_files']} files)")

    log("session-shift reference (leave one baseline session out):")
    ref = loso_reference(recs, log)
    log("signal report...")
    signal, spectra = signal_report(recs)

    metrics = {"subject": subject, "run_at": time.strftime("%Y-%m-%d %H:%M"),
               "pipeline": config.pipeline_signature(), "classifier": name, "search": search,
               "split": {"train": [str(r.path.name) for r in train], "test": [str(r.path.name) for r in test]},
               "results": results, "per_attack_session": per_session,
               "session_shift_reference": ref, "signal": signal,
               "elapsed_s": round(time.time() - t0, 1)}
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    write_report(out_dir / "report.md", subject, metrics)
    plot_confusions(results, out_dir / "confusion_matrices.png")
    plot_spectra(spectra, out_dir / "spectrum_by_condition.png")
    log(f"wrote {out_dir} in {metrics['elapsed_s']}s")
    return metrics


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subject", required=True)
    ap.add_argument("--fast", action="store_true", help="fixed ExtraTrees params, no search")
    args = ap.parse_args()
    run(args.subject, fast=args.fast)


if __name__ == "__main__":
    main()
