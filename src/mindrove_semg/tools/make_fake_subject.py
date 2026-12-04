"""
Writes a synthetic subject (FakeSource signals) in the real on-disk layout,
to test the pipeline and the Live tab without the armband:

    python tools/make_fake_subject.py --subject fake01

Creates 3 baseline sessions and a 50 Hz "attack" session (a 50 Hz tone added
to every channel), 9 gestures x 5 sets x 3 s each.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from semg import config, storage  # noqa: E402
from semg.device import FakeSource  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", default="fake01")
    ap.add_argument("--sets", type=int, default=5)
    ap.add_argument("--seconds", type=float, default=3.0)
    args = ap.parse_args()

    plan = [("baseline1", "baseline", None), ("baseline2", "baseline", None),
            ("baseline3", "baseline", None), ("attack50_1", "attack_50hz", 50)]
    for session, condition, hz in plan:
        src = FakeSource(seed=0)
        src.start()
        src.set_attack(hz, 40.0)
        n = int(args.seconds * config.SAMPLE_RATE_HZ)
        for g in config.GESTURES:
            src.set_gesture(g)
            for s in range(1, args.sets + 1):
                rows = src.generate(n)
                storage.save_recording(args.subject, session, condition, g, s, rows,
                                       notes="synthetic (tools/make_fake_subject.py)")
                time.sleep(0.002)  # unique epoch-ms filenames
        print(f"{args.subject}/{session}: {len(config.GESTURES) * args.sets} recordings ({condition})")


if __name__ == "__main__":
    main()
