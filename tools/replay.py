"""
Replay a recorded clip through the SAME alert rules as the live app, and print when alarms
would have fired. Use it to tune the settings with real footage instead of guessing.

  1. In the dashboard press "Record clip" during normal life (and during a staged fall).
  2. python tools/replay.py clips/clip-20260101-120000.avi
     python tools/replay.py clips/x.avi --zone "0.55,0.2;0.98,0.2;0.98,0.98;0.55,0.98" --fall-hold 4

Face rules (unknown person, child/adult) are not replayed - only posture, zone and climbing.
"""
import argparse
import os
import sys

import cv2

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from monitor import pose, rules, state  # noqa: E402


def run(path, zone=None, model=None, pose_fps=6.0, fall_hold=None):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
    model = model or pose.load_pose()
    rules.tracks.clear()
    rules.deb.since.clear()
    rules.deb.touched.clear()
    state.state["zone"] = zone or []
    if fall_hold:
        state.settings["fall_hold"] = fall_hold
    step = max(1, round(fps / pose_fps))
    log, prev, idx, t = [], set(), 0, 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = idx / fps
        idx += 1
        if (idx - 1) % step:
            continue
        h, w = frame.shape[:2]
        reasons, _ = rules.analyse(model.detect(frame), t, w, h)
        cur = set(reasons)
        log += [(t, "START", r) for r in sorted(cur - prev)] + [(t, "END", r) for r in sorted(prev - cur)]
        prev = cur
    log += [(t, "END", r) for r in sorted(prev)]
    return log, t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clip")
    ap.add_argument("--zone", help='normalised points "x,y;x,y;x,y;..."')
    ap.add_argument("--fall-hold", type=float)
    ap.add_argument("--pose-fps", type=float, default=6.0)
    a = ap.parse_args()
    zone = [[float(v) for v in p.split(",")] for p in a.zone.split(";")] if a.zone else None
    log, length = run(a.clip, zone, pose_fps=a.pose_fps, fall_hold=a.fall_hold)
    for t, kind, r in log:
        print(f"{int(t // 60):02d}:{t % 60:05.2f}  {kind:5s} {r}")
    starts = [e for e in log if e[1] == "START"]
    print(f"\n{len(starts)} alarm(s) in {length / 60:.1f} minutes of video.")


if __name__ == "__main__":
    main()
