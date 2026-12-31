"""Posture logic, tracking and the alert rules (unit-tested, no camera or model needed)."""
import math

import cv2
import numpy as np

from .config import CLIMB_HOLD, KP_CONF, LYING_ANGLE, STRANGER_HOLD, UPRIGHT_ANGLE, ZONE_HOLD
from .state import face_result, gallery, lock, settings, state

# ================================================================ posture logic (pure functions, unit-tested)
def _mid(k, i, j):
    pts = [(k[a][0], k[a][1]) for a in (i, j) if k[a][2] >= KP_CONF]
    return (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)) if pts else None


def torso(k):
    """Needs BOTH shoulders and at least one hip. Returns None if the body is not
    visible enough - then we make NO posture decision (sitting at a desk, half out of frame...)."""
    if k[5][2] < KP_CONF or k[6][2] < KP_CONF:
        return None
    sh, hp = _mid(k, 5, 6), _mid(k, 11, 12)
    if sh is None or hp is None:
        return None
    sw = math.hypot(k[5][0] - k[6][0], k[5][1] - k[6][1])
    ln = math.hypot(sh[0] - hp[0], sh[1] - hp[1])
    if sw < 8 or ln < 8:
        return None
    angle = math.degrees(math.atan2(abs(sh[0] - hp[0]), abs(sh[1] - hp[1]) + 1e-6))
    return {"angle": angle, "len": ln, "sw": sw}


def posture(k):
    t = torso(k)
    if t is None:
        return None, None
    upright = t["angle"] <= UPRIGHT_ANGLE
    lying = t["angle"] >= LYING_ANGLE and t["len"] >= 0.8 * t["sw"]   # long AND sideways, not just foreshortened
    return upright, lying


def zone_points(k, box, frame_h):
    """body points used for the zone test: feet, knees, hips, bottom of the box (if not cut off)"""
    pts = [(k[i][0], k[i][1]) for i in (15, 16, 13, 14) if k[i][2] >= KP_CONF]
    hp = _mid(k, 11, 12)
    if hp:
        pts.append(hp)
    x1, y1, x2, y2 = box
    if y2 < frame_h * 0.97:
        pts.append(((x1 + x2) / 2, y2))
    if not pts:
        pts.append(((x1 + x2) / 2, (y1 + y2) / 2))
    return pts


def hands_up(k):
    t = torso(k) or ({"sw": math.hypot(k[5][0] - k[6][0], k[5][1] - k[6][1])}
                     if k[5][2] >= KP_CONF and k[6][2] >= KP_CONF else None)
    if t is None or k[0][2] < KP_CONF:
        return False
    return any(k[i][2] >= KP_CONF and k[i][1] < k[0][1] - 0.8 * t["sw"] for i in (9, 10))


# ================================================================ tracking + decisions
class Debouncer:
    def __init__(self):
        self.since, self.touched = {}, set()

    def update(self, kind, key, cond, now, hold):
        k = (kind, key)
        self.touched.add(k)
        if not cond:
            self.since.pop(k, None)
            return False
        return now - self.since.setdefault(k, now) >= hold

    def sweep(self):
        for k in [k for k in self.since if k not in self.touched]:
            del self.since[k]
        self.touched.clear()


class Track:
    def __init__(self, tid, box, k, now):
        self.id, self.box, self.k, self.last = tid, box, k, now
        self.upright_t = 0.0
        self.lying_since = None
        self.info_t = now
        self.pid, self.pid_t = None, 0.0

    @property
    def centre(self):
        return ((self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2)


tracks, deb, _tid = {}, Debouncer(), [0]


def update_tracks(dets, now):
    for t in [t for t in tracks.values() if now - t.last > 2.0]:
        del tracks[t.id]
    free = list(tracks.values())
    assigned = []
    for box, k in dets:
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        size = max(box[2] - box[0], box[3] - box[1])
        best, bd = None, 0.6 * size
        for t in free:
            d = math.hypot(cx - t.centre[0], cy - t.centre[1])
            if d < bd:
                best, bd = t, d
        if best is None:
            _tid[0] += 1
            best = Track(_tid[0], box, k, now)
            tracks[best.id] = best
        else:
            free.remove(best)
        best.box, best.k, best.last = box, k, now
        assigned.append(best)
    return assigned


def analyse(dets, now, w, h):
    """returns (reasons, drawing info)"""
    with lock:
        zone = [tuple(p) for p in state["zone"]]
        cfg = dict(settings)
        faces = list(face_result["items"]) if now - face_result["time"] < 1.5 else []
        who = {pid: (p["name"], p["role"]) for pid, p in gallery.items()}
        adult_in_view = any(p["role"] == "adult" and p["present"] for p in gallery.values())
        trusted_exists = any(p["role"] for p in gallery.values())
    poly = (np.array([[int(x * w), int(y * h)] for x, y in zone], np.int32) if len(zone) >= 3 else None)

    reasons, draw = set(), []
    for t in update_tracks(dets, now):
        for it in faces:                              # link a face to this body
            if it["pid"] is None:
                continue
            fx, fy = (it["box"][0] + it["box"][2]) / 2, (it["box"][1] + it["box"][3]) / 2
            if t.box[0] <= fx <= t.box[2] and t.box[1] <= fy <= t.box[1] + 0.6 * (t.box[3] - t.box[1]):
                t.pid, t.pid_t = it["pid"], now
        name, role = who.get(t.pid, ("", "")) if now - t.pid_t < 8.0 else ("", "")

        # --- posture / fall
        upright, lying = posture(t.k)
        if upright is not None:
            t.info_t = now
            if upright:
                t.upright_t = now
            t.lying_since = (t.lying_since or now) if lying else None
        elif now - t.info_t > 1.5:
            t.lying_since = None                      # body no longer visible: forget it
        fell = (cfg["fall"] and t.lying_since is not None and now - t.lying_since >= cfg["fall_hold"]
                and t.upright_t >= t.lying_since - 4.0)      # was standing/sitting just before
        if fell:
            reasons.add("Possible fall")

        # --- zone
        in_zone = False
        if poly is not None:
            in_zone = any(cv2.pointPolygonTest(poly, (float(px), float(py)), False) >= 0
                          for px, py in zone_points(t.k, t.box, h))
        skip = role == "adult" or (role == "child" and cfg["adult_ok"] and adult_in_view)
        if deb.update("zone", t.id, cfg["zone"] and in_zone and not skip, now, ZONE_HOLD):
            reasons.add("Child in restricted zone" if role == "child" else "Person in restricted zone")

        # --- climbing / reaching up (children only)
        if deb.update("climb", t.id, cfg["climb"] and role == "child" and hands_up(t.k), now, CLIMB_HOLD):
            reasons.add("Child climbing / reaching up")

        label = (f"{name} ({role})" if role else name) or "person"
        draw.append({"box": t.box, "k": t.k, "label": label,
                     "flag": "fall" if fell else ("zone" if in_zone and not skip else "")})

    # --- unknown person (only once somebody has been marked Adult/Child, so you are not "a stranger")
    for pid in {it["pid"] for it in faces if it["pid"] is not None and it["reliable"]}:
        unknown = not who.get(pid, ("", "x"))[1]
        if deb.update("stranger", pid, cfg["stranger"] and trusted_exists and unknown, now, STRANGER_HOLD):
            reasons.add("Unknown person")
    deb.sweep()
    return sorted(reasons), draw
