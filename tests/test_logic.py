"""Unit tests for the alert rules. No camera, no AI model and no network needed:
    pip install pytest && python -m pytest -q
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from monitor import rules, state  # noqa: E402

ZONE = [[.55, .2], [.98, .2], [.98, .98], [.55, .98]]      # right side of a 640x480 picture
W, H = 640, 480


# ------------------------------------------------------------------ fake bodies
def kp():
    return [[0.0, 0.0, 0.0] for _ in range(17)]


def put(k, i, x, y, c=0.9):
    k[i] = [x, y, c]


def upright(cx, y0=60, hips=True, legs=True):
    k = kp()
    put(k, 0, cx, y0)
    put(k, 5, cx - 40, y0 + 50); put(k, 6, cx + 40, y0 + 50)
    put(k, 9, cx - 60, y0 + 130); put(k, 10, cx + 60, y0 + 130)
    if hips:
        put(k, 11, cx - 25, y0 + 170); put(k, 12, cx + 25, y0 + 170)
    if hips and legs:
        put(k, 13, cx - 25, y0 + 250); put(k, 14, cx + 25, y0 + 250)
        put(k, 15, cx - 25, y0 + 330); put(k, 16, cx + 25, y0 + 330)
    return k


def lying(cx=300, cy=350):
    k = kp()
    put(k, 0, cx - 110, cy)
    put(k, 5, cx - 60, cy - 40); put(k, 6, cx - 60, cy + 40)
    put(k, 11, cx + 70, cy - 25); put(k, 12, cx + 70, cy + 25)
    put(k, 13, cx + 150, cy - 25); put(k, 14, cx + 150, cy + 25)
    return k


def det(k):
    pts = [(a, b) for a, b, c in k if c > 0.5]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return [min(xs) - 15, min(ys) - 15, max(xs) + 15, max(ys) + 15], k


def reset(**cfg):
    rules.tracks.clear()
    rules.deb.since.clear(); rules.deb.touched.clear()
    state.gallery.clear()
    state.state["zone"] = []
    state.face_result.update(items=[], time=0.0)
    state.settings.update(state.DEFAULT_SETTINGS)
    state.settings.update(cfg)


def feed(frames, step=0.2, t0=100.0):
    """frames = list of (list_of_keypoint_sets). returns the set of reasons seen at each step"""
    seen = []
    for i, people in enumerate(frames):
        reasons, _ = rules.analyse([det(k) for k in people], t0 + i * step, W, H)
        seen.append(set(reasons))
    return seen


def person(pid, name, role, present=True):
    state.gallery[pid] = {"name": name, "role": role, "visits": 1, "present": present,
                        "last_seen": 0.0, "last_emb_time": 0.0, "embs": []}


# ------------------------------------------------------------------ posture
def test_upright_and_lying():
    assert rules.posture(upright(200)) == (True, False)
    assert rules.posture(lying()) == (False, True)


def test_no_decision_when_hips_are_not_visible():
    # a person sitting at a desk, lower body out of frame: must never be judged
    assert rules.posture(upright(200, hips=False)) == (None, None)


def test_arms_spread_wide_is_not_a_fall():
    k = upright(320, legs=False)
    put(k, 9, 100, 200); put(k, 10, 540, 200)        # bounding box now wider than tall
    assert rules.posture(k) == (True, False)


def test_hands_up():
    k = upright(300)
    assert not rules.hands_up(k)
    put(k, 9, 260, 0); put(k, 10, 340, 0)            # wrists far above the nose
    k[0] = [300, 80, 0.9]
    assert rules.hands_up(k)


# ------------------------------------------------------------------ fall rule
def test_fall_needs_standing_first_and_time_on_the_floor():
    reset(fall_hold=1.0)
    seq = [[upright(320)]] * 5 + [[lying()]] * 12      # 1 s standing, then 2.4 s down
    seen = feed(seq)
    assert "Possible fall" not in seen[5] and "Possible fall" not in seen[6]   # just went down
    assert "Possible fall" in seen[-1]                                          # stayed down


def test_lying_from_the_start_is_not_a_fall():
    reset(fall_hold=1.0)
    assert not any("Possible fall" in s for s in feed([[lying()]] * 20))


def test_sitting_is_never_a_fall():
    reset(fall_hold=1.0)
    assert not any("Possible fall" in s for s in feed([[upright(320, hips=False)]] * 40))


def test_fall_alert_can_be_switched_off():
    reset(fall_hold=1.0, fall=False)
    assert not any("Possible fall" in s for s in feed([[upright(320)]] * 5 + [[lying()]] * 12))


def test_standing_up_again_clears_it():
    reset(fall_hold=1.0)
    seen = feed([[upright(320)]] * 5 + [[lying()]] * 12 + [[upright(320)]] * 3)
    assert "Possible fall" in seen[16] and "Possible fall" not in seen[-1]


# ------------------------------------------------------------------ zone rule
def link_face(pid, cx, now):
    state.face_result.update(items=[{"box": (cx - 30, 40, cx + 30, 110), "label": "x", "pid": pid,
                                   "reliable": True}], time=now)


def test_unknown_person_in_zone_alerts_after_hold():
    reset()
    state.state["zone"] = ZONE
    seen = feed([[upright(480)]] * 10)
    assert "Person in restricted zone" not in seen[0]            # needs ZONE_HOLD seconds
    assert "Person in restricted zone" in seen[-1]


def test_person_outside_zone_is_fine():
    reset()
    state.state["zone"] = ZONE
    assert not any(feed([[upright(120)]] * 10))


def test_adult_in_zone_is_ignored_child_is_not():
    reset()
    state.state["zone"] = ZONE
    person(1, "Mom", "adult", present=False)
    person(2, "Sam", "child", present=False)
    for pid, expected in ((1, False), (2, True)):
        rules.tracks.clear(); rules.deb.since.clear()
        got = False
        for i in range(10):
            now = 100.0 + i * 0.2
            link_face(pid, 480, now)
            r, _ = rules.analyse([det(upright(480))], now, W, H)
            got = got or any("restricted zone" in x for x in r)
        assert got is expected


def test_child_with_adult_in_view_is_not_alerted_when_enabled():
    reset(adult_ok=True)
    state.state["zone"] = ZONE
    person(1, "Mom", "adult", present=True)
    person(2, "Sam", "child", present=False)
    got = False
    for i in range(10):
        now = 100.0 + i * 0.2
        link_face(2, 480, now)
        r, _ = rules.analyse([det(upright(480))], now, W, H)
        got = got or bool(r)
    assert not got


# ------------------------------------------------------------------ unknown person
def test_unknown_person_only_when_somebody_is_trusted():
    reset()
    person(5, "Person 5", "", present=True)
    for trusted, expected in ((False, False), (True, True)):
        if trusted:
            person(1, "Mom", "adult")
        rules.deb.since.clear()
        got = False
        for i in range(30):
            now = 100.0 + i * 0.2
            state.face_result.update(items=[{"box": (200, 40, 280, 140), "label": "Person 5", "pid": 5,
                                           "reliable": True}], time=now)
            r, _ = rules.analyse([], now, W, H)
            got = got or "Unknown person" in r
        assert got is expected


# ------------------------------------------------------------------ helpers
def test_debouncer():
    d = rules.Debouncer()
    assert not d.update("a", 1, True, 0.0, 1.0)
    assert d.update("a", 1, True, 1.1, 1.0)
    assert not d.update("a", 1, False, 1.2, 1.0)
    assert not d.update("a", 1, True, 1.3, 1.0)        # timer restarted


def test_replay_tool_with_a_fake_model(tmp_path):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
    import replay
    clip = str(tmp_path / "c.avi")
    vw = cv2.VideoWriter(clip, cv2.VideoWriter_fourcc(*"MJPG"), 10, (W, H))
    for _ in range(60):
        vw.write(np.full((H, W, 3), 80, np.uint8))
    vw.release()

    class Fake:
        n = 0

        def detect(self, frame):
            Fake.n += 1
            return [det(upright(320) if Fake.n < 10 else lying())]

    reset()
    log, _ = replay.run(clip, model=Fake(), pose_fps=10, fall_hold=1.0)
    assert any(kind == "START" and r == "Possible fall" for _, kind, r in log)
