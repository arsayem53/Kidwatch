"""Flask routes for the dashboard."""
import json
import os
import time

import cv2
from flask import Flask, Response, jsonify, request, send_from_directory

from . import faces
from .camera import esp_get, set_night_mode
from .config import FACES_FILE, HERE, ZONE_FILE
from .rules import deb
from .state import (
    DEFAULT_SETTINGS, cam, cam_lock, camera_url, events, frame_cond, gallery, incidents, lock,
    night, out, pending, pose_state, reason, rec, save_settings, settings, state)

STATIC_DIR = os.path.join(HERE, "static")
app = Flask(__name__, static_folder=STATIC_DIR)

# ================================================================ routes
@app.route("/")
def index():
    return send_from_directory(STATIC_DIR, "index.html")


def mjpeg():
    last = -1
    while True:
        with frame_cond:
            frame_cond.wait_for(lambda: out["id"] != last, timeout=2.0)
            jpg, last = out["jpeg"], out["id"]
        if jpg is None:
            continue
        yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpg)).encode()
               + b"\r\n\r\n" + jpg + b"\r\n")


@app.route("/video")
def video():
    return Response(mjpeg(), mimetype="multipart/x-mixed-replace; boundary=frame",
                    headers={"Cache-Control": "no-store"})


@app.route("/snapshot")
def snapshot():
    """newest picture at the camera's FULL resolution, no drawings"""
    with cam_lock:
        frame = cam["frame"]
    if frame is None:
        return "no picture yet", 503
    ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return Response(jpg.tobytes(), mimetype="image/jpeg",
                    headers={"Content-Disposition": f"attachment; filename=kidwatch-{int(time.time())}.jpg"})


@app.route("/status")
def status():
    now = time.time()
    with cam_lock:
        age = round(now - cam["time"], 1) if cam["time"] else None
        size = list(cam["frame"].shape[1::-1]) if cam["frame"] is not None else None
    with lock:
        res = {k: state[k] for k in ("alert", "acked", "alert_since", "fps", "cam_fps", "pose_fps",
                                     "face_fps", "face_error", "pose_error", "zone_saved", "zone_restored")}
        res.update(frame_age=age, size=size, zone_set=len(state["zone"]) >= 3,
                   people_now=sum(1 for p in gallery.values() if p["present"]),
                   people_total=len(gallery),
                   people=[{"id": pid, "name": p["name"], "role": p["role"], "visits": p["visits"],
                            "present": p["present"]} for pid, p in gallery.items()],
                   events=events[-12:], incidents=incidents[::-1], reason=reason["text"],
                   settings=dict(settings), pose_idle=pose_state["idle"], recording=rec["want"],
                   night={"mode": night["mode"], "auto": night["auto"], "luma": night["luma"]})
    return jsonify(res)


@app.route("/zone", methods=["POST", "DELETE"])
def zone():
    with lock:
        if request.method == "DELETE":
            state["zone"], state["zone_saved"], state["zone_restored"] = [], False, False
            try:
                os.remove(ZONE_FILE)
            except OSError:
                pass
        else:
            body = request.get_json(force=True)
            clean = [[min(max(float(x), 0), 1), min(max(float(y), 0), 1)] for x, y in body.get("points", [])]
            if len(clean) < 3:
                return jsonify(error="Need at least 3 points"), 400
            remember = bool(body.get("remember"))
            state["zone"], state["zone_saved"], state["zone_restored"] = clean, remember, False
            if remember:
                with open(ZONE_FILE, "w") as fh:
                    json.dump({"remember": True, "points": clean}, fh)
            else:
                try:
                    os.remove(ZONE_FILE)
                except OSError:
                    pass
        state["alert"], state["acked"] = False, False
    deb.since.clear()
    return jsonify(ok=True)


@app.route("/settings", methods=["POST"])
def set_settings():
    body = request.get_json(force=True)
    with lock:
        for k, v in body.items():
            if k in DEFAULT_SETTINGS and isinstance(v, type(DEFAULT_SETTINGS[k])):
                settings[k] = round(min(max(v, 1.0), 10.0), 1) if k == "fall_hold" else v
        save_settings()
    return jsonify(settings)


@app.route("/camera")
def camera_settings():
    if not camera_url["host"]:
        return jsonify(error="No ESP32 camera connected yet"), 503
    d = esp_get("/control?" + request.query_string.decode(), timeout=4)
    if d is None:
        return jsonify(error="Camera did not answer. Upload the latest KidWatch.ino sketch."), 502
    if "night" in d:
        with lock:
            night["mode"] = "night" if d["night"] else "day"
    return jsonify(d)


@app.route("/night", methods=["POST"])
def night_route():
    mode = request.get_json(force=True).get("mode")
    if mode == "auto":
        with lock:
            night["auto"] = True
    elif mode in ("day", "night"):
        with lock:
            night["auto"] = False
        if set_night_mode(mode) is None:
            return jsonify(error="Camera did not answer"), 502
    return jsonify(night={"mode": night["mode"], "auto": night["auto"], "luma": night["luma"]})


@app.route("/record", methods=["POST"])
def record_route():
    rec["want"] = bool(request.get_json(force=True).get("on"))
    return jsonify(on=rec["want"])


@app.route("/ack", methods=["POST"])
def ack():
    with lock:
        state["acked"] = True
    return jsonify(ok=True)


@app.route("/rename", methods=["POST"])
def rename():
    d = request.get_json(force=True)
    with lock:
        pid, name = int(d.get("id", -1)), str(d.get("name", "")).strip()[:30]
        if pid in gallery and name:
            gallery[pid]["name"] = name
            faces.gallery_dirty = True
    return jsonify(ok=True)


@app.route("/role", methods=["POST"])
def role():
    d = request.get_json(force=True)
    with lock:
        pid = int(d.get("id", -1))
        if pid in gallery and d.get("role") in ("", "adult", "child"):
            gallery[pid]["role"] = d["role"]
            faces.gallery_dirty = True
    return jsonify(ok=True)


@app.route("/delete", methods=["POST"])
def delete_person():
    with lock:
        gallery.pop(int(request.get_json(force=True).get("id", -1)), None)
        faces.gallery_dirty = True
    return jsonify(ok=True)


@app.route("/forget", methods=["POST"])
def forget():
    with lock:
        gallery.clear(), events.clear(), pending.clear()
        faces.gallery_dirty = False
        if os.path.exists(FACES_FILE):
            os.remove(FACES_FILE)
    return jsonify(ok=True)
