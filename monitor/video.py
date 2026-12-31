"""Draws the picture, latches the alarm, records clips and sends alerts."""
import os
import threading
import time
import urllib.request

import cv2
import numpy as np

from .config import (
    HERE, OUT_FPS, OUT_MAX_WIDTH, JPEG_QUALITY, KP_CONF, CLEAR_SECONDS, SNAP_DIR, CLIP_DIR,
    REC_FPS, REC_MAX_SECONDS, BONES)
from .state import (
    analysis, cam, cam_lock, camera_url, face_result, frame_cond, incidents, lock, log_err, out,
    reason, rec, state)

# ================================================================ incidents / telegram / alarm
def send_telegram(text, path):
    """telegram.txt: line 1 = bot token, line 2 = chat id"""
    try:
        import requests
        with open(os.path.join(HERE, "telegram.txt")) as fh:
            token, chat = fh.read().split()[:2]
        with open(path, "rb") as img:
            requests.post(f"https://api.telegram.org/bot{token}/sendPhoto",
                          data={"chat_id": chat, "caption": text}, files={"photo": img}, timeout=15)
    except FileNotFoundError:
        pass
    except Exception as e:
        print("Telegram failed:", type(e).__name__)


def record(text, jpg):
    os.makedirs(SNAP_DIR, exist_ok=True)
    name = f"{int(time.time() * 1000)}.jpg"
    path = os.path.join(SNAP_DIR, name)
    with open(path, "wb") as fh:
        fh.write(jpg)
    old = sorted(os.listdir(SNAP_DIR))[:-60]               # keep the last 60 pictures only
    for f in old:
        try:
            os.remove(os.path.join(SNAP_DIR, f))
        except OSError:
            pass
    with lock:
        incidents.append({"t": time.time(), "text": text, "img": "/static/snaps/" + name})
        del incidents[:-12]
    threading.Thread(target=send_telegram, args=(text, path), daemon=True).start()


def alarm_loop():
    while True:
        time.sleep(1)
        with lock:
            on = int(state["alert"] and not state["acked"])
        host = camera_url["host"]
        if host:
            try:
                urllib.request.urlopen(f"http://{host}/alarm?on={on}", timeout=2).close()
            except OSError:
                pass


# ================================================================ video thread (draw + alarm latch)
def draw_scene(frame, zone_norm, tracks_draw, faces):
    h, w = frame.shape[:2]
    if len(zone_norm) >= 3:
        poly = np.array([[int(x * w), int(y * h)] for x, y in zone_norm], np.int32)
        overlay = frame.copy()
        cv2.fillPoly(overlay, [poly], (0, 200, 90))
        frame = cv2.addWeighted(overlay, 0.28, frame, 0.72, 0)
        cv2.polylines(frame, [poly], True, (0, 230, 110), 2)
    for t in tracks_draw:
        col = (0, 0, 255) if t["flag"] else (160, 224, 111)
        x1, y1, x2, y2 = [int(v) for v in t["box"]]
        cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2 if t["flag"] else 1)
        for a, b in BONES:
            ka, kb = t["k"][a], t["k"][b]
            if ka[2] > KP_CONF and kb[2] > KP_CONF:
                cv2.line(frame, (int(ka[0]), int(ka[1])), (int(kb[0]), int(kb[1])), (121, 212, 255), 2)
        tag = t["label"] + ("  FALL?" if t["flag"] == "fall" else "  IN ZONE" if t["flag"] == "zone" else "")
        cv2.putText(frame, tag, (x1, max(y1 - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
    for it in faces:
        x1, y1, x2, y2 = it["box"]
        col = (255, 200, 0) if it["pid"] is not None else (0, 165, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
        cv2.putText(frame, it["label"], (x1, min(y2 + 18, h - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
    return frame


def handle_recording(frame, now):
    """saves the raw camera picture (no drawings) to clips/ - used to tune the alerts with tools/replay.py"""
    if rec["want"] and now - rec["started"] > REC_MAX_SECONDS and rec["writer"] is not None:
        rec["want"] = False
    if rec["want"]:
        size = (frame.shape[1], frame.shape[0])
        if rec["writer"] is not None and rec["size"] != size:       # resolution changed: start a new clip
            rec["writer"].release()
            rec["writer"] = None
        if rec["writer"] is None:
            os.makedirs(CLIP_DIR, exist_ok=True)
            rec["path"] = os.path.join(CLIP_DIR, time.strftime("clip-%Y%m%d-%H%M%S.avi"))
            rec["writer"] = cv2.VideoWriter(rec["path"], cv2.VideoWriter_fourcc(*"MJPG"), REC_FPS, size)
            rec["size"], rec["started"], rec["last"] = size, now, 0.0
        if now - rec["last"] >= 1.0 / REC_FPS:
            rec["writer"].write(frame)
            rec["last"] = now
    elif rec["writer"] is not None:
        rec["writer"].release()
        rec["writer"] = None


def video_loop():
    last_id, last_out, last_t, last_active = -1, 0.0, time.time(), 0.0
    prev, last_rec = set(), {}
    while True:
        try:
            with cam_lock:
                frame, fid = cam["frame"], cam["id"]
            if frame is None or fid == last_id:
                time.sleep(0.004)
                continue
            last_id = fid
            now = time.time()
            handle_recording(frame, now)
            if now - last_out < 1.0 / OUT_FPS:
                continue                                # too soon: skip this frame, no work done
            last_out = now
            with lock:
                zone_norm = [tuple(p) for p in state["zone"]]
                an = dict(analysis) if now - analysis["time"] < 2.0 else {"reasons": [], "tracks": []}
                faces = list(face_result["items"]) if now - face_result["time"] < 1.0 else []
            reasons = an["reasons"]

            frame = draw_scene(frame.copy(), zone_norm, an["tracks"], faces)
            h, w = frame.shape[:2]

            new = set()
            with lock:
                if reasons:
                    last_active = now
                    if not state["alert"]:
                        state["alert"], state["acked"], state["alert_since"] = True, False, now
                    new = set(reasons) - prev
                    if new:
                        state["acked"] = False
                    prev |= set(reasons)
                    reason["text"] = ", ".join(reasons)
                elif state["alert"] and now - last_active > CLEAR_SECONDS:
                    state["alert"], state["acked"], state["alert_since"] = False, False, None
                    prev.clear()
                    reason["text"] = ""
                dt = now - last_t
                state["fps"] = round(0.8 * state["fps"] + 0.2 / dt, 1) if dt > 0 else 0.0
                alert_now = state["alert"]
            last_t = now

            if alert_now:
                cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), 6)
            if w > OUT_MAX_WIDTH:
                frame = cv2.resize(frame, (OUT_MAX_WIDTH, int(h * OUT_MAX_WIDTH / w)), interpolation=cv2.INTER_AREA)
            ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            if not ok:
                continue
            data = jpg.tobytes()
            for r in new:                               # snapshot + Telegram, at most once per 30 s per reason
                if now - last_rec.get(r, 0) > 30:
                    last_rec[r] = now
                    record(r, data)
            with frame_cond:
                out["jpeg"], out["time"] = data, time.time()
                out["id"] += 1
                frame_cond.notify_all()
        except Exception:
            log_err("video")
            time.sleep(0.05)
