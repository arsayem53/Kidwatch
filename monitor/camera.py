"""Camera input and automatic day / night mode."""
import json
import socket
import time
import urllib.request

import cv2
import numpy as np

from .config import NIGHT_DWELL, NIGHT_OFF_LUMA, NIGHT_ON_LUMA, NIGHT_SUSTAIN
from .state import cam, cam_lock, camera_url, lock, night, state

# ================================================================ camera input
def host_of(url):
    return url.split("//")[1].split("/")[0].split(":")[0]


def find_camera():
    """waits for the ESP32 to announce itself on the Wi-Fi (UDP port 4210)"""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("", 4210))
        s.settimeout(5)
        print("Looking for the KidWatch camera...")
        while True:
            try:
                data, addr = s.recvfrom(64)
            except socket.timeout:
                print("Not found yet. Is the camera powered and on the same Wi-Fi?")
                continue
            if data == b"KIDWATCH":
                print(f"Camera found at {addr[0]}")
                return f"http://{addr[0]}:81/stream"


def mjpeg_frames(url):
    """Own MJPEG reader. Yields the NEWEST decoded frame; older ones are dropped.
    (OpenCV's built-in reader queues frames when the PC is busy, which looks like a
    freeze followed by a fast-forward.)"""
    resp = urllib.request.urlopen(url, timeout=5)
    buf = bytearray()
    try:
        while True:
            chunk = resp.read1(65536)
            if not chunk:
                raise ConnectionError("stream closed by the camera")
            buf += chunk
            last = None
            while True:
                i = buf.find(b"\xff\xd8")
                if i < 0:
                    del buf[:-1]
                    break
                j = buf.find(b"\xff\xd9", i + 2)
                if j < 0:
                    if i:
                        del buf[:i]
                    break
                last = bytes(buf[i:j + 2])
                del buf[:j + 2]
            if len(buf) > 3_000_000:
                buf.clear()
            if last is not None:
                img = cv2.imdecode(np.frombuffer(last, np.uint8), cv2.IMREAD_COLOR)
                if img is not None:
                    yield img
    finally:
        resp.close()


def push(frame):
    now = time.time()
    with cam_lock:
        dt = now - cam["time"] if cam["time"] else 0.0
        cam["frame"] = frame
        cam["id"] += 1
        cam["time"] = now
    if 0 < dt < 2:
        state["cam_fps"] = round(0.9 * state["cam_fps"] + 0.1 / dt, 1)


def camera_loop(source):
    auto = source == "auto"
    url = None if auto else source
    fails = 0
    while True:
        try:
            if auto and (url is None or fails >= 6):
                url = find_camera()
                fails = 0
            if isinstance(url, str) and url.lower().startswith("http"):
                camera_url["host"] = host_of(url)
                n = 0
                for img in mjpeg_frames(url):
                    push(img)
                    n += 1
                    fails = 0
                if n == 0:
                    fails += 1
            else:                                   # webcam number or video file
                cap = cv2.VideoCapture(url)
                if isinstance(url, int):
                    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                bad = 0
                while bad < 30:
                    ok, frame = cap.read()
                    if ok and frame is not None:
                        bad = 0
                        push(frame)
                        if isinstance(url, str):
                            time.sleep(1 / 30)
                    else:
                        bad += 1
                        time.sleep(0.05)
                cap.release()
                fails += 1
        except Exception as e:
            fails += 1
            print(f"Camera stream lost ({type(e).__name__}: {e}). Reconnecting...")
        time.sleep(0.5)


# ================================================================ day / night camera mode
def esp_get(path, timeout=3):
    host = camera_url["host"]
    if not host:
        return None
    try:
        with urllib.request.urlopen(f"http://{host}{path}", timeout=timeout) as r:
            return json.load(r)
    except (OSError, ValueError):
        return None


def set_night_mode(mode):
    d = esp_get(f"/control?var=night&val={1 if mode == 'night' else 0}")
    if d is not None:
        with lock:
            night["mode"] = "night" if d.get("night", mode == "night") else "day"
            night["changed"] = time.time()
        return d
    return None


def exposure_loop():
    synced, dark_since, bright_since = False, None, None
    while True:
        time.sleep(1)
        with cam_lock:
            frame = cam["frame"]
        if frame is None:
            continue
        luma = float(cv2.cvtColor(cv2.resize(frame, (64, 48)), cv2.COLOR_BGR2GRAY).mean())
        now = time.time()
        with lock:
            night["luma"] = round(luma if night["luma"] is None else 0.7 * night["luma"] + 0.3 * luma, 1)
            auto, mode, L, changed = night["auto"], night["mode"], night["luma"], night["changed"]
        if not camera_url["host"]:
            continue
        if not synced:                                  # learn what the camera is currently set to
            d = esp_get("/control")
            if d is not None:
                if "night" in d:
                    with lock:
                        night["mode"] = "night" if d["night"] else "day"
                synced = True
            continue
        if not auto:
            dark_since = bright_since = None
            continue
        if mode == "day":
            dark_since = (dark_since or now) if L < NIGHT_ON_LUMA else None
            if dark_since and now - dark_since >= NIGHT_SUSTAIN and now - changed >= NIGHT_DWELL:
                set_night_mode("night")
                dark_since = None
        else:
            bright_since = (bright_since or now) if L > NIGHT_OFF_LUMA else None
            if bright_since and now - bright_since >= NIGHT_SUSTAIN and now - changed >= NIGHT_DWELL:
                set_night_mode("day")
                bright_since = None
