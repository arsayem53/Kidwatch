"""
KidWatch v2

 - Live video from the ESP32-S3 camera (or webcam / video file)
 - Restricted zone you draw yourself (nothing is pre-made)
 - Pose model: person in zone, fall, climbing
 - Face recognition: who is in the room, unknown person
 - Automatic day / night camera mode

Run:  python app.py                (finds the ESP32 by itself)
      python app.py --source 0     (webcam)
      python app.py --source http://192.168.0.50:81/stream
      python app.py --pose-model yolov8s-pose.pt --pose-imgsz 640   (more accurate, needs a stronger PC)

Threads (so nothing can freeze the video):
  camera   reads frames (own MJPEG reader, always keeps only the NEWEST frame)
  video    draws + encodes the picture for the browser, runs the alarm latch
  pose     person / skeleton model, ~6 per second when something happens, ~1.5 when the room is empty
  face     face recognition, ~5 per second
  exposure watches scene brightness, switches camera day / night
  alarm    tells the ESP32 to flash / buzz
"""
import argparse
import json
import math
import os
import socket
import threading
import time
import traceback
import urllib.request
from collections import deque

import cv2
import numpy as np
from flask import Flask, Response, jsonify, request, send_from_directory

HERE = os.path.dirname(os.path.abspath(__file__))
cv2.setNumThreads(2)

# ================================================================ settings you can tune
# --- output to the browser
OUT_FPS = 15                # the browser gets at most this many frames per second
OUT_MAX_WIDTH = 960         # picture sent to the browser is shrunk to this width (lighter)
JPEG_QUALITY = 80

# --- pose model (person / fall / zone)
POSE_MODEL = os.environ.get("KIDWATCH_POSE_MODEL", "yolov8n-pose.pt")
POSE_IMGSZ = int(os.environ.get("KIDWATCH_POSE_IMGSZ", "480"))   # model input size: bigger = sees small / far people better
POSE_FPS = 6                # checks per second while a person is around or something moves
POSE_IDLE_FPS = 1.5         # checks per second in an empty, still room (saves CPU)
POSE_ACTIVE_HOLD = 10.0     # stay in "active" mode this long after the last person was seen
MOTION_DIFF = 5.0           # picture change (0-255) that wakes the pose model up
POSE_CONF = 0.5
KP_CONF = 0.5               # a body point counts only if the model is this sure

# --- alert rules
ZONE_HOLD = 0.7             # seconds inside the zone before alerting
CLIMB_HOLD = 1.5
STRANGER_HOLD = 4.0
UPRIGHT_ANGLE = 35          # torso within 35 degrees of vertical = upright
LYING_ANGLE = 60            # torso more than 60 degrees from vertical = lying
CLEAR_SECONDS = 3.0         # alert stays on this long after the last problem

# --- faces
FACE_FPS = 5
FACE_DET_WIDTH = 640        # detection runs on a shrunk copy, recognition on the FULL picture
DET_SCORE = 0.80
MATCH_THRESHOLD = 0.363     # cosine similarity for "same person"
CONFIRM_FRAMES = 3
ABSENT_SECONDS = 8.0
MAX_EMBS = 10
RELIABLE_SCORE = 0.85       # a NEW person is only created from a clear, front-facing, big face
RELIABLE_WIDTH = 70
YAW_RANGE = (0.6, 1.7)

# --- automatic night mode
NIGHT_ON_LUMA = 35          # scene darker than this (0-255) for NIGHT_SUSTAIN s -> night mode
NIGHT_OFF_LUMA = 125        # brighter than this while in night mode -> day mode
NIGHT_SUSTAIN = 6
NIGHT_DWELL = 20            # never switch more often than this (seconds)

FACES_FILE = os.path.join(HERE, "faces.json")
ZONE_FILE = os.path.join(HERE, "zone.json")
SETTINGS_FILE = os.path.join(HERE, "settings.json")
MODEL_DIR = os.path.join(HERE, "models")
SNAP_DIR = os.path.join(HERE, "static", "snaps")
CLIP_DIR = os.path.join(HERE, "clips")
REC_FPS = 10                # recorded clips are saved at this speed
REC_MAX_SECONDS = 600       # a clip stops by itself after 10 minutes
YUNET = ("face_detection_yunet_2023mar.onnx",
         "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx")
SFACE = ("face_recognition_sface_2021dec.onnx",
         "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx")
BONES = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12),
         (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6)]

# ================================================================ shared state
lock = threading.Lock()                 # state, settings, gallery, events, analysis, night ...
cam_lock = threading.Lock()             # newest camera frame
frame_cond = threading.Condition()      # newest JPEG for the browser

state = {"zone": [], "zone_saved": False, "zone_restored": False,
         "alert": False, "acked": False, "alert_since": None,
         "fps": 0.0, "cam_fps": 0.0, "pose_fps": 0.0, "face_fps": 0.0,
         "face_error": None, "pose_error": None}
DEFAULT_SETTINGS = {"zone": True, "fall": True, "stranger": True, "climb": False,
                    "adult_ok": True, "fall_hold": 3.0}
settings = dict(DEFAULT_SETTINGS)
cam = {"frame": None, "id": 0, "time": 0.0}
camera_url = {"host": None}
out = {"jpeg": None, "id": 0, "time": 0.0}
face_result = {"items": [], "time": 0.0}
analysis = {"time": 0.0, "reasons": [], "tracks": []}
night = {"mode": "day", "auto": True, "luma": None, "changed": 0.0}
pose_state = {"idle": False}
rec = {"want": False, "writer": None, "path": None, "last": 0.0, "started": 0.0, "size": None}

gallery = {}        # id -> {name, role, embs, visits, present, last_seen, last_emb_time}
events = []
pending = []
incidents = []
reason = {"text": ""}
gallery_dirty = False
next_id = 1

app = Flask(__name__, static_folder="static")
_last_err = {}


def log_err(tag):
    now = time.time()
    if now - _last_err.get(tag, 0) > 5:
        _last_err[tag] = now
        print(f"\n[{tag}] ERROR (the app keeps running):")
        traceback.print_exc()


# ================================================================ settings / zone files
def load_settings():
    try:
        with open(SETTINGS_FILE) as fh:
            data = json.load(fh)
        for k, v in DEFAULT_SETTINGS.items():
            if k in data and isinstance(data[k], type(v)):
                settings[k] = data[k]
    except (OSError, ValueError):
        pass


def save_settings():
    with open(SETTINGS_FILE, "w") as fh:
        json.dump(settings, fh)


def load_zone():
    """A zone is restored ONLY if you ticked 'Remember after restart' when you set it."""
    try:
        with open(ZONE_FILE) as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return
    if isinstance(data, dict) and data.get("remember") and len(data.get("points", [])) >= 3:
        state["zone"] = data["points"]
        state["zone_saved"] = True
        state["zone_restored"] = True
        print("Restored the zone you saved last time (Clear zone removes it).")
    else:
        try:
            os.remove(ZONE_FILE)                # old format from earlier versions: ignore it
        except OSError:
            pass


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


# ================================================================ faces
def ensure_model(fname, url):
    os.makedirs(MODEL_DIR, exist_ok=True)
    path = os.path.join(MODEL_DIR, fname)
    if not os.path.exists(path) or os.path.getsize(path) < 100_000:
        print(f"Downloading {fname} (one time)...")
        urllib.request.urlretrieve(url, path)
        if os.path.getsize(path) < 100_000:
            os.remove(path)
            raise RuntimeError(f"Download of {fname} failed")
    return path


class FaceEngine:
    def __init__(self):
        self.det = cv2.FaceDetectorYN.create(ensure_model(*YUNET), "", (320, 320), DET_SCORE, 0.3, 5000)
        self.rec = cv2.FaceRecognizerSF.create(ensure_model(*SFACE), "")
        self.size = None

    def process(self, img):
        """Detect on a shrunk copy (fast), but recognise from the FULL-resolution picture
        (this is what makes a higher camera resolution actually help)."""
        h, w = img.shape[:2]
        fs = min(1.0, FACE_DET_WIDTH / w)
        small = cv2.resize(img, None, fx=fs, fy=fs) if fs < 1.0 else img
        sh, sw = small.shape[:2]
        if self.size != (sw, sh):
            self.det.setInputSize((sw, sh))
            self.size = (sw, sh)
        _, faces = self.det.detect(small)
        res = []
        if faces is None:
            return res
        for f in faces:
            full = f.copy()
            full[:14] /= fs                         # back to full-resolution coordinates
            aligned = self.rec.alignCrop(img, full)
            emb = self.rec.feature(aligned).flatten().astype(np.float32)
            emb /= (np.linalg.norm(emb) + 1e-9)
            res.append((full, emb))
        return res


def face_reliable(row):
    """clear + big + roughly front-facing"""
    dl, dr = float(row[8] - row[4]), float(row[6] - row[8])      # nose-to-eye distances
    ratio = dl / dr if abs(dr) > 1e-3 else 99.0
    return (float(row[14]) >= RELIABLE_SCORE and float(row[2]) >= RELIABLE_WIDTH
            and YAW_RANGE[0] <= ratio <= YAW_RANGE[1])


# ---- gallery helpers (call with `lock` held)
def add_event(text):
    events.append({"t": time.time(), "text": text})
    del events[:-40]


def load_gallery():
    global next_id
    if not os.path.exists(FACES_FILE):
        return
    try:
        with open(FACES_FILE) as fh:
            data = json.load(fh)
        for pid, p in data["people"].items():
            role = p.get("role")
            if role is None:                        # file from an older version
                nm = p["name"]
                role = "child" if "child" in nm.lower() else ("" if nm.startswith("Person ") else "adult")
            gallery[int(pid)] = {
                "name": p["name"], "role": role, "visits": p.get("visits", 0), "present": False,
                "last_seen": 0.0, "last_emb_time": 0.0,
                "embs": [np.array(e, np.float32) for e in p["embs"]]}
        next_id = data.get("next_id", max(gallery, default=0) + 1)
        print(f"Loaded {len(gallery)} known face(s)")
    except Exception as e:
        print("Could not read faces.json (starting empty):", e)


def save_gallery():
    data = {"next_id": next_id, "people": {
        str(pid): {"name": p["name"], "role": p["role"], "visits": p["visits"],
                   "embs": [e.tolist() for e in p["embs"]]} for pid, p in gallery.items()}}
    tmp = FACES_FILE + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(data, fh)
    os.replace(tmp, FACES_FILE)


def match_identity(emb):
    best_id, best = None, -1.0
    for pid, p in gallery.items():
        for e in p["embs"]:
            s = float(np.dot(emb, e))
            if s > best:
                best, best_id = s, pid
    return (best_id, best) if best >= MATCH_THRESHOLD else (None, best)


def mark_seen(pid, emb, sim, now):
    global gallery_dirty
    p = gallery[pid]
    if not p["present"]:
        p["present"] = True
        p["visits"] += 1
        add_event(f"{p['name']} arrived")
        gallery_dirty = True
    p["last_seen"] = now
    if sim >= 0.5 and len(p["embs"]) < MAX_EMBS and now - p["last_emb_time"] > 2.0:
        p["embs"].append(emb)
        p["last_emb_time"] = now
        gallery_dirty = True


def handle_face(emb, row, now):
    """returns (label, pid or None)"""
    global next_id, gallery_dirty
    pid, sim = match_identity(emb)
    if pid is not None:
        mark_seen(pid, emb, sim, now)
        return gallery[pid]["name"], pid
    if not face_reliable(row):
        return "?", None                            # blurry / sideways: never create a person from it
    pending[:] = [q for q in pending if now - q["t"] < 3.0]
    for q in pending:
        if float(np.dot(q["emb"], emb)) >= 0.5:
            q["count"] += 1
            q["t"] = now
            if q["count"] >= CONFIRM_FRAMES:
                pending.remove(q)
                pid = next_id
                next_id += 1
                gallery[pid] = {"name": f"Person {pid}", "role": "", "visits": 0, "present": False,
                                "last_seen": now, "last_emb_time": now, "embs": [emb]}
                add_event(f"New face learned: Person {pid}")
                mark_seen(pid, emb, 1.0, now)
                gallery_dirty = True
                return gallery[pid]["name"], pid
            return "new face...", None
    pending.append({"emb": emb, "count": 1, "t": now})
    return "new face...", None


def face_loop():
    global gallery_dirty
    try:
        engine = FaceEngine()
        print("Face recognition ready.")
    except Exception as e:
        with lock:
            state["face_error"] = f"Face recognition is off: {e}"
        print(state["face_error"])
        return
    last_id, last_save, last_run = -1, 0.0, time.time()
    while True:
        t0 = time.time()
        try:
            with cam_lock:
                frame, fid = cam["frame"], cam["id"]
            if frame is None or fid == last_id:
                time.sleep(0.02)
                continue
            last_id = fid
            results = engine.process(frame)         # slow part: outside the lock
            now = time.time()
            items = []
            with lock:
                for row, emb in results:
                    label, pid = handle_face(emb, row, now)
                    x, y, fw, fh = [float(v) for v in row[:4]]
                    items.append({"box": (int(x), int(y), int(x + fw), int(y + fh)), "label": label,
                                  "pid": pid, "reliable": face_reliable(row)})
                face_result["items"] = items
                face_result["time"] = now
                for p in gallery.values():
                    if p["present"] and now - p["last_seen"] > ABSENT_SECONDS:
                        p["present"] = False
                        add_event(f"{p['name']} left")
                if gallery_dirty and now - last_save > 5.0:
                    save_gallery()
                    gallery_dirty = False
                    last_save = now
                dt = now - last_run
                state["face_fps"] = round(0.8 * state["face_fps"] + 0.2 / dt, 1) if dt > 0 else 0.0
                last_run = now
        except Exception:
            log_err("face")
            time.sleep(0.1)
        rest = 1.0 / FACE_FPS - (time.time() - t0)
        if rest > 0:
            time.sleep(rest)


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


class PoseModel:
    def __init__(self):
        import torch
        torch.set_num_threads(2)                      # leave CPU for the rest of the app
        from ultralytics import YOLO
        self.model = YOLO(POSE_MODEL, task="pose")      # also accepts an exported OpenVINO / ONNX model
        self.model.predict(np.zeros((POSE_IMGSZ, POSE_IMGSZ, 3), np.uint8), imgsz=POSE_IMGSZ, verbose=False)

    def detect(self, frame):
        r = self.model.predict(frame, imgsz=POSE_IMGSZ, conf=POSE_CONF, verbose=False)[0]
        if r.boxes is None or r.keypoints is None or len(r.boxes) == 0:
            return []
        return list(zip(r.boxes.xyxy.tolist(), r.keypoints.data.tolist()))


def load_pose():
    return PoseModel()


def pose_loop():
    try:
        model = load_pose()
        print(f"Pose model ready ({POSE_MODEL}, input {POSE_IMGSZ}px).")
    except Exception as e:
        with lock:
            state["pose_error"] = f"Pose model is off ({type(e).__name__}: {e}). Run: pip install ultralytics"
        print(state["pose_error"])
        return
    last_id, last_run, last_person, last_ref = -1, 0.0, 0.0, 0.0
    ref, motion = None, False
    while True:
        try:
            with cam_lock:
                frame, fid = cam["frame"], cam["id"]
            if frame is None or fid == last_id:
                time.sleep(0.02)
                continue
            last_id = fid
            now = time.time()

            # cheap motion check on a tiny picture: an empty, still room costs almost nothing
            g = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(frame, (64, 48)), cv2.COLOR_BGR2GRAY), (5, 5), 0)
            if ref is None:
                ref = g
            if now - last_ref > 0.5:
                motion = float(cv2.absdiff(g, ref).mean()) > MOTION_DIFF
                ref, last_ref = g, now
            active = motion or now - last_person < POSE_ACTIVE_HOLD
            pose_state["idle"] = not active
            if now - last_run < 1.0 / (POSE_FPS if active else POSE_IDLE_FPS):
                time.sleep(0.03)
                continue

            h, w = frame.shape[:2]
            dets = model.detect(frame)
            now = time.time()
            if dets:
                last_person = now
            reasons, draw = analyse(dets, now, w, h)
            with lock:
                analysis.update(time=now, reasons=reasons, tracks=draw)
                dt = now - last_run
                state["pose_fps"] = round(0.8 * state["pose_fps"] + 0.2 / dt, 1) if 0 < dt < 5 else state["pose_fps"]
            last_run = now
        except Exception:
            log_err("pose")
            time.sleep(0.2)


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


# ================================================================ routes
@app.route("/")
def index():
    return send_from_directory("static", "index.html")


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
    global gallery_dirty
    d = request.get_json(force=True)
    with lock:
        pid, name = int(d.get("id", -1)), str(d.get("name", "")).strip()[:30]
        if pid in gallery and name:
            gallery[pid]["name"] = name
            gallery_dirty = True
    return jsonify(ok=True)


@app.route("/role", methods=["POST"])
def role():
    global gallery_dirty
    d = request.get_json(force=True)
    with lock:
        pid = int(d.get("id", -1))
        if pid in gallery and d.get("role") in ("", "adult", "child"):
            gallery[pid]["role"] = d["role"]
            gallery_dirty = True
    return jsonify(ok=True)


@app.route("/delete", methods=["POST"])
def delete_person():
    global gallery_dirty
    with lock:
        gallery.pop(int(request.get_json(force=True).get("id", -1)), None)
        gallery_dirty = True
    return jsonify(ok=True)


@app.route("/forget", methods=["POST"])
def forget():
    global gallery_dirty
    with lock:
        gallery.clear(), events.clear(), pending.clear()
        gallery_dirty = False
        if os.path.exists(FACES_FILE):
            os.remove(FACES_FILE)
    return jsonify(ok=True)


def start_threads(src):
    load_gallery()
    load_settings()
    load_zone()
    for fn, args in ((camera_loop, (src,)), (video_loop, ()), (face_loop, ()),
                     (pose_loop, ()), (alarm_loop, ()), (exposure_loop, ())):
        threading.Thread(target=fn, args=args, daemon=True).start()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="auto", help="auto (find the ESP32), 0 for webcam, a video file, or a stream URL")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--pose-model", help="pose model file, e.g. yolov8s-pose.pt or an exported *_openvino_model folder")
    ap.add_argument("--pose-imgsz", type=int, help="pose model input size (320 fast ... 640 accurate)")
    args = ap.parse_args()
    if args.pose_model:
        POSE_MODEL = args.pose_model
    if args.pose_imgsz:
        POSE_IMGSZ = args.pose_imgsz
    src = int(args.source) if args.source.isdigit() else args.source
    start_threads(src)
    app.run(host="0.0.0.0", port=args.port, threaded=True)
