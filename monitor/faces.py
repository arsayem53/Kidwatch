"""Face detection, recognition and the gallery of known people."""
import json
import os
import time
import urllib.request

import cv2
import numpy as np

from .config import (
    FACE_FPS, FACE_DET_WIDTH, DET_SCORE, MATCH_THRESHOLD, CONFIRM_FRAMES, ABSENT_SECONDS, MAX_EMBS,
    RELIABLE_SCORE, RELIABLE_WIDTH, YAW_RANGE, FACES_FILE, MODEL_DIR, YUNET, SFACE)
from .state import cam, cam_lock, events, face_result, gallery, lock, log_err, pending, state

gallery_dirty = False
next_id = 1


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
