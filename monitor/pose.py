"""Pose model and the thread that runs it."""
import time

import cv2
import numpy as np

from . import config
from .config import MOTION_DIFF, POSE_ACTIVE_HOLD, POSE_CONF, POSE_FPS, POSE_IDLE_FPS
from .rules import analyse
from .state import analysis, cam, cam_lock, lock, log_err, pose_state, state

class PoseModel:
    def __init__(self):
        import torch
        torch.set_num_threads(2)                      # leave CPU for the rest of the app
        from ultralytics import YOLO
        self.model = YOLO(config.POSE_MODEL, task="pose")      # also accepts an exported OpenVINO / ONNX model
        self.model.predict(np.zeros((config.POSE_IMGSZ, config.POSE_IMGSZ, 3), np.uint8), imgsz=config.POSE_IMGSZ, verbose=False)

    def detect(self, frame):
        r = self.model.predict(frame, imgsz=config.POSE_IMGSZ, conf=POSE_CONF, verbose=False)[0]
        if r.boxes is None or r.keypoints is None or len(r.boxes) == 0:
            return []
        return list(zip(r.boxes.xyxy.tolist(), r.keypoints.data.tolist()))


def load_pose():
    return PoseModel()


def pose_loop():
    try:
        model = load_pose()
        print(f"Pose model ready ({config.POSE_MODEL}, input {config.POSE_IMGSZ}px).")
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
