"""State shared between the threads, plus the settings / zone files."""
import json
import os
import threading
import time
import traceback

from .config import SETTINGS_FILE, ZONE_FILE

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
