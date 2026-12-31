"""Tunable settings, file locations and model downloads."""
import os

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # project root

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
