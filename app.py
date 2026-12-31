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

The code lives in the monitor/ package.

Threads (so nothing can freeze the video):
  camera   reads frames (own MJPEG reader, always keeps only the NEWEST frame)
  video    draws + encodes the picture for the browser, runs the alarm latch
  pose     person / skeleton model, ~6 per second when something happens, ~1.5 when the room is empty
  face     face recognition, ~5 per second
  exposure watches scene brightness, switches camera day / night
  alarm    tells the ESP32 to flash / buzz
"""
import argparse
import threading

import cv2

from monitor import config
from monitor.camera import camera_loop, exposure_loop
from monitor.faces import face_loop, load_gallery
from monitor.pose import pose_loop
from monitor.state import load_settings, load_zone
from monitor.video import alarm_loop, video_loop
from monitor.web import app

cv2.setNumThreads(2)


def start_threads(src):
    load_gallery()
    load_settings()
    load_zone()
    for fn, args in ((camera_loop, (src,)), (video_loop, ()), (face_loop, ()),
                     (pose_loop, ()), (alarm_loop, ()), (exposure_loop, ())):
        threading.Thread(target=fn, args=args, daemon=True).start()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="auto", help="auto (find the ESP32), 0 for webcam, a video file, or a stream URL")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--pose-model", help="pose model file, e.g. yolov8s-pose.pt or an exported *_openvino_model folder")
    ap.add_argument("--pose-imgsz", type=int, help="pose model input size (320 fast ... 640 accurate)")
    args = ap.parse_args()
    if args.pose_model:
        config.POSE_MODEL = args.pose_model
    if args.pose_imgsz:
        config.POSE_IMGSZ = args.pose_imgsz
    src = int(args.source) if args.source.isdigit() else args.source
    start_threads(src)
    app.run(host="0.0.0.0", port=args.port, threaded=True)


if __name__ == "__main__":
    main()
