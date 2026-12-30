"""
OPTIONAL speed-up: export the pose model to OpenVINO (fast on Intel CPUs) and use it.

  venv/bin/pip install openvino
  venv/bin/python tools/export_model.py yolov8s-pose.pt 480
  venv/bin/python app.py --pose-model yolov8s-pose_openvino_model --pose-imgsz 480

Not tested on every machine. If it fails, just keep using the normal .pt model.
"""
import sys

from ultralytics import YOLO

name = sys.argv[1] if len(sys.argv) > 1 else "yolov8n-pose.pt"
size = int(sys.argv[2]) if len(sys.argv) > 2 else 480
print("Exported to:", YOLO(name).export(format="openvino", imgsz=size))
