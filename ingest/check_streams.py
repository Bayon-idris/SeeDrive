import os
import time

os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp"
)  # before importing cv2

import cv2

from configs.config import CONFIG_PATH
from ingest.rtsp_reader import load_cameras, start_cameras, stop_cameras

cameras = load_cameras(CONFIG_PATH)  # enabled cameras only
print(f"{len(cameras)} enabled camera(s): {[c['id'] for c in cameras]}")

processes = start_cameras(cameras)  # one FFmpeg per camera -> MediaMTX
try:
    time.sleep(3)  # let FFmpeg start publishing
    for cam in cameras:
        cap = cv2.VideoCapture(cam["rtsp_url"], cv2.CAP_FFMPEG)
        ok, frame = cap.read()
        cap.release()
        status = "OK  " if ok else "FAIL"
        size = frame.shape if ok else ""
        print(f"[{status}] {cam['id']:7s} {cam['rtsp_url']}  {size}")
finally:
    stop_cameras(processes)
