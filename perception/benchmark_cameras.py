import os

os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")   # before importing cv2

import argparse
import threading
import time

from ultralytics import YOLO

from configs.config import CONFIG_PATH
from ingest.rtsp_reader import load_cameras, start_cameras, stop_cameras
from perception.live import MODEL_PATH, Latest
from perception.multi_live import perception_loop, start_readers

WARMUP = 8         # seconds: streams start + model warm-up (not measured)
MEASURE = 10       # seconds measured for each number of cameras


def measure(model, cameras, half):
    """Run the pipeline on these cameras, return {camera_id: frames processed per second}."""
    processes = start_cameras(cameras)
    stop = threading.Event()
    frames = start_readers(cameras, stop)
    results = {cam["id"]: Latest() for cam in cameras}
    threading.Thread(target=perception_loop, args=(model, frames, results, stop, half),
                     daemon=True).start()
    try:
        time.sleep(WARMUP)
        start = {cid: slot.get()[1] for cid, slot in results.items()}
        time.sleep(MEASURE)
        return {cid: (slot.get()[1] - start[cid]) / MEASURE for cid, slot in results.items()}
    finally:
        stop.set()
        time.sleep(1)                       # let the threads finish their current frame
        stop_cameras(processes)
        time.sleep(2)                       # let MediaMTX free the streams before the next run


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SeeDrive - multi-camera benchmark")
    parser.add_argument("--model", default=str(MODEL_PATH), help="model file (.pt, .engine, ...)")
    parser.add_argument("--half", action="store_true", help="FP16 inference (PyTorch models)")
    parser.add_argument("--max-cameras", type=int, default=None, help="test 1..N cameras (default: all enabled)")
    args = parser.parse_args()

    cameras = load_cameras(CONFIG_PATH)[:args.max_cameras]
    model = YOLO(args.model)
    precision = "FP16" if args.half else "default"
    print(f"Model: {args.model} | precision: {precision} | cameras: {len(cameras)}")

    rows = []
    for n in range(1, len(cameras) + 1):
        fps = measure(model, cameras[:n], args.half)
        mean, slowest = sum(fps.values()) / n, min(fps.values())
        rows.append((n, mean, slowest, mean * n))
        print(f"[{n} camera(s)] " + ", ".join(f"{cid}: {f:.1f}" for cid, f in fps.items()))

    print("\n| Cameras | FPS per camera (mean) | Slowest camera | Total frames/s |")
    print("|---|---|---|---|")
    for n, mean, slowest, total in rows:
        print(f"| {n} | {mean:.1f} | {slowest:.1f} | {total:.0f} |")