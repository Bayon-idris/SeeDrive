import os

os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp"
)  # before importing cv2

import threading
import time
import cv2

from configs.config import CONFIG_PATH, FPS, OUTPUTS_DIR
from logic.engine import TrafficLogic
from logic.overlay import draw_tag

import numpy as np
from ultralytics import YOLO

from configs.config import CONFIG_PATH
import sort_tracker  # noqa: E402  (configs.config adds the C++ build folder to sys.path)
from ingest.rtsp_reader import load_cameras, start_cameras, stop_cameras
from perception.live import MODEL_PATH, Latest, add_classes, reader_loop


def start_readers(cameras, stop):
    """One reader thread + one 'latest frame' slot per camera. Returns {camera_id: Latest}."""
    frames = {}
    for cam in cameras:
        frames[cam["id"]] = Latest()
        threading.Thread(
            target=reader_loop,
            args=(cam["rtsp_url"], frames[cam["id"]], stop),
            daemon=True,
        ).start()
    return frames


def perception_loop(model, frames, results, stop, half=False):
    """Take the newest frame of every camera, run YOLO on all of them in ONE call,
    then give each camera's detections to that camera's own SORT tracker."""
    trackers = {
        cid: sort_tracker.Sort(
            max_age=30, min_hits=3, iou_threshold=0.3, det_threshold=0.5
        )
        for cid in frames
    }
    last_version = {cid: 0 for cid in frames}

    while not stop.is_set():
        batch = []  # [(camera_id, frame_no, image), ...]
        for cid, slot in frames.items():
            data, version = slot.get()
            if data is not None and version != last_version[cid]:
                last_version[cid] = version
                batch.append((cid, *data))
        if not batch:
            time.sleep(0.001)  # no new frame on any camera yet
            continue

        extra = {"quantize": 16} if half else {}              # FP16 inference ('half' is deprecated)
        predictions = model.predict(
            [image for _, _, image in batch],
            imgsz=960,
            conf=0.1,
            verbose=False,
            **extra,
        )

        for (cid, frame_no, image), result in zip(batch, predictions):
            dets = np.hstack(
                [
                    result.boxes.xyxy.cpu().numpy(),  # (N, 5): x1 y1 x2 y2 score
                    result.boxes.conf.cpu().numpy()[:, None],
                ]
            )
            classes = result.boxes.cls.cpu().numpy()
            tracks = add_classes(trackers[cid].update(dets), dets, classes, model.names)
            results[cid].put((frame_no, image, tracks))


TILE = (640, 360)  # size of one camera in the mosaic (width, height)


def make_mosaic(tiles, cols=2):
    """Put the camera images in a grid (2 x 2 for 4 cameras). Missing places stay black."""
    tiles = list(tiles)
    while len(tiles) % cols:
        tiles.append(np.zeros((TILE[1], TILE[0], 3), np.uint8))
    rows = [np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)]
    return np.vstack(rows)


def run_multi(save=False):
    """Live pipeline on every enabled camera, shown as a mosaic (until 'q' or Ctrl+C).
    save=True also records the mosaic in outputs/demo_multi.mp4"""
    cameras = load_cameras(CONFIG_PATH)
    model = YOLO(str(MODEL_PATH))
    names = [model.names[k] for k in sorted(model.names)]
    logics = {cam["id"]: TrafficLogic(cam["id"], class_names=names) for cam in cameras}

    processes = start_cameras(cameras)
    stop = threading.Event()
    frames = start_readers(cameras, stop)
    results = {cam["id"]: Latest() for cam in cameras}
    threading.Thread(
        target=perception_loop, args=(model, frames, results, stop), daemon=True
    ).start()

    tiles = {
        cid: np.zeros((TILE[1], TILE[0], 3), np.uint8) for cid in logics
    }  # black until 1st frame
    last_version = {cid: 0 for cid in logics}
    fps = {cid: 0.0 for cid in logics}
    counted = {cid: 0 for cid in logics}
    fps_t0 = next_show = time.perf_counter()
    writer = None

    try:
        while not stop.is_set():
            for cid, slot in results.items():  # 1) new results -> logic + drawing
                data, version = slot.get()
                if data is None or version == last_version[cid]:
                    continue
                last_version[cid] = version
                frame_no, image, tracks = data
                logics[cid].update(frame_no, tracks)
                logics[cid].draw(image, frame_no)
                draw_tag(
                    image,
                    f"{cid} | {fps[cid]:.1f} FPS",
                    image.shape[1] - 175,
                    28,
                    (40, 40, 40),
                    (255, 255, 255),
                    0.55,
                )
                tiles[cid] = cv2.resize(image, TILE)
                counted[cid] += 1

            now = time.perf_counter()
            if now - fps_t0 >= 1.0:  # 2) processed frames per second, per camera
                fps = {cid: counted[cid] / (now - fps_t0) for cid in logics}
                counted = {cid: 0 for cid in logics}
                fps_t0 = now

            if now < next_show:  # 3) show / record 25 times per second
                time.sleep(0.001)
                continue
            next_show += 1 / FPS
            mosaic = make_mosaic(tiles.values())

            if save:
                if writer is None:
                    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
                    out_path = OUTPUTS_DIR / "demo_multi.mp4"
                    h, w = mosaic.shape[:2]
                    writer = cv2.VideoWriter(
                        str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w, h)
                    )
                writer.write(mosaic)

            cv2.imshow("SeeDrive - multi-camera", mosaic)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        stop_cameras(processes)
        cv2.destroyAllWindows()
        if writer is not None:
            writer.release()
            print(f"[OK] Demo video saved -> {out_path}")
        for cid, logic in logics.items():
            if logic.routes:
                for (origin, dest), counts in logic.routes.counts.items():
                    print(f"{cid} {origin} -> {dest}: {dict(counts)}")


if __name__ == "__main__":
    run_multi()
