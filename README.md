# SeeDrive

**Real-time multi-camera traffic analysis: detection, tracking, origin → destination counting, speed and alerts, running live on a laptop GPU.**

First step of a perception project that goes from roadside camera analytics toward autonomous-driving perception.

<p align="center">
  <img src="assets/demo_multi.gif" width="900" alt="SeeDrive: 4 live cameras with vehicle IDs and per-class route counts">
</p>
<p align="center"><em>4 simulated IP cameras (UA-DETRAC test sequences, never seen in training) processed live: every vehicle gets an ID, and each camera counts its own routes (L1 → L2, …) per vehicle class.</em></p>

---

## Highlights

- **4 cameras in real time** (~25 FPS each) on a laptop RTX 3060: one batched detector for all cameras, one tracker per camera.
- **Own C++ tracker**: SORT (Kalman filter + IoU matching) written in C++ with Eigen, called from Python through pybind11, compared with ByteTrack using TrackEval.
- **Fine-tuned detector**: YOLO11n trained on UA-DETRAC with 4 classes (car, bus, van, others).
- **Traffic understanding**: origin → destination counts per class, speed in km/h through an image → ground homography, alerts for stopped vehicles, wrong-way driving and forbidden zones.
- **Measured, not assumed**: PyTorch FP32 / FP16 / TensorRT benchmarked both alone and inside the full pipeline (see [Optimization](#optimization)).

## Demo

<p align="center">
  <img src="assets/demo.gif" width="800" alt="SeeDrive demo: route counting at a rainy intersection">
</p>
<p align="center"><em>Rainy intersection (MVI_40892): green boxes with "ID class confidence", red dot = point that crosses the lines, counts panel per route and per class.</em></p>

## What it does

- **Simulated live cameras**: UA-DETRAC videos are published as RTSP streams (FFmpeg → MediaMTX) and read like real IP cameras.
- **Detection**: YOLO11n fine-tuned on UA-DETRAC (official train / test split), 4 classes.
- **Tracking**: C++ SORT, one tracker per camera, so each camera has its own vehicle IDs.
- **Traffic logic**, configured by one YAML file per camera:
  - origin → destination route counting between named lines (L1 → L2, …), per class
  - speed in km/h (cameras with a homography)
  - stopped vehicle, wrong-way driving, vehicle in a forbidden zone → live alerts + JSONL log
- **Real time**: every camera has its own reader thread that keeps only the newest frame. If the system is slower than the cameras, it skips frames instead of falling behind.

## Architecture

<p align="center">
  <img src="assets/architecture.png" width="900" alt="SeeDrive architecture: each step with its folder and files">
</p>

### Multi-camera pipeline

`python main.py --multi` starts every enabled camera:

```
cam_21 ─► reader thread ─► [latest frame] ─┐
cam_63 ─► reader thread ─► [latest frame] ─┼─► ONE batched YOLO ─► SORT per camera ─► TrafficLogic per camera ─┐
cam_73 ─► reader thread ─► [latest frame] ─┤   (all newest frames                                              ├─► 2 x 2 mosaic
cam_79 ─► reader thread ─► [latest frame] ─┘    in one GPU call)                                                ┘   (+ .mp4 with --save)
```

1. **Simulated cameras** (`ingest/rtsp_reader.py`): one FFmpeg process per camera publishes its video at real speed (25 FPS) to the MediaMTX RTSP server.
2. **Read frames** (`perception/multi_live.py`): one reader thread per camera puts each frame in that camera's *latest frame* slot.
3. **Detect + track**: one perception thread takes the newest frame of every camera, runs YOLO on all of them in a single call, then gives each camera's detections to that camera's own C++ SORT tracker.
4. **Traffic logic** (`logic/engine.py`): each camera has its own `TrafficLogic`, which loads that camera's scene (`configs/cameras/<id>.yaml`) and runs only what the scene defines: routes, speed, alerts.
5. **Outputs**: boxes, lines and counts panel (`logic/overlay.py`), alert banners and JSONL log (`logic/alerts.py`), mosaic display and `--save` recording.

### Two files per camera

- `configs/cameras.yaml`: **how to reach the camera** (id, RTSP URL, source video, `enabled`).
- `configs/cameras/<id>.yaml`: **what to analyse in its image** (lines, routes, zones, homography). Every section is optional: a camera without homography simply has no speed.

## Results

### Detection (UA-DETRAC, validation split)

| Detector | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| YOLO11n fine-tuned, 1 class (vehicle) | 97.3 | 94.2 | 97.8 | 75.9 |
| YOLO11n fine-tuned, 4 classes | 83.4 | 77.6 | 82.2 | 65.9 |

Per class (4-class model): car 95.7, bus 97.2, van 77.3, others 58.6 mAP50. Vans are often confused with cars, and "others" has very few examples. The 4-class mAP is an average over classes, so it is not directly comparable with the 1-class model.

Fine-tuning: 960 px input, early stopping, about 2 h on an RTX 3060 Laptop (6 GB). Unlabeled areas of UA-DETRAC ("ignored regions") are masked in the training images.

### How many cameras in real time?

Full pipeline (RTSP decoding, batched YOLO11n at 960 px, C++ SORT, traffic logic), no display, RTX 3060 Laptop, PyTorch FP32. A camera sends 25 frames per second, so 25 is the maximum per camera.

| Cameras | FPS per camera | Total frames/s |
|---|---|---|
| 1 | 25.0 | 25 |
| 2 | 24.9 | 50 |
| 3 | 24.8 | 74 |
| 4 | 22.9 | 92 |
| 5 | 20.6 | 103 |
| 6 | 16.8 | 101 |
| 7 | 13.7 | 96 |
| 8 | 11.4 | 91 |

The pipeline peaks at about 100 frames per second. Beyond that, the same capacity is shared between more cameras, and all cameras slow down together. With FP16 inference, 4 cameras run at 24.7 FPS each (99 frames/s).

Reproduce: `python -m perception.benchmark_cameras` (add `--half` for FP16).

### Optimization

The same detector in three versions, measured twice: the detector alone (same batch of 4 images), then inside the full 4-camera pipeline.

| Model | Detector alone (batch of 4) | Inference per image | Full pipeline, 4 cameras |
|---|---|---|---|
| PyTorch FP32 | 47.6 ms | 4.4 ms | 94 frames/s |
| PyTorch FP16 | 37.0 ms | 3.5 ms | **99 frames/s** |
| TensorRT FP16 | **29.9 ms** | **1.4 ms** | 83 frames/s |

- **TensorRT makes the network 3× faster** (4.4 → 1.4 ms per image) and the whole detector call takes 37 % less time (47.6 → 29.9 ms).
- **Inside the multi-camera pipeline it is slower**: the number of new frames changes at every step (1 to 4 images), and the dynamic TensorRT engine has to adapt to each new batch size. PyTorch FP16 is therefore the configuration used by SeeDrive.
- **With TensorRT, the network is no longer the bottleneck**: image preprocessing (3.0 ms) and postprocessing (2.7 ms) now cost more than the inference itself.

Reproduce: `python -m perception.export_model --format engine --quantize 16`, then `python -m perception.benchmark_model`.

## Quick start

Tested on Windows with Python 3.12 and an NVIDIA GPU. FFmpeg must be in the PATH.

```bash
# 1. Python environment
python -m venv seedrive
seedrive\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/<your CUDA version>   # see pytorch.org
pip install -r requirements.txt

# 2. Build the C++ tracker (CMake + a C++17 compiler; Eigen is downloaded if missing)
cmake -S tracking/sort_cpp -B tracking/sort_cpp/build
cmake --build tracking/sort_cpp/build --config Release

# 3. Data: download UA-DETRAC into datasets/, then make the camera videos
python -m ingest.create_detrac_videos

# 4. Start the RTSP server (MediaMTX binary in the project root), then run
mediamtx
python main.py --multi                    # every enabled camera, as a mosaic
python main.py --multi --save             # also records outputs/demo_multi.mp4
python main.py --camera cam_79            # one camera: intersection + route counting
python main.py --camera cam_01 --simulate # one camera: highway + speed + alerts (demo: directions swapped)
```

Cameras are switched on with `enabled: true` in `configs/cameras.yaml`. Press `q` to stop.
Check that every enabled camera streams: `python -m ingest.check_streams`.

Model weights are not stored in the repository: train them with `python -m perception.build_yolo_dataset` then `python -m perception.train_detector`, or download `best.pt` from the Releases page into `runs/yolo11n_detrac_4cls/weights/`.

## Add a camera

1. Add it to `configs/cameras.yaml` (id, RTSP URL, source video).
2. Create `configs/cameras/<id>.yaml`. Example (`cam_79`):

```yaml
camera: cam_79
sequence: MVI_40892
lines:                         # route counting: 1st line crossed = origin, next one = destination
  - name: L1
    points: [[70, 345], [70, 110]]
  - name: L2
    points: [[110, 120], [620, 175]]
routes:                        # rows of the counts panel
  - [L1, L2]
  - [L2, L1]
```

3. Optional: `homography` (speed, made with `python -m logic.calibrate`), `zones` (forbidden / expected direction) and `thresholds` (alerts). See `configs/cameras/cam_01.yaml`.
4. Check the scene before running it: `python -m logic.scene --camera <id>`.

## Project structure

```
SeeDrive/
├── main.py                      entry point: one camera (--camera) or all enabled cameras (--multi), --save
├── requirements.txt
│
├── configs/                     every setting in one place
│   ├── config.py                paths and constants (dataset, outputs, FPS, C++ build folder)
│   ├── helpers.py               small shared helpers (model loading)
│   ├── cameras.yaml             how to reach each camera: RTSP URL, source video, enabled
│   ├── cameras/cam_XX.yaml      what to analyse in each camera: lines, routes, zones, thresholds
│   └── homography/<seq>.json    image -> ground calibration, used for speed
│
├── ingest/                      simulated cameras
│   ├── create_detrac_videos.py  UA-DETRAC image folders -> .mp4 videos
│   ├── rtsp_reader.py           loads cameras.yaml, starts FFmpeg -> MediaMTX (RTSP), stops it
│   └── check_streams.py         checks that every enabled camera can be read
│
├── perception/                  detection and the live pipelines
│   ├── live.py                  one camera: reader thread, perception thread (YOLO + SORT), display
│   ├── multi_live.py            several cameras: one reader per camera, batched YOLO, mosaic
│   ├── benchmark_cameras.py     FPS of the full pipeline with 1, 2, ... N cameras
│   ├── benchmark_model.py       timing of the detector alone: PyTorch FP32 / FP16 / TensorRT
│   ├── export_model.py          exports the detector to ONNX or TensorRT
│   ├── build_yolo_dataset.py    UA-DETRAC XML -> YOLO dataset (4 classes, ignored regions masked)
│   ├── check_yolo_labels.py     draws YOLO labels on images to check the conversion
│   ├── train_detector.py        fine-tunes YOLO11n -> runs/
│   ├── compare_detectors.py     COCO model vs fine-tuned model on the test split (mAP)
│   ├── inference.py             first threaded RTSP + YOLO pipeline, with per-stage timings
│   ├── latency.py               latency statistics for each stage of the pipeline
│   └── shared_slot.py           "latest value" slot shared between threads
│
├── tracking/                    multi-object tracking
│   ├── sort_cpp/                SORT in C++ (Eigen) + pybind11 module "sort_tracker"
│   │   ├── include/, src/       iou, kalman_box_tracker, matching, sort, bindings
│   │   └── CMakeLists.txt       builds the library, C++ tests and the Python module
│   ├── save_detections.py       runs YOLO on a sequence, saves boxes (MOT format)
│   ├── check_detections.py      draws saved detections to check them
│   ├── convert_gt.py            UA-DETRAC XML -> MOT ground truth + ignored regions
│   ├── check_gt.py              draws the ground truth to check it
│   ├── run_sort.py              SORT (C++) and ByteTrack on the same detections
│   └── evaluate.py              TrackEval scores: HOTA, MOTA, IDF1
│
├── logic/                       understanding the traffic
│   ├── engine.py                TrafficLogic: runs speed, counts and rules for one camera
│   ├── vehicles.py              one object per tracked vehicle: history, speed, direction, class vote
│   ├── speed.py                 ground point of a box, speed over 1 s, smoothing
│   ├── rules.py                 geometry + RouteCounter, LineCounter, stopped, wrong way, forbidden zone
│   ├── scene.py                 loads and draws a camera's scene YAML
│   ├── overlay.py               drawing: boxes, "ID class conf" tags, lines, counts panel
│   ├── alerts.py                alert banners on screen + JSONL log
│   ├── calibrate.py             click 4 ground points -> homography JSON
│   ├── check_homography.py      loads a homography, bird's-eye view to check it
│   ├── pick_points.py           click on an image to get pixel coordinates (for the YAML)
│   ├── show_speeds.py           replays a sequence with speeds (offline check)
│   └── replay.py                replays a sequence with all the logic, from saved tracks
│
├── assets/                      images and GIFs of this README
├── datasets/                    UA-DETRAC (not in the repository)
├── runs/                        training results and weights (not in the repository)
└── outputs/                     detections, TrackEval files, alerts, demo videos (not in the repository)
```

## Limitations

- **Simulated cameras**: real videos, but replayed from files; no network losses or camera failures.
- **Parked vehicles** next to the road are detected and tracked too; a region of interest per camera would ignore them.
- **Speed** depends on a manual 4-point calibration and on a flat road; the bottom-center of the box only approximates where the vehicle touches the ground.
- **SORT** has no appearance model: when vehicles overlap, IDs can switch, and a vehicle that changes ID between two lines is not counted.
- **Night scenes**: headlight glare lowers detection of distant vehicles.
- **Classes**: vans are often confused with cars, and "others" (rare in UA-DETRAC) is detected poorly.
- **Lines and zones** are drawn for each camera, from the vehicle trajectories of the sequence.
- UA-DETRAC was filmed in Beijing and Tianjin (day, night, rain); the system was not tested on other countries' roads.


## Credits

- [UA-DETRAC](https://detrac-db.rit.albany.edu/) benchmark (research use)
- [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) and its ByteTrack implementation
- SORT: Bewley et al., *Simple Online and Realtime Tracking*, 2016
- [TrackEval](https://github.com/JonathonLuiten/TrackEval), [MediaMTX](https://github.com/bluenviron/mediamtx), [TensorRT](https://developer.nvidia.com/tensorrt), [Eigen](https://eigen.tuxfamily.org/), [pybind11](https://github.com/pybind/pybind11)