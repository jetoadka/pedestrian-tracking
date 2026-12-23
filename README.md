# Multi-camera pedestrian tracking on WILDTRACK

https://github.com/jetoadka/pedestrian-tracking

This project tracks pedestrians across seven synchronized cameras. The main pipeline
uses YOLO for detection, ByteTrack for tracking within each camera, and camera
calibration to filter observations and link people across views. TrackEval scores
the resulting identities against WILDTRACK annotations.

**Detection → Tracking → Ground-plane filtering → Global association → Evaluation**

## Setup

Run commands from the project root using Python 3.10 or later. The reference
run used Python 3.12. Install the tracking, filtering and evaluation dependencies
from [requirements.txt](requirements.txt).

```shell
python -m pip install -r requirements.txt
```

For detection from images, also install Ultralytics. The detector accepts a
model name or a local path to YOLO weights.

```shell
python -m pip install ultralytics
```

Keep the original WILDTRACK directory names and frame filenames. Each camera
folder contains the undistorted images in capture order.

```text
Wildtrack_dataset/
├── Image_subsets/
│   ├── C1/
│   ├── ...
│   └── C7/
├── calibrations/
│   ├── intrinsic_zero/
│   └── extrinsic/
└── annotations_positions/
```

The commands below write to `outputs/wildtrack/`. Each stage reads the previous
stage's output explicitly because the scripts have different default paths.
Use a fresh output directory to keep multiple runs.

- **Starting from images** — run all five steps in order.
- **Using the saved detections** — skip step 1 and use `--input outputs/detections`
  in step 2. This reproduces the reference run.
- **Using existing global tracks** — go to step 5 and point `--tracks` at the
  directory containing the seven global CSVs.

## 1. Detection

[run_detection.py](src/detection/run_detection.py) enumerates the camera
directories and sorts the images by filename. [detector.py](src/detection/detector.py)
runs YOLO on batches of images and keeps only the person class (class 0).

```shell
python src/detection/run_detection.py --input Wildtrack_dataset/Image_subsets --output outputs/wildtrack/detections --model yolov10m.pt --conf 0.1 --imgsz 1280 --batch 4
```

The command uses the detector's default model, confidence cutoff, image size and
batch size. For an offline run, supply an available weights file with `--model`.

**Output** — `outputs/wildtrack/detections/C1.csv` through `C7.csv`, with one
row per detection and pixel coordinates for the top-left and bottom-right corners.

```csv
frame_id,x1,y1,x2,y2,confidence
```

`frame_id` is the zero-based index in the sorted image list. For example, frame
index 1 corresponds to `00000005.png` in the supplied sequence. Keep this indexing
consistent across cameras.

## 2. Tracking within each camera

[run_tracking.py](src/tracking/run_tracking.py) reads the detection CSVs and
starts a separate [ByteTrack tracker](src/tracking/tracker.py) for each camera.
It assigns a `local_track_id` and converts the box coordinates to width and height.
The same local ID in two cameras can refer to different people.

```shell
python src/tracking/run_tracking.py --input outputs/wildtrack/detections --config configs/bytetrack.yaml --output outputs/wildtrack/tracks
```

The reference [ByteTrack configuration](configs/bytetrack.yaml) uses the following
settings at WILDTRACK's 2 fps sampling rate.

| Setting | Value |
| --- | ---: |
| `track_activation_threshold` | 0.30 |
| `minimum_matching_threshold` | 0.72 |
| `lost_track_buffer` | 4 |
| `frame_rate` | 30 |
| `minimum_consecutive_frames` | 1 |

**Output** — `outputs/wildtrack/tracks/C1.csv` through `C7.csv`.

```csv
frame_id,local_track_id,x1,y1,w,h,conf
```

## 3. Ground-plane filtering

[run_spatial_filter.py](src/tracking/run_spatial_filter.py) restricts observations
to the monitored area. A camera may see pedestrians beyond WILDTRACK's
annotation grid, where a correct detection can still count as a false positive.

```shell
python -m src.tracking.run_spatial_filter --dataset Wildtrack_dataset --tracks outputs/wildtrack/tracks --output outputs/wildtrack/filtered_local --margin 0
```

For each box, the filter estimates the pedestrian's feet at `(x1 + w/2, y1 + h)`.
It uses that camera's undistorted intrinsics and extrinsics to project this point
onto the ground plane at `Z = 0`. It keeps points in front of the camera within
the 12 × 36 m area spanning X from −3 to 9 m and Y from −9 to 27 m.

Filtering operates on individual rows and preserves the local IDs. A track can
have gaps when a pedestrian crosses the boundary. Occlusion or a cropped box can
shift the estimated foot position. Use `--margin 0.5` to expand each boundary
by half a metre. This stage uses no ground-truth labels.

**Output** — `outputs/wildtrack/filtered_local/` contains the retained camera
CSVs and `filter_summary.json` with the input, retained and removed row counts.

## 4. Appearance-based association with OSNet

[extractor.py](src/reid/extractor.py) extracts normalized OSNet
features from pedestrian crops. [run_reid.py](src/reid/run_reid.py) averages
them per local track and writes one pickle per camera. Supply the actual
images and `weights/osnet_x1_0_msmt17.pth`. Regenerate the pickles whenever
the input tracks change, since local IDs can be reassigned.

Run the following after step 3.

```shell
python -m pip install torch torchvision torchreid==0.2.5 gdown tensorboard

foreach ($camera in 1..7) {
    python src/reid/run_reid.py --tracks "outputs/wildtrack/filtered_local/C$camera.csv" --images "Wildtrack_dataset/Image_subsets/C$camera" --model-path weights/osnet_x1_0_msmt17.pth --sample-step 1 --output "outputs/wildtrack/embeddings/C$camera.pkl"
}

python -m src.reid.run_association --tracks outputs/wildtrack/filtered_local --embeddings outputs/wildtrack/embeddings --output outputs/wildtrack/appearance_tracks --threshold 0.655 --min-overlap 13 --max-tracks-per-camera 0
python -m src.evaluation.run_evaluation --dataset Wildtrack_dataset --tracks outputs/wildtrack/appearance_tracks --global-id-column global_track_id --output outputs/wildtrack/metrics_appearance.json
```

[run_association.py](src/reid/run_association.py) compares tracks by cosine
similarity. The example requires a similarity of at least 0.655 and 13 common
frames. Set `--min-overlap 0` to allow links without temporal overlap. With
a cap of 1, the script uses Hungarian assignment for each camera pair. With
a higher or unlimited cap, it considers eligible links in descending similarity
order. Tracks without usable embeddings keep separate IDs.

### Optional global ID timeout

Both `run_association` and `run_ground_association` accept `--max-gap-frames N`.
After forming the groups, the script collects the actual frames of each ID
across **all cameras**. A sighting in any view keeps the ID active. If more
than N consecutive frames are missing, the ID is permanently retired and
the next observation receives a fresh ID. The local ID stays unchanged.

At 2 fps, `--max-gap-frames 2` allows two missing frames (one second of
missed observations). After a sighting at frame 10, a return at frame 13
keeps the ID. A return at frame 14 gets a new ID if no view saw it in between.
Set the limit to 0 for uninterrupted observations or omit it to disable
expiry. The minimum pairwise overlap remains a separate condition.

```shell
python -m src.reid.run_association --tracks outputs/wildtrack/filtered_local --embeddings outputs/wildtrack/embeddings --output outputs/wildtrack/appearance_gap2 --threshold 0.655 --min-overlap 13 --max-tracks-per-camera 0 --max-gap-frames 2
python -m src.evaluation.run_evaluation --tracks outputs/wildtrack/appearance_gap2 --global-id-column global_track_id --output outputs/wildtrack/metrics_gap2.json
```

In `associations.json`, `links` describes the original groups and `id_splits`
records each retired ID, replacement and gap. Read the CSVs for the final
frame-specific assignments, since even one local track can span an expiry.
Apply spatial filtering first if only sightings inside the monitored area
should count.


## 5. Evaluation

[wildtrack.py](src/evaluation/wildtrack.py) aligns the camera CSVs with the
annotation filenames and clips boxes to 1920 × 1080 pixels.
[run_evaluation.py](src/evaluation/run_evaluation.py) uses
[TrackEval](https://github.com/JonathonLuiten/TrackEval) to score 2D boxes
in each camera view. Use the global ID column to measure cross-camera identity
consistency.

```shell
python -m src.evaluation.run_evaluation --dataset Wildtrack_dataset --tracks outputs/wildtrack/global_tracks --global-id-column global_track_id --output outputs/wildtrack/metrics.json
```

**Output** — the console prints percentages. `outputs/wildtrack/metrics.json`
stores scores as ratios and includes false positives (`FP`), missed detections
(`FN`) and identity switches (`IDSW`).

| Report section | What it measures |
| --- | --- |
| `cameras.C1` through `cameras.C7` | IDF1, HOTA and MOTA within each view. |
| `combined` | Pooled camera statistics.|
| `mtmc` | Cross-camera IDF1 and HOTA. Identities are shared across views, while boxes can match only within the same camera and frame. |

**IDF1** measures how consistently detections carry the correct identity.
**HOTA** balances detection and association accuracy over 19 IoU thresholds
from 0.05 to 0.95. **MOTA** penalizes false positives, misses and ID switches.
IDF1 and MOTA use an IoU threshold of 0.5 by default, configurable with
`--iou-threshold`.

Only cameras with a supplied CSV are scored. A header-only CSV represents
a camera with no predictions. All labelled frames count, including empty ones.
Predictions on unlabelled images are counted separately and skipped. Without
the image folders, the evaluator assumes the standard WILDTRACK filename
sequence `00000000`, `00000005`, and so on.

### Reference results

Running steps 2–5 on the saved detections gives the following results over
400 labelled frames per camera. These settings were tuned on this sequence.
New detections or a different sequence may change the scores.

| Scope | IDF1 | HOTA | MOTA |
| --- | ---: | ---: | ---: |
| Cross-camera (`mtmc`) | 32.30% | 23.58% | — |
| Combined | 40.58% | 31.11% | 24.64% |

The filter retained 26,982 of 42,732 observations. Association mapped 2,265
local tracks to 617 global IDs. The evaluator skipped 77 observations on
unlabelled images.

### Compare against local IDs

To measure the effect of global association, score the same filtered boxes
with camera-local identities. The empty `--global-id-column=` argument keeps
IDs separate across cameras. To inspect one camera, pass its CSV to `--tracks`.

```shell
python -m src.evaluation.run_evaluation --dataset Wildtrack_dataset --tracks outputs/wildtrack/filtered_local --global-id-column= --output outputs/wildtrack/metrics_local.json
```

## Optional modules

### Evaluate pedestrian detections

[run_detection_evaluation.py](src/evaluation/run_detection_evaluation.py)
compares YOLO boxes with WILDTRACK annotations before and after ground-plane
filtering. Run it after step 1. The evaluator applies the filter internally, so
you can check detection quality without running the tracker.

```shell
python -m src.evaluation.run_detection_evaluation --dataset Wildtrack_dataset --detections outputs/wildtrack/detections --output outputs/wildtrack/evaluation/detection
```

To use the saved detections, set `--detections outputs/detections`. After step 3,
you can also add `--filtered-tracks outputs/wildtrack/filtered_local` to compare
the filtered ByteTrack boxes using the same matching rules. Track IDs are ignored.

**Output** — `metrics.json` reports precision, recall and F1 at IoU 0.50, plus
AP50, AP75 and AP50:95 for each camera and all cameras combined.
`confidence.csv` shows how precision, recall and F1 change as the confidence
threshold increases from 0.10 to 1.00.

### Inspect one camera

[visualize.py](src/tracking/visualize.py) overlays bounding boxes and
`local_track_id` values on a camera's frames and saves an MP4.

```shell
python src/tracking/visualize.py --tracks outputs/wildtrack/filtered_local/C1.csv --images Wildtrack_dataset/Image_subsets/C1 --output outputs/wildtrack/C1.mp4 --fps 2
```

### Inspect all cameras

[visualize_multicam.py](src/tracking/visualize_multicam.py) places the seven
views in one grid and labels boxes with `global_track_id`. A person linked across
cameras keeps the same ID and color in every view. The empty part of the grid
lists the IDs currently visible in two or more cameras.

```shell
python src/tracking/visualize_multicam.py --tracks outputs/wildtrack/global_tracks --images Wildtrack_dataset/Image_subsets --output outputs/wildtrack/multicam.mp4 --fps 2
```