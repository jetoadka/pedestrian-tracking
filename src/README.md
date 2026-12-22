# Multi-camera pedestrian tracking

Pedestrian tracking across seven WILDTRACK cameras using YOLOv10,
ByteTrack, ground-plane filtering and OSNet.

## Setup

Place the dataset in `Wildtrack_dataset/` and OSNet weights in
`weights/osnet_x1_0_msmt17.pth`.

```bash
pip install -r requirements.txt
```

## Run

```bash
python src/run_pipeline.py
```

Detection → Tracking → Spatial filtering → ReID → Association → Evaluation

Results are saved in `outputs/wildtrack/`.
