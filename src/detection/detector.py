from pathlib import Path

import pandas as pd
from ultralytics import YOLO

PERSON_CLASS_ID = 0
COLUMNS = ["frame_id", "x1", "y1", "x2", "y2", "confidence"]


class PedestrianDetector:
    """Wrapper around a YOLO model that keeps only pedestrian detections."""

    def __init__(self, model: str = "yolov10m.pt", conf: float = 0.1, imgsz: int = 1280):
        self.model = YOLO(model)
        self.conf = conf
        self.imgsz = imgsz

    def detect_sequence(self, image_paths: list[Path]) -> pd.DataFrame:
        """Detect pedestrians in ordered frames."""
        results = self.model.predict(
            [str(p) for p in image_paths],
            classes=[PERSON_CLASS_ID],
            conf=self.conf,
            imgsz=self.imgsz,
            stream=True,
            verbose=False,
        )
        rows = []
        for frame_id, result in enumerate(results):
            boxes = result.boxes
            for (x1, y1, x2, y2), conf in zip(boxes.xyxy.tolist(), boxes.conf.tolist()):
                rows.append((frame_id, x1, y1, x2, y2, conf))
        return pd.DataFrame(rows, columns=COLUMNS)