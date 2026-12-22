"""Align the project's per-camera tracker CSVs with WILDTRACK annotations."""

import csv
import json
import math
from dataclasses import dataclass, field
from pathlib import Path


Box = tuple[float, float, float, float]  # left, top, right, bottom
WIDTH, HEIGHT = 1920, 1080


@dataclass
class Frame:
    """One labelled image. WILDTRACK person IDs are shared across cameras."""

    gt: dict[int, Box] = field(default_factory=dict)
    tracks: dict[tuple[str, int], Box] = field(default_factory=dict)


def _clip(left: float, top: float, right: float, bottom: float) -> Box:
    return (
        min(WIDTH, max(0, left)),
        min(HEIGHT, max(0, top)),
        min(WIDTH, max(0, right)),
        min(HEIGHT, max(0, bottom)),
    )


def _annotations(directory: Path, cameras: list[str]) -> dict[str, dict[int, Frame]]:
    files = sorted(directory.glob("*.json"), key=lambda p: int(p.stem))
    if not files:
        raise FileNotFoundError(f"No WILDTRACK annotations in {directory}")

    frames = {camera: {} for camera in cameras}
    for path in files:
        number = int(path.stem)
        for camera in cameras:
            frames[camera][number] = Frame()
        for person in json.loads(path.read_bytes()):
            person_id = person["personID"]
            for view in person["views"]:
                camera = f"C{view['viewNum'] + 1}"
                if camera not in frames:
                    continue
                box = _clip(view["xmin"], view["ymin"], view["xmax"], view["ymax"])
                if box[2] <= box[0] or box[3] <= box[1]:
                    continue  # Invisible (-1) or entirely outside this camera.
                gt = frames[camera][number].gt
                if person_id in gt:
                    raise ValueError(f"{path}: duplicate person {person_id} in {camera}")
                gt[person_id] = box
    return frames


def _image_numbers(directory: Path) -> list[int]:
    # Match the order used by detection/run_detection.py, including unlabelled images.
    if not directory.is_dir():
        return []
    images = sorted(p for p in directory.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    numbers = [int(p.stem) for p in images]
    if len(set(numbers)) != len(numbers):
        raise ValueError(f"Duplicate image numbers in {directory}")
    return numbers


def _read_tracks(
    path: Path,
    frames: dict[int, Frame],
    images: list[int],
    global_id_column: str | None,
) -> int:
    """Populate labelled frames and return the number of unlabelled predictions."""
    id_column = global_id_column or "local_track_id"
    namespace = "" if global_id_column else path.stem
    skipped = 0
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = {"frame_id", id_column, "x1", "y1", "w", "h"} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: missing columns {', '.join(sorted(missing))}")
        for row in reader:
            try:
                index = int(row["frame_id"])
                if index < 0 or (images and index >= len(images)):
                    raise ValueError(f"frame_id {index} outside the image sequence")
                # With annotations alone, use the standard WILDTRACK sampling interval.
                number = images[index] if images else 5 * index
                if number not in frames:
                    skipped += 1
                    continue

                track_id = int(row[id_column])
                if track_id < 0:
                    raise ValueError(f"negative {id_column}")
                x, y, w, h = (float(row[k]) for k in ("x1", "y1", "w", "h"))
                if not all(map(math.isfinite, (x, y, w, h))) or w <= 0 or h <= 0:
                    raise ValueError("invalid box coordinates or size")
                tracks = frames[number].tracks
                key = (namespace, track_id)
                if key in tracks:
                    raise ValueError(f"duplicate {id_column} {track_id} in frame {index}")
                tracks[key] = _clip(x, y, x + w, y + h)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{reader.line_num}: {exc}") from exc
    return skipped


def load_wildtrack(
    dataset: Path, tracks: Path, global_id_column: str | None = None
) -> tuple[dict[str, list[Frame]], dict[str, int]]:
    """Load every annotated frame, including frames with zero predictions."""
    files = sorted(tracks.glob("C[1-7].csv")) if tracks.is_dir() else [tracks]
    if not files:
        raise FileNotFoundError(f"No C1.csv through C7.csv in {tracks}")
    if any(not p.match("C[1-7].csv") for p in files):
        raise ValueError("Track files must be named C1.csv through C7.csv")
    cameras = [p.stem.upper() for p in files]
    frames = _annotations(dataset / "annotations_positions", cameras)
    skipped = {}
    for path, camera in zip(files, cameras):
        images = _image_numbers(dataset / "Image_subsets" / camera)
        skipped[camera] = _read_tracks(path, frames[camera], images, global_id_column)
    return {cam: list(seq.values()) for cam, seq in frames.items()}, skipped
