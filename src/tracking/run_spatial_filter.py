"""Keep WILDTRACK observations whose estimated footpoints fall in the monitored area."""

import argparse
import csv
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


CAMERAS = {
    "C1": "CVLab1", "C2": "CVLab2", "C3": "CVLab3", "C4": "CVLab4",
    "C5": "IDIAP1", "C6": "IDIAP2", "C7": "IDIAP3",
}
# WILDTRACK's 480 x 1440 ground cells are 0.025 m wide, starting at (-3, -9).
GROUND_MIN = np.array([-3.0, -9.0])
GROUND_MAX = np.array([9.0, 27.0])


def _values(root: ET.Element, tag: str, count: int, path: Path) -> np.ndarray:
    values = np.asarray((root.findtext(tag) or "").split(), dtype=float)
    if values.size != count or not np.isfinite(values).all():
        raise ValueError(f"{path}: expected {count} finite values in {tag}")
    return values


def image_to_ground(dataset: Path, camera: str) -> np.ndarray:
    """Return the inverse homography from undistorted pixels to the Z=0 plane in metres."""
    calibration = dataset / "calibrations"
    name = CAMERAS[camera]
    intrinsic = calibration / "intrinsic_zero" / f"intr_{name}.xml"
    extrinsic = calibration / "extrinsic" / f"extr_{name}.xml"
    intr = ET.parse(intrinsic).getroot()
    extr = ET.parse(extrinsic).getroot()
    k = _values(intr, "camera_matrix/data", 9, intrinsic).reshape(3, 3)
    rotation = Rotation.from_rotvec(_values(extr, "rvec", 3, extrinsic)).as_matrix()
    translation = _values(extr, "tvec", 3, extrinsic) / 100.0  # centimetres to metres
    # With world Z fixed to zero, the third rotation column drops out.
    ground_to_image = k @ np.column_stack((rotation[:, :2], translation))
    try:
        return np.linalg.inv(ground_to_image)
    except np.linalg.LinAlgError as exc:
        raise ValueError(f"{camera}: singular ground-plane projection") from exc


def ground_positions(boxes: np.ndarray, projection: np.ndarray) -> np.ndarray:
    """Project box bottom centres to metres, with NaN for points outside the visible plane."""
    x, y, w, h = boxes.T
    if not np.isfinite(boxes).all() or np.any(w <= 0) or np.any(h <= 0):
        raise ValueError("Expected finite box coordinates and positive widths and heights")
    feet = np.column_stack((x + w / 2, y + h, np.ones(len(boxes))))
    ground = feet @ projection.T
    # The homogeneous scale is inverse camera depth. Reject points at the
    # horizon or behind the camera before dividing.
    visible = ground[:, 2] > 1e-12
    xy = np.full((len(boxes), 2), np.nan)
    xy[visible] = ground[visible, :2] / ground[visible, 2:3]
    return xy


def ground_mask(boxes: np.ndarray, projection: np.ndarray, margin: float = 0.0) -> np.ndarray:
    """Test the bottom centre of each (x1, y1, width, height) box against the ground bounds."""
    if not np.isfinite(margin) or margin < 0:
        raise ValueError("Margin must be a nonnegative distance in metres")
    xy = ground_positions(boxes, projection)
    return np.all((xy >= GROUND_MIN - margin) & (xy <= GROUND_MAX + margin), axis=1)


def run_spatial_filter(
    dataset: Path = Path("Wildtrack_dataset"),
    tracks: Path = Path("outputs/global_tracks"),
    output: Path = Path("outputs/filtered_tracks"),
    margin: float = 0.0,
) -> dict:
    """Filter each camera CSV independently, preserving IDs, row order and all fields."""
    if tracks.resolve() == output.resolve():
        raise ValueError("Choose a separate output directory to preserve the input tracks")
    files = sorted(tracks.glob("C[1-7].csv"))
    if not files:
        raise FileNotFoundError(f"No WILDTRACK camera CSVs in {tracks}")
    extra = {p.name for p in output.glob("C[1-7].csv")} - {p.name for p in files}
    if extra:
        raise ValueError(f"{output} contains other cameras {sorted(extra)}. Choose a separate folder.")

    tables, counts = {}, {}
    for path in files:
        camera = path.stem.upper()
        projection = image_to_ground(dataset, camera)
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            fields = reader.fieldnames or []
            missing = {"frame_id", "x1", "y1", "w", "h"} - set(fields)
            if missing:
                raise ValueError(f"{path}: missing columns {', '.join(sorted(missing))}")
            rows = list(reader)
        try:
            boxes = np.asarray(
                [[r["x1"], r["y1"], r["w"], r["h"]] for r in rows], dtype=float
            ).reshape(-1, 4)
            mask = ground_mask(boxes, projection, margin)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
        kept = [row for row, valid in zip(rows, mask) if valid]
        tables[camera] = fields, kept
        counts[camera] = {"input": len(rows), "kept": len(kept), "removed": len(rows) - len(kept)}

    output.mkdir(parents=True, exist_ok=True)
    for camera, (fields, rows) in tables.items():
        with (output / f"{camera}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    report = {
        "source": str(tracks),
        "margin_m": margin,
        "ground_min_m": GROUND_MIN.tolist(),
        "ground_max_m": GROUND_MAX.tolist(),
        "cameras": counts,
        "total": {k: sum(c[k] for c in counts.values()) for k in ("input", "kept", "removed")},
    }
    (output / "filter_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--dataset", type=Path, default=Path("Wildtrack_dataset"), help="WILDTRACK root"
    )
    parser.add_argument(
        "--tracks", type=Path, default=Path("outputs/tracks"), help="Input CSV directory"
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/filtered_tracks"), help="Filtered CSV directory"
    )
    parser.add_argument(
        "--margin", type=float, default=0.0, help="Expand each ground boundary by this many metres"
    )
    args = parser.parse_args()
    try:
        report = run_spatial_filter(args.dataset, args.tracks, args.output, args.margin)
    except (OSError, ValueError, ET.ParseError, csv.Error) as exc:
        parser.error(str(exc))
    for camera, counts in report["cameras"].items():
        print(f"{camera}  kept {counts['kept']} of {counts['input']} rows")
    print(f"Saved {report['total']['kept']} observations to {args.output}")


if __name__ == "__main__":
    main()
