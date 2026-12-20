"""Score WILDTRACK image-plane tracks using TrackEval."""

import argparse
import json
from itertools import chain
from pathlib import Path

import numpy as np
from trackeval.datasets._base_dataset import _BaseDataset
from trackeval.metrics import CLEAR, HOTA, Identity

if __package__:
    from .wildtrack import Frame, load_wildtrack
else:
    from wildtrack import Frame, load_wildtrack


def _dense_ids(boxes: dict, index: dict) -> np.ndarray:
    """Assign each new ID the next free index while preserving box order."""
    return np.array([index.setdefault(key, len(index)) for key in boxes], dtype=int)


def _trackeval_data(frames: list[Frame]) -> dict:
    """Build aligned ID arrays and one ground truth by prediction IoU matrix per image."""
    gt_index = {}
    track_index = {}
    gt_ids, track_ids, similarities = [], [], []
    for frame in frames:
        gt_ids.append(_dense_ids(frame.gt, gt_index))
        track_ids.append(_dense_ids(frame.tracks, track_index))
        gt = np.asarray(list(frame.gt.values()), dtype=float).reshape(-1, 4)
        pred = np.asarray(list(frame.tracks.values()), dtype=float).reshape(-1, 4)
        similarities.append(_BaseDataset._calculate_box_ious(gt, pred, box_format="x0y0x1y1"))
    return {
        "num_timesteps": len(frames),
        "num_gt_ids": len(gt_index),
        "num_tracker_ids": len(track_index),
        "num_gt_dets": sum(map(len, gt_ids)),
        "num_tracker_dets": sum(map(len, track_ids)),
        "gt_ids": gt_ids,
        "tracker_ids": track_ids,
        "similarity_scores": similarities,
    }


def _summary(identity: dict, hota: dict, clear: dict, skipped: int) -> dict:
    return {
        "IDF1": float(identity["IDF1"]),
        "HOTA": float(np.mean(hota["HOTA"])),
        "MOTA": float(clear["MOTA"]),
        "gt_detections": int(clear["CLR_TP"] + clear["CLR_FN"]),
        "predictions": int(clear["CLR_TP"] + clear["CLR_FP"]),
        "skipped_predictions": skipped,
        "FP": int(clear["CLR_FP"]),
        "FN": int(clear["CLR_FN"]),
        "IDSW": int(clear["IDSW"]),
    }


def evaluate(
    dataset: Path = Path("Wildtrack_dataset"),
    tracks: Path = Path("outputs/tracks"),
    *,
    global_id_column: str | None = None,
    iou_threshold: float = 0.5,
) -> dict:
    """Return per-camera and pooled scores as ratios, plus joint IDF1 and HOTA for multiple views."""
    if not 0 < iou_threshold <= 1:
        raise ValueError("IoU threshold must be in (0, 1]")
    sequences, skipped = load_wildtrack(dataset, tracks, global_id_column)
    config = {"THRESHOLD": iou_threshold, "PRINT_CONFIG": False}
    identity, hota, clear = Identity(config), HOTA(), CLEAR(config)
    ids, hotas, clears = {}, {}, {}
    cameras = {}
    for camera, frames in sequences.items():
        data = _trackeval_data(frames)
        ids[camera] = identity.eval_sequence(data)
        hotas[camera] = hota.eval_sequence(data)
        clears[camera] = clear.eval_sequence(data)
        cameras[camera] = _summary(ids[camera], hotas[camera], clears[camera], skipped[camera])

    report = {
        "id_column": global_id_column or "local_track_id",
        "id_scope": "global" if global_id_column else "camera-local",
        "iou_threshold": iou_threshold,
        "annotated_frames_per_camera": len(next(iter(sequences.values()))),
        "cameras": cameras,
        "combined": _summary(
            identity.combine_sequences(ids),
            hota.combine_sequences(hotas),
            clear.combine_sequences(clears),
            sum(skipped.values()),
        ),
    }
    if len(sequences) > 1:
        # Each camera-frame has its own matching problem, even for simultaneous views.
        # Share identity histories across them. CLEAR stays per-camera because the
        # ordering of simultaneous views must not introduce artificial ID switches.
        joint = _trackeval_data(list(chain.from_iterable(sequences.values())))
        report["mtmc"] = {
            "IDF1": float(identity.eval_sequence(joint)["IDF1"]),
            "HOTA": float(np.mean(hota.eval_sequence(joint)["HOTA"])),
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, default=Path("Wildtrack_dataset"),
        help="WILDTRACK root containing annotations_positions and Image_subsets",
    )
    parser.add_argument(
        "--tracks", type=Path, default=Path("outputs/global_tracks"),
        help="Folder of per-camera CSVs or one file such as C1.csv",
    )
    parser.add_argument("--global-id-column", default="global_track_id", help="Shared ID column across cameras")
    parser.add_argument(
        "--iou-threshold", type=float, default=0.5, help="IoU for IDF1 and MOTA (default 0.5)"
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/evaluation/metrics_filtered.json"), help="JSON report path"
    )
    args = parser.parse_args()
    try:
        report = evaluate(
            args.dataset, args.tracks,
            global_id_column=args.global_id_column, iou_threshold=args.iou_threshold,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    print(
        f"{report['annotated_frames_per_camera']} labelled frames per camera, "
        f"{report['id_scope']} IDs, {report['combined']['skipped_predictions']} "
        "predictions skipped on unlabelled images"
    )
    print(f"{'Scope':<10} {'IDF1':>9} {'HOTA':>9} {'MOTA':>9} {'FP':>7} {'FN':>7} {'IDSW':>6}")
    for name, row in {**report["cameras"], "Combined": report["combined"]}.items():
        print(
            f"{name:<10} {row['IDF1']:9.2%} {row['HOTA']:9.2%} {row['MOTA']:9.2%} "
            f"{row['FP']:7} {row['FN']:7} {row['IDSW']:6}"
        )
    if "mtmc" in report:
        row = report["mtmc"]
        print(f"{'MTMC':<10} {row['IDF1']:9.2%} {row['HOTA']:9.2%}")
        if report["id_scope"] == "camera-local":
            print("MTMC baseline uses separate IDs in each camera. No cross-camera links were supplied.")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
