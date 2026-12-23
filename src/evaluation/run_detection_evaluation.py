"""Evaluate YOLO person boxes on WILDTRACK before and after ground-plane filtering."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from trackeval.datasets._base_dataset import _BaseDataset

from src.evaluation.wildtrack import HEIGHT, WIDTH, _annotations, _clip, _image_numbers
from src.tracking.run_spatial_filter import ground_mask, image_to_ground

IOUS = np.arange(50, 100, 5) / 100


def _read_boxes(path, images, annotations, tracked=False):
    """Align CSV indices to annotation filenames. Preserve every prediction on labelled images."""
    columns = ["x1", "y1", "w", "h", "conf"] if tracked else ["x1", "y1", "x2", "y2", "confidence"]
    frames = defaultdict(list)
    skipped = 0
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not {"frame_id", *columns}.issubset(reader.fieldnames or []):
            raise ValueError(f"{path}: expected frame_id and {columns}")
        for row in reader:
            try:
                index = int(row["frame_id"])
                if index < 0 or (images and index >= len(images)):
                    raise ValueError("frame index outside the image sequence")
                number = images[index] if images else 5 * index
                if number not in annotations:
                    skipped += 1
                    continue
                x, y, right, bottom, score = (float(row[k]) for k in columns)
                if tracked:
                    right += x
                    bottom += y
                if not (np.isfinite([x, y, right, bottom, score]).all()
                        and x < right and y < bottom and 0 <= score <= 1):
                    raise ValueError("invalid box or confidence")
                frames[number].append((x, y, right, bottom, score))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{reader.line_num}: {exc}") from exc
    return frames, skipped


def _matches(overlap, threshold):
    """Match predictions in descending confidence order to the best remaining GT box."""
    result = np.full(len(overlap), -1, dtype=int)
    if overlap.shape[1]:
        available = overlap.copy()
        for i, row in enumerate(available):
            j = row.argmax()
            if row[j] >= threshold:
                result[i] = j
                available[:, j] = -1
    return result


def _iou(a, b):
    return _BaseDataset._calculate_box_ious(a, b, box_format="x0y0x1y1")


@dataclass
class ImageResult:
    number: int
    scores: np.ndarray
    hits: np.ndarray  # prediction x IoU threshold
    people: list[int]
    detected: np.ndarray  # one flag for every GT box at IoU 0.50
    height: np.ndarray
    crowded: np.ndarray
    edge: np.ndarray
    best_iou: np.ndarray


def _score_image(number, gt, boxes):
    truth = np.asarray(list(gt.values()), dtype=float).reshape(-1, 4)
    boxes = boxes[np.argsort(-boxes[:, 4], kind="stable")]
    coords = np.array([_clip(*box[:4]) for box in boxes], dtype=float).reshape(-1, 4)
    overlap = _iou(coords, truth)
    matches = np.column_stack([_matches(overlap, threshold) for threshold in IOUS])
    detected = np.zeros(len(gt), dtype=bool)
    detected[matches[matches[:, 0] >= 0, 0]] = True
    neighbours = _iou(truth, truth)
    np.fill_diagonal(neighbours, 0)
    return ImageResult(
        number, boxes[:, 4], matches >= 0, list(gt), detected, truth[:, 3] - truth[:, 1],
        neighbours.max(axis=1, initial=0) > 0.30,
        (truth[:, :2] == 0).any(axis=1) | (truth[:, 2:] == [WIDTH, HEIGHT]).any(axis=1),
        overlap.max(axis=0, initial=0),
    )


def _counts(tp, n, gt):
    return dict(predictions=n, gt=gt, TP=tp, FP=n - tp, FN=gt - tp,
                precision=tp / max(n, 1), recall=tp / max(gt, 1), F1=2 * tp / max(n + gt, 1))


def _average_precision(hits, gt):
    """Interpolate the precision envelope at 101 recall levels for each IoU."""
    if not gt or not len(hits):
        return np.zeros(len(IOUS))
    tp = np.cumsum(hits, axis=0)
    precision = tp / np.arange(1, len(hits) + 1)[:, None]
    envelope = np.maximum.accumulate(precision[::-1], axis=0)[::-1]
    padded = np.vstack([envelope, np.zeros(len(IOUS))])
    required = np.arange(101) * gt / 100
    return np.array([padded[np.searchsorted(tp[:, j], required), j].mean()
                     for j in range(len(IOUS))])


def _diagnostics(results):
    found = np.concatenate([r.detected for r in results])
    heights = np.concatenate([r.height for r in results])
    crowded = np.concatenate([r.crowded for r in results])
    edge = np.concatenate([r.edge for r in results])
    best = np.concatenate([r.best_iou for r in results])
    groups = {
        "height_le_150": heights <= 150, "height_151_to_300": (heights > 150) & (heights <= 300),
        "height_gt_300": heights > 300, "overlap_gt_0.30": crowded, "overlap_le_0.30": ~crowded,
        "touches_edge": edge, "away_from_edge": ~edge,
    }
    recall = {}
    for name, mask in groups.items():
        count = int(mask.sum())
        hits = int(found[mask].sum())
        recall[name] = dict(gt=count, TP=hits, FN=count - hits, recall=hits / count if count else None)
    # A GT person may appear in several simultaneous camera views.
    views = Counter()
    for r in results:
        for person, hit in zip(r.people, r.detected):
            views[r.number, person] += int(hit)
    return {
        "recall_by_gt": recall,
        "misses_by_best_iou": {
            "below_0.30": int((~found & (best < 0.30)).sum()),
            "0.30_to_below_0.50": int((~found & (best >= 0.30) & (best < 0.50)).sum()),
            "competing_match_at_0.50": int((~found & (best >= 0.50)).sum()),
        },
        "person_frames": len(views),
        "matched_in_any_view": sum(v > 0 for v in views.values()),
        "matched_in_multiple_views": sum(v > 1 for v in views.values()),
    }


def _summarize(results):
    scores = np.concatenate([r.scores for r in results])
    order = np.argsort(-scores, kind="stable")
    scores = scores[order]
    hits = np.concatenate([r.hits for r in results])[order]
    gt = sum(len(r.people) for r in results)
    ap = _average_precision(hits, gt)
    totals = np.r_[0, np.cumsum(hits[:, 0])]
    summary = _counts(int(totals[-1]), len(scores), gt)
    summary.update(AP50=float(ap[0]), AP75=float(ap[5]), AP50_95=float(ap.mean()))
    summary.update(_diagnostics(results))
    curve = []
    # Lower-scored predictions never displace higher-scored matches.
    for percent in range(10, 101):
        threshold = percent / 100
        n = int(np.searchsorted(-scores, -threshold, side="right"))
        curve.append(dict(confidence=threshold, **_counts(int(totals[n]), n, gt)))
    return summary, curve


def evaluate_detections(dataset, detections, filtered_tracks=None):
    """Compare the same labelled camera-frames, optionally with saved ByteTrack results."""
    paths = sorted(detections.glob("C[1-7].csv"))
    if not paths:
        raise FileNotFoundError(f"No WILDTRACK detection CSVs in {detections}")
    annotations = _annotations(dataset / "annotations_positions", [p.stem for p in paths])
    stages = {"raw": {}, "ground": {}}
    if filtered_tracks is not None:
        stages["tracked"] = {}
    skipped = {}
    for path in paths:
        camera = path.stem
        images = _image_numbers(dataset / "Image_subsets" / camera)
        frames = annotations[camera]
        pred, count = _read_boxes(path, images, frames)
        skipped[camera] = {"raw": count}
        if filtered_tracks is not None:
            tracks, count = _read_boxes(filtered_tracks / path.name, images, frames, tracked=True)
            skipped[camera]["tracked"] = count
        projection = image_to_ground(dataset, camera)
        for stage in stages.values():
            stage[camera] = []
        for number, frame in frames.items():
            boxes = np.asarray(pred[number], dtype=float).reshape(-1, 5)
            xywh = boxes[:, :4].copy()
            xywh[:, 2:] -= xywh[:, :2]
            kept = boxes[ground_mask(xywh, projection)]
            stages["raw"][camera].append(_score_image(number, frame.gt, boxes))
            stages["ground"][camera].append(_score_image(number, frame.gt, kept))
            if filtered_tracks is not None:
                saved = np.asarray(tracks[number], dtype=float).reshape(-1, 5)
                stages["tracked"][camera].append(_score_image(number, frame.gt, saved))

    report = {
        "detections": str(detections),
        "filtered_tracks": str(filtered_tracks) if filtered_tracks is not None else None,
        "labelled_frames_per_camera": len(next(iter(annotations.values()))),
        "skipped_unlabelled_rows": skipped,
        "iou": 0.5,
        "stages": {},
    }
    curves = []
    for name, cameras in stages.items():
        report["stages"][name] = {}
        pooled = [r for results in cameras.values() for r in results]
        for label, results in {**cameras, "all": pooled}.items():
            summary, curve = _summarize(results)
            report["stages"][name][label] = summary
            curves.extend(dict(stage=name, camera=label, **row) for row in curve)
    return report, curves


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("Wildtrack_dataset"))
    parser.add_argument("--detections", type=Path, default=Path("outputs/detections"))
    parser.add_argument("--filtered-tracks", type=Path, help="Optional filtered ByteTrack CSVs for comparison")
    parser.add_argument("--output", type=Path, default=Path("outputs/evaluation/detection"))
    args = parser.parse_args()
    try:
        report, curves = evaluate_detections(args.dataset, args.detections, args.filtered_tracks)
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                                  encoding="utf-8")
        with (args.output / "confidence.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=curves[0].keys())
            writer.writeheader()
            writer.writerows(curves)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print("Stage    Camera      TP      FP      FN    Prec.   Recall       F1     AP50  AP50:95")
    for stage, cameras in report["stages"].items():
        for camera, row in cameras.items():
            print(f"{stage:<9}{camera:<6} {row['TP']:7} {row['FP']:7} {row['FN']:7} "
                  f"{row['precision']:8.2%} {row['recall']:8.2%} {row['F1']:8.2%} "
                  f"{row['AP50']:8.2%} {row['AP50_95']:8.2%}")
    print(f"Saved results to {args.output}")


if __name__ == "__main__":
    main()
