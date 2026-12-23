"""Associate local pedestrian tracks across cameras using OSNet appearance embeddings."""

import argparse
import csv
import json
import pickle
from collections import defaultdict
from collections.abc import Iterator
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


Track = tuple[str, int]  # camera, local_track_id
Frames = dict[Track, set[int]]
Vectors = dict[Track, np.ndarray]
Link = tuple[float, Track, Track]


def _read_tracks(path: Path) -> tuple[list[str], list[dict], Frames]:
    """Keep the original CSV fields and record the actual frames of each track."""
    frames = defaultdict(set)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        if not {"frame_id", "local_track_id"}.issubset(fields):
            raise ValueError(f"{path}: expected frame_id and local_track_id")
        if "global_track_id" in fields:
            raise ValueError(f"{path}: expected local tracks, found global_track_id")
        rows = []
        for row in reader:
            try:
                frame = int(row["frame_id"])
                local_id = int(row["local_track_id"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{reader.line_num}: invalid frame or track ID") from exc
            key = (path.stem, local_id)
            if frame < 0 or local_id < 0 or frame in frames[key]:
                raise ValueError(f"{path}:{reader.line_num}: negative or duplicate frame/track ID")
            frames[key].add(frame)
            rows.append(row)
    return fields, rows, frames


def _read_embeddings(path: Path, tracks: Frames) -> Vectors:
    """Read run_reid.py output and normalize each usable embedding."""
    with path.open("rb") as stream:
        records = pickle.load(stream)
    if not isinstance(records, dict):
        raise ValueError(f"{path}: expected a dictionary of local tracks from run_reid.py")
    vectors = {}
    for key in sorted(tracks):
        record = records.get(key[1])
        if record is None:
            continue  # Some tracks have no valid crop.
        if not isinstance(record, dict) or "embedding" not in record:
            raise ValueError(f"{path}: missing embedding field for track {key[1]}")
        for field in ("start_frame", "end_frame"):
            if field in record and record[field] not in tracks[key]:
                raise ValueError(f"{path}: {field} for track {key[1]} disagrees with the track CSV")
        vector = np.asarray(record["embedding"], dtype=np.float64)
        if vector.ndim != 1:
            raise ValueError(f"{path}: expected a vector for track {key[1]}")
        norm = np.linalg.norm(vector)
        if np.isfinite(norm) and norm > 1e-12:
            vectors[key] = vector / norm
    return vectors


def _pair_matches(
    left: Vectors, right: Vectors, frames: Frames, threshold: float, min_overlap: int,
    allow_fragments: bool = False,
) -> Iterator[Link]:
    """Propose links for one camera pair, using one-to-one assignment in strict mode."""
    if not left or not right:
        return
    a, b = list(left), list(right)
    cosine = np.stack(list(left.values())) @ np.stack(list(right.values())).T
    cosine = np.clip(cosine, -1.0, 1.0)
    # Only eligible pairs have positive weight. A poor match must not displace
    # a good one merely to fill the assignment matrix.
    weights = np.zeros_like(cosine)
    for i, j in zip(*np.nonzero(cosine >= threshold - 1e-12)):
        if len(frames[a[i]] & frames[b[j]]) >= min_overlap:
            if allow_fragments:
                # A continuous track may correspond to several shorter ones in the other view.
                yield float(cosine[i, j]), a[i], b[j]
                continue
            weights[i, j] = max(cosine[i, j] - threshold, 1e-12)

    if allow_fragments:
        return
    rows, cols = linear_sum_assignment(weights, maximize=True)
    for i, j in zip(rows, cols):
        if weights[i, j] > 0:
            yield float(cosine[i, j]), a[i], b[j]


def _associate(
    frames: Frames, embeddings: dict[str, Vectors], threshold: float, min_overlap: int,
    max_tracks_per_camera: int = 1,
) -> tuple[dict[Track, int], list[Link]]:
    proposals = []
    for left, right in combinations(embeddings.values(), 2):
        proposals.extend(_pair_matches(
            left, right, frames, threshold, min_overlap, allow_fragments=max_tracks_per_camera != 1
        ))
    return merge_links(frames, proposals, max_tracks_per_camera)


def merge_links(
    frames: Frames, proposals: list[Link], max_tracks_per_camera: int
) -> tuple[dict[Track, int], list[Link]]:
    """Merge strongest links first. A global ID can appear only once per camera-frame."""
    if max_tracks_per_camera < 0:
        raise ValueError("max_tracks_per_camera must be nonnegative")
    groups = {key: {key[0]: [key]} for key in frames}
    links = []
    for score, a, b in sorted(proposals, key=lambda match: -match[0]):
        first, second = groups[a], groups[b]
        if first is second:
            continue
        shared = first.keys() & second.keys()
        if max_tracks_per_camera and any(
            len(first[c]) + len(second[c]) > max_tracks_per_camera for c in shared
        ):
            continue
        # Check the whole groups, including links through a third camera.
        if any(
            not frames[x].isdisjoint(frames[y])
            for c in shared for x in first[c] for y in second[c]
        ):
            continue
        merged = first | second
        for camera in shared:
            merged[camera] = first[camera] + second[camera]
        for members in merged.values():
            for key in members:
                groups[key] = merged
        links.append((score, a, b))

    global_ids = {}
    next_id = 1
    for key in sorted(groups):
        if key not in global_ids:
            for members in groups[key].values():
                for member in members:
                    global_ids[member] = next_id
            next_id += 1
    return global_ids, links


def run_association(
    tracks: Path = Path("outputs/tracks"),
    embeddings: Path = Path("outputs/embeddings"),
    output: Path = Path("outputs/global_tracks"),
    threshold: float = 0.75,
    min_overlap: int = 1,
    max_tracks_per_camera: int = 1,
    max_gap_frames: int | None = None,
) -> dict[Track, int]:
    """Return each local track's first global ID. The CSVs contain the ID at every frame."""
    if not 0 <= threshold <= 1 or min_overlap < 0:
        raise ValueError("Expected threshold in [0, 1] and min_overlap >= 0")
    if output.resolve() == tracks.resolve():
        raise ValueError("Use a separate output directory to preserve the local tracks")
    files = sorted(tracks.glob("C[1-7].csv"))
    if not files:
        raise FileNotFoundError(f"No WILDTRACK camera CSVs in {tracks}")
    extra = {p.name for p in output.glob("C[1-7].csv")} - {p.name for p in files}
    if extra:
        raise ValueError(f"{output} contains other cameras {sorted(extra)}. Choose a separate folder.")

    tables, frames, vectors = {}, {}, {}
    for path in files:
        camera = path.stem
        fields, rows, observed = _read_tracks(path)
        tables[camera] = fields, rows
        frames.update(observed)
        vectors[camera] = _read_embeddings(embeddings / f"{camera}.pkl", observed) if observed else {}
    dimensions = {v.size for camera in vectors.values() for v in camera.values()}
    if len(dimensions) > 1:
        raise ValueError(f"Inconsistent embedding dimensions: {sorted(dimensions)}")

    global_ids, links = _associate(frames, vectors, threshold, min_overlap, max_tracks_per_camera)
    first_ids, stats = write_global_tracks(output, tables, global_ids, max_gap_frames)
    report = {
        "threshold": threshold,
        "min_overlap": min_overlap,
        "max_tracks_per_camera": max_tracks_per_camera,
        "local_tracks": len(frames),
        **stats,
        "without_embedding": len(frames) - sum(map(len, vectors.values())),
        "links": [
            {
                "global_track_id": global_ids[a],
                "from": a,
                "to": b,
                "cosine_similarity": score,
                "shared_frames": len(frames[a] & frames[b]),
            }
            for score, a, b in links
        ],
    }
    (output / "associations.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"{len(frames)} local tracks, {len(links)} links, {report['global_tracks']} global IDs")
    print(f"{report['multi_camera_ids']} IDs shared across cameras")
    print(f"{report['without_embedding']} tracks without usable embeddings kept as separate IDs")
    print(f"Saved {len(tables)} camera CSVs and associations.json to {output}")
    return first_ids


def _id_timeline(
    observed: dict[int, set[int]], max_gap_frames: int,
) -> tuple[dict[tuple[int, int], int], list[dict]]:
    """Split each provisional ID on gaps in the union of its cameras' observations."""
    if max_gap_frames < 0:
        raise ValueError("max_gap_frames must be nonnegative")
    next_id = max(observed, default=0) + 1
    timeline, splits = {}, []
    for original in sorted(observed):
        current = original
        last = None
        for frame in sorted(observed[original]):
            if last is not None and frame - last - 1 > max_gap_frames:
                splits.append({
                    "original_global_track_id": original,
                    "locked_global_track_id": current,
                    "new_global_track_id": next_id,
                    "last_seen_frame": last,
                    "return_frame": frame,
                    "missing_frames": frame - last - 1,
                })
                current = next_id
                next_id += 1
            timeline[original, frame] = current
            last = frame
    return timeline, splits


def write_global_tracks(
    output: Path, tables: dict, global_ids: dict[Track, int], max_gap_frames: int | None = None,
) -> tuple[dict[Track, int], dict]:
    """Apply the global inactivity limit after all links are known, preserving CSV order."""
    timeline, splits = {}, []
    if max_gap_frames is not None:
        observed = defaultdict(set)
        for camera, (_, rows) in tables.items():
            for row in rows:
                original = global_ids[camera, int(row["local_track_id"])]
                observed[original].add(int(row["frame_id"]))
        timeline, splits = _id_timeline(observed, max_gap_frames)

    cameras = defaultdict(set)
    first_seen = {}
    first_ids = {}
    output.mkdir(parents=True, exist_ok=True)
    for camera, (fields, rows) in tables.items():
        with (output / f"{camera}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=[*fields, "global_track_id"])
            writer.writeheader()
            for row in rows:
                key = (camera, int(row["local_track_id"]))
                frame = int(row["frame_id"])
                original = global_ids[key]
                assigned = original if max_gap_frames is None else timeline[original, frame]
                cameras[assigned].add(camera)
                if key not in first_seen or frame < first_seen[key]:
                    first_seen[key] = frame
                    first_ids[key] = assigned
                writer.writerow({**row, "global_track_id": assigned})
    if max_gap_frames is not None:
        print(f"Locked {len(splits)} IDs after gaps longer than {max_gap_frames} frames")
    return first_ids, {
        "max_gap_frames": max_gap_frames,
        "global_tracks": len(cameras),
        "multi_camera_ids": sum(len(views) > 1 for views in cameras.values()),
        "id_splits": splits,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--tracks", type=Path, default=Path("outputs/tracks"), help="Local track CSV directory"
    )
    parser.add_argument(
        "--embeddings", type=Path, default=Path("outputs/embeddings"), help="ReID pickle directory"
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/global_tracks"), help="Global track directory"
    )
    parser.add_argument("--threshold", type=float, default=0.655, help="Minimum cosine similarity")
    parser.add_argument(
        "--min-overlap", type=int, default=13, help="Minimum shared frames, 0 allows disjoint tracks"
    )
    parser.add_argument(
        "--max-tracks-per-camera", type=int, default=0,
        help="Local tracks per global ID in one view. 0 allows any number with disjoint frames",
    )
    parser.add_argument(
        "--max-gap-frames", type=int, default=None,
        help="Maximum consecutive frames absent from all cameras before a fresh ID is required. "
             "0 requires consecutive appearances. Omit to disable.",
    )
    args = parser.parse_args()
    try:
        run_association(
            args.tracks, args.embeddings, args.output, args.threshold, args.min_overlap,
            args.max_tracks_per_camera, args.max_gap_frames,
        )
    except (OSError, ValueError, pickle.UnpicklingError, EOFError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
