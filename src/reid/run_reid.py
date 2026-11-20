import argparse
import pickle
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from extractor import ReIDExtractor


def crop_bbox(
    image: np.ndarray,
    x1: float,
    y1: float,
    w: float,
    h: float,
    min_size: int = 10,
) -> np.ndarray | None:
    """
    Crop a bounding box from an image, clamping coordinates to image bounds.
    """
    img_h, img_w = image.shape[:2]
    ix1 = max(0, round(x1))
    iy1 = max(0, round(y1))
    ix2 = min(img_w, round(x1 + w))
    iy2 = min(img_h, round(y1 + h))

    # Skip too small crops
    if (ix2 - ix1) < min_size or (iy2 - iy1) < min_size:
        return None

    return image[iy1:iy2, ix1:ix2]


def run_reid(
    tracks_csv: Path,
    output_pkl: Path,
    images_dir: Path | None = None,
    model_name: str = "osnet_x1_0",
    model_path: str = "weights/osnet_x1_0_msmt17.pth",
    sample_step: int = 1,
):
    """
    Extract and aggregate L2-normalized OSNet embeddings for each local track.
    """
    df = pd.read_csv(tracks_csv)
    if df.empty:
        print(f"No tracks found in {tracks_csv}. Exiting.")
        return

    image_files = []
    if images_dir is not None:
        image_files = sorted(
            [p for p in images_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}]
        )
        if not image_files:
            print(f"No images found in {images_dir}. Exiting.")
            return
    else:
        # TODO: Remove dummy mode
        print("Warning: --images not provided. Running in dummy mode on blank 640x480 frames.")

    extractor = ReIDExtractor(model_name=model_name, model_path=model_path)

    track_embeddings: dict[int, list[np.ndarray]] = defaultdict(list)
    track_frames: dict[int, list[int]] = defaultdict(list)

    # Process detections frame by frame to load each images only once
    for frame_id, group in df.groupby("frame_id"):
        frame_id = int(frame_id)
        if frame_id % sample_step != 0:
            continue

        if image_files:
            if frame_id >= len(image_files):
                continue
            frame = cv2.imread(str(image_files[frame_id]))
            if frame is None:
                continue
        else:
            # TODO: Remove dummy frames for testing without real images
            frame = np.zeros((480, 640, 3), dtype=np.uint8)

        crops = []
        valid_ids = []

        for _, row in group.iterrows():
            crop = crop_bbox(frame, row["x1"], row["y1"], row["w"], row["h"])
            if crop is not None:
                crops.append(crop)
                valid_ids.append(int(row["local_track_id"]))

        if not crops:
            continue

        # Batch-extract embeddings for all pedestrians in the current frame
        embeddings = extractor.extract(crops)
        for track_id, emb in zip(valid_ids, embeddings):
            track_embeddings[track_id].append(emb)
            track_frames[track_id].append(frame_id)


    # Aggregate per-frame embeddings into a single L2-normalized mean vector per track
    results = {}

    for track_id, embs in track_embeddings.items():
        mean_emb = np.mean(np.stack(embs, axis=0), axis=0).astype(np.float32)
        norm = np.linalg.norm(mean_emb)
        if norm > 1e-12:
            mean_emb = mean_emb / norm

        frames = track_frames[track_id]
        results[track_id] = {
            "embedding": mean_emb,          # np.ndarray of shape (512,), L2-normalized
            "start_frame": min(frames),
            "end_frame": max(frames),
            "num_samples": len(frames),
        }

    output_pkl.parent.mkdir(parents=True, exist_ok=True)
    with open(output_pkl, "wb") as f:
        pickle.dump(results, f)

    print(f"Saved embeddings for {len(results)} tracks to {output_pkl}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract OSNet ReID embeddings for tracked pedestrians.")
    parser.add_argument("--tracks", type=Path, required=True, help="Path to single-camera tracks CSV.")
    parser.add_argument("--output", type=Path, required=True, help="Path to output .pkl file.")
    parser.add_argument("--images", type=Path, default=None, help="Directory with camera frames (optional for smoke test).")
    parser.add_argument("--model-name", type=str, default="osnet_x1_0", help="OSNet architecture name.")
    parser.add_argument("--model-path", type=str, default="weights/osnet_x1_0_msmt17.pth", help="Optional path to ReID pretrained weights (.pth).")
    parser.add_argument("--sample-step", type=int, default=1, help="Extract features every N-th frame (default: 1).")
    args = parser.parse_args()

    run_reid(
        tracks_csv=args.tracks,
        output_pkl=args.output,
        images_dir=args.images,
        model_name=args.model_name,
        model_path=args.model_path,
        sample_step=args.sample_step,
    )