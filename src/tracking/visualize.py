import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def get_color(track_id: int) -> tuple[int, int, int]:
    """
    Generate a unique color for each track ID.
    """
    np.random.seed(track_id*42)
    color = np.random.randint(60, 255, size=3).tolist()  # Avoid very dark colors
    return int(color[0]), int(color[1]), int(color[2])


def visualize_tracking_results(
        input_csv: Path,
        output_video: Path,
        images_dir: Path | None = None,
        fps: int = 2,
        canvas_size: tuple[int, int] = (640, 480),
):
    """
    Visualize tracking results from a CSV file and save as a video.
    """
    df = pd.read_csv(input_csv)

    if df.empty:
        print(f"No tracking results found in {input_csv}. Exiting.")
        return

    images_files = []
    if images_dir is not None:
        images_files = sorted(
            [p for p in images_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}]
        )
        if not images_files:
            print(f"No images found in {images_dir}. Exiting.")
            return
        first_img = cv2.imread(str(images_files[0]))
        height, width = first_img.shape[:2]
        total_frames = len(images_files)
    else:
        width, height = canvas_size
        total_frames = int(df["frame_id"].max()) + 1

    output_video.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(output_video), fourcc, fps, (width, height))

    for frame_id in range(total_frames):
        if images_files:
            frame = cv2.imread(str(images_files[frame_id]))
        else:
            frame = np.zeros((height, width, 3), dtype=np.uint8)

        frame_tracks = df[df["frame_id"] == frame_id]

        for _, row in frame_tracks.iterrows():
            track_id = int(row["local_track_id"])
            x1 = int(row["x1"])
            y1 = int(row["y1"])
            x2 = int(row["x1"] + row["w"])
            y2 = int(row["y1"] + row["h"])
            color = get_color(track_id)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            label = f"ID: {track_id}"
            (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x1, max(0, y1 - text_height - 8)), (x1 + text_width + 4, y1), color, -1)
            cv2.putText(frame, label, (x1 + 2, max(text_height, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        cv2.putText(frame, f"Frame: {frame_id}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        writer.write(frame)

    writer.release()
    print(f"Visualization video saved to {output_video}")



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize tracking results from a CSV file and save as a video.")
    parser.add_argument("--tracks", type=Path, required=True, help="Path to the input CSV file containing tracking results.")
    parser.add_argument("--output", type=Path, required=True, help="Path to the output video file.")
    parser.add_argument("--images", type=Path, default=None, help="Directory containing input images (optional).")
    parser.add_argument("--fps", type=int, default=2, help="Frame rate of the output video (default: 2).")

    args = parser.parse_args()

    visualize_tracking_results(
        input_csv=args.tracks,
        output_video=args.output,
        images_dir=args.images,
        fps=args.fps,
    )