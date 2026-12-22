import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from visualize import get_color


COLUMNS = {"frame_id", "global_track_id", "x1", "y1", "w", "h"}
FONT = cv2.FONT_HERSHEY_SIMPLEX
LINE_HEIGHT = 26


def _load_tracks(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {', '.join(sorted(missing))}. Run reid/run_association.py first.")
    return df


def _list_images(images_dir: Path, cameras: list[str]) -> dict[str, list[Path]]:
    """List the frames of each camera and check that all views are synchronized."""
    images = {}
    for camera in cameras:
        camera_dir = images_dir / camera
        images[camera] = sorted(
            p for p in camera_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
        )
        if not images[camera]:
            raise FileNotFoundError(f"No images found in {camera_dir}")
        # frame_id is an index in this list, so it must mean the same moment in every camera
        if [p.stem for p in images[camera]] != [p.stem for p in images[cameras[0]]]:
            raise ValueError(f"{camera_dir}: image names differ from {images_dir / cameras[0]}")
    return images


def draw_view(image: np.ndarray, tracks: pd.DataFrame, camera: str, size: tuple[int, int]) -> np.ndarray:
    """Shrink one camera image and draw its tracks."""
    width, height = size
    scale_x, scale_y = width / image.shape[1], height / image.shape[0]
    view = cv2.resize(image, size, interpolation=cv2.INTER_AREA)

    for row in tracks.itertuples():
        track_id = int(row.global_track_id)
        x1, y1 = int(row.x1 * scale_x), int(row.y1 * scale_y)
        x2, y2 = int((row.x1 + row.w) * scale_x), int((row.y1 + row.h) * scale_y)
        color = get_color(track_id)
        cv2.rectangle(view, (x1, y1), (x2, y2), color, 2)

        label = str(track_id)
        (text_width, text_height), _ = cv2.getTextSize(label, FONT, 0.5, 1)
        # Keep the label inside the view, even for people cut off by the image border.
        left = min(max(0, x1), width - text_width - 4)
        bottom = max(text_height + 6, y1)
        cv2.rectangle(view, (left, bottom - text_height - 6), (left + text_width + 4, bottom), color, -1)
        cv2.putText(view, label, (left + 2, bottom - 3), FONT, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

    cv2.rectangle(view, (0, height - 28), (44, height), (0, 0, 0), -1)
    cv2.putText(view, camera, (8, height - 8), FONT, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.rectangle(view, (0, 0), (width - 1, height - 1), (0, 0, 0), 1)
    return view


def draw_legend(cameras_by_id: dict[int, list[str]], frame_id: int, size: tuple[int, int]) -> np.ndarray:
    """List the people visible in several cameras at once, those seen by the most cameras first."""
    width, height = size
    legend = np.zeros((height, width, 3), dtype=np.uint8)
    shared = sorted(
        ((track_id, cameras) for track_id, cameras in cameras_by_id.items() if len(cameras) > 1),
        key=lambda item: (-len(item[1]), item[0]),
    )
    cv2.putText(legend, f"Frame: {frame_id}", (20, 36), FONT, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    summary = f"Visible IDs: {len(cameras_by_id)}, in 2+ cameras: {len(shared)}"
    cv2.putText(legend, summary, (20, 66), FONT, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

    top, column_width = 100, 300
    rows = max(1, (height - top) // LINE_HEIGHT)
    capacity = rows * max(1, width // column_width)
    hidden = len(shared) - capacity
    if hidden > 0:
        # Free the last slot for the number of IDs that do not fit
        shared, hidden = shared[:capacity - 1], hidden + 1
    for index, (track_id, cameras) in enumerate(shared):
        x = 20 + index // rows * column_width
        y = top + index % rows * LINE_HEIGHT
        cv2.rectangle(legend, (x, y - 12), (x + 14, y + 2), get_color(track_id), -1)
        text = f"{track_id}: {' '.join(cameras)}"
        cv2.putText(legend, text, (x + 24, y), FONT, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    if hidden > 0:
        x, y = 20 + (capacity - 1) // rows * column_width, top + (rows - 1) * LINE_HEIGHT
        cv2.putText(legend, f"+ {hidden} more", (x, y), FONT, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return legend


def visualize_multicam(
    tracks: Path = Path("outputs/global_tracks"),
    images: Path = Path("Wildtrack_dataset/Image_subsets"),
    output: Path = Path("outputs/videos/multicam.mp4"),
    fps: int = 2,
    columns: int = 3,
    tile_width: int = 640,
) -> None:
    """Save one video with a grid of all cameras and a legend in the free cells of the last row."""
    if fps < 1 or columns < 1 or tile_width < 160:
        raise ValueError("Expected fps >= 1, columns >= 1 and tile width >= 160")
    files = sorted(tracks.glob("C[1-7].csv"))
    if not files:
        raise FileNotFoundError(f"No WILDTRACK camera CSVs in {tracks}")
    cameras = [p.stem for p in files]
    tables = {p.stem: dict(list(_load_tracks(p).groupby("frame_id"))) for p in files}
    image_files = _list_images(images, cameras)

    tile = tile_width, tile_width * 9 // 16  # images are 1920 x 1080
    grid_rows = len(cameras) // columns + 1  # Always leaves at least one free cell for the legend
    legend_column = len(cameras) % columns
    legend_size = (columns - legend_column) * tile[0], tile[1]
    frame_size = columns * tile[0], grid_rows * tile[1]

    output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, frame_size)
    if not writer.isOpened():
        raise OSError(f"Cannot write video to {output}")

    total_frames = len(image_files[cameras[0]])
    empty = pd.DataFrame(columns=sorted(COLUMNS))
    try:
        for frame_id in range(total_frames):
            cameras_by_id = defaultdict(list)
            cells = []
            for camera in cameras:
                path = image_files[camera][frame_id]
                image = cv2.imread(str(path))
                if image is None:
                    raise OSError(f"Cannot read {path}")
                frame_tracks = tables[camera].get(frame_id, empty)
                for track_id in frame_tracks["global_track_id"].unique():
                    cameras_by_id[int(track_id)].append(camera)
                cells.append(draw_view(image, frame_tracks, camera, tile))
            cells.append(draw_legend(cameras_by_id, frame_id, legend_size))
            grid = [np.hstack(cells[i:i + columns]) for i in range(0, len(cells), columns)]
            writer.write(np.vstack(grid))
    finally:
        writer.release()
    print(f"{len(cameras)} cameras, {total_frames} frames -> {output}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--tracks", type=Path, default=Path("outputs/global_tracks"), help="Global track CSV directory"
    )
    parser.add_argument(
        "--images", type=Path, default=Path("Wildtrack_dataset/Image_subsets"),
        help="Folder with one sub-folder of images per camera",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/videos/multicam.mp4"), help="Output video path"
    )
    parser.add_argument("--fps", type=int, default=2, help="Frame rate of the output video")
    parser.add_argument("--columns", type=int, default=3, help="Number of cameras in one grid row")
    parser.add_argument("--tile-width", type=int, default=640, help="Width of one camera view in pixels")
    args = parser.parse_args()
    try:
        visualize_multicam(args.tracks, args.images, args.output, args.fps, args.columns, args.tile_width)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
