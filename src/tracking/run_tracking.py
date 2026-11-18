import argparse
from pathlib import Path

import pandas as pd
from tracker import PedestrianTracker


def run_tracking(input_csv: Path, output_csv: Path, fps: int = 2):
    df = pd.read_csv(input_csv)

    if df.empty:
        print(f"No detections found in {input_csv}. Exiting.")
        return

    tracker = PedestrianTracker(frame_rate=fps)

    all_tracked_results = []

    min_frame = int(df["frame_id"].min())
    max_frame = int(df["frame_id"].max())


    for frame_id in range(min_frame, max_frame + 1):
        frame_detections = df[df["frame_id"] == frame_id]
        tracked_results = tracker.update(frame_detections)

        for result in tracked_results:
            result["frame_id"] = frame_id
            all_tracked_results.append(result)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_df = pd.DataFrame(
        all_tracked_results,
        columns=["frame_id", "local_track_id", "x1", "y1", "w", "h", "conf"]
    )

    output_df.to_csv(output_csv, index=False)
    print(f"Tracking results {len(output_df)} saved to {output_csv}")



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run single-camera tracking on a CSV of detections.")
    parser.add_argument("--input", type=Path, required=True, help="Path to the input CSV file containing detections.")
    parser.add_argument("--output", type=Path, required=True, help="Path to the output CSV file to save tracking results.")
    parser.add_argument("--fps", type=int, default=2, help="Frame rate of the video (default: 2).")
    args = parser.parse_args()

    run_tracking(args.input, args.output, args.fps)
