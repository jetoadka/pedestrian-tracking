import argparse
from pathlib import Path

import pandas as pd
import yaml
from tracker import PedestrianTracker


def load_config(config_path: Path) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)["tracker"]

def run_tracking(input_csv: Path, output_csv: Path, config_path: Path):
    df = pd.read_csv(input_csv)

    if df.empty:
        print(f"No detections found in {input_csv}. Exiting.")
        return

    config = load_config(config_path)
    tracker = PedestrianTracker(**config)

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
    print(f"Tracking results ({len(output_df)} rows) saved to {output_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run single-camera tracking on a CSV of detections.")
    parser.add_argument("--input", type=Path, required=True, help="Path to the input CSV file containing detections.")
    parser.add_argument("--output", type=Path, required=True, help="Path to the output CSV file to save tracking results.")
    parser.add_argument("--config", type=Path, default=Path("configs/bytetrack.yaml"), help="Path to YAML configuration.")
    args = parser.parse_args()

    run_tracking(args.input, args.output, args.config)
