import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
DATASET = ROOT / "Wildtrack_dataset"
OUTPUT = ROOT / "outputs/wildtrack"


def run(script, *args):
    subprocess.run(
        [sys.executable, str(SRC / script), *map(str, args)],
        cwd=ROOT,
        check=True,
    )

def log_stage(name):
    print(f"\n{'=' * 50}\n{name}\n{'=' * 50}", flush=True)
    

def main():

    log_stage("4. ReID")
    for csv in sorted((OUTPUT / "filtered_local").glob("C*.csv")):
        print(f"\nProcessing camera {csv.stem}", flush=True)
        run("reid/run_reid.py",
            "--tracks", csv,
            "--images", DATASET / "Image_subsets" / csv.stem,
            "--output", OUTPUT / "embeddings" / f"{csv.stem}.pkl")

    log_stage("5. Global association")
    run("reid/run_association.py",
        "--tracks", OUTPUT / "filtered_local",
        "--embeddings", OUTPUT / "embeddings",
        "--output", OUTPUT / "global_tracks",
        "--threshold", 0.655,
        "--min-overlap", 13,
        "--max-tracks-per-camera", 0)

    log_stage("6. Evaluation")
    run("evaluation/run_evaluation.py",
        "--tracks", OUTPUT / "global_tracks",
        "--output", OUTPUT / "metrics.json")

    log_stage("Pipeline finished")


if __name__ == "__main__":
    main()