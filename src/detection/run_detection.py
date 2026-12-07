import argparse
from pathlib import Path

from detector import PedestrianDetector

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}


def list_images(camera_dir: Path) -> list[Path]:
    return sorted(p for p in camera_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)


def run_detection(input_dir: Path, output_dir: Path, model: str, conf: float, imgsz: int, batch: int) -> None:
    camera_dirs = sorted(d for d in input_dir.iterdir() if d.is_dir())
    if not camera_dirs:
        raise FileNotFoundError(f"No camera folders found in {input_dir}")

    detector = PedestrianDetector(model, conf, imgsz, batch)
    output_dir.mkdir(parents=True, exist_ok=True)

    for camera_dir in camera_dirs:
        images = list_images(camera_dir)
        if not images:
            print(f"Skipping {camera_dir.name}: no images found")
            continue
        detections = detector.detect_sequence(images)
        output_csv = output_dir / f"{camera_dir.name}.csv"
        detections.to_csv(output_csv, index=False, float_format="%.4f")
        print(f"{camera_dir.name}: {len(images)} frames, {len(detections)} detections -> {output_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a YOLO person detector on every camera and save one CSV per camera.")
    parser.add_argument("--input", type=Path, required=True, help="Folder with one sub-folder of images per camera (Wildtrack/Image_subsets).")
    parser.add_argument("--output", type=Path, required=True, help="Output folder for <camera>.csv per camera.")
    parser.add_argument("--model", default="yolov10m.pt", help="Model name or path to weights.")
    parser.add_argument("--conf", type=float, default=0.1, help="Minimum confidence.")
    parser.add_argument("--imgsz", type=int, default=1280, help="Inference image size.")
    parser.add_argument("--batch", type=int, default=4, help="Images per inference batch.")
    args = parser.parse_args()

    run_detection(args.input, args.output, args.model, args.conf, args.imgsz, args.batch)


if __name__ == "__main__":
    main()