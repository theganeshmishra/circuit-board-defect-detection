"""Train YOLOv8n locally and evaluate on the official DeepPCB holdout."""
import argparse
from pathlib import Path
import random
from urllib.request import urlretrieve
from zipfile import ZipFile

from ultralytics import YOLO
import yaml

ROOT = Path(__file__).resolve().parent
REVISION = "08e98c4db5922613fb97176eb3d6497d48260cb1"
NAMES = ["open", "short", "mousebite", "spur", "copper", "pin-hole"]


def prepare(archive_path):
    if not archive_path.exists():
        partial = archive_path.with_suffix(".download")
        urlretrieve(f"https://codeload.github.com/tangsanli5201/DeepPCB/zip/{REVISION}", partial)
        partial.replace(archive_path)

    data = ROOT / "dataset"
    prefix = f"DeepPCB-{REVISION}/PCBData/"
    with ZipFile(archive_path) as archive:
        development = archive.read(prefix + "trainval.txt").decode().splitlines()
        official_test = archive.read(prefix + "test.txt").decode().splitlines()
        assert len(development) == 1000 and len(official_test) == 500
        assert not set(development).intersection(official_test)
        random.Random(42).shuffle(development)
        for split, members in {
            "train": development[:800], "val": development[800:], "test": official_test,
        }.items():
            images = data / "images" / split
            labels = data / "labels" / split
            images.mkdir(parents=True, exist_ok=True)
            labels.mkdir(parents=True, exist_ok=True)
            for member in members:
                image, annotation = member.split()
                stem = Path(image).stem
                (images / f"{stem}.jpg").write_bytes(archive.read(prefix + image[:-4] + "_test.jpg"))
                entries = []
                for line in archive.read(prefix + annotation).decode().splitlines():
                    if not line.strip():
                        continue
                    x1, y1, x2, y2, kind = map(int, line.split())
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(640, x2), min(640, y2)
                    if not (x2 > x1 and y2 > y1 and 1 <= kind <= len(NAMES)):
                        raise ValueError(f"Invalid annotation in {annotation}: {line}")
                    values = [(x1 + x2) / 1280, (y1 + y2) / 1280,
                              (x2 - x1) / 640, (y2 - y1) / 640]
                    entries.append(f"{kind - 1} " + " ".join(f"{x:.8f}" for x in values))
                (labels / f"{stem}.txt").write_text("\n".join(entries))
    config = data / "deeppcb.yaml"
    config.write_text(yaml.safe_dump({"path": str(data), "train": "images/train",
                                      "val": "images/val", "test": "images/test", "names": NAMES}))
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "DeepPCB-data.zip")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--evaluate", type=Path, help="Evaluate an existing checkpoint instead of training.")
    args = parser.parse_args()
    config = prepare(args.archive)
    runs = ROOT / "runs"
    if args.evaluate:
        checkpoint = args.evaluate
    else:
        model = YOLO("yolov8n.pt")  # General COCO weights. PCB training happens locally.
        model.train(data=str(config), epochs=args.epochs, imgsz=args.size, batch=args.batch,
                    device=args.device, workers=0, seed=42, patience=10, project=str(runs),
                    name="train", plots=True, amp=False)
        checkpoint = Path(model.trainer.best)
    scores = YOLO(str(checkpoint)).val(data=str(config), split="test", imgsz=args.size,
                                      batch=args.batch, device=args.device, workers=0,
                                      project=str(runs), name="official-test", plots=True)
    print(f"Official test mAP50: {scores.box.map50:.2%}")
    print(f"Official test mAP50–95: {scores.box.map:.2%}")
    print(f"Checkpoint: {checkpoint.resolve()}")
    print(f"Test output: {scores.save_dir}")


if __name__ == "__main__":
    main()
