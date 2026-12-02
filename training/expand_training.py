"""Fine-tune on DeepPCB plus compatible PKU-PCB classes with board-wise splits."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
from urllib.request import urlretrieve
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import cv2 as cv
import numpy as np
from ultralytics import YOLO
import yaml

NAMES = ["open", "short", "mousebite", "spur", "copper", "pin-hole"]
PKU_CLASSES = {"open_circuit": 0, "short": 1, "mouse_bite": 2,
               "spur": 3, "spurious_copper": 4}
DOWNLOAD = "https://www.dropbox.com/s/32kolsaa45z2mpj/PCB_DATASET.zip?dl=1"
PKU_SOURCE = "https://robotics.pkusz.edu.cn/resources/datasetENG/"


def prepare(args):
    if not args.archive.exists():
        args.archive.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.archive.with_suffix(".download")
        urlretrieve(DOWNLOAD, temporary)
        temporary.replace(args.archive)
    data = args.output / "dataset"
    for split in ("train", "val", "test"):
        for kind in ("images", "labels"):
            destination = data / kind / split
            destination.mkdir(parents=True, exist_ok=True)
            for source in sorted((args.deep_data / kind / split).glob("*")):
                shutil.copy2(source, destination / source.name)

    records = []
    skipped = 0
    with ZipFile(args.archive) as archive:
        annotations = sorted(n for n in archive.namelist()
                             if "/Annotations/" in n and n.endswith(".xml"))
        for name in annotations:
            tree = ET.fromstring(archive.read(name))
            objects = tree.findall("object")
            if any(obj.findtext("name") not in PKU_CLASSES for obj in objects):
                skipped += 1
                continue
            filename = tree.findtext("filename")
            board = filename.split("_")[0]
            split = "test" if board in ("11", "12") else "val" if board == "10" else "train"
            image_path = name.replace("/Annotations/", "/images/").removesuffix(".xml") + ".jpg"
            image = cv.imdecode(np.frombuffer(archive.read(image_path), np.uint8), cv.IMREAD_GRAYSCALE)
            if image is None:
                raise ValueError(f"Cannot decode {image_path}")
            height, width = image.shape
            declared = (int(tree.findtext("size/height")), int(tree.findtext("size/width")))
            if declared != image.shape:
                raise ValueError(f"Annotation size mismatch in {name}")
            labels = []
            for obj in objects:
                box = obj.find("bndbox")
                # Pascal VOC coordinates are one-based and inclusive.
                x1 = max(0, int(box.findtext("xmin")) - 1)
                y1 = max(0, int(box.findtext("ymin")) - 1)
                x2 = min(width, int(box.findtext("xmax")))
                y2 = min(height, int(box.findtext("ymax")))
                if x2 <= x1 or y2 <= y1:
                    raise ValueError(f"Invalid bounding box in {name}")
                normalized = ((x1 + x2) / (2 * width), (y1 + y2) / (2 * height),
                              (x2 - x1) / width, (y2 - y1) / height)
                category = PKU_CLASSES[obj.findtext("name")]
                labels.append(f"{category} " + " ".join(f"{v:.8f}" for v in normalized))
            scale = min(1.0, 1280 / max(height, width))
            resized = cv.resize(image, (round(width * scale), round(height * scale)),
                                interpolation=cv.INTER_AREA)
            stem = "pku_" + Path(filename).stem
            target = data / "images" / split / (stem + ".jpg")
            if not cv.imwrite(str(target), resized):
                raise OSError(f"Cannot save {target}")
            (data / "labels" / split / (stem + ".txt")).write_text("\n".join(labels))
            records.append({"filename": filename, "board": board, "split": split,
                            "image_sha256": hashlib.sha256(image.tobytes()).hexdigest()})

    assert len({r["image_sha256"] for r in records}) == len(records)
    groups = {split: {r["board"] for r in records if r["split"] == split}
              for split in ("train", "val", "test")}
    assert not groups["train"] & groups["val"]
    assert not groups["train"] & groups["test"]
    assert not groups["val"] & groups["test"]
    pku_counts = Counter(record["split"] for record in records)
    counts = {split: len(list((data / "images" / split).glob("*.jpg")))
              for split in ("train", "val", "test")}
    assert counts["train"] == 800 + pku_counts["train"]
    assert counts["val"] == 200 + pku_counts["val"]
    assert counts["test"] == 500 + pku_counts["test"]

    configs = {}
    subsets = {
        "combined": ("images/train", "images/val", "images/test"),
        "deeppcb": ("images/train", "images/val", "deep-test.txt"),
        "pku": ("images/train", "images/val", "pku-test.txt"),
    }
    for prefix in ("deep", "pku"):
        paths = sorted((data / "images" / "test").glob("*.jpg"))
        paths = [p.resolve() for p in paths if p.name.startswith("pku_") == (prefix == "pku")]
        (data / f"{prefix}-test.txt").write_text("\n".join(map(str, paths)) + "\n")
    for name, (train, val, test) in subsets.items():
        config = data / f"{name}.yaml"
        config.write_text(yaml.safe_dump({"path": str(data.resolve()), "train": train,
                                         "val": val, "test": test, "names": NAMES}))
        configs[name] = config
    provenance = {"pku_source": PKU_SOURCE, "archive_url": DOWNLOAD,
                  "class_mapping": PKU_CLASSES, "excluded_missing_hole_images": skipped,
                  "pku_images": len(records), "pku_counts": dict(pku_counts),
                  "pku_board_groups": {k: sorted(v) for k, v in groups.items()},
                  "combined_counts": counts, "records": records}
    (args.output / "data_provenance.json").write_text(json.dumps(provenance, indent=2))
    print("DATA COUNTS", json.dumps(counts), "PKU", dict(pku_counts), flush=True)
    return configs, provenance


def evaluate(checkpoint, config, args, name):
    score = YOLO(str(checkpoint)).val(
        data=str(config), split="test", device=args.device, imgsz=640, batch=8, workers=0,
        project=str((args.output / "runs").resolve()), name=name, plots=True)
    return {"precision": float(score.box.mp), "recall": float(score.box.mr),
            "mAP50": float(score.box.map50), "mAP50_95": float(score.box.map),
            "output": str(score.save_dir)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--deep-data", type=Path, required=True)
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    configs, provenance = prepare(args)
    before = {name: evaluate(args.initial, configs[name], args, "before-" + name)
              for name in ("deeppcb", "pku")}
    model = YOLO(str(args.initial))
    model.train(data=str(configs["combined"]), epochs=args.epochs, imgsz=640, batch=8,
                device=args.device, workers=0, seed=42, patience=args.epochs,
                lr0=0.0001, optimizer="AdamW", amp=False, close_mosaic=0,
                project=str((args.output / "runs").resolve()), name="expanded-train",
                plots=True)
    best = Path(model.trainer.best)
    after = {name: evaluate(best, configs[name], args, "after-" + name)
             for name in ("deeppcb", "pku")}
    result = {"epochs": args.epochs, "initial_checkpoint": str(args.initial),
              "best_checkpoint": str(best), "combined_counts": provenance["combined_counts"],
              "pku_counts": provenance["pku_counts"], "before": before, "after": after,
              "note": "PKU test board designs 11 and 12 are excluded from training and validation."}
    (args.output / "comparison.json").write_text(json.dumps(result, indent=2))
    print("FINAL COMPARISON", json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
