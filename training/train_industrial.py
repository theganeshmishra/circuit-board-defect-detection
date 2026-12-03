"""Train PCB-IND's eight native classes; evaluate the selected model once on test.

Prepare data with prepare_industrial_data.py first. Training uses only train;
checkpoint selection and early stopping use validation, never test.
"""

import argparse
import csv
import hashlib
import json
import platform
import time
from pathlib import Path

import torch
import ultralytics
import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "industrial/dataset/data.yaml")
    parser.add_argument("--initial", default="yolov8n.pt", help="Generic COCO initialization.")
    parser.add_argument("--output", type=Path, default=ROOT / "industrial/runs")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--size", type=int, default=320)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--resume", type=Path, help="Resume an interrupted last.pt checkpoint.")
    args = parser.parse_args()
    config = yaml.safe_load(args.data.read_text())
    data_root = Path(config["path"])
    if not data_root.is_absolute():
        data_root = args.data.resolve().parent / data_root
    counts = {s: len(list((data_root / config[s]).glob("*.jpg"))) for s in ("train", "val", "test")}
    if counts != {"train": 3833, "val": 478, "test": 478} or len(config["names"]) != 8:
        raise ValueError("Expected the audited eight-class PCB-IND v4 official splits.")
    start = time.time()
    model = YOLO(str(args.resume) if args.resume else args.initial)
    initial_path = Path(model.ckpt_path)
    initial_sha = file_hash(initial_path)

    def progress(trainer):
        if trainer.csv.exists():
            with trainer.csv.open() as stream:
                rows = list(csv.DictReader(stream))
            if rows:
                report = {"epoch": int(rows[-1]["epoch"]), "epochs": trainer.epochs,
                          "validation_mAP50": float(rows[-1]["metrics/mAP50(B)"]),
                          "validation_mAP50_95": float(rows[-1]["metrics/mAP50-95(B)"]),
                          "elapsed_seconds": round(time.time() - start, 1),
                          "test_evaluated": False}
                (trainer.save_dir / "progress.json").write_text(json.dumps(report, indent=2))
                print("EPOCH_STATUS " + json.dumps(report), flush=True)

    model.add_callback("on_fit_epoch_end", progress)
    if args.resume:
        model.train(resume=True, device=args.device, workers=0)
    else:
        model.train(
            data=str(args.data.resolve()), epochs=args.epochs, imgsz=args.size,
            batch=args.batch, device=args.device, workers=0, seed=42,
            optimizer="AdamW", lr0=0.002, lrf=0.01, cos_lr=True,
            warmup_epochs=3, warmup_bias_lr=0.01, weight_decay=0.0005,
            hsv_h=0.015, hsv_s=0.3, hsv_v=0.3, translate=0.1, scale=0.3,
            mosaic=0.5, close_mosaic=10, mixup=0, fliplr=0.5,
            patience=12, amp=False, cache=False, plots=True,
            project=str(args.output.resolve()), name="train",
        )
    checkpoint = Path(model.trainer.best)
    history = list(csv.DictReader(model.trainer.csv.open()))
    # Ultralytics 8.4.215 selects checkpoints using validation mAP50-95 fitness.
    best_row = max(history, key=lambda r: float(r["metrics/mAP50-95(B)"]))
    scores = YOLO(str(checkpoint)).val(
        data=str(args.data.resolve()), split="test", imgsz=args.size,
        batch=args.batch, device=args.device, workers=0, conf=0.001,
        iou=0.7, max_det=300, augment=False, plots=True, save_json=True,
        project=str(args.output.resolve()), name="official-test",
    )
    per_class = []
    for index, class_id in enumerate(scores.box.ap_class_index):
        class_id = int(class_id)
        per_class.append({"id": class_id, "name": scores.names[class_id],
                          "test_boxes": int(scores.nt_per_class[class_id]),
                          "precision": float(scores.box.p[index]),
                          "recall": float(scores.box.r[index]),
                          "AP50": float(scores.box.ap50[index]),
                          "AP50_95": float(scores.box.ap[index])})
    result = {
        "dataset": "PCB-IND v4", "source": "https://doi.org/10.5281/zenodo.19723114",
        "model": "YOLOv8n, eight-class detection", "initial_checkpoint_sha256": initial_sha,
        "initialization": "resumed checkpoint" if args.resume else "general COCO pretrained weights",
        "checkpoint_sha256": file_hash(checkpoint), "checkpoint": str(checkpoint.resolve()),
        "official_split": counts, "epochs_completed": len(history),
        "selected_epoch": int(best_row["epoch"]), "selection": "maximum validation mAP50-95",
        "validation_mAP50": float(best_row["metrics/mAP50(B)"]),
        "validation_mAP50_95": float(best_row["metrics/mAP50-95(B)"]),
        "test_protocol": "class-aware detection; official test held out from training and selection",
        "precision": float(scores.box.mp), "recall": float(scores.box.mr),
        "mAP50": float(scores.box.map50), "mAP50_95": float(scores.box.map),
        "per_class": per_class, "input_size": args.size,
        "training_arguments": str(model.trainer.save_dir / "args.yaml"),
        "test_output": str(scores.save_dir), "wall_seconds": round(time.time() - start, 2),
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "ultralytics": ultralytics.__version__, "device": args.device},
        "limitations": ["AOI crops do not establish full-board inspection accuracy.",
                        "Only 14 open-defect test boxes are present.",
                        "Different classes and datasets prevent direct comparison with prior F1 scores."]}
    (model.trainer.save_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    (model.trainer.save_dir / "progress.json").write_text(json.dumps({
        "status": "complete", "epochs_completed": len(history),
        "test_evaluated": True, "test_mAP50": result["mAP50"],
        "result": "result.json"}, indent=2) + "\n")
    print("FINAL_RESULT " + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
