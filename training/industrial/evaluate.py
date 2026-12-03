"""Recompute the saved checkpoint's official test metrics without retraining."""
import argparse
import hashlib
import json
from pathlib import Path

from ultralytics import YOLO

from predict_onnx import NAMES


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=here / "dataset/data.yaml")
    parser.add_argument("--checkpoint", type=Path, default=here / "best.pt")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    model = YOLO(str(args.checkpoint))
    if [model.names[i] for i in range(len(model.names))] != NAMES:
        raise ValueError("Expected the group's eight-class PCB-IND checkpoint.")
    metrics = model.val(data=str(args.data.resolve()), split="test", imgsz=320,
                        batch=32, device=args.device, workers=0, conf=0.001,
                        iou=0.7, max_det=300, augment=False, plots=True,
                        project=str(here / "runs"), name="recheck-test")
    result = {"checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
              "protocol": "official PCB-IND test split; class-aware detection",
              "precision": float(metrics.box.mp), "recall": float(metrics.box.mr),
              "mAP50": float(metrics.box.map50), "mAP50_95": float(metrics.box.map),
              "per_class": [{"id": int(c), "name": metrics.names[int(c)],
                             "test_boxes": int(metrics.nt_per_class[int(c)]),
                             "AP50": float(metrics.box.ap50[i]), "AP50_95": float(metrics.box.ap[i])}
                            for i, c in enumerate(metrics.box.ap_class_index)]}
    (metrics.save_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
