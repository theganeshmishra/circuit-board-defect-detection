"""Fine-tune the PCB-IND detector at higher resolution with class-balanced loss.

This stage trains and validates only. Test evaluation must wait until checkpoint
and inference settings have been selected using validation data.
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


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=here/'dataset/data.yaml')
    parser.add_argument('--initial', type=Path, default=here/'best.pt')
    parser.add_argument('--output', type=Path, default=here/'fine-tune/runs')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--size', type=int, default=416)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--resume', type=Path)
    args = parser.parse_args()
    config = yaml.safe_load(args.data.read_text())
    data = Path(config['path'])
    counts = {s: len(list((data/config[s]).glob('*.jpg'))) for s in ['train', 'val']}
    if counts != {'train': 3833, 'val': 478} or len(config['names']) != 8:
        raise ValueError('Expected the audited PCB-IND training and validation splits.')
    initial_hash = sha256(args.resume or args.initial)
    started = time.time()
    model = YOLO(str(args.resume or args.initial))

    def progress(trainer):
        if not trainer.csv.exists(): return
        rows = list(csv.DictReader(trainer.csv.open()))
        if not rows: return
        row = rows[-1]
        report = {'epoch': int(row['epoch']), 'planned_epochs': trainer.epochs,
                  'validation_mAP50': float(row['metrics/mAP50(B)']),
                  'validation_mAP50_95': float(row['metrics/mAP50-95(B)']),
                  'seconds': round(time.time()-started, 1), 'test_evaluated': False}
        (trainer.save_dir/'progress.json').write_text(json.dumps(report, indent=2)+'\n')
        print('EPOCH_STATUS', json.dumps(report), flush=True)

    model.add_callback('on_fit_epoch_end', progress)
    if args.resume:
        model.train(resume=True, device=args.device, workers=0)
    else:
        model.train(data=str(args.data.resolve()), resume=False, epochs=args.epochs,
                    imgsz=args.size, batch=args.batch, device=args.device, workers=0,
                    seed=42, optimizer='AdamW', lr0=.0002, lrf=.05, cos_lr=True,
                    momentum=.9, warmup_epochs=1, warmup_bias_lr=.001,
                    weight_decay=.0005, cls_pw=.5,
                    hsv_h=.01, hsv_s=.15, hsv_v=.2, translate=.05, scale=.15,
                    fliplr=.5, flipud=.5, degrees=0, mosaic=0, close_mosaic=0,
                    mixup=0, patience=6, amp=False, cache=False, plots=True,
                    project=str(args.output.resolve()), name='train')
    checkpoint = Path(model.trainer.best)
    history = list(csv.DictReader(model.trainer.csv.open()))
    chosen = max(history, key=lambda row: float(row['metrics/mAP50-95(B)']))
    # Re-evaluate the saved, stripped checkpoint on validation, matching the
    # published checkpoint format rather than relying on training EMA metrics.
    scores = YOLO(str(checkpoint)).val(data=str(args.data.resolve()), split='val',
        imgsz=args.size, batch=args.batch, device=args.device, workers=0,
        conf=.001, iou=.7, max_det=300, augment=False, plots=True,
        project=str(args.output.resolve()), name='selected-validation')
    result = {'model': 'YOLOv8n fine-tuned from the group PCB-IND checkpoint',
              'initial_checkpoint_sha256': initial_hash, 'checkpoint_sha256': sha256(checkpoint),
              'checkpoint': str(checkpoint.resolve()), 'train_validation_images': counts,
              'epochs_completed': len(history), 'selected_epoch': int(chosen['epoch']),
              'training_input_size': args.size, 'validation_canvas': args.size+32,
              'selection': 'maximum validation mAP50-95; test not evaluated',
              'class_balance': 'inverse training-label frequency raised to power 0.5, normalized to mean one',
              'validation': {'mAP50': float(scores.box.map50), 'mAP50_95': float(scores.box.map),
                  'precision': float(scores.box.mp), 'recall': float(scores.box.mr),
                  'per_class': [{'id': int(c), 'name': scores.names[int(c)],
                                 'AP50': float(scores.box.ap50[i]), 'AP50_95': float(scores.box.ap[i])}
                                for i, c in enumerate(scores.box.ap_class_index)]},
              'test_evaluated': False, 'seconds': round(time.time()-started, 1),
              'environment': {'python': platform.python_version(), 'torch': torch.__version__,
                              'ultralytics': ultralytics.__version__, 'device': args.device}}
    (model.trainer.save_dir/'result.json').write_text(json.dumps(result, indent=2)+'\n')
    print('VALIDATION_RESULT', json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
