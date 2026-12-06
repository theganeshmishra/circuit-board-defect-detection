"""Train a larger PCB-IND detector using train/validation only.

The published detector is retained until a candidate passes the recorded
validation rule. This script never evaluates the test split.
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

NAMES = ['mouse_bite', 'missing_copper', 'scratch', 'spurious_copper',
         'copper_burr', 'stain', 'short', 'open']


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=here/'dataset/data.yaml')
    parser.add_argument('--initial', default='yolov8s.pt')
    parser.add_argument('--output', type=Path, default=here/'larger/runs')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--size', type=int, default=320)
    parser.add_argument('--resume', type=Path)
    args = parser.parse_args()
    config = yaml.safe_load(args.data.read_text())
    data = Path(config['path'])
    if not data.is_absolute(): data = args.data.resolve().parent/data
    names = config['names']
    if isinstance(names, dict): names = [names[i] for i in range(len(names))]
    counts = {split: len(list((data/config[split]).glob('*.jpg'))) for split in ['train', 'val']}
    if counts != {'train': 3833, 'val': 478} or names != NAMES:
        raise ValueError('Expected the audited official PCB-IND train/validation splits and native class order.')
    model = YOLO(str(args.resume or args.initial))
    initial_hash = digest(model.ckpt_path)
    started = time.time()

    def progress(trainer):
        with trainer.csv.open() as stream: rows = list(csv.DictReader(stream))
        if not rows: return
        row = rows[-1]
        status = {'epoch': int(row['epoch']), 'planned_epochs': trainer.epochs,
                  'validation_mAP50': float(row['metrics/mAP50(B)']),
                  'validation_mAP50_95': float(row['metrics/mAP50-95(B)']),
                  'wall_seconds': round(time.time()-started, 1), 'test_evaluated': False}
        (trainer.save_dir/'progress.json').write_text(json.dumps(status, indent=2)+'\n')
        print('EPOCH_STATUS', json.dumps(status), flush=True)

    model.add_callback('on_fit_epoch_end', progress)
    if args.resume:
        model.train(resume=True, device=args.device, workers=0)
    else:
        model.train(data=str(args.data.resolve()), epochs=args.epochs, imgsz=args.size,
                    batch=args.batch, device=args.device, workers=0, seed=42,
                    optimizer='AdamW', lr0=.0015, lrf=.01, cos_lr=True,
                    warmup_epochs=3, warmup_bias_lr=.001, weight_decay=.0005,
                    cls_pw=.5, hsv_h=.01, hsv_s=.2, hsv_v=.2,
                    translate=.05, scale=.2, fliplr=.5, flipud=.5, degrees=0,
                    mosaic=0, mixup=0, close_mosaic=0, patience=15,
                    amp=False, cache=False, plots=True,
                    project=str(args.output.resolve()), name='train')
    checkpoint = Path(model.trainer.best)
    with model.trainer.csv.open() as stream: history = list(csv.DictReader(stream))
    selected = max(history, key=lambda row: float(row['metrics/mAP50-95(B)']))
    resize = int(model.trainer.args.imgsz)
    scores = YOLO(str(checkpoint)).val(data=str(args.data.resolve()), split='val',
        imgsz=resize, batch=args.batch, device=args.device, workers=0,
        conf=.001, iou=.7, max_det=300, plots=True,
        project=str(args.output.resolve()), name='selected-validation')
    result = {'model': 'YOLOv8s eight-class PCB-IND detector',
              'initialization': 'general COCO pretrained checkpoint' if not args.resume else 'resumed checkpoint',
              'initial_checkpoint_sha256': initial_hash, 'checkpoint_sha256': digest(checkpoint),
              'checkpoint': str(checkpoint.resolve()), 'train_validation_images': counts,
              'epochs_completed': len(history), 'selected_epoch': int(selected['epoch']),
              'training_resize': resize, 'validation_canvas': resize+32,
              'selection': 'maximum validation mAP50-95; no test evaluation',
              'validation': {'mAP50': float(scores.box.map50), 'mAP50_95': float(scores.box.map),
                             'precision': float(scores.box.mp), 'recall': float(scores.box.mr),
                             'per_class': [{'id': int(c), 'name': scores.names[int(c)],
                                            'AP50': float(scores.box.ap50[i]), 'AP50_95': float(scores.box.ap[i])}
                                           for i, c in enumerate(scores.box.ap_class_index)]},
              'test_evaluated': False, 'wall_seconds': round(time.time()-started, 1),
              'environment': {'python': platform.python_version(), 'torch': torch.__version__,
                              'ultralytics': ultralytics.__version__, 'device': args.device}}
    (model.trainer.save_dir/'result.json').write_text(json.dumps(result, indent=2)+'\n')
    print('VALIDATION_RESULT', json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
