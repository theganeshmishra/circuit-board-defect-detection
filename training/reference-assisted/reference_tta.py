"""Evaluate validation-selected class-specific augmentation on paired PKU inputs."""
import argparse
from functools import partial
import hashlib
import json
from pathlib import Path
import platform

import torch
import ultralytics
import yaml
from ultralytics import YOLO
from ultralytics.models.yolo.detect.val import DetectionValidator
from ultralytics.utils.files import increment_path


def choose_augmented_classes(comparison):
    baseline = {row['id']: row for row in comparison['baseline_validation']['per_class']}
    return [row['id'] for row in comparison['augmented_validation']['per_class']
            if all(row[key] > baseline[row['id']][key] for key in ['AP50', 'AP50_95'])]


def mix_predictions(baseline, augmented, classes, maximum=300):
    selected = torch.as_tensor(classes, device=baseline['cls'].device, dtype=baseline['cls'].dtype)
    keep_base = ~torch.isin(baseline['cls'], selected)
    keep_augmented = torch.isin(augmented['cls'], selected)
    result = {key: torch.cat((baseline[key][keep_base], augmented[key][keep_augmented]))
              for key in baseline}
    order = result['conf'].argsort(descending=True, stable=True)[:maximum]
    return {key: value[order] for key, value in result.items()}


class AdaptiveDetectionValidator(DetectionValidator):
    def __init__(self, *args, augmented_classes, **kwargs):
        super().__init__(*args, **kwargs)
        self.augmented_classes = augmented_classes

    def get_model(self, model, trainer=None):
        self.single_view_model = super().get_model(model, trainer)
        return self.single_view_model

    def preprocess(self, batch):
        batch = super().preprocess(batch)
        self.current_images = batch['img']
        return batch

    def postprocess(self, predictions):
        augmented = super().postprocess(predictions)
        baseline = super().postprocess(self.single_view_model(self.current_images, augment=False))
        return [mix_predictions(base, extra, self.augmented_classes, self.args.max_det)
                for base, extra in zip(baseline, augmented)]


def metric_record(scores):
    return {'mAP50': float(scores.box.map50), 'mAP50_95': float(scores.box.map),
            'precision': float(scores.box.mp), 'recall': float(scores.box.mr),
            'per_class': [{'id': int(c), 'name': scores.names[int(c)],
                          'AP50': float(scores.box.ap50[i]), 'AP50_95': float(scores.box.ap[i]),
                          'boxes': int(scores.nt_per_class[int(c)])}
                         for i, c in enumerate(scores.box.ap_class_index)]}


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=here/'reference-data')
    parser.add_argument('--checkpoint', type=Path, default=here/'yolo-comparison/best.pt')
    parser.add_argument('--comparison', type=Path, default=here/'tta/result.json')
    parser.add_argument('--output', type=Path, default=here/'tta/runs/class-adaptive')
    args = parser.parse_args()
    counts = {s: len(list((args.data/'images'/s).glob('*.png'))) for s in ['train', 'val', 'test']}
    if counts != {'train': 451, 'val': 27, 'test': 100}:
        raise ValueError('Expected the original audited reference-assisted PKU splits.')
    comparison = json.loads(args.comparison.read_text())
    checkpoint_hash = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    if checkpoint_hash != comparison['checkpoint_sha256']:
        raise ValueError('Validation selection must use the same frozen checkpoint.')
    classes = choose_augmented_classes(comparison)
    output = increment_path(args.output, mkdir=True)
    config = output/'dataset.yaml'
    config.write_text(yaml.safe_dump({'path': str(args.data.resolve()),
        'train': 'images/train', 'val': 'images/val', 'test': 'images/test',
        'names': ['open', 'short', 'mousebite', 'spur', 'copper', 'pin-hole']}))
    factory = partial(AdaptiveDetectionValidator, augmented_classes=classes)

    def evaluate(split):
        scores = YOLO(str(args.checkpoint)).val(validator=factory, data=str(config.resolve()),
            split=split, imgsz=960, batch=4, device='cpu', workers=0,
            conf=.001, iou=.7, max_det=300, augment=True, plots=False,
            project=str(output.resolve()), name=split)
        return metric_record(scores)

    baseline = comparison['baseline_validation']
    validation = evaluate('val')
    result = {'checkpoint_sha256': checkpoint_hash, 'augmented_class_ids': classes,
              'class_selection': 'Both class AP50 and AP50-95 must improve on validation.',
              'baseline_validation': baseline, 'validation': validation,
              'selected': all(validation[k] > baseline[k] for k in ['mAP50', 'mAP50_95']),
              'split_images': counts, 'test_evaluated': False,
              'scope': 'Subsequent exploratory comparison; the test benchmark was already examined for baseline and uniform augmentation.',
              'environment': {'python': platform.python_version(), 'torch': torch.__version__,
                              'ultralytics': ultralytics.__version__, 'device': 'cpu'}}
    (output/'result.json').write_text(json.dumps(result, indent=2)+'\n')
    print('VALIDATION_SELECTION', json.dumps(result), flush=True)
    if result['selected']:
        result['test'] = evaluate('test')
        result['test_evaluated'] = True
        result['test_reused'] = True
        result['target_reached'] = result['test']['mAP50'] >= .9
        (output/'result.json').write_text(json.dumps(result, indent=2)+'\n')
        print('REUSED_TEST', json.dumps(result['test']), flush=True)
    print('RESULT_FILE', output/'result.json', flush=True)


if __name__ == '__main__':
    main()
