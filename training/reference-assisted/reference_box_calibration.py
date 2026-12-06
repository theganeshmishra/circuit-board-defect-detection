"""Choose simple class-specific box scales on PKU validation, never test labels."""
import argparse
from functools import partial
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from ultralytics import YOLO
from ultralytics.utils.files import increment_path
from ultralytics.utils.metrics import DetMetrics
from reference_tta import AdaptiveDetectionValidator, choose_augmented_classes, metric_record

FACTORS = [.75, .9, 1., 1.1, 1.25, 1.5]


def scale_boxes(prediction, factors):
    result = {key: value.clone() for key, value in prediction.items()}
    scale = torch.as_tensor(factors, dtype=result['bboxes'].dtype,
                            device=result['bboxes'].device)[result['cls'].long()]
    changed = scale != 1
    boxes = result['bboxes'][changed]
    centre = (boxes[:, :2]+boxes[:, 2:])/2
    radius = (boxes[:, 2:]-boxes[:, :2])*scale[changed, None]/2
    result['bboxes'][changed] = torch.cat((centre-radius, centre+radius), dim=1)
    return result


class BoxCalibrationValidator(AdaptiveDetectionValidator):
    def __init__(self, *args, factors=None, capture=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.factors = factors or [1.]*6
        self.capture = capture
        self.cached_samples = []

    def postprocess(self, predictions):
        return [scale_boxes(pred, self.factors) for pred in super().postprocess(predictions)]

    def update_metrics(self, predictions, batch):
        if self.capture:
            for i, pred in enumerate(predictions):
                truth = self._prepare_batch(i, batch)
                self.cached_samples.append((
                    {key: value.detach().cpu().clone() for key, value in pred.items()},
                    {key: truth[key].detach().cpu().clone() for key in ['cls', 'bboxes']}))
        super().update_metrics(predictions, batch)


def cached_metrics(validator, factors):
    metrics = DetMetrics(names=validator.names)
    for i, (prediction, truth) in enumerate(validator.cached_samples):
        pred = scale_boxes(prediction, factors)
        classes = truth['cls'].numpy()
        metrics.update_stats({**validator._process_batch(pred, truth),
            'target_cls': classes, 'target_img': np.unique(classes),
            'conf': pred['conf'].numpy(), 'pred_cls': pred['cls'].numpy(),
            'im_name': 'validation-'+str(i)})
    metrics.process(plot=False)
    return metric_record(metrics)


def select_factors(comparisons, classes=6):
    baseline = {row['id']: row for row in comparisons['1.0']['per_class']}
    selected = [1.]*classes
    for category, base in baseline.items():
        options = []
        for factor, record in comparisons.items():
            row = next(row for row in record['per_class'] if row['id'] == category)
            if row['AP50'] >= base['AP50'] and row['AP50_95'] >= base['AP50_95']:
                options.append((float(factor), row))
        selected[category] = max(options, key=lambda pair:
            (pair[1]['AP50'], pair[1]['AP50_95'], -abs(pair[0]-1)))[0]
    return selected


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=here/'reference-data')
    parser.add_argument('--checkpoint', type=Path, default=here/'yolo-comparison/best.pt')
    parser.add_argument('--comparison', type=Path, default=here/'tta/result.json')
    parser.add_argument('--output', type=Path, default=here/'tta/runs/box-calibration')
    args = parser.parse_args()
    counts = {s: len(list((args.data/'images'/s).glob('*.png'))) for s in ['train', 'val', 'test']}
    if counts != {'train': 451, 'val': 27, 'test': 100}:
        raise ValueError('Expected the audited PKU splits.')
    comparison = json.loads(args.comparison.read_text())
    sha = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    if sha != comparison['checkpoint_sha256']:
        raise ValueError('Validation selection must use the same frozen checkpoint.')
    classes = choose_augmented_classes(comparison)
    output = increment_path(args.output, mkdir=True)
    config = output/'dataset.yaml'
    config.write_text(yaml.safe_dump({'path': str(args.data.resolve()),
        'train': 'images/train', 'val': 'images/val', 'test': 'images/test',
        'names': ['open', 'short', 'mousebite', 'spur', 'copper', 'pin-hole']}))
    captured = []

    def capture_factory(**kwargs):
        validator = BoxCalibrationValidator(augmented_classes=classes, capture=True, **kwargs)
        captured.append(validator)
        return validator

    common = dict(data=str(config.resolve()), imgsz=960, batch=4, device='cpu',
                  workers=0, conf=.001, iou=.7, max_det=300, augment=True,
                  plots=False, project=str(output.resolve()))
    live = metric_record(YOLO(str(args.checkpoint)).val(
        validator=capture_factory, split='val', name='validation-cache', **common))
    validator = captured[0]
    baseline = cached_metrics(validator, [1.]*6)
    differences = {key: abs(live[key]-baseline[key])
                   for key in ['mAP50', 'mAP50_95', 'precision', 'recall']}
    if max(differences.values()) > 1e-10:
        raise RuntimeError('Cached metrics must reproduce the live validator before calibration.')
    comparisons = {str(factor): cached_metrics(validator, [factor]*6) for factor in FACTORS}
    factors = select_factors(comparisons)
    validation = cached_metrics(validator, factors)
    result = {'checkpoint_sha256': sha, 'augmented_class_ids': classes,
              'factor_grid': FACTORS, 'factors': factors,
              'cached_baseline_absolute_difference': differences,
              'baseline_validation': baseline, 'validation_comparison': comparisons,
              'validation': validation, 'test_evaluated': False, 'split_images': counts,
              'selected': all(validation[key] > baseline[key] for key in ['mAP50', 'mAP50_95']),
              'scope': 'Subsequent exploratory comparison on the already examined PKU benchmark; no fresh independent confirmation.'}
    (output/'result.json').write_text(json.dumps(result, indent=2)+'\n')
    print('VALIDATION_SELECTION', json.dumps(result), flush=True)
    if result['selected']:
        factory = partial(BoxCalibrationValidator, augmented_classes=classes, factors=factors)
        result['test'] = metric_record(YOLO(str(args.checkpoint)).val(
            validator=factory, split='test', name='reused-test', **common))
        result.update(test_evaluated=True, test_reused=True,
                      target_reached=result['test']['mAP50'] >= .9)
        (output/'result.json').write_text(json.dumps(result, indent=2)+'\n')
        print('REUSED_TEST', json.dumps(result['test']), flush=True)
    print('RESULT_FILE', output/'result.json', flush=True)


if __name__ == '__main__':
    main()
