"""Reproduce the frozen PKU single-view and uniform-augmentation comparison."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.utils.files import increment_path
import yaml
from reference_tta import metric_record


if __name__ == '__main__':
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=here/'reference-data')
    parser.add_argument('--checkpoint', type=Path, default=here/'yolo-comparison/best.pt')
    parser.add_argument('--output', type=Path, default=here/'tta/runs/uniform-reproduction')
    parser.add_argument('--validation-only', action='store_true')
    args = parser.parse_args()
    counts = {s: len(list((args.data/'images'/s).glob('*.png'))) for s in ['train', 'val', 'test']}
    if counts != {'train': 451, 'val': 27, 'test': 100}:
        raise ValueError('Expected the audited PKU splits.')
    output = increment_path(args.output, mkdir=True)
    config = output/'dataset.yaml'
    config.write_text(yaml.safe_dump({'path': str(args.data.resolve()),
        'train': 'images/train', 'val': 'images/val', 'test': 'images/test',
        'names': ['open', 'short', 'mousebite', 'spur', 'copper', 'pin-hole']}))

    def evaluate(split, augment, name):
        return metric_record(YOLO(str(args.checkpoint)).val(data=str(config.resolve()),
            split=split, imgsz=960, batch=4, device='cpu', workers=0,
            conf=.001, iou=.7, max_det=300, augment=augment, plots=False,
            project=str(output.resolve()), name=name))

    baseline = evaluate('val', False, 'baseline-validation')
    augmented = evaluate('val', True, 'augmented-validation')
    result = {'checkpoint_sha256': hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
              'baseline_validation': baseline, 'augmented_validation': augmented,
              'selected': all(augmented[k] > baseline[k] for k in ['mAP50', 'mAP50_95']),
              'test_evaluated': False, 'split_images': counts,
              'environment': {'python': platform.python_version(), 'torch': torch.__version__,
                              'ultralytics': ultralytics.__version__, 'device': 'cpu'}}
    (output/'result.json').write_text(json.dumps(result, indent=2)+'\n')
    if result['selected'] and not args.validation_only:
        result['test'] = evaluate('test', True, 'reused-test')
        result.update(test_evaluated=True, test_reused=True, test_images=100,
                      target_reached=result['test']['mAP50'] >= .9)
        (output/'result.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))
    print('RESULT_FILE', output/'result.json')
