"""Evaluate the official test set or run a separate all-image diagnostic."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile
import cv2 as cv
import numpy as np
from deeppcb_detector import NAMES, predict, match_detections, average_precision, reference_statistics


def read_samples(archive, prefix, split):
    if split not in ['test', 'all']:
        raise ValueError('Choose test or all.')
    files = ['test.txt'] if split == 'test' else ['trainval.txt', 'test.txt']
    samples = []
    for filename in files:
        rows = [line.split() for line in archive.read(prefix+filename).decode().splitlines() if line.strip()]
        if len(rows) != (500 if filename == 'test.txt' else 1000):
            raise ValueError('The official split sizes must remain 1000 development and 500 test.')
        samples.extend(rows)
    expected = 500 if split == 'test' else 1500
    if len(samples) != expected or len({sample[0] for sample in samples}) != expected:
        raise ValueError('Unexpected image count or overlapping dataset splits.')
    return sorted(samples, key=lambda sample: Path(sample[0]).stem)


if __name__ == '__main__':
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=here/'deeppcb/model.onnx')
    parser.add_argument('--archive', type=Path, default=here.parent/'DeepPCB-data.zip')
    parser.add_argument('--split', choices=['test', 'all'], default='test',
                        help='All is a diagnostic containing training and validation images.')
    parser.add_argument('--include-references', action='store_true',
                        help='Also run the model on the normal image in every selected pair.')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.output is None:
        filename = 'deeppcb-evaluation.json' if args.split == 'test' else 'deeppcb-all-images-diagnostic.json'
        if args.include_references:
            filename = f'deeppcb-{args.split}-pairs-diagnostic.json'
        args.output = Path(filename)
    revision = '08e98c4db5922613fb97176eb3d6497d48260cb1'
    if not args.archive.exists():
        partial = args.archive.with_suffix('.download')
        urlretrieve(f'https://codeload.github.com/tangsanli5201/DeepPCB/zip/{revision}', partial)
        partial.replace(args.archive)
    prefix = f'DeepPCB-{revision}/PCBData/'
    cv.setNumThreads(2)
    net = cv.dnn.readNetFromONNX(str(args.model))
    hits, confidence, predicted, targets = [], [], [], []
    reference_counts = []
    with ZipFile(args.archive) as archive:
        samples = read_samples(archive, prefix, args.split)
        for index, (image, label) in enumerate(samples, 1):
            tested = cv.imdecode(np.frombuffer(archive.read(prefix+image[:-4]+'_test.jpg'), np.uint8), cv.IMREAD_GRAYSCALE)
            rows = np.asarray([list(map(int, line.split())) for line in archive.read(prefix+label).decode().splitlines()
                               if line.strip()], np.int32).reshape(-1, 5)
            truth, classes = rows[:, :4], rows[:, 4]-1
            detections = predict(tested, net)
            hits.extend(match_detections(detections, truth, classes))
            confidence.extend(detections[:, 4]); predicted.extend(detections[:, 5]); targets.extend(classes)
            if args.include_references:
                reference = cv.imdecode(np.frombuffer(archive.read(prefix+image[:-4]+'_temp.jpg'), np.uint8), cv.IMREAD_GRAYSCALE)
                reference_counts.append(len(predict(reference, net, .25)))
            if index % 100 == 0:
                multiplier = 2 if args.include_references else 1
                print('Processed', index*multiplier, 'of', len(samples)*multiplier, 'image files', flush=True)
    targets = np.asarray(targets)
    ap = average_precision(np.asarray(hits).reshape(-1, 10), np.asarray(confidence), np.asarray(predicted), targets)
    result = {'split': args.split, 'evaluated_images': len(samples), 'evaluated_boxes': len(targets),
              'mAP50': float(ap[:, 0].mean()), 'mAP50_95': float(ap.mean()),
              'model_sha256': hashlib.sha256(args.model.read_bytes()).hexdigest(),
              'per_class': [{'id': i, 'name': name,
                             ('test_boxes' if args.split == 'test' else 'diagnostic_boxes'): int((targets == i).sum()),
                             'AP50': float(ap[i, 0]), 'AP50_95': float(ap[i].mean())} for i, name in enumerate(NAMES)]}
    if args.split == 'test':
        result.update(test_images=500, test_boxes=len(targets), contains_training_images=False, test_reused=True)
    else:
        result.update(contains_training_images=True, official_test_subset_reused=True,
                      exposure_counts={'training': 800, 'validation': 200, 'official_test': 500},
                      scope='All-image diagnostic includes training and validation data; not a held-out test score.')
    result['processed_image_files'] = len(samples)+len(reference_counts)
    result['defective_images_evaluated'] = len(samples)
    if args.include_references:
        result['normal_reference_diagnostics'] = reference_statistics(reference_counts)
        result['defective_images_mAP50'] = result.pop('mAP50')
        result['defective_images_mAP50_95'] = result.pop('mAP50_95')
        result['defective_image_per_class'] = result.pop('per_class')
        result['defective_annotated_boxes'] = result.pop('evaluated_boxes')
        result.pop('evaluated_images')
        result['metric_scope'] = 'AP applies to defective images only. Normal references use a separate false-alarm check at confidence 0.25. Paired files are not independent board designs.'
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))
