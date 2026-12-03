"""Reproduce the validation-selected multiview benchmark without retraining."""
import argparse
import json
from pathlib import Path
import cv2 as cv
import yaml
from refine_classifier import labels, evaluate
from multiview import PROTOCOLS, view_candidates, fuse


if __name__ == '__main__':
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=here/'dataset/data.yaml')
    parser.add_argument('--model', type=Path, default=here/'multiview/model.onnx')
    parser.add_argument('--split', choices=['val', 'test'], default='test')
    parser.add_argument('--protocol', choices=list(PROTOCOLS), default='horizontal')
    parser.add_argument('--select', action='store_true', help='Compare predefined protocols on validation only.')
    args = parser.parse_args()
    if args.select and args.split != 'val': parser.error('--select requires --split val; never select on test.')
    data = Path(yaml.safe_load(args.data.read_text())['path'])
    network = cv.dnn.readNetFromONNX(str(args.model)); cv.setNumThreads(2)
    protocols = PROTOCOLS if args.select else {args.protocol: PROTOCOLS[args.protocol]}
    samples = {name: [] for name in protocols}
    for index, path in enumerate(sorted((data/'images'/args.split).glob('*.jpg')), 1):
        image = cv.imread(str(path)); classes, truth = labels(data/'labels'/args.split/(path.stem+'.txt'))
        needed = set(view for members in protocols.values() for view in members)
        views = {view: view_candidates(image, network, view) for view in needed}
        for name, members in protocols.items():
            boxes, scores = fuse([views[view] for view in members])
            samples[name].append({'boxes': boxes, 'scores': scores, 'classes': classes, 'truth': truth})
        if index % 100 == 0: print(args.split, index, 'images', flush=True)
    result = {name: evaluate(values) for name, values in samples.items()}
    output = here/'multiview/runs'/args.split
    suffix = 1
    while output.exists():
        suffix += 1; output = here/'multiview/runs'/(args.split+str(suffix))
    output.mkdir(parents=True)
    (output/'result.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))
