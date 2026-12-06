"""Reproduce the validation-selected multiview benchmark without retraining."""
import argparse
import hashlib
import json
from pathlib import Path
import cv2 as cv
import yaml
from refine_classifier import labels, evaluate
from multiview import PROTOCOLS, view_candidates, fuse, ensemble_candidates


if __name__ == '__main__':
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=here/'dataset/data.yaml')
    parser.add_argument('--model', type=Path, default=here/'multiview/model.onnx')
    parser.add_argument('--split', choices=['val', 'test'], default='test')
    parser.add_argument('--protocol', choices=list(PROTOCOLS), default='horizontal')
    parser.add_argument('--resize', type=int, default=320, help='Resize before the 16-pixel validation border.')
    parser.add_argument('--ensemble', action='store_true', help='Use both saved checkpoints with fixed horizontal views at 320 and 416.')
    parser.add_argument('--classwise', action='store_true', help='Keep overlapping defect classes independent when fusing the two-model ensemble.')
    parser.add_argument('--select', action='store_true', help='Compare predefined protocols on validation only.')
    args = parser.parse_args()
    if args.classwise and not args.ensemble:
        parser.error('--classwise requires --ensemble.')
    if args.select and args.split != 'val': parser.error('--select requires --split val; never select on test.')
    if args.ensemble and (args.select or args.resize != 320 or args.protocol != 'horizontal'):
        parser.error('--ensemble uses the fixed 320/416 horizontal protocol; do not combine with selection or other inference settings.')
    if args.resize <= 0 or args.resize % 32:
        parser.error('--resize must be a positive multiple of 32 matching the exported model.')
    data = Path(yaml.safe_load(args.data.read_text())['path'])
    network = cv.dnn.readNetFromONNX(str(args.model)); cv.setNumThreads(2)
    protocols = PROTOCOLS if args.select else {args.protocol: PROTOCOLS[args.protocol]}
    if args.ensemble:
        second_model = here/'fine-tune/model.onnx'
        networks = [(network, 320), (cv.dnn.readNetFromONNX(str(second_model)), 416)]
        ensemble_name = 'classwise-ensemble' if args.classwise else 'ensemble'
        protocols = {ensemble_name: ['identity', 'lr']}
        if args.classwise:
            from classwise import classwise_ensemble_candidates
    samples = {name: [] for name in protocols}
    images = sorted((data/'images'/args.split).glob('*.jpg'))
    if not images: raise ValueError('No images found in the requested split: '+str(data))
    for index, path in enumerate(images, 1):
        image = cv.imread(str(path)); classes, truth = labels(data/'labels'/args.split/(path.stem+'.txt'))
        if args.ensemble:
            boxes, scores = (classwise_ensemble_candidates(image, networks) if args.classwise
                             else ensemble_candidates(image, networks))
            samples[ensemble_name].append({'boxes': boxes, 'scores': scores, 'classes': classes, 'truth': truth})
        else:
            needed = set(view for members in protocols.values() for view in members)
            views = {view: view_candidates(image, network, view, resize=args.resize) for view in needed}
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
    provenance = {'split': args.split, 'images': len(images), 'resize': args.resize,
                  'canvas': args.resize+32, 'protocols': list(protocols),
                  'validation_comparison': args.select, 'classwise_fusion': args.classwise,
                  'model_sha256': hashlib.sha256(args.model.read_bytes()).hexdigest()}
    if args.ensemble:
        provenance.update({'resizes': [320, 416], 'canvases': [352, 448],
                           'second_model_sha256': hashlib.sha256(second_model.read_bytes()).hexdigest()})
    (output/'run.json').write_text(json.dumps(provenance, indent=2)+'\n')
    print(json.dumps(result, indent=2))
