"""Reproduce a frozen detector profile on the official PCB-IND val or test split."""
import argparse
import hashlib
import json
from pathlib import Path
import cv2 as cv
import yaml
from configured_detector import load_profile, configured_candidates
from refine_classifier import labels, evaluate


if __name__ == '__main__':
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=here/'dataset/data.yaml')
    parser.add_argument('--profile', type=Path, default=here/'larger/deployment.json')
    parser.add_argument('--split', choices=['val', 'test'], default='test')
    args = parser.parse_args()
    config = yaml.safe_load(args.data.read_text())
    data = Path(config['path'])
    if not data.is_absolute(): data = args.data.resolve().parent/data
    images = sorted((data/'images'/args.split).glob('*.jpg'))
    if not images: raise ValueError('No images found for the requested split.')
    profile, networks = load_profile(args.profile)
    cv.setNumThreads(2)
    samples = []
    for i, path in enumerate(images, 1):
        classes, truth = labels(data/'labels'/args.split/(path.stem+'.txt'))
        boxes, scores = configured_candidates(cv.imread(str(path)), networks, profile['fusion'] == 'classwise')
        samples.append({'boxes': boxes, 'scores': scores, 'classes': classes, 'truth': truth})
        if i % 100 == 0: print(args.split, i, 'images', flush=True)
    result = {'metrics': evaluate(samples), 'split': args.split, 'images': len(images),
              'profile_sha256': hashlib.sha256(args.profile.read_bytes()).hexdigest(),
              'profile': profile}
    output = here/'larger/runs'/('profile-'+args.split)
    suffix = 1
    while output.exists():
        suffix += 1; output = here/'larger/runs'/('profile-'+args.split+str(suffix))
    output.mkdir(parents=True)
    (output/'result.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))
    print('RESULT_FILE', output/'result.json')
