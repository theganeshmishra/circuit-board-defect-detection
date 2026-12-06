"""Run a frozen validation-selected detector profile using OpenCV and NumPy."""
import argparse
import hashlib
import json
from pathlib import Path
import cv2 as cv
from multiview import PROTOCOLS, view_candidates, fuse, final_detections
from classwise import classwise_candidates, classwise_fusion
from predict_onnx import draw_predictions


def load_profile(path):
    path = Path(path)
    profile = json.loads(path.read_text())
    if profile['fusion'] not in ['shared', 'classwise'] or not profile['models']:
        raise ValueError('Expected a nonempty shared or classwise detector profile.')
    networks = []
    for item in profile['models']:
        model = path.parent/item['path']
        if hashlib.sha256(model.read_bytes()).hexdigest() != item['sha256']:
            raise ValueError('Model file differs from the frozen profile: '+str(model))
        resize, views = item['resize'], item['views']
        if resize <= 0 or resize % 32 or not views or any(v not in PROTOCOLS['dihedral'] for v in views):
            raise ValueError('Invalid resize or view list in the detector profile.')
        networks.append((cv.dnn.readNetFromONNX(str(model)), resize, views))
    return profile, networks


def configured_candidates(image, networks, classwise=False):
    if image is None or image.shape != (300, 300, 3):
        raise ValueError('Expected a 300 x 300 colour PCB-IND crop.')
    predictions = []
    for network, resize, views in networks:
        for view in views:
            predictions.append(classwise_candidates(image, network, resize, view) if classwise
                               else view_candidates(image, network, view, resize=resize))
    if not predictions:
        raise ValueError('At least one detector view is required.')
    return classwise_fusion(predictions) if classwise else fuse(predictions)


def predict_configured(image, networks, classwise=False, confidence=.25):
    return final_detections(*configured_candidates(image, networks, classwise), confidence=confidence)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path)
    parser.add_argument('--profile', type=Path, default=Path(__file__).parent/'larger/deployment.json')
    parser.add_argument('--output', type=Path, default=Path('prediction.png'))
    parser.add_argument('--confidence', type=float, default=.25)
    args = parser.parse_args()
    if not 0 <= args.confidence <= 1:
        parser.error('--confidence must be between 0 and 1.')
    cv.setNumThreads(2)
    profile, networks = load_profile(args.profile)
    image = cv.imread(str(args.image))
    predictions = predict_configured(image, networks, profile['fusion'] == 'classwise', args.confidence)
    if not cv.imwrite(str(args.output), draw_predictions(image, predictions)):
        raise OSError('Could not save '+str(args.output))
    print(predictions)
