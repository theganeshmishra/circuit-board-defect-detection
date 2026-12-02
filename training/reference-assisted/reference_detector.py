"""Reference-assisted PKU detector. A matching normal board image is required.

python reference_detector.py --test defective.jpg --reference normal.JPG \
    --weights model.pt --output prediction.jpg
"""
from pathlib import Path
import argparse
import cv2 as cv
import numpy as np
import torch
from torchvision.models import mobilenet_v3_small

NAMES = ['open', 'short', 'mousebite', 'spur', 'copper', 'background']

def prepare(tested, reference):
    tested = cv.cvtColor(tested, cv.COLOR_BGR2GRAY) if tested.ndim == 3 else tested
    reference = cv.cvtColor(reference, cv.COLOR_BGR2GRAY) if reference.ndim == 3 else reference
    if tested.shape != reference.shape:
        raise ValueError('Test and reference must be aligned and have the same dimensions.')
    difference = tested.astype(np.int16) - reference.astype(np.int16)
    extra = np.clip((difference - 5) * 12, 0, 255).astype(np.uint8)
    missing = np.clip((-difference - 5) * 12, 0, 255).astype(np.uint8)
    image = cv.merge((reference, extra, missing))
    h, w = image.shape[:2]
    scale = min(1, 1280 / max(h, w))
    return cv.resize(image, (round(w * scale), round(h * scale)), interpolation=cv.INTER_AREA)

def proposals(image):
    change = np.maximum(image[:, :, 1], image[:, :, 2])
    mask = (change > 30).astype(np.uint8)
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    _, regions, stats, _ = cv.connectedComponentsWithStats(mask)
    h, w = mask.shape
    return [(np.array([max(0, x-12), max(0, y-12), min(w, x+bw+12), min(h, y+bh+12)], float),
             float(change[regions == i].mean() / 255))
            for i, (x, y, bw, bh, area) in enumerate(stats[1:], 1) if area >= 4]

def crop(image, box, size):
    x1, y1, x2, y2 = box
    margin = max(x2-x1, y2-y1) * .25
    h, w = image.shape[:2]
    patch = image[max(0, int(y1-margin)):min(h, int(y2+margin)+1),
                  max(0, int(x1-margin)):min(w, int(x2+margin)+1)]
    return cv.resize(patch, (size, size))

def features(image, box):
    patch = crop(image, box, 64)
    _, dark = cv.threshold(patch[:, :, 0], 0, 1, cv.THRESH_BINARY_INV | cv.THRESH_OTSU)
    positive = (patch[:, :, 1] > 60).astype(np.uint8)
    negative = (patch[:, :, 2] > 60).astype(np.uint8)
    modified = (dark & (1-positive)) | negative
    def count(mask):
        _, _, stats, _ = cv.connectedComponentsWithStats(mask)
        return int((stats[1:, 4] >= 4).sum())
    ratio = float(positive.sum() / max(int(positive.sum()+negative.sum()), 1))
    topology = np.array([(count(modified)-count(dark))*5, ratio*10,
                         count(positive), count(negative)], np.float32)
    hog = cv.HOGDescriptor((64,64), (16,16), (8,8), (8,8), 9)
    return np.concatenate([hog.compute(patch[:, :, c]).ravel() for c in range(3)] + [topology]).astype(np.float32)

class Detector:
    def __init__(self, weights, device='cpu', padding_by_class=None):
        self.padding_by_class = padding_by_class
        self.device = torch.device(device)
        self.svm = str(weights).endswith('.xml')
        if self.svm:
            self.model = cv.ml.SVM_load(str(weights))
        else:
            self.model = mobilenet_v3_small(weights=None)
            self.model.classifier[-1] = torch.nn.Linear(self.model.classifier[-1].in_features, 6)
            self.model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
            self.model.to(self.device).eval()

    def predict(self, image):
        candidates = proposals(image)
        if not candidates:
            return []
        if self.svm:
            rows = np.array([features(image, box) for box, _ in candidates])
            classes = self.model.predict(rows)[1].ravel().astype(int)
            return [(box, int(cls), score) for (box, score), cls in zip(candidates, classes)]
        patches = [crop(image, box, 128)[:, :, ::-1].copy().transpose(2,0,1) for box, _ in candidates]
        batch = torch.from_numpy(np.array(patches))
        probabilities = []
        mean = torch.tensor([.485,.456,.406], device=self.device)[None,:,None,None]
        std = torch.tensor([.229,.224,.225], device=self.device)[None,:,None,None]
        with torch.no_grad():
            for start in range(0,len(batch),64):
                tensor = batch[start:start+64].to(self.device, dtype=torch.float32) / 255
                probabilities.append(self.model((tensor-mean)/std).softmax(1).cpu())
        probabilities = torch.cat(probabilities).numpy()
        results = []
        for (box, _), probability in zip(candidates, probabilities):
            category = int(probability.argmax())
            if category != 5:
                if self.padding_by_class is not None:
                    delta = self.padding_by_class[category] - 12
                    box = box + np.array([-delta,-delta,delta,delta])
                    h,w = image.shape[:2]
                    box = np.clip(box,[0,0,0,0],[w,h,w,h])
                results.append((box, category, float(probability[category])))
        return sorted(results, key=lambda p: -p[2])

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--test', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('prediction.jpg'))
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--calibration', type=Path, help='Validation-selected padding JSON')
    parser.add_argument('--confidence', type=float, default=.25)
    args = parser.parse_args()
    tested, reference = cv.imread(str(args.test)), cv.imread(str(args.reference))
    if tested is None or reference is None:
        raise ValueError('Unable to read both input images.')
    image = prepare(cv.imread(str(args.test), cv.IMREAD_GRAYSCALE),
                    cv.imread(str(args.reference), cv.IMREAD_GRAYSCALE))
    height, width = tested.shape[:2]
    factors = np.array([width/image.shape[1], height/image.shape[0]]*2)
    import json
    padding = json.loads(args.calibration.read_text())['padding_by_class'] if args.calibration else None
    for box, category, confidence in Detector(args.weights, args.device, padding).predict(image):
        if confidence < args.confidence:
            continue
        x1,y1,x2,y2 = np.rint(box*factors).astype(int)
        cv.rectangle(tested, (x1,y1), (x2,y2), (0,0,255), 3)
        cv.putText(tested, f'{NAMES[category]} {confidence:.2f}', (x1,max(20,y1-5)),
                   cv.FONT_HERSHEY_SIMPLEX, .7, (0,0,255), 2)
    if not cv.imwrite(str(args.output), tested):
        raise OSError(f'Unable to write {args.output}')
    print(f'Saved {args.output}')

if __name__ == '__main__':
    main()
