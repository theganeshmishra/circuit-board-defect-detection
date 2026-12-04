"""OpenCV-only multiview inference and confidence-weighted box fusion."""
import cv2 as cv
import numpy as np

PROTOCOLS = {
    'identity': ['identity'],
    'horizontal': ['identity', 'lr'],
    'flips': ['identity', 'lr', 'ud'],
    'rotations': ['identity', 'r90', 'r180', 'r270'],
    'dihedral': ['identity', 'lr', 'ud', 'r180', 'r90', 'r270', 'r90lr', 'r270lr'],
}


def transform(image, view):
    if view == 'lr': return np.fliplr(image).copy()
    if view == 'ud': return np.flipud(image).copy()
    turns = {'r90': 1, 'r180': 2, 'r270': 3, 'r90lr': 1, 'r270lr': 3}.get(view, 0)
    result = np.rot90(image, turns)
    if view.endswith('lr'): result = np.fliplr(result)
    return result.copy()


def inverse_boxes(boxes, view):
    points = boxes[:, [0, 1, 2, 1, 2, 3, 0, 3]].reshape(-1, 4, 2).copy()
    if view in ['lr', 'r90lr', 'r270lr']: points[:, :, 0] = 300-points[:, :, 0]
    if view == 'ud': points[:, :, 1] = 300-points[:, :, 1]
    turns = {'r90': 1, 'r180': 2, 'r270': 3, 'r90lr': 1, 'r270lr': 3}.get(view, 0)
    x, y = points[:, :, 0].copy(), points[:, :, 1].copy()
    if turns == 1: points[:, :, 0], points[:, :, 1] = 300-y, x
    if turns == 2: points[:, :, 0], points[:, :, 1] = 300-x, 300-y
    if turns == 3: points[:, :, 0], points[:, :, 1] = y, 300-x
    return np.concatenate((points.min(1), points.max(1)), axis=1)


def view_candidates(image, network, view, resize=320):
    if image is None or image.shape != (300, 300, 3):
        raise ValueError('Expected a 300 x 300 colour PCB-IND crop.')
    if resize <= 0 or resize % 32:
        raise ValueError('The detector resize must be a positive multiple of 32.')
    image = transform(image, view)
    canvas = resize+32
    padded = cv.copyMakeBorder(cv.resize(image, (resize, resize)), 16, 16, 16, 16,
                              cv.BORDER_CONSTANT, value=(114, 114, 114))
    network.setInput(cv.dnn.blobFromImage(padded, 1/255., (canvas, canvas), swapRB=True))
    raw = network.forward()[0].T
    if raw.shape[1] != 12: raise ValueError('Expected an eight-class detector exported for this canvas size.')
    scores = raw[:, 4:]
    accepted = scores.max(1) > .001
    raw, scores = raw[accepted], scores[accepted]
    if not len(raw): return np.empty((0, 4), np.float32), np.empty((0, 8), np.float32)
    boxes = (np.column_stack((raw[:, :2]-raw[:, 2:4]/2, raw[:, :2]+raw[:, 2:4]/2))-16)*300/resize
    xywh = np.column_stack((boxes[:, :2], boxes[:, 2:]-boxes[:, :2]))
    keep = np.asarray(cv.dnn.NMSBoxes(xywh.tolist(), scores.max(1).tolist(), .001, .7), int).reshape(-1)
    keep = keep[np.argsort(-scores[keep].max(1), kind='stable')][:300]
    return inverse_boxes(boxes[keep], view), scores[keep]


def overlap_one(box, boxes):
    intersection = np.maximum(0, np.minimum(box[2:], boxes[:, 2:])-np.maximum(box[:2], boxes[:, :2])).prod(1)
    union = np.maximum(0, box[2:]-box[:2]).prod()+np.maximum(0, boxes[:, 2:]-boxes[:, :2]).prod(1)-intersection
    return intersection/np.maximum(union, 1e-9)


def fuse(candidates):
    rows = [(float(score.max()), view, box, score) for view, (boxes, scores) in enumerate(candidates)
            for box, score in zip(boxes, scores)]
    clusters = []
    for weight, view, box, score in sorted(rows, key=lambda row: -row[0]):
        if clusters:
            ious = overlap_one(box, np.stack([c['box'] for c in clusters]))
            matches = np.flatnonzero(ious >= .55)
        else: matches = []
        eligible = [int(i) for i in matches if view not in clusters[int(i)]['views']]
        if eligible:
            chosen = max(eligible, key=lambda i: ious[i]); c = clusters[chosen]
            c['box'] = (c['box']*c['weight']+box*weight)/(c['weight']+weight)
            c['weight'] += weight; c['scores'] += score; c['views'].add(view)
        elif not len(matches):
            clusters.append({'box': box.copy(), 'weight': weight, 'scores': score.copy(), 'views': {view}})
    if not clusters: return np.empty((0, 4), np.float32), np.empty((0, 8), np.float32)
    return np.stack([c['box'] for c in clusters]), np.stack([c['scores']/len(candidates) for c in clusters])


def final_detections(boxes, scores, confidence=.25):
    result = []
    xywh = np.column_stack((boxes[:, :2], boxes[:, 2:]-boxes[:, :2]))
    for category in range(8):
        members = np.flatnonzero(scores[:, category] > .001)
        if not len(members): continue
        keep = np.asarray(cv.dnn.NMSBoxes(xywh[members].tolist(), scores[members, category].tolist(), .001, .7), int).reshape(-1)
        for i in members[keep]: result.append([*boxes[i], scores[i, category], category])
    result = np.asarray(result, np.float32).reshape(-1, 6)
    if not len(result): return result
    result = result[np.argsort(-result[:, 4], kind='stable')][:300]
    return result[result[:, 4] >= confidence]


def predict_multiview(image, network, protocol='horizontal', confidence=.25, resize=320):
    candidates = [view_candidates(image, network, view, resize=resize) for view in PROTOCOLS[protocol]]
    return final_detections(*fuse(candidates), confidence=confidence)


def ensemble_candidates(image, networks):
    """Combine equal-weight identity and horizontal views from each detector."""
    if not networks: raise ValueError('At least one detector is required.')
    return fuse([view_candidates(image, net, view, resize=resize)
                 for net, resize in networks for view in ['identity', 'lr']])


def predict_ensemble(image, networks, confidence=.25):
    return final_detections(*ensemble_candidates(image, networks), confidence=confidence)


if __name__ == '__main__':
    import argparse
    from pathlib import Path
    from predict_onnx import draw_predictions
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path)
    parser.add_argument('--model', type=Path, default=Path(__file__).parent/'multiview/model.onnx')
    parser.add_argument('--output', type=Path, default=Path('prediction.png'))
    parser.add_argument('--resize', type=int, default=320, help='Must match the exported model: canvas is resize+32.')
    parser.add_argument('--protocol', choices=list(PROTOCOLS), default='horizontal')
    args = parser.parse_args(); cv.setNumThreads(2)
    image = cv.imread(str(args.image))
    predictions = predict_multiview(image, cv.dnn.readNetFromONNX(str(args.model)),
                                    protocol=args.protocol, resize=args.resize)
    if not cv.imwrite(str(args.output), draw_predictions(image, predictions)):
        raise OSError('Could not save '+str(args.output))
    print(predictions)
