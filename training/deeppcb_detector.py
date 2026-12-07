"""OpenCV inference and NumPy AP for the group's six-class DeepPCB model.

Matching and 101-point AP follow the Ultralytics evaluation convention.
"""
import cv2 as cv
import numpy as np

NAMES = ['open', 'short', 'mousebite', 'spur', 'copper', 'pin-hole']
IOU_LEVELS = np.linspace(.5, .95, 10, dtype=np.float32)


def reference_statistics(box_counts):
    """Summarize false alarms on the dataset's defect-free reference images."""
    counts = np.asarray(box_counts, dtype=int)
    if counts.ndim != 1 or not len(counts) or (counts < 0).any():
        raise ValueError('Expected nonnegative box counts for at least one reference image.')
    return {'images': len(counts), 'confidence': .25,
            'images_with_alarms': int((counts > 0).sum()),
            'false_alarm_image_rate': float((counts > 0).mean()),
            'predicted_boxes': int(counts.sum())}


def box_iou(a, b):
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    intersection = np.maximum(0, np.minimum(a[:, None, 2:], b[None, :, 2:])-
                              np.maximum(a[:, None, :2], b[None, :, :2])).prod(2)
    union = (a[:, 2:]-a[:, :2]).prod(1)[:, None]+(b[:, 2:]-b[:, :2]).prod(1)[None]-intersection
    return intersection/(union+1e-7)


def predict(gray, net, confidence=.001):
    if gray.shape != (640, 640):
        raise ValueError('Expected a 640 x 640 DeepPCB image.')
    image = cv.copyMakeBorder(cv.cvtColor(gray, cv.COLOR_GRAY2RGB), 16, 16, 16, 16,
                             cv.BORDER_CONSTANT, value=(114, 114, 114))
    net.setInput(cv.dnn.blobFromImage(image, 1/255., (672, 672)))
    raw = net.forward()[0].T
    boxes = np.column_stack((raw[:, :2]-raw[:, 2:4]/2, raw[:, :2]+raw[:, 2:4]/2))-16
    xywh = np.column_stack((boxes[:, :2], boxes[:, 2:]-boxes[:, :2]))
    detections = []
    for category in range(6):
        members = np.flatnonzero(raw[:, 4+category] > confidence)
        if not len(members):
            continue
        keep = np.asarray(cv.dnn.NMSBoxes(xywh[members].tolist(), raw[members, 4+category].tolist(),
                                         confidence, .7), int).reshape(-1)
        detections.extend([*boxes[i], raw[i, 4+category], category] for i in members[keep])
    detections = np.asarray(detections, np.float32).reshape(-1, 6)
    return detections[np.argsort(-detections[:, 4], kind='stable')[:300]]


def match_detections(predictions, truth, classes):
    correct = np.zeros((len(predictions), 10), bool)
    if not len(predictions) or not len(truth):
        return correct
    iou = box_iou(truth, predictions[:, :4])*(classes[:, None] == predictions[:, 5])
    used = np.zeros((len(truth), 10), bool)
    for index in np.flatnonzero((iou >= .5).any(0)):
        available = np.where(used, 0, iou[:, index, None])
        best = available.argmax(0)
        correct[index] = available[best, np.arange(10)] >= IOU_LEVELS
        used[best, np.arange(10)] |= correct[index]
    return correct


def average_precision(correct, confidence, predicted_classes, target_classes):
    order = np.argsort(-confidence)
    correct, predicted_classes = correct[order], predicted_classes[order]
    ap = np.zeros((6, 10))
    x = np.linspace(0, 1, 101)
    for category in range(6):
        selected = predicted_classes == category
        count = int((target_classes == category).sum())
        if not count or not selected.any():
            continue
        tp = correct[selected].cumsum(0)
        recall = tp/count
        precision = tp/np.arange(1, len(tp)+1)[:, None]
        for level in range(10):
            r = np.r_[0., recall[:, level], recall[-1, level], 1.]
            p = np.r_[1., precision[:, level], 0., 0.]
            envelope = np.maximum.accumulate(p[::-1])[::-1]
            curve = np.interp(x, r, envelope)
            ap[category, level] = np.sum(np.diff(x)*(curve[:-1]+curve[1:])/2)
    return ap
