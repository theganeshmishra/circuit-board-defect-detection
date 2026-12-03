"""Run the group's PCB-IND detector with only OpenCV and NumPy."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np

NAMES = ["mouse_bite", "missing_copper", "scratch", "spurious_copper",
         "copper_burr", "stain", "short", "open"]


def predict_industrial(image, network, confidence=0.25):
    """Return x1,y1,x2,y2,confidence,class_id for a 300x300 BGR AOI crop."""
    if image is None or image.shape != (300, 300, 3):
        raise ValueError("Provide a 300 x 300 colour ROI image, as used in PCB-IND.")
    blob = cv.dnn.blobFromImage(image, 1 / 255.0, (320, 320), swapRB=True)
    network.setInput(blob)
    proposals = network.forward()[0].T
    if proposals.shape[1] != 4 + len(NAMES):
        raise ValueError("Expected the group's eight-class PCB-IND ONNX model.")
    classes = proposals[:, 4:].argmax(axis=1)
    scores = proposals[np.arange(len(proposals)), classes + 4]
    accepted = scores >= confidence
    boxes, scores, classes = proposals[accepted, :4], scores[accepted], classes[accepted]
    if not len(boxes):
        return np.empty((0, 6), dtype=np.float32)
    top_left = np.clip((boxes[:, :2] - boxes[:, 2:] / 2) * 300 / 320, 0, 300)
    bottom_right = np.clip((boxes[:, :2] + boxes[:, 2:] / 2) * 300 / 320, 0, 300)
    xywh = np.column_stack((top_left, bottom_right - top_left))
    keep = []
    # Suppress overlaps within each class, preserving different defect labels.
    for class_id in np.unique(classes):
        members = np.flatnonzero(classes == class_id)
        local = cv.dnn.NMSBoxes(xywh[members].tolist(), scores[members].tolist(), confidence, 0.7)
        keep.extend(members[np.asarray(local, dtype=int).reshape(-1)].tolist())
    keep = np.asarray(keep, dtype=int)
    keep = keep[np.argsort(-scores[keep], kind="stable")]
    return np.column_stack((top_left, bottom_right, scores, classes))[keep]


def draw_predictions(image, detections):
    marked = image.copy()
    for x1, y1, x2, y2, score, class_id in detections:
        x1, y1, x2, y2 = map(int, np.rint([x1, y1, x2, y2]))
        cv.rectangle(marked, (x1, y1), (x2, y2), (0, 165, 255), 2)
        label = "%s %.2f" % (NAMES[int(class_id)], score)
        text_width = cv.getTextSize(label, cv.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0][0]
        text_x = max(0, min(x1, marked.shape[1] - text_width - 1))
        cv.putText(marked, label, (text_x, max(12, y1 - 4)),
                   cv.FONT_HERSHEY_SIMPLEX, 0.45, (0, 165, 255), 1, cv.LINE_AA)
    return marked


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--model", type=Path, default=Path(__file__).with_name("model.onnx"))
    parser.add_argument("--output", type=Path, default=Path("prediction.png"))
    args = parser.parse_args()
    cv.setNumThreads(2)
    image = cv.imread(str(args.image))
    detections = predict_industrial(image, cv.dnn.readNetFromONNX(str(args.model)))
    if not cv.imwrite(str(args.output), draw_predictions(image, detections)):
        raise OSError("Could not save prediction image: " + str(args.output))
    print("Detections (x1, y1, x2, y2, confidence, class_id):\n", detections)
