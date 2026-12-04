"""Run the validation-selected two-checkpoint detector using OpenCV only."""
import argparse
from pathlib import Path
import cv2 as cv
from multiview import predict_ensemble
from predict_onnx import draw_predictions


if __name__ == '__main__':
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path)
    parser.add_argument('--output', type=Path, default=Path('prediction.png'))
    args = parser.parse_args()
    cv.setNumThreads(2)
    networks = [(cv.dnn.readNetFromONNX(str(here/'multiview/model.onnx')), 320),
                (cv.dnn.readNetFromONNX(str(here/'fine-tune/model.onnx')), 416)]
    image = cv.imread(str(args.image))
    predictions = predict_ensemble(image, networks)
    if not cv.imwrite(str(args.output), draw_predictions(image, predictions)):
        raise OSError('Could not save '+str(args.output))
    print(predictions)
