"""Reproduce the full official DeepPCB evaluation using OpenCV and NumPy."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile
import cv2 as cv
import numpy as np
from deeppcb_detector import NAMES, predict, match_detections, average_precision

if __name__ == '__main__':
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=here/'deeppcb/model.onnx')
    parser.add_argument('--archive', type=Path, default=here.parent/'DeepPCB-data.zip')
    parser.add_argument('--output', type=Path, default=Path('deeppcb-evaluation.json'))
    args = parser.parse_args()
    revision = '08e98c4db5922613fb97176eb3d6497d48260cb1'
    if not args.archive.exists():
        partial = args.archive.with_suffix('.download')
        urlretrieve(f'https://codeload.github.com/tangsanli5201/DeepPCB/zip/{revision}', partial)
        partial.replace(args.archive)
    prefix = f'DeepPCB-{revision}/PCBData/'
    cv.setNumThreads(2)
    net = cv.dnn.readNetFromONNX(str(args.model))
    hits, confidence, predicted, targets = [], [], [], []
    with ZipFile(args.archive) as archive:
        samples = sorted([line.split() for line in archive.read(prefix+'test.txt').decode().splitlines()
                          if line.strip()], key=lambda sample: Path(sample[0]).stem)
        assert len(samples) == 500
        for index, (image, label) in enumerate(samples, 1):
            tested = cv.imdecode(np.frombuffer(archive.read(prefix+image[:-4]+'_test.jpg'), np.uint8), cv.IMREAD_GRAYSCALE)
            rows = np.asarray([list(map(int, line.split())) for line in archive.read(prefix+label).decode().splitlines()
                               if line.strip()], np.int32).reshape(-1, 5)
            truth, classes = rows[:, :4], rows[:, 4]-1
            detections = predict(tested, net)
            hits.extend(match_detections(detections, truth, classes))
            confidence.extend(detections[:, 4]); predicted.extend(detections[:, 5]); targets.extend(classes)
            if index % 100 == 0:
                print('Evaluated', index, 'of 500 images', flush=True)
    targets = np.asarray(targets)
    ap = average_precision(np.asarray(hits).reshape(-1, 10), np.asarray(confidence), np.asarray(predicted), targets)
    result = {'test_images': len(samples), 'test_boxes': len(targets),
              'mAP50': float(ap[:, 0].mean()), 'mAP50_95': float(ap.mean()),
              'model_sha256': hashlib.sha256(args.model.read_bytes()).hexdigest(),
              'test_reused': True,
              'per_class': [{'id': i, 'name': name, 'test_boxes': int((targets == i).sum()),
                             'AP50': float(ap[i, 0]), 'AP50_95': float(ap[i].mean())} for i, name in enumerate(NAMES)]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))
