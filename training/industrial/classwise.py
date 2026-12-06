"""Class-preserving confidence-weighted fusion, under validation comparison.

Concept: Solovyev, Wang and Gabruseva, Weighted Boxes Fusion (2021),
https://arxiv.org/abs/1910.13302. This implementation retains one vote per view.
"""
import cv2 as cv
import numpy as np
from multiview import transform, inverse_boxes, fuse, final_detections

def classwise_candidates(image,network,size,view):
 """Return one (boxes, confidence, class ID) group per class and view."""
 padded=cv.copyMakeBorder(cv.resize(transform(image,view),(size,size)),16,16,16,16,cv.BORDER_CONSTANT,value=(114,114,114))
 network.setInput(cv.dnn.blobFromImage(padded,1/255.,(size+32,size+32),swapRB=True))
 raw=network.forward()[0].T;scores=raw[:,4:]
 boxes=(np.column_stack((raw[:,:2]-raw[:,2:4]/2,raw[:,:2]+raw[:,2:4]/2))-16)*300/size
 xywh=np.column_stack((boxes[:,:2],boxes[:,2:]-boxes[:,:2]));output=[]
 for category in range(8):
  members=np.flatnonzero(scores[:,category]>.001)
  if not len(members):continue
  keep=np.asarray(cv.dnn.NMSBoxes(xywh[members].tolist(),scores[members,category].tolist(),.001,.7),int).reshape(-1)
  selected=members[keep];selected=selected[np.argsort(-scores[selected,category],kind='stable')][:300]
  output.append((inverse_boxes(boxes[selected],view),scores[selected,category],category))
 return output

def classwise_fusion(views):
 """Fuse same-class groups; an empty view still counts as a missing vote."""
 output_boxes=[];output_scores=[]
 for category in range(8):
  members=[]
  for view in views:
   boxes=np.empty((0,4),np.float32);scores=np.empty((0,8),np.float32)
   for b,s,c in view:
    if c==category:
     boxes=b;scores=np.zeros((len(s),8),np.float32);scores[:,category]=s
   members.append((boxes,scores))
  boxes,scores=fuse(members)
  if len(boxes):output_boxes.append(boxes);output_scores.append(scores)
 if not output_boxes:return np.empty((0,4),np.float32),np.empty((0,8),np.float32)
 return np.concatenate(output_boxes),np.concatenate(output_scores)


def classwise_ensemble_candidates(image, networks):
    if image is None or image.shape != (300, 300, 3):
        raise ValueError('Expected a 300 x 300 colour PCB-IND crop.')
    if not networks or any(size <= 0 or size % 32 for _, size in networks):
        raise ValueError('Expected detectors with positive resize values divisible by 32.')
    return classwise_fusion([classwise_candidates(image, net, size, view)
                            for net, size in networks for view in ['identity', 'lr']])


def predict_classwise_ensemble(image, networks, confidence=.25):
    return final_detections(*classwise_ensemble_candidates(image, networks), confidence=confidence)


if __name__ == '__main__':
    import argparse
    from pathlib import Path
    from predict_onnx import draw_predictions
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path)
    parser.add_argument('--output', type=Path, default=Path('prediction.png'))
    args = parser.parse_args()
    cv.setNumThreads(2)
    networks = [(cv.dnn.readNetFromONNX(str(here/'multiview/model.onnx')), 320),
                (cv.dnn.readNetFromONNX(str(here/'fine-tune/model.onnx')), 416)]
    image = cv.imread(str(args.image))
    predictions = predict_classwise_ensemble(image, networks)
    if not cv.imwrite(str(args.output), draw_predictions(image, predictions)):
        raise OSError('Could not save '+str(args.output))
    print(predictions)
