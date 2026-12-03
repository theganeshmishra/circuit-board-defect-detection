"""Validation-selected ROI classification to refine the frozen PCB-IND detector.

Only training images build classifier crops. Validation chooses the checkpoint
and fusion weight. Test is used once after selection and is explicitly a reused
benchmark, since the previous model's test results have already been examined.
"""
import argparse
import hashlib
import json
import random
import shutil
import time
from collections import Counter
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
from ultralytics import YOLO
from ultralytics.utils.metrics import ap_per_class
from ultralytics.utils.nms import non_max_suppression
import yaml

NAMES = ["mouse_bite", "missing_copper", "scratch", "spurious_copper",
         "copper_burr", "stain", "short", "open", "background"]
TWO_VIEWS = False


def labels(path):
    rows = np.array([list(map(float, row.split())) for row in path.read_text().splitlines()
                     if row.strip()], np.float32).reshape(-1, 5)
    xywh = rows[:, 1:] * 300
    return rows[:, 0].astype(int), np.column_stack((xywh[:, :2]-xywh[:, 2:]/2,
                                                  xywh[:, :2]+xywh[:, 2:]/2))


def overlaps(a, b):
    area = np.maximum(0, np.minimum(a[:, None, 2:], b[None, :, 2:]) -
                      np.maximum(a[:, None, :2], b[None, :, :2])).prod(2)
    union = np.maximum(0, a[:, 2:]-a[:, :2]).prod(1)[:, None] + np.maximum(0, b[:, 2:]-b[:, :2]).prod(1)[None] - area
    return area / np.maximum(union, 1e-9)


def crop(image, box, size=128):
    center = (box[:2]+box[2:])/2
    extent = float(np.max(box[2:]-box[:2]))
    def view(side):
        x1, y1 = np.floor(center-side/2).astype(int)
        x2, y2 = np.ceil(center+side/2).astype(int)
        patch = image[max(0, y1):min(300, y2), max(0, x1):min(300, x2)]
        if patch.size == 0:
            patch = np.zeros((size, size, 3), np.uint8)
        return cv.resize(patch, (size, size))[:, :, ::-1].copy().transpose(2, 0, 1)
    context = view(max(64., extent*2.5))
    if TWO_VIEWS:
        return np.concatenate((view(max(12., extent*1.25)), context), axis=0)
    return context


def training_crops(data):
    rng = np.random.default_rng(42)
    images, targets = [], []
    for path in sorted((data/'images/train').glob('*.jpg')):
        image = cv.imread(str(path)); classes, truth = labels(data/'labels/train'/(path.stem+'.txt'))
        for category, box in zip(classes, truth):
            for variant in range(3):
                offset = np.zeros(2) if variant == 0 else rng.normal(0, .07, 2) * (box[2:]-box[:2])
                jittered = box + np.tile(offset, 2)
                images.append(crop(image, jittered)); targets.append(int(category))
        for attempt in range(20):
            center = rng.uniform(25, 275, 2); size = rng.uniform(15, 45)
            box = np.r_[center-size/2, center+size/2]
            side = max(64., size*2.5)
            context = np.r_[center-side/2, center+side/2][None]
            # Reject any background crop whose context intersects a true defect.
            if len(truth) and (overlaps(context, truth)>0).any():
                continue
            images.append(crop(image, box)); targets.append(8); break
    return torch.from_numpy(np.stack(images)), torch.tensor(targets)


def proposals(data, split, net):
    samples, patches = [], []
    for path in sorted((data/'images'/split).glob('*.jpg')):
        image = cv.imread(str(path)); classes, truth = labels(data/'labels'/split/(path.stem+'.txt'))
        # Ultralytics rectangular validation uses pad=0.5: square 320 inputs
        # receive one extra stride (16 pixels on each edge), producing 352.
        padded = cv.copyMakeBorder(cv.resize(image, (320, 320)), 16, 16, 16, 16,
                                   cv.BORDER_CONSTANT, value=(114, 114, 114))
        net.setInput(cv.dnn.blobFromImage(padded, 1/255., (352, 352), swapRB=True))
        raw = net.forward()
        _, kept = non_max_suppression(torch.from_numpy(raw.copy()), conf_thres=.001,
                                      iou_thres=.7, multi_label=True, nc=8,
                                      max_det=300, return_idxs=True)
        ids = np.unique(kept[0].numpy())
        xywh = raw[0, :4, ids] if raw[0, :4, ids].shape == (len(ids), 4) else raw[0, :4][:, ids].T
        # Preserve un-clipped geometry, matching Ultralytics' validation IoU.
        # The crop helper alone clips image sampling to the valid pixel region.
        boxes = (np.column_stack((xywh[:, :2]-xywh[:, 2:]/2,
                                  xywh[:, :2]+xywh[:, 2:]/2))-16)*300/320
        scores = raw[0, 4:][:, ids].T
        offset = len(patches)
        patches.extend(crop(image, box) for box in boxes)
        samples.append({'filename': path.name, 'classes': classes, 'truth': truth,
                        'boxes': boxes, 'scores': scores, 'offset': offset})
    return samples, torch.from_numpy(np.stack(patches))


def detections(boxes, scores):
    raw = np.concatenate(((boxes[:, :2]+boxes[:, 2:])/2, boxes[:, 2:]-boxes[:, :2], scores), axis=1).T[None]
    # Ultralytics identifies BxNx6 tensors as end-to-end outputs. A legacy
    # Bx12x6 candidate tensor needs a zero-score dummy anchor to avoid ambiguity.
    if raw.shape[-1] == 6:
        raw = np.concatenate((raw, np.zeros((1, 12, 1), dtype=raw.dtype)), axis=2)
    return non_max_suppression(torch.from_numpy(raw.copy()), conf_thres=.001,
                               iou_thres=.7, multi_label=True, nc=8, max_det=300)[0].numpy()


def evaluate(samples, probabilities=None, alpha=0.):
    hits, confidence, predicted, target = [], [], [], []
    thresholds = np.linspace(.5, .95, 10)
    for sample in samples:
        scores = sample['scores']
        if alpha:
            probability = probabilities[sample['offset']:sample['offset']+len(scores)]
            scores = np.maximum(scores, 1e-9)**(1-alpha) * np.maximum(probability[:, :8], 1e-9)**alpha
        pred = detections(sample['boxes'], scores)
        cls, truth = sample['classes'], sample['truth']
        correct = np.zeros((len(pred), 10), bool)
        if len(pred) and len(truth):
            iou = overlaps(truth, pred[:, :4]) * (cls[:, None] == pred[:, 5])
            matched = np.zeros((len(truth), 10), bool)
            for j in np.flatnonzero((iou >= .5).any(0)):
                available = np.where(matched, 0, iou[:, j, None])
                k = available.argmax(0)
                correct[j] = available[k, np.arange(10)] >= thresholds
                matched[k, np.arange(10)] |= correct[j]
        hits.extend(correct); confidence.extend(pred[:, 4]); predicted.extend(pred[:, 5]); target.extend(cls)
    values = ap_per_class(np.asarray(hits).reshape(-1, 10), np.array(confidence), np.array(predicted), np.array(target))
    ap = values[5]
    return {'mAP50': float(ap[:, 0].mean()), 'mAP50_95': float(ap.mean()),
            'precision': float(values[2].mean()), 'recall': float(values[3].mean()),
            'per_class': [{'id': int(c), 'name': NAMES[int(c)], 'AP50': float(ap[i, 0]),
                           'AP50_95': float(ap[i].mean())} for i, c in enumerate(values[6])]}


def main():
    global TWO_VIEWS
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=here/'dataset/data.yaml')
    parser.add_argument('--detector', type=Path, default=here/'best.pt')
    parser.add_argument('--output', type=Path, default=here/'refinement')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch', type=int, default=128)
    parser.add_argument('--device', default='mps')
    parser.add_argument('--views', type=int, choices=[1, 2], default=1)
    args = parser.parse_args()
    TWO_VIEWS = args.views == 2
    args.output.mkdir(parents=True, exist_ok=True)
    start = time.time(); random.seed(42); np.random.seed(42); torch.manual_seed(42)
    torch.set_num_threads(2); cv.setNumThreads(2)
    data = Path(yaml.safe_load(args.data.read_text())['path'])
    cache = args.output/'cache'; cache.mkdir(exist_ok=True)
    detector_hash = hashlib.sha256(args.detector.read_bytes()).hexdigest()
    shutil.copy2(args.detector, cache/'detector.pt')
    model_path = YOLO(str(cache/'detector.pt')).export(format='onnx', imgsz=352, opset=12,
                                                     simplify=False, dynamic=False, device='cpu')
    net = cv.dnn.readNetFromONNX(str(model_path))
    print('Preparing training crops and validation proposals; test remains unused.', flush=True)
    x, y = training_crops(data)
    validation, val_x = proposals(data, 'val', net)
    baseline = evaluate(validation)
    if abs(baseline['mAP50']-.82592)>.005 or abs(baseline['mAP50_95']-.58168)>.005:
        raise RuntimeError('Metric parity check failed: '+json.dumps(baseline))
    counts = torch.bincount(y, minlength=9)
    print('BASELINE_VALIDATION',json.dumps(baseline),flush=True)
    print('TRAIN_CROPS',len(x),'CLASS_COUNTS',counts.tolist(),'VALIDATION_CROPS',len(val_x),flush=True)
    model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
    if TWO_VIEWS:
        first = model.features[0][0]
        replacement = nn.Conv2d(6, first.out_channels, first.kernel_size,
                                 first.stride, first.padding, bias=False)
        with torch.no_grad():
            replacement.weight.copy_(first.weight.repeat(1, 2, 1, 1)/2)
        model.features[0][0] = replacement
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 9)
    model.to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=.00003)
    criterion = nn.CrossEntropyLoss(label_smoothing=.03)
    mean = torch.tensor([.485,.456,.406]*args.views,device=args.device)[None,:,None,None]
    std = torch.tensor([.229,.224,.225]*args.views,device=args.device)[None,:,None,None]
    def normalized(batch): return (batch.to(args.device,dtype=torch.float32)/255-mean)/std
    def probabilities(batch):
        model.eval(); output=[]
        with torch.no_grad():
            for first in range(0,len(batch),args.batch):
                output.append(model(normalized(batch[first:first+args.batch])).softmax(1).cpu())
        return torch.cat(output).numpy()
    history=[]; best=baseline['mAP50_95']; selected=None
    for epoch in range(args.epochs):
        model.train(); weights=(1./counts.float().clamp_min(1))[y]
        order=torch.multinomial(weights,len(y),replacement=True); losses=[]
        for first in range(0,len(y),args.batch):
            ids=order[first:first+args.batch]; batch=x[ids].to(args.device,dtype=torch.float32)
            if random.random()<.5:batch=batch.flip(-1)
            if random.random()<.5:batch=batch.flip(-2)
            batch=torch.rot90(batch,random.randrange(4),(-2,-1))
            batch=(batch*random.uniform(.88,1.12)).clamp(0,255)
            optimizer.zero_grad();loss=criterion(model((batch/255-mean)/std),y[ids].to(args.device))
            loss.backward();optimizer.step();losses.append(float(loss.detach().cpu()))
        scheduler.step(); probability=probabilities(val_x)
        candidates=[]
        for alpha in [.35,.65,.9]:
            score=evaluate(validation,probability,alpha);score['alpha']=alpha;candidates.append(score)
        chosen=max(candidates,key=lambda r:r['mAP50_95'])
        row={'epoch':epoch+1,'loss':float(np.mean(losses)), 'validation':chosen,'seconds':round(time.time()-start,1)}
        history.append(row)
        if chosen['mAP50_95']>best:
            best=chosen['mAP50_95'];selected={'epoch':epoch+1,**chosen}
            torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},args.output/'best.pt')
            (args.output/'selection.json').write_text(json.dumps(selected,indent=2)+'\n')
        (args.output/'history.json').write_text(json.dumps(history,indent=2)+'\n')
        print('EPOCH_STATUS',json.dumps({'epoch':epoch+1,'epochs':args.epochs,'validation_mAP50':chosen['mAP50'],
              'validation_mAP50_95':chosen['mAP50_95'],'alpha':chosen['alpha'],'best_mAP50_95':best,
              'seconds':round(time.time()-start,1),'test_evaluated':False}),flush=True)
    result={'frozen_detector_sha256':detector_hash,'baseline_validation':baseline,'selected':selected,'views':args.views,
            'training_crops_by_class':dict(zip(NAMES,counts.tolist())), 'epochs':args.epochs,
            'selection':'maximum validation mAP50-95, alpha in [0.35,0.65,0.9]',
            'limitation':'The official test is a reused benchmark, not a fresh independent confirmation.'}
    if selected:
        model.load_state_dict(torch.load(args.output/'best.pt',map_location=args.device,weights_only=True))
        test,test_x=proposals(data,'test',net)
        result['test']=evaluate(test,probabilities(test_x),selected['alpha'])
        result['baseline_test_same_evaluator']=evaluate(test)
    else:result['test']='not evaluated: no candidate improved validation mAP50-95'
    (args.output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print('FINAL_RESULT',json.dumps(result),flush=True)


if __name__=='__main__':
    main()
