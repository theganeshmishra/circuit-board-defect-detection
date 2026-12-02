"""Reproduce the reference-assisted experiment using the original PKU archive.

prepare --archive PKU-PCB.zip --data reference-data
train --data reference-data --output reference-run --device mps
 evaluate --data reference-data --weights reference-run/best.pt --split test
"""
import argparse
import json
import random
from pathlib import Path
from zipfile import ZipFile
from xml.etree import ElementTree as ET
import cv2 as cv
import numpy as np
import torch
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
from ultralytics.utils.metrics import ap_per_class
from reference_detector import Detector, prepare, proposals, crop


def sample(path, data):
    image = cv.imread(str(path)); h,w = image.shape[:2]
    rows = np.loadtxt(data/'labels'/path.parent.name/(path.stem+'.txt'), ndmin=2)
    classes = rows[:,0].astype(int)
    cx,cy,bw,bh = rows[:,1:].T
    truth = np.column_stack(((cx-bw/2)*w,(cy-bh/2)*h,(cx+bw/2)*w,(cy+bh/2)*h))
    return image,classes,truth


def overlap(box, truth):
    intersection = np.maximum(0,np.minimum(box[2:],truth[:,2:])-np.maximum(box[:2],truth[:,:2])).prod(1)
    return intersection/((box[2:]-box[:2]).prod()+(truth[:,2:]-truth[:,:2]).prod(1)-intersection)


def evaluate(detector, samples):
    hit=[]; confidence=[]; predicted=[]; targets=[]
    for image,classes,truth in samples:
        used=set()
        for box,category,score in sorted(detector.predict(image),key=lambda row:-row[2]):
            iou=overlap(box,truth)
            eligible=[i for i in range(len(truth)) if i not in used and classes[i]==category]
            matched=False
            if eligible:
                best=max(eligible,key=lambda i:iou[i])
                if iou[best]>=.5:
                    used.add(best);matched=True
            hit.append([matched]);confidence.append(score);predicted.append(category)
        targets.extend(classes)
    if not hit:
        return {'mAP50':0.0,'per_class_AP50':{},'images':len(samples)}
    metrics=ap_per_class(np.array(hit),np.array(confidence),np.array(predicted),np.array(targets))
    return {'mAP50':float(metrics[5].mean()),'per_class_AP50':
            {str(int(cls)):float(ap[0]) for cls,ap in zip(metrics[6],metrics[5])},'images':len(samples)}


def prepare_data(archive_path, data):
    class_map={'Open_circuit':0,'Short':1,'Mouse_bite':2,'Spur':3,'Spurious_copper':4}
    records=[]
    with ZipFile(archive_path) as archive:
        for filename in sorted(archive.namelist()):
            parts=filename.split('/')
            if len(parts)!=4 or parts[1]!='images' or parts[2] not in class_map or not filename.endswith('.jpg'):
                continue
            board=parts[3].split('_')[0]
            split='test' if board in ('11','12') else ('val' if board=='10' else 'train')
            tested=cv.imdecode(np.frombuffer(archive.read(filename),np.uint8),cv.IMREAD_GRAYSCALE)
            reference=cv.imdecode(np.frombuffer(archive.read(f'PCB_DATASET/PCB_USED/{board}.JPG'),np.uint8),cv.IMREAD_GRAYSCALE)
            image=prepare(tested,reference)
            h,w=tested.shape[:2]
            annotation=ET.fromstring(archive.read(filename.replace('/images/','/Annotations/').replace('.jpg','.xml')))
            labels=[]
            for obj in annotation.findall('object'):
                b=obj.find('bndbox')
                x1,y1=int(b.findtext('xmin'))-1,int(b.findtext('ymin'))-1
                x2,y2=int(b.findtext('xmax')),int(b.findtext('ymax'))
                labels.append(f'{class_map[parts[2]]} {(x1+x2)/(2*w):.8f} {(y1+y2)/(2*h):.8f} {(x2-x1)/w:.8f} {(y2-y1)/h:.8f}')
            stem='pku_'+Path(filename).stem
            for sub in ('images','labels'):(data/sub/split).mkdir(parents=True,exist_ok=True)
            if not cv.imwrite(str(data/'images'/split/(stem+'.png')),image):
                raise OSError(f'Cannot save {stem}.png')
            (data/'labels'/split/(stem+'.txt')).write_text('\n'.join(labels)+'\n')
            records.append({'filename':parts[3],'board':board,'split':split})
    (data/'split_provenance.json').write_text(json.dumps(records,indent=2))
    print({split:sum(r['split']==split for r in records) for split in ('train','val','test')})


def train(data, output, device, epochs, initialize=None, learning_rate=.0003):
    torch.set_num_threads(2);torch.manual_seed(42);random.seed(42)
    patches=[];labels=[]
    for path in sorted((data/'images'/'train').glob('*.png')):
        image,classes,truth=sample(path,data)
        def append(box,cls):
            patches.append(crop(image,box,128)[:,:,::-1].copy().transpose(2,0,1));labels.append(int(cls))
        for box,cls in zip(truth,classes):append(box,cls)
        backgrounds=0
        for box,_ in proposals(image):
            iou=overlap(box,truth);best=iou.argmax()
            if iou[best]>=.3:append(box,classes[best])
            elif iou[best]<.1 and backgrounds<2:
                center=(box[:2]+box[2:])/2
                if not ((truth[:,:2]<=center)&(truth[:,2:]>=center)).all(1).any():
                    append(box,5);backgrounds+=1
    x=torch.from_numpy(np.array(patches));y=torch.tensor(labels)
    validation=[sample(p,data) for p in sorted((data/'images'/'val').glob('*.png'))]
    model=mobilenet_v3_small(weights=None if initialize else MobileNet_V3_Small_Weights.DEFAULT)
    model.classifier[-1]=torch.nn.Linear(model.classifier[-1].in_features,6)
    if initialize:model.load_state_dict(torch.load(initialize,map_location='cpu',weights_only=True))
    model.to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=learning_rate)
    loss_function=torch.nn.CrossEntropyLoss()
    mean=torch.tensor([.485,.456,.406],device=device)[None,:,None,None]
    std=torch.tensor([.229,.224,.225],device=device)[None,:,None,None]
    output.mkdir(parents=True,exist_ok=True);history=[];best=-1
    detector=Detector.__new__(Detector);detector.model=model;detector.device=torch.device(device);detector.svm=False;detector.padding_by_class=None
    for epoch in range(epochs):
        model.train();order=torch.randperm(len(x));losses=[]
        for start in range(0,len(x),64):
            ids=order[start:start+64];batch=x[ids].to(device,dtype=torch.float32)
            if random.random()<.5:batch=batch.flip(-1)
            if random.random()<.5:batch=batch.flip(-2)
            batch=torch.rot90(batch,random.randrange(4),(-2,-1))
            optimizer.zero_grad();loss=loss_function(model((batch/255-mean)/std),y[ids].to(device))
            loss.backward();optimizer.step();losses.append(float(loss.detach().cpu()))
        model.eval();score=evaluate(detector,validation)['mAP50']
        history.append({'epoch':epoch+1,'loss':float(np.mean(losses)),'validation_mAP50':score})
        print(history[-1],flush=True)
        if score>best:
            best=score;torch.save(model.cpu().state_dict(),output/'best.pt');model.to(device)
        (output/'history.json').write_text(json.dumps(history,indent=2))
    result=evaluate(Detector(output/'best.pt',device),[sample(p,data) for p in sorted((data/'images'/'test').glob('*.png'))])
    result.update(validation_mAP50=best,requires='Aligned matching defect-free reference image',
                  training_images=len(list((data/'images'/'train').glob('*.png'))),validation_images=len(validation))
    (output/'result.json').write_text(json.dumps(result,indent=2));print(result)


def calibrate(detector,samples,output):
    # Cache predictions. Classifier crops always retain padding 12.
    cached=[((detector.predict(image),image.shape[:2]),classes,truth) for image,classes,truth in samples]
    class CachedDetector:
        def predict(self,payload):
            candidates,(height,width)=payload
            result=[]
            for box,category,score in candidates:
                delta=padding[category]-12
                adjusted=box+np.array([-delta,-delta,delta,delta])
                adjusted=np.clip(adjusted,[0,0,0,0],[width,height,width,height])
                result.append((adjusted,category,score))
            return result
    padding=[12]*5
    for category in range(5):
        best_score=-1;best_padding=12
        for candidate in (4,6,8,10,12,14,16,18,20,24):
            padding[category]=candidate
            score=evaluate(CachedDetector(),cached)['mAP50']
            if score>best_score:best_score=score;best_padding=candidate
        padding[category]=best_padding
    result=evaluate(CachedDetector(),cached)
    result['padding_by_class']=padding
    result['selection']='Validation board 10 only; classifier crop padding remains 12'
    output.mkdir(parents=True,exist_ok=True)
    (output/'calibration.json').write_text(json.dumps(result,indent=2));print(result)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','train','evaluate','calibrate'])
    parser.add_argument('--data',type=Path,default=Path('reference-data'))
    parser.add_argument('--archive',type=Path)
    parser.add_argument('--output',type=Path,default=Path('reference-run'))
    parser.add_argument('--weights',type=Path)
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--epochs',type=int,default=15)
    parser.add_argument('--initialize',type=Path)
    parser.add_argument('--learning-rate',type=float,default=.0003)
    parser.add_argument('--calibration',type=Path)
    parser.add_argument('--split',choices=['val','test'],default='test')
    args=parser.parse_args()
    torch.set_num_threads(2);cv.setNumThreads(2)
    if args.action=='prepare':
        if args.archive is None:parser.error('--archive is required for preparation')
        prepare_data(args.archive,args.data)
    elif args.action=='train':train(args.data,args.output,args.device,args.epochs,args.initialize,args.learning_rate)
    else:
        if args.weights is None:parser.error('--weights is required for evaluation')
        samples=[sample(p,args.data) for p in sorted((args.data/'images'/('val' if args.action=='calibrate' else args.split)).glob('*.png'))]
        if args.action=='calibrate':
            calibrate(Detector(args.weights,args.device),samples,args.output)
        else:
            padding=json.loads(args.calibration.read_text())['padding_by_class'] if args.calibration else None
            print(json.dumps(evaluate(Detector(args.weights,args.device,padding),samples),indent=2))

if __name__=='__main__':main()
