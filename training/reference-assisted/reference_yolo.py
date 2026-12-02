"""Train the separate reference-channel YOLOv8n comparison.
Prepare data first with reference_experiment.py prepare.
"""
import argparse,json
from pathlib import Path
import yaml
from ultralytics import YOLO

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=Path('reference-data'))
    parser.add_argument('--output',type=Path,default=Path('yolo-comparison'))
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--epochs',type=int,default=20)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    config=args.output/'dataset.yaml'
    config.write_text(yaml.safe_dump({'path':str(args.data.resolve()),'train':'images/train',
        'val':'images/val','test':'images/test','names':['open','short','mousebite','spur','copper','pin-hole']}))
    model=YOLO('yolov8n.pt')
    model.train(data=str(config),epochs=args.epochs,imgsz=960,batch=4,device=args.device,workers=0,
        seed=42,optimizer='AdamW',lr0=.001,warmup_epochs=2,warmup_bias_lr=.01,
        hsv_h=0,hsv_s=0,hsv_v=0,scale=.2,mosaic=0,translate=.05,fliplr=.5,
        close_mosaic=0,patience=8,amp=False,project=str(args.output/'runs'),name='train',plots=True)
    checkpoint=Path(model.trainer.best)
    scores=YOLO(str(checkpoint)).val(data=str(config),split='test',imgsz=960,batch=4,
        device=args.device,workers=0,project=str(args.output/'runs'),name='test',plots=True)
    counts={split:len(list((args.data/'images'/split).glob('*.png'))) for split in ('train','val','test')}
    result={'checkpoint':str(checkpoint),'training_images':counts['train'],'validation_images':counts['val'],'test_images':counts['test'],
        'input':'reference context plus positive and negative difference channels; requires paired template',
        'precision':float(scores.box.mp),'recall':float(scores.box.mr),'mAP50':float(scores.box.map50),
        'mAP50_95':float(scores.box.map),'test_board_ids':['11','12']}
    (args.output/'result.json').write_text(json.dumps(result,indent=2));print(result)
