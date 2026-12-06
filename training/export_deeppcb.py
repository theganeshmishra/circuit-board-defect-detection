"""Export the group's checkpoint to the FP32 OpenCV validation canvas."""
import argparse
from pathlib import Path
import shutil
import tempfile
from ultralytics import YOLO

if __name__ == '__main__':
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=here/'runs/train/weights/best.pt')
    parser.add_argument('--output', type=Path, default=here/'deeppcb/model.onnx')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temporary:
        checkpoint = Path(temporary)/'model.pt'
        shutil.copy2(args.checkpoint, checkpoint)
        exported = YOLO(str(checkpoint)).export(format='onnx', imgsz=672, batch=1,
                                               opset=12, simplify=False, dynamic=False, device='cpu')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(exported, args.output)
    print('Exported', args.output.resolve())
