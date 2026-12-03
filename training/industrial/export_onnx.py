"""Export a trained checkpoint for OpenCV; not needed to run the notebook."""
import argparse
import shutil
import tempfile
from pathlib import Path

import onnx
from onnxconverter_common import float16
from ultralytics import YOLO


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path(__file__).with_name("best.pt"))
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("model.onnx"))
    parser.add_argument("--fp32", action="store_true", help="Keep full precision instead of FP16 weights.")
    parser.add_argument("--size", type=int, default=320, help="Square ONNX canvas; multiview uses 352.")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temporary:
        checkpoint = Path(temporary) / "model.pt"
        shutil.copy2(args.checkpoint, checkpoint)
        exported = YOLO(str(checkpoint)).export(format="onnx", imgsz=args.size, opset=12,
                                               simplify=False, dynamic=False, batch=1, device="cpu")
        model = onnx.load(exported)
        if not args.fp32:
            model = float16.convert_float_to_float16(model, keep_io_types=True)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        onnx.save(model, str(args.output))
    print("Exported:", args.output.resolve())
