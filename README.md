# Circuit Board Defect Detection with OpenCV

Group members are Ganesh Mishra, Lakshya Sharma and Sagar Patel.

This project develops and evaluates a registered OpenCV inspection pipeline and compares it with YOLOv8n on DeepPCB.

## Submit these two files

- [Project report](Circuit%20Board%20Defect%20Detection%20Report.docx)
- [Self-contained Jupyter notebook](Circuit%20Board%20Defect%20Detection.ipynb)

The notebook embeds the comparison ONNX model and the local training history. It restores the model automatically and downloads DeepPCB on the first run. Only the report and notebook are needed for submission.

## Supporting project files

- [Executed Jupyter notebook](Circuit%20Board%20Defect%20Detection.ipynb) contains the classical methods, registered detector and pretrained comparison.
- [Expanded Word report](Circuit%20Board%20Defect%20Detection%20Report.docx) explains the implementation, research, ethics and local training.
- [Local training code](train.py) prepares the official splits, trains the model and evaluates its best checkpoint.
- [Locally trained weights](locally-trained-best.pt) are the best checkpoint from the completed 20-epoch local run.
- [Epoch metrics](local-training-results.csv) document training and validation.
- [Local training and results bundle](Local%20Training%20and%20Results.zip) contains the full local training project, saved checkpoint, training log and evaluation plots.
- [OpenCV DNN model](DeepPCB-YOLOv8n.onnx) is the exported published checkpoint used by the notebook.

## Run

Use Python 3.12. Download the repository files to a folder, open it in VS Code and run these commands in its terminal.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter notebook
```

Open the project notebook and select Run All. The notebook restores its embedded ONNX model automatically. The first run downloads the DeepPCB archive.

The notebook loads its embedded ONNX model through OpenCV DNN. Its installation code cell installs only OpenCV, NumPy and Matplotlib. It also contains a Canny and contour comparison and an epoch-history plot.

To reproduce local training, use a separate Python environment with requirements-training.txt. Apple Silicon uses the MPS device. Other machines can use --device cpu.

```sh
python3.12 -m venv .venv-training
source .venv-training/bin/activate
python -m pip install -r requirements-training.txt
PYTORCH_ENABLE_MPS_FALLBACK=1 python train.py --device mps --epochs 20
```

The script downloads the dataset and general COCO initialization weights. It splits the official 1,000 development images into 800 training and 200 validation images using seed 42. It evaluates on the 500 official test images after training. Outputs are saved under runs/.

To evaluate the included local checkpoint with the same script, run:

```sh
python train.py --device cpu --evaluate locally-trained-best.pt
```

## Results and interpretation

| Experiment | Precision | Recall | F1 |
|---|---:|---:|---:|
| Registered OpenCV pipeline | 62.81% | 87.13% | 73.00% |
| Published YOLOv8n comparison | 90.95% | 97.26% | 94.00% |

The notebook uses class-agnostic localization at IoU ≥ 0.33. The registered pipeline falls below the combined 80% precision and recall target.

The separate locally fine-tuned YOLOv8n model achieved **95.90% mAP@0.50** and **69.91% mAP@0.50–0.95** after 20 epochs. These are class-aware Ultralytics evaluation metrics, so their numerical values have a different interpretation from the notebook's F1. The existing notebook's pretrained section uses the published weights. Local training and evaluation are reproduced through train.py.

DeepPCB uses prepared grayscale images and includes artificial defects. Performance on new cameras or board designs needs further testing.

## Sources and attribution

- [DeepPCB dataset and authors' documentation](https://github.com/tangsanli5201/DeepPCB)
- [DeepPCB paper](https://arxiv.org/abs/1902.06197)
- [Published checkpoint and model card](https://huggingface.co/thangkt/PCB-Prune-YOLO-Baseline)
- [Checkpoint authors' training code](https://github.com/pnthang04/PCB-Prune-YOLO)
- [Ultralytics YOLOv8](https://docs.ultralytics.com/models/yolov8/)
- [OpenCV documentation](https://docs.opencv.org/4.x/)

The published checkpoint is credited to PCB-Prune-YOLO. The locally trained checkpoint was fine-tuned from general-purpose YOLOv8n COCO weights. Consult the upstream sources for their respective licences and terms.

The published checkpoint's pinned model card declares an MIT licence. Ultralytics distributes its source under AGPL-3.0 and offers enterprise licensing. The model-card declaration and Ultralytics software licence describe separate upstream materials.
