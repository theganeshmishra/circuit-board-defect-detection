# Circuit Board Defect Detection with OpenCV

**Ganesh Mishra · Lakshya Sharma · Sagar Patel**

## Submission

Submit these two files.

- [Project report](Circuit%20Board%20Defect%20Detection%20Report.docx)
- [Jupyter notebook](Circuit%20Board%20Defect%20Detection.ipynb)

The notebook embeds its comparison model and local training history. It downloads DeepPCB on the first run and restores the embedded model automatically. The Word report covers the methods, research, limitations and ethics.

## Run the notebook

Use Python 3.12. Open the notebook in Jupyter or VS Code, run the installation cell, then select Run All. Installation and the first data download need internet access. The model and history need no separate download.

Alternatively, install the notebook environment from the repository root.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter notebook
```

The simplified notebook passed execution from top to bottom. Its embedded model was also verified by loading it in OpenCV and running inference.

## Results

| Experiment | Precision | Recall | F1 |
|---|---:|---:|---:|
| Registered OpenCV pipeline | 62.81% | 87.13% | 73.00% |
| Published YOLOv8n comparison | 90.95% | 97.26% | 94.00% |

These are class-agnostic localization scores at IoU ≥ 0.33. The registered pipeline falls below the combined 80% precision and recall target.

The separately fine-tuned local YOLOv8n model achieved **95.90% mAP@0.50** and **69.91% mAP@0.50–0.95** on the 500 official test images after 20 epochs. These class-aware measures use a different evaluation protocol from the notebook's F1.

## Local training evidence

The [training folder](training/) contains the training script, dependencies, saved checkpoint, epoch metrics, test plots and original run log.

- [Training code](training/train.py)
- [Best local checkpoint](training/runs/train/weights/best.pt)
- [Epoch history](training/runs/train/results.csv)
- [Official test plots](training/runs/official-test/)
- [Training and evaluation log](training/training.log)

To reproduce local training, create a separate environment.

```sh
cd training
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
PYTORCH_ENABLE_MPS_FALLBACK=1 python train.py --device mps --epochs 20
```

Apple Silicon can use mps. Other machines can use --device cpu. The script splits the 1,000 official development images into 800 training and 200 validation images using seed 42. It evaluates the selected checkpoint on the 500 official test images. Run names increment to preserve existing results.

To evaluate the saved checkpoint:

```sh
python train.py --device cpu --evaluate runs/train/weights/best.pt
```

## Sources and limitations

- [DeepPCB dataset](https://github.com/tangsanli5201/DeepPCB) and [paper](https://arxiv.org/abs/1902.06197)
- [Published checkpoint and model card](https://huggingface.co/thangkt/PCB-Prune-YOLO-Baseline)
- [Checkpoint authors' code](https://github.com/pnthang04/PCB-Prune-YOLO)
- [Ultralytics YOLOv8](https://docs.ultralytics.com/models/yolov8/)
- [OpenCV](https://docs.opencv.org/4.x/)

DeepPCB contains prepared images and artificial defects. New cameras, physical defects and unseen board designs require additional evaluation.

The published comparison checkpoint is credited to PCB-Prune-YOLO. Its pinned model card declares MIT. Local training initialized from general COCO weights. Ultralytics source uses AGPL-3.0 and offers enterprise licensing. Consult the upstream sources for their respective terms.
