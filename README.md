# Circuit Board Defect Detection with OpenCV

**Ganesh Mishra · Lakshya Sharma · Sagar Patel**

## Submission

Submit these two files.

- [Project report](Circuit%20Board%20Defect%20Detection%20Report.docx)
- [Jupyter notebook](Circuit%20Board%20Defect%20Detection.ipynb)

The cleaned notebook includes short explanations at each stage and five knowledge-check questions with answers. Repeated experiment descriptions have been consolidated, and saved progress chatter has been removed. The 11 working code cells, embedded model and result figures are preserved.

The notebook embeds its comparison model and local training history. It downloads DeepPCB on the first run and restores the embedded model automatically. The Word report covers the methods, research, limitations and ethics.

## Run the notebook

Open the latest notebook and choose **Run All** from the top. The first code cell installs missing NumPy, OpenCV (`cv2`) and Matplotlib packages into the notebook's current Python environment. Existing installations are reused. Internet is needed for installation and the first dataset download. A CPU runtime is sufficient; full evaluation takes several minutes and prints progress.

- **Google Colab:** [Open the notebook](https://colab.research.google.com/github/theganeshmishra/circuit-board-defect-detection/blob/main/Circuit%20Board%20Defect%20Detection.ipynb), then select **Runtime → Run all**.
- **VS Code:** install the Python and Jupyter extensions, open the `.ipynb`, select a Python 3.8+ kernel at the top right and choose **Run All**. The kernel selector determines where libraries are installed.

If you previously imported libraries and then changed packages, restart the kernel once before Run All.

Alternatively, install the notebook environment from the repository root.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter notebook
```

The updated notebook passed all 11 code cells on Python 3.9.6 in a new environment without OpenCV, NumPy or Matplotlib preinstalled. Setup installed OpenCV 4.11.0, NumPy 2.0.2 and Matplotlib 3.9.4 automatically, and all 500 test images completed. Results matched the previous Python 3.12 check: registered OpenCV F1 73.00%, published comparison F1 94.00%. The Python 3.10 restriction has been removed. These are local kernel tests; the Colab interface itself was not used for testing.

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

### Prepared industrial data

**PCB-IND v4 adds a separate 4,789-image dataset**, using its official 3,833 training / 478 validation / 478 test split. All images are 300 × 300 industrial AOI crops. The eight-class labels, image checks and one excluded zero-height box are documented in [the preparation notes](training/industrial/). Raw images are downloaded locally by [the preparation script](training/prepare_industrial_data.py); they are not stored in Git. This dataset has been prepared and checked, **not yet trained or evaluated**, so it adds no new accuracy claim. [Source and CC BY 4.0 licence](https://doi.org/10.5281/zenodo.19723114).

The published comparison checkpoint is credited to PCB-Prune-YOLO. Its pinned model card declares MIT. Local training initialized from general COCO weights. Ultralytics source uses AGPL-3.0 and offers enterprise licensing. Consult the upstream sources for their respective terms.

## Additional training with PKU PCB images

A five-epoch fine-tuning experiment added 578 compatible PKU-PCB images to DeepPCB. The PKU images have simulated defects from different board designs. Five classes align with our labels. Missing-hole images were excluded because that category differs from pin-hole.

| Split | DeepPCB | Additional PKU | Total |
|---|---:|---:|---:|
| Training | 800 | 451 | 1,251 |
| Validation | 200 | 27 | 227 |
| Test | 500 | 100 | 600 |

PKU board 10 is used for validation. Boards 11 and 12 are reserved for testing. Other PKU boards supply training images. No rotated duplicates or generated crops were added.

| Test source | Before mAP@0.50 | After mAP@0.50 | After mAP@0.50–0.95 |
|---|---:|---:|---:|
| DeepPCB, 500 images | 95.90% | 95.35% | 62.36% |
| PKU, 100 images | 0.03% | 2.71% | 0.89% |

The two test sources differ strongly in appearance. The separate scores show how each model handles that difference. This is an additional experiment. The earlier 20-epoch DeepPCB training results remain documented as that run's results. Both datasets contain artificial defects, so this evaluation does not establish performance on real factory defects.

The checkpoint was selected on the combined validation set. Metrics are class-aware Ultralytics detection metrics. The PKU test subset has five represented defect classes.

[PKU source](https://robotics.pkusz.edu.cn/resources/datasetENG/) · [Preparation and training code](https://github.com/theganeshmishra/circuit-board-defect-detection/blob/main/training/expand_training.py) · [Saved results](https://github.com/theganeshmishra/circuit-board-defect-detection/tree/main/training/expanded)

## Further local training with normal reference templates

A reference-assisted OpenCV and MobileNetV3 region detector achieved **84.58% class-aware mAP@0.50** on the 100 held-out PKU images, after 15 initial epochs and a separate 15-epoch refinement phase. Its checkpoint and box padding were selected on validation board 10, where the selected pipeline scored 97.27%. Test boards 11 and 12 were excluded from selection.

This result requires an aligned normal template and uses a separate detector from the original DeepPCB model. The original DeepPCB result is 95.90% mAP@0.50. **The requested 90% target has not been achieved on both datasets.** Short-circuit AP on the PKU test boards is 42.06%, while the other four classes range from 90.82% to 99.47%.

[Saved models, training histories, results and reproduction instructions](training/reference-assisted/) include the completed reference-assisted YOLO comparison, region classifier and validation calibration. Raw archives and full-resolution PKU images are kept local.

The completed reference-assisted YOLOv8n comparison achieved **87.11% test mAP@0.50** on PKU, with 79.59% precision and 82.40% recall. Its best validation mAP was 70.47%, below the region pipeline’s calibrated validation score. This is the strongest observed PKU test result among these experiments, and it remains below 90%. The validation-selected region pipeline is retained separately with its 84.58% test result.
