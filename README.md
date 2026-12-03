# Circuit Board Defect Detection with OpenCV

**Ganesh Mishra · Lakshya Sharma · Sagar Patel**

Faculty guide: **Dr Himanshu Patel**

## Submission files

- [Project report](Circuit%20Board%20Defect%20Detection%20Report.docx)
- [Jupyter notebook](Circuit%20Board%20Defect%20Detection.ipynb)

The notebook contains short explanations, knowledge checks, embedded ONNX models and saved local training evidence. It runs the original OpenCV inspection comparison and our newly trained industrial model. Full neural-network training is reproduced separately using the scripts below.

## Run the notebook

- **VS Code:** install the Python and Jupyter extensions, select a Python 3.8+ kernel and choose **Run All**.
- **Google Colab:** upload the `.ipynb` through **File → Upload notebook**, then **Runtime → Run all**. Alternatively, [open from GitHub](https://colab.research.google.com/github/theganeshmishra/circuit-board-defect-detection/blob/main/Circuit%20Board%20Defect%20Detection.ipynb), then **Runtime → Run all**. A private repository may require GitHub access.

The first cell installs missing NumPy, OpenCV (`cv2`) and Matplotlib packages into the current kernel. Both models are embedded, so running the notebook needs no PyTorch, Ultralytics or ONNX conversion. Internet is required for missing libraries and the initial DeepPCB download (about 87 MiB). A CPU is sufficient; evaluation prints progress. Model files and the dataset archive are cached locally.

Alternatively:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter notebook
```

The updated notebook is checked from top to bottom on Python 3.9.6 and Python 3.12, including the new OpenCV model demonstration. The notebook setup previously passed a clean environment check with no OpenCV, NumPy or Matplotlib installed. These are local kernel checks; the Google Colab interface itself has not been used for testing.

## Latest code improvement

The validation-selected horizontal-flip method improved PCB-IND **test mAP@0.50 from 72.77% to 74.22%** and mAP@0.50–0.95 from 51.96% to 52.99%, on the same 478 test images. The checkpoint is unchanged. The code combines two views, maps boxes back into the original image and fuses matching regions. Both validation measures improved before the test evaluation was run.

[Code, model and measured comparison](training/industrial/multiview/) include all five predefined validation protocols and the selected result. The official test set had already been examined for the baseline; this is a reused benchmark comparison, not a fresh independent confirmation. **The 90% target across all datasets remains unmet.**

The notebook now demonstrates this improved inference code. The report retains the earlier baseline study.

## Measured results

**Original DeepPCB localization comparison**, 500 test pairs, class-agnostic IoU ≥ 0.33:

| Method | Precision | Recall | F1 |
|---|---:|---:|---:|
| Our registered OpenCV pipeline | 62.81% | 87.13% | 73.00% |
| Published PCB-Prune-YOLO comparison | 90.95% | 97.26% | 94.00% |

The original OpenCV pipeline does not meet both 80% precision and recall targets. The published comparison belongs to its credited authors.

**Separate locally trained detectors**, class-aware held-out evaluation:

| Source and detector | Test images | mAP@0.50 | mAP@0.50–0.95 |
|---|---:|---:|---:|
| DeepPCB, YOLOv8n, 20 epochs | 500 | 95.90% | 69.91% |
| PKU, reference-assisted YOLOv8n | 100 | 87.11% | 46.15% |
| PKU, validation-selected region classifier | 100 | 84.58% | See saved results |
| PCB-IND, original eight-class YOLOv8n | 478 | 72.77% | 51.96% |
| PCB-IND, validation-selected multiview code | 478 | 74.22% | 52.99% |

mAP is a detection measure, not classification accuracy or the localization F1 above. These are different models, datasets and class sets. PKU models need matching normal templates; the industrial model uses a single AOI crop. **90% performance across all datasets has not been established.**

The notebook recomputes the original 500-image comparison and reruns industrial one-image inference. The full industrial test metrics shown there are saved benchmark results on all 478 images. The original and improved results are distinguished. The embedded FP16 ONNX export is for the inference demonstration; the published FP32 export reproduces the full benchmark.

## Reproduce training

Create a separate Python 3.12 training environment:

```sh
python3.12 -m venv training/.venv
source training/.venv/bin/activate
python -m pip install -r training/requirements.txt
```

Original DeepPCB experiment:

```sh
cd training
PYTORCH_ENABLE_MPS_FALLBACK=1 python train.py --device mps --epochs 20
```

The script creates an 800 training / 200 validation split from the 1,000 development pairs using seed 42, then evaluates on the 500 official test pairs. CPU machines can use `--device cpu`. [Original checkpoint, epoch history and test plots](training/runs/).

For PCB-IND, from the repository root:

```sh
python training/prepare_industrial_data.py
PYTORCH_ENABLE_MPS_FALLBACK=1 python training/train_industrial.py --device mps
```

The preparation script verifies the pinned archive checksum, extracts only the YOLO image copy, and keeps the official **3,833 train / 478 validation / 478 test** split. Training selects checkpoints on validation mAP@0.50–0.95, then evaluates test. Existing runs are preserved by incrementing output names. Raw images and new runs stay local.

[Industrial training evidence and detailed instructions](training/industrial/) include the selected checkpoint, ready-to-use ONNX model, arguments, epoch history, class results, test plots and data manifest. [PKU experiments](training/reference-assisted/) preserve the normal-template pipelines and their limitations. The earlier five-epoch [combined-source experiment](training/expanded/) remains documented separately.

## Sources and limitations

- [DeepPCB paper](https://arxiv.org/abs/1902.06197) and [dataset](https://github.com/tangsanli5201/DeepPCB)
- [PKU source](https://robotics.pkusz.edu.cn/resources/datasetENG/)
- [PCB-IND v4, CC BY 4.0](https://doi.org/10.5281/zenodo.19723114) and [peer-reviewed descriptor](https://doi.org/10.1038/s41597-026-07684-4)
- [Published comparison checkpoint and model card](https://huggingface.co/thangkt/PCB-Prune-YOLO-Baseline), [authors' code](https://github.com/pnthang04/PCB-Prune-YOLO)
- [OpenCV](https://docs.opencv.org/4.x/), [Ultralytics](https://docs.ultralytics.com/models/yolov8/), [TorchVision MobileNetV3](https://docs.pytorch.org/vision/stable/models/mobilenetv3.html)

DeepPCB and PKU contain artificial defects. PCB-IND supplies real AOI regions, but the 4,789 crops are not distinct full boards, and its open-defect test subset has only 14 boxes. These results do not establish reliability on arbitrary boards or factory readiness. The report discusses source reliability, dataset bias, human accountability, privacy, inspection jobs and future evaluation.

The published comparison model card declares MIT. Ultralytics source is distributed under AGPL-3.0 with enterprise licensing available; source, datasets and pretrained weights have separate terms. PCB-IND examples are attributed to Hao Yan under CC BY 4.0, with group-added annotations and layout identified.
