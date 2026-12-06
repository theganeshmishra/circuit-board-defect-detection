# Circuit Board Defect Detection with OpenCV

**Ganesh Mishra · Lakshya Sharma · Sagar Patel**

Faculty guide: **Dr Himanshu Patel**

## Submission files

- [Project report](Circuit%20Board%20Defect%20Detection%20Report.docx)
- [Jupyter notebook](Circuit%20Board%20Defect%20Detection.ipynb)

The notebook contains short explanations, knowledge checks, embedded ONNX models and saved local training evidence. It runs the original OpenCV inspection comparison and our validation-selected industrial ensemble. Full neural-network training is reproduced separately using the scripts below.

## Run the notebook

- **VS Code:** install the Python and Jupyter extensions, select a Python 3.8+ kernel and choose **Run All**.
- **Google Colab:** upload the `.ipynb` through **File → Upload notebook**, then **Runtime → Run all**. Alternatively, [open from GitHub](https://colab.research.google.com/github/theganeshmishra/circuit-board-defect-detection/blob/main/Circuit%20Board%20Defect%20Detection.ipynb), then **Runtime → Run all**. A private repository may require GitHub access.

The first cell installs missing NumPy, OpenCV (`cv2`) and Matplotlib packages into the current kernel. The models are embedded, so running the notebook needs no PyTorch, Ultralytics or ONNX conversion. Internet is required for missing libraries and the initial DeepPCB download (about 87 MiB). A CPU is sufficient; evaluation prints progress. Model files and the dataset archive are cached locally.

Alternatively:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter notebook
```

The updated notebook is checked from top to bottom on Python 3.9.6 and Python 3.12, including the new OpenCV model demonstration. The notebook setup previously passed a clean environment check with no OpenCV, NumPy or Matplotlib installed. These are local kernel checks; the Google Colab interface itself has not been used for testing.

## Latest code improvement

A completed **60-epoch YOLOv8s trial** and validation-selected three-checkpoint horizontal ensemble improved PCB-IND **test mAP@0.50 from 75.53% to 76.15%** and mAP@0.50–0.95 from 54.50% to 55.58%. The original single-view result was 72.77% / 51.96%. The new profile combines our original nano detector, its fine-tuned follow-up and the larger model. Checkpoints and inference settings were selected on validation before this test evaluation.

[Training evidence, models and all validation comparisons](training/industrial/larger/) preserve the full experiment. Separate [PKU inference trials](training/reference-assisted/tta/) reached **87.73% test mAP@0.50**, with slightly lower stricter mAP than its original model. Uniform PKU augmentation and box calibration failed to improve test performance; those results are retained, too.

**The 90% target across all datasets remains unmet.** These official test sets were already examined in previous experiments. The latest values are reused benchmark comparisons, not fresh independent confirmation. More capacity or better validation scores did not guarantee better test results.

The notebook keeps **13 code cells**, with **378 visible code lines instead of 496 (24% shorter)**. Shared evaluation, model loading and suppression helpers replace repeated code. It implements only the selected horizontal ensemble; other experimental options remain in the training scripts. The original OpenCV threshold and area settings are frozen from development tuning, with [the tuning evidence preserved](training/opencv-settings.json), so Run All does not repeat that search.

It embeds the required model files using lossless packing. It restores and checks their exact bytes before inference; running it requires no model conversion or PyTorch. The report remains the earlier baseline study, following the request to focus on code.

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
| PKU, class-adaptive augmentation alternative | 100 | 87.73% | 45.63% |
| PKU, validation-selected region classifier | 100 | 84.58% | See saved results |
| PCB-IND, original eight-class YOLOv8n | 478 | 72.77% | 51.96% |
| PCB-IND, validation-selected horizontal views | 478 | 74.22% | 52.99% |
| PCB-IND, previous two-checkpoint ensemble | 478 | 75.53% | 54.50% |
| PCB-IND, selected three-checkpoint ensemble | 478 | 76.15% | 55.58% |

mAP is a detection measure, not classification accuracy or the localization F1 above. These are different models, datasets and class sets. PKU models need matching normal templates; the industrial model uses a single AOI crop. **90% performance across all datasets has not been established.**

The notebook recomputes the original 500-image comparison and reruns industrial one-image inference. The full industrial test metrics shown there are saved benchmark results on all 478 images. The original and improved results are distinguished. The embedded FP16 ONNX exports are for the inference demonstration; the published FP32 exports reproduce the full industrial benchmark.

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

For the latest larger-model trial and selected profile, follow the [training and inference instructions](training/industrial/larger/). The inference command is:

```sh
python training/industrial/configured_detector.py /path/to/300-by-300-image.jpg --output prediction.png
```

[Industrial training evidence and detailed instructions](training/industrial/) include the selected checkpoint, ready-to-use ONNX model, arguments, epoch history, class results, test plots and data manifest. [PKU experiments](training/reference-assisted/) preserve the normal-template pipelines and their limitations. The earlier five-epoch [combined-source experiment](training/expanded/) remains documented separately.

## Sources and limitations

- [DeepPCB paper](https://arxiv.org/abs/1902.06197) and [dataset](https://github.com/tangsanli5201/DeepPCB)
- [PKU source](https://robotics.pkusz.edu.cn/resources/datasetENG/)
- [PCB-IND v4, CC BY 4.0](https://doi.org/10.5281/zenodo.19723114) and [peer-reviewed descriptor](https://doi.org/10.1038/s41597-026-07684-4)
- [Published comparison checkpoint and model card](https://huggingface.co/thangkt/PCB-Prune-YOLO-Baseline), [authors' code](https://github.com/pnthang04/PCB-Prune-YOLO)
- [OpenCV](https://docs.opencv.org/4.x/), [Ultralytics](https://docs.ultralytics.com/models/yolov8/), [TorchVision MobileNetV3](https://docs.pytorch.org/vision/stable/models/mobilenetv3.html)

DeepPCB and PKU contain artificial defects. PCB-IND supplies real AOI regions, but the 4,789 crops are not distinct full boards, and its open-defect test subset has only 14 boxes. These results do not establish reliability on arbitrary boards or factory readiness. The report discusses source reliability, dataset bias, human accountability, privacy, inspection jobs and future evaluation.

The published comparison model card declares MIT. Ultralytics source is distributed under AGPL-3.0 with enterprise licensing available; source, datasets and pretrained weights have separate terms. PCB-IND examples are attributed to Hao Yan under CC BY 4.0, with group-added annotations and layout identified.

Fusion concept: [Weighted Boxes Fusion, Solovyev, Wang and Gabruseva](https://arxiv.org/abs/1910.13302). Our implementation limits votes per view and matching region.
