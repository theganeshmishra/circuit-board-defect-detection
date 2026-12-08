# Circuit Board Defect Detection with OpenCV

**Ganesh Mishra · Lakshya Sharma · Sagar Patel**
Guide: **Dr Himanshu Patel**

The main project uses **one dataset: DeepPCB**. It compares a reference-based OpenCV inspection pipeline with **our own locally trained YOLOv8n model**, run through OpenCV DNN. This keeps the 30-mark submission focused on working code, computer-vision understanding and clear interpretation.

## Main files

- [Jupyter notebook](Circuit%20Board%20Defect%20Detection.ipynb)
- [Project report](Circuit%20Board%20Defect%20Detection%20Report.docx)

The report and notebook cover the same DeepPCB study. The current notebook has 26 cells across 20 main steps; the measured results and inspection methods are unchanged. The report covers the rubric criteria, evaluates sources, explains the OpenCV methods and discusses the measured limitations.

The notebook is self-contained: it embeds our FP32 model and training history. **26 code cells**, **361 visible code lines**, approximately **13.7 MiB**. It processes **all 3,000 image files: 1,500 defective images and 1,500 normal references**, and separately recomputes the **official 500-image test score**, rather than displaying a cached neural-network score. The all-image diagnostic includes training and validation images. No PyTorch or model conversion is required to run it.

## Run

**VS Code:** install the Python and Jupyter extensions, open the notebook, select a Python kernel and choose **Run All**. **Colab:** upload the notebook and choose **Runtime → Run all**. The first cell installs missing NumPy, OpenCV and Matplotlib into the active kernel. Internet is needed for missing packages and the first pinned DeepPCB download (about 87 MiB); models are already embedded. A CPU is sufficient. The download reports progress, uses a 30-second socket timeout, retries up to three times and validates the ZIP before saving it. Seven small, collapsed data cells avoid sending the entire embedded model as one oversized code cell.

The corrected **26-cell notebook passed complete local Python 3.9.6 and 3.12.14 kernel runs**, processing all 3,000 files without errors, and **13 automated tests passed in each environment**. A full **Google Colab CPU run on Python 3.13.18 / OpenCV 5.1.0** also completed with the same 95.97% test mAP50 and 85.30% all-file diagnostic accuracy. Allow around 15–20 minutes for the complete 3,000-file Colab CPU evaluation; start Run All once and follow its progress messages. The earlier 20-cell layout also passed the VS Code interface on Python 3.12.16. Details are recorded in [verification.json](training/deeppcb/verification.json).

Alternatively:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter notebook
```

## Explain the notebook

Follow the same sequence as the numbered sections: **load pairs → find differences → align images → run our model → evaluate → inspect results**. The 20 numbered steps cover 26 code cells: 19 setup, processing and visualization cells plus seven collapsed model-data cells. The notebook includes short **What to explain** notes and a **one-minute explanation**. Descriptive names distinguish development pairs, test pairs, label boxes and the model's confidence threshold. Evaluation helpers keep box matching and AP calculation separate from the main image loop.

The graphs appear directly beneath their plotting cells. Optional PNG exports are in [notebook-graphs/](notebook-graphs/).

## Data and measured results

DeepPCB contains **1,500 original image pairs** and six defect classes. Our neural model used **800 training / 200 validation / 500 official test images**. The classical OpenCV settings were selected from the 1,000 development pairs; this rerun uses frozen settings. The test set has been examined during earlier project work, as disclosed below.

- Registered OpenCV baseline: **73.00% localization F1**, class-agnostic IoU ≥ 0.33.
- Our model, refreshed OpenCV FP32 evaluation: **95.97% mAP50 / 69.96% mAP50–95**, on **all 500 test images / 3,140 boxes**, with all six classes included.
- Our model under the shared localization rule: **86.31% precision / 96.82% recall / 91.26% F1**.
- Binary image-level accuracy: **85.30% (2,559 / 3,000 files)** at confidence 0.25. All 1,500 defective files were flagged; 1,059 normal references were left clear. This diagnostic includes training and validation files and does not assess defect class or box fit.

**The model processes 3,000 files from 1,500 pairs.** The official detection test contains 500 defective images. The other 1,000 defective images include 800 training and 200 validation images. Both files in every pair pass through the model, giving **3,000 processed files**. Normal references receive a separate false-alarm check at confidence 0.25. These are paired files, not 3,000 independent board designs. The combined defective-image diagnostic score is not held-out test performance; the separate 500-image result is the test result. No image flips or repeated copies are counted as new independent images.

The full paired-file diagnostic found **441 / 1,500 normal references with predicted defects (29.40%)** at confidence 0.25, comprising 773 boxes. This false-alarm diagnostic is separate from defective-image AP and exposes a limitation for clean-board acceptance. Clean training negatives and validation-based threshold selection are future work; linked test references must not enter training.

F1 and mAP measure different conditions. mAP50 is a detection measure, not image-classification accuracy. The original PyTorch test log recorded **95.90% / 69.91%**; the refreshed OpenCV backend/postprocessing gives slightly different values. The notebook recomputes its own values directly.

Our exact checkpoint is [best.pt](training/runs/train/weights/best.pt), with [20-epoch training history](training/runs/train/results.csv), [training log](training/training.log) and [original test plots](training/runs/official-test/). The checkpoint matches the original local training artifact byte for byte. The model is initialized from general COCO weights and trained by the group; it is not the published PCB-Prune checkpoint used in an earlier project version.

## Reproduce training

Use a separate training environment with `training/requirements.txt`:

```sh
python3.12 -m venv training/.venv
source training/.venv/bin/activate
python -m pip install -r training/requirements.txt
python training/train.py --device mps --epochs 20
```

Use `--device cpu` on other machines. Training creates the 800/200 development split with seed 42 and evaluates the selected checkpoint on the official 500-image test split. Full neural training is separate from **Run All**. Frozen OpenCV threshold/area tuning evidence remains in [opencv-settings.json](training/opencv-settings.json).

To reproduce the refreshed OpenCV benchmark without PyTorch:

```sh
python training/evaluate_deeppcb.py
python training/evaluate_deeppcb.py --split all
python training/evaluate_deeppcb.py --split all --include-references
```

The default command evaluates only the official test set. `--split all` writes a separately named diagnostic result that explicitly records training/validation exposure. Adding `--include-references` also evaluates normal templates, records 3,000 processed files for the full dataset, and reports normal-image false alarms separately. AP still applies to the defective-image cohort.

The ready FP32 export is [model.onnx](training/deeppcb/model.onnx). Optional re-export uses `python training/export_deeppcb.py` in the separate training/export environment; running the notebook does not need export dependencies.

## Scope and limitations

DeepPCB uses artificial defects and limited capture conditions. These results do not establish factory readiness, performance on real production boards or accuracy on other datasets. The official test has been examined during earlier project work; this rerun checks reproducibility and is not fresh independent confirmation. Human review, accountability for missed defects, and board-layout privacy remain important.

Earlier PKU and PCB-IND studies remain under `training/reference-assisted/` and `training/industrial/` as historical extensions. They are **not part of the main notebook** and their results are not claimed for this model. The extra PCB-IND run was stopped when the group selected this simpler scope; its valid epoch-19 checkpoint and unfinished work are preserved locally outside the submission.

## Sources

- [DeepPCB paper](https://arxiv.org/abs/1902.06197) and [dataset](https://github.com/tangsanli5201/DeepPCB)
- [OpenCV documentation](https://docs.opencv.org/4.x/)
- [Ultralytics YOLOv8](https://docs.ultralytics.com/models/yolov8/) and [metrics reference](https://docs.ultralytics.com/reference/utils/metrics/)
- [Szeliski's computer-vision textbook](https://szeliski.org/Book/)
- [Petkov and Ivanova's PCB inspection review](https://doi.org/10.11591/eei.v13i4.7601)
- [OMRON PCB inspection industry context](https://industrial.omron.eu/en/industries/automotive-electric-vehicle-manufacturing/adas-ecu-and-electronics/pcb-inspection)

Ultralytics code and derivatives retain their applicable AGPL-3.0 terms; datasets, other libraries and general initialization weights have their own terms. The project cites the original sources and does not claim their work as the group's contribution.
