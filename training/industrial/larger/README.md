# Completed larger-model trial and selected detector

The requested 90% target was **not achieved across all datasets**. On PCB-IND, the selected three-checkpoint profile reached **76.15% test mAP@0.50 / 55.58% mAP@0.50–0.95**, compared with 75.53% / 54.50% for the previous ensemble. The original single-view detector reached 72.77% / 51.96%.

## Training and validation selection

YOLOv8s completed **60 local epochs**, initialized from general COCO weights. The audited split remains **3,833 train / 478 validation / 478 test**, with all eight native classes and all 4,789 original AOI crops. No new test images or augmented copies were counted as extra independent data.

Training used 320-pixel inputs, batch 32, seed 42, AdamW with initial learning rate 0.0015, cosine decay, mild colour/geometric augmentation, horizontal/vertical flips and inverse-training-frequency class loss weights raised to power 0.5. Mosaic and mixup were disabled. Validation mAP@0.50–0.95 selected **epoch 51**. The saved checkpoint's standard validation result was 79.28% / 56.12%. The standalone larger configuration did not surpass the previous nano ensemble. Its diversity helped the combined profile selected below.

[best.pt](best.pt), [training-result.json](training-result.json), [args.yaml](args.yaml), [results.csv](results.csv) and [training-summary.log](training-summary.log) preserve the experiment. Wall time includes long laptop sleep intervals, so it must not be treated as continuous compute time.

Five fixed larger-model view protocols and one fixed three-checkpoint horizontal combination were recorded before comparison. Two subsequent exploratory probes used the frozen nano models: native-canvas inference failed the original two-metric validation rule, while class-preserving fusion improved both measures. The latter was included in final validation selection; it was not selected for a new test evaluation. [plan.json](plan.json) records this chronology.

All candidates had to strictly exceed both previous validation measures, then maximize validation mAP@0.50–0.95:

| Inference candidate | Validation mAP@0.50 | Validation mAP@0.50–0.95 |
|---|---:|---:|
| identity | 78.81% | 55.41% |
| horizontal | 80.76% | 56.87% |
| flips | 81.52% | 57.20% |
| rotations | 80.57% | 54.85% |
| dihedral | 80.85% | 55.03% |
| three-checkpoint-horizontal | 86.12% | 61.83% |
| frozen-classwise-horizontal | 86.09% | 60.94% |

The selected **three-checkpoint-horizontal** method combines original and horizontal views from the original nano checkpoint at resize 320, its follow-up at 416, and the larger checkpoint at 320. Each receives a 16-pixel grey border, giving canvases 352 / 448 / 352. Predictions return to native 300 × 300 coordinates. Scores average across six views, and matching boxes are confidence-weighted at IoU 0.55, followed by class-aware NMS at 0.7. AP retains scores above 0.001; image display uses confidence 0.25.

## Final measured result

| Measure | Previous two-model ensemble | Selected three-model ensemble |
|---|---:|---:|
| Validation mAP@0.50 | 85.91% | 86.12% |
| Validation mAP@0.50–0.95 | 60.75% | 61.83% |
| Test mAP@0.50 | 75.53% | 76.15% |
| Test mAP@0.50–0.95 | 54.50% | 55.58% |

The full evaluation covers **478 test images / 547 boxes**. Test precision is 76.81% and recall 70.55% at the evaluator's precision–recall operating point. Full per-class AP and comparisons are in [evaluation.json](evaluation.json) and [release-result.json](release-result.json). These are detection mAP measures, not classification accuracy.

**The test benchmark had already been examined for earlier project versions. This is a reused benchmark comparison, not fresh independent confirmation.** Training and candidate selection used train/validation only. A release guard retains the previous release if candidate test mAP@0.50 fails to improve; this guard uses an already-examined benchmark and is disclosed in the release metadata. No classes or difficult test images were removed. Open defects have only 14 test boxes.

The [dataset paper, Table 6](https://pmc.ncbi.nlm.nih.gov/articles/PMC13619565/) reports a best test mAP@0.50 of 76.2% among its evaluated detectors and 73.0% for its YOLOv8s setting. Those are the authors' separate experiments. Larger model size does not establish 90% performance. The report remains the earlier baseline study, following the request to focus on code.

## Run the frozen profile

Only OpenCV and NumPy are needed for image inference, with no training or conversion:

```sh
python training/industrial/configured_detector.py /path/to/300-by-300-image.jpg --output prediction.png
```

[deployment.json](deployment.json) lists the three ready-to-use FP32 exports and checks their hashes: `../multiview/model.onnx`, `../fine-tune/model.onnx` and [model.onnx](model.onnx). The profile uses six forward passes instead of the previous four, so the gain has a compute cost.

The notebook embeds FP16 demonstration copies. Those were checked on 16 validation images; display class multisets agreed on all 16. Model packing is lossless and restored bytes are checked before inference. Full benchmark values above use FP32 exports, while Run All recomputes one-image FP16 inference and displays saved full-test metrics.

With the separate training environment and prepared dataset, reproduce all metrics:

```sh
python training/industrial/evaluate_profile.py --split test
python training/industrial/evaluate_profile.py --split val
```

Add `--data /path/to/data.yaml` if needed. Outputs go into new local directories under `larger/runs/`, preserving the recorded evidence. The public evaluator reads a frozen profile and cannot select a new protocol on test.

## Reproduce the larger-model trial

Prepare PCB-IND and install `training/requirements.txt`, then:

```sh
PYTORCH_ENABLE_MPS_FALLBACK=1 python training/industrial/train_larger.py --device mps
```

Use `--device cpu` when needed, or add `--data /path/to/data.yaml`. The script trains and validates only. Existing runs are preserved by incrementing output names; interrupted runs support `--resume path/to/last.pt`. Raw images, temporary exports and optimizer checkpoints remain local.

Optional re-export requires the separate export dependencies:

```sh
python training/industrial/export_onnx.py --checkpoint training/industrial/larger/best.pt --fp32 --size 352 --output training/industrial/larger/model.onnx
```

Re-export can change ONNX metadata and file hashes; the published frozen exports reproduce the benchmark. Run All does not need export tools. [verification.json](verification.json) records the final notebook, model and public-benchmark checks.

Sources: [Ultralytics YOLOv8](https://docs.ultralytics.com/models/yolov8/), [PCB-IND v4, Hao Yan, CC BY 4.0](https://doi.org/10.5281/zenodo.19723114), [Weighted Boxes Fusion](https://arxiv.org/abs/1910.13302). Library and initialization terms remain those described in the parent README.
