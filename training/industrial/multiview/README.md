# Horizontal-view PCB-IND inference code

This version remains reproducible. The later [two-checkpoint ensemble](../fine-tune/) improves the reused test benchmark to 75.53% mAP@0.50.

The trained YOLOv8n checkpoint is frozen. Five predefined inference protocols were compared on the 478 validation images: identity, horizontal flip, horizontal/vertical flips, quarter-turn rotations and eight dihedral views. Horizontal flip was selected using validation mAP@0.50–0.95 and improved both validation measures.

| Measure | Original baseline | Horizontal view fusion |
|---|---:|---:|
| Validation mAP@0.50 | 82.59% | 83.87% |
| Validation mAP@0.50–0.95 | 58.18% | 59.28% |
| Test mAP@0.50 | 72.77% | 74.22% |
| Test mAP@0.50–0.95 | 51.96% | 52.99% |

Test evaluation uses the same 478 images and 547 boxes. **This is a reused benchmark, not fresh independent confirmation.** No test images enter training or protocol selection. Full class results are in [result.json](result.json); [selection.json](selection.json) records all validation comparisons. The 90% target has not been achieved across all datasets.

## Run the improved model

Only OpenCV and NumPy are needed for image inference:

```sh
python training/industrial/multiview.py /path/to/300-by-300-image.jpg --output prediction.png
```

[model.onnx](model.onnx) is a ready-to-use FP32 export of the original group checkpoint. Input preparation exactly matches the original rectangular validator: resize to 320 × 320 and add a 16-pixel grey border, making 352 × 352. Predictions are mapped back before confidence-weighted box fusion at IoU 0.55. Each view contributes at most one vote per region, and class-aware suppression follows. The display confidence cutoff is 0.25; AP evaluation retains scores above 0.001.

To recreate the FP32 export from the saved checkpoint, install the parent training and export requirements, then run:

```sh
python training/industrial/export_onnx.py --fp32 --size 352 --output training/industrial/multiview/model.onnx
```

The latest notebook combines a smaller FP16 copy of this export with the fine-tuned detector for one-image inference. Its numerical agreement was checked on 16 validation images; details are in `result.json`. Full benchmark values above use the FP32 export.

## Reproduce the benchmark

Prepare the dataset first, then use the separate training environment for the standard detection metrics:

```sh
python training/industrial/evaluate_multiview.py --split test
python training/industrial/evaluate_multiview.py --split val --select
```

The second command compares protocols on validation only. Selection on test is rejected. Results are written to new local directories under `multiview/runs/`, preserving the published results. To use a different dataset location, add `--data /path/to/data.yaml`.

## Checks and alternative attempts

```sh
python -m unittest discover -s training/industrial -p 'test_*.py'
```

Nine OpenCV-only checks cover transforms, box fusion, independent votes, class-aware suppression, padding and channel order. Three further training-metric checks run when the training dependencies are installed; they are skipped in an OpenCV-only environment. The custom metric implementation reproduced the original validator's validation results exactly before use.

A 20-epoch context-region classifier did not beat the validation baseline. A two-view close-up/context classifier was stopped after 14 completed epochs without a validation gain. Neither classifier was selected or tested. Their scripts and validation histories are retained under `refine_classifier.py`, `refinement/` and `refinement-two-view/` for transparency. Generated caches remain local. Augmented crops do not increase the count of 4,789 independent source images.

Dataset source: [PCB-IND v4, Hao Yan, CC BY 4.0](https://doi.org/10.5281/zenodo.19723114). Model initialization and upstream library terms are described in the parent project README.
