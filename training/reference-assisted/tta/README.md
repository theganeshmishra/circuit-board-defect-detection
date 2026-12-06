# PKU inference comparisons

These experiments keep the original locally trained reference-assisted YOLOv8n checkpoint frozen. Input combines a matching normal reference with positive and negative differences; this is not ordinary single-image detection. All comparisons preserve the audited 451 training / 27 validation / 100 test images. The model outputs six classes, with five represented defect types in this compatible subset. Missing-hole images remain excluded for the original documented taxonomy reason; no additional difficult classes or test images are removed.

## Actual results

| Method | Validation mAP@0.50 | Validation mAP@0.50–0.95 | Test mAP@0.50 | Test mAP@0.50–0.95 |
|---|---:|---:|---:|---:|
| Original single view | 70.47% | 32.10% | 87.11% | 46.15% |
| Uniform built-in augmentation | 71.53% | 35.17% | 85.83% | 44.33% |
| Class-adaptive augmentation | 73.87% | 34.91% | **87.73%** | 45.63% |
| Class-adaptive augmentation plus box calibration | 75.53% | 38.73% | 70.45% | 37.70% |

The best observed test mAP@0.50 is **87.73%, below the 90% target**. Its stricter mAP is slightly below the original model's 46.15%; do not claim improvement in every test measure. The box-calibrated variant failed to generalize and is rejected. All results, including the poor calibration result, are preserved.

**This is a reused benchmark, not fresh independent confirmation.** The same 100 test images on boards 11 and 12 had already been examined for the baseline. The class-adaptive and calibrated comparisons are subsequent exploratory work after earlier aggregate test results were known. Parameters are derived from validation only; no per-class test metrics select the augmented classes or box scales. More independent board-level validation is needed before claiming robust generalization.

## Methods and evidence

1. **Uniform augmentation:** one fixed built-in Ultralytics protocol uses scales 1.0, 0.83 and 0.67, with a horizontal flip at the middle scale. It improved both validation measures, then reduced the reused-test result. [Plan](plan.json), [result](result.json).
2. **Class-adaptive augmentation:** use augmented predictions only for classes that improve both validation AP measures; preserve single-view predictions for other classes. The validation rule selected open, mousebite and spur. Predictions keep their selected source, are ranked by confidence and retain the original maximum 300 detections. [Plan](class-adaptive-plan.json), [result](class-adaptive-result.json), [code](../reference_tta.py).
3. **Box calibration:** try one fixed grid of width/height scales around box centres: 0.75, 0.9, 1.0, 1.1, 1.25 and 1.5. Per class, allow only factors that do not decrease either validation AP measure; choose best AP@0.50, then stricter AP, then the factor closest to 1. Unrepresented classes retain 1. The selected scales were 1.1 for open, 1.5 for short and 1.0 otherwise. The calibration changes coordinates after NMS, without changing scores, classes or the detection limit. Cached validation first had to reproduce the live standard evaluator exactly. [Plan](box-calibration-plan.json), [full grid and result](box-calibration-result.json), [code](../reference_box_calibration.py).

Validation contains only one board design. The large gap between better calibrated validation and much worse test performance demonstrates that tuning one board can overfit its annotation/geometry characteristics. The experiment does not justify replacing measured test results with a validation score.

## Reproduce

Use the original PKU archive and the existing preparation instructions in the parent README. Install the repository's separate training requirements. From the repository root, with prepared paired-channel images and labels:

```sh
python training/reference-assisted/uniform_tta.py --data /path/to/reference-data
python training/reference-assisted/reference_tta.py --data /path/to/reference-data
python training/reference-assisted/reference_box_calibration.py --data /path/to/reference-data
```

The scripts use the published frozen checkpoint by default and create new local run directories. Uniform control can be limited to validation with `--validation-only`. Class-adaptive selection reads the recorded uniform validation comparison and verifies its checkpoint hash. Calibration verifies cached-versus-live metrics before using cached predictions for its grid. Test evaluation is gated on validation improvement. The scripts run on CPU so they can coexist with the separate industrial training job. Raw images, generated configurations and temporary runs are excluded from Git.

Checks:

```sh
python -m unittest discover -s training/reference-assisted -p 'test_*.py'
```

Four tests cover validation-only class selection, class-specific prediction sources, the detection limit, exact identity geometry and rejection of calibration factors that harm either validation AP measure. They require the separate training environment and are skipped without those dependencies.

Sources: [PKU academic dataset](https://robotics.pkusz.edu.cn/resources/datasetENG/), [Ultralytics YOLOv8](https://docs.ultralytics.com/models/yolov8/). Model and source terms remain those described in the parent project documentation.
