# Reference-assisted PKU experiment

This experiment extends the PCB project with an OpenCV difference pipeline and a locally trained MobileNetV3 Small region classifier. It requires the tested image and an aligned, defect-free reference of the same board. Its scores cannot be presented as single-image or factory inspection performance.

## Data and held-out evaluation

The original PKU PCB archive contains 693 annotated images with simulated defects. This experiment uses 578 compatible originals. The 115 missing-hole images are excluded because missing-hole differs from DeepPCB's pin-hole label.

- Training: 451 original images from boards 01, 04, 05, 06, 07, 08 and 09.
- Validation: 27 originals from board 10.
- Test: 100 originals from boards 11 and 12.

Rotated duplicates are excluded. Extracted training regions are augmentation and do not increase the count of independent source images. The test boards are excluded from training, checkpoint selection and box calibration. This is a small benchmark of artificial defects on two unseen test designs.

The detector encodes normal reference intensity and the positive and negative image differences into three channels. OpenCV connected components propose defect regions. A TorchVision ImageNet-pretrained MobileNetV3 Small is locally fine-tuned to classify five defect classes plus background. The output boxes are adjusted by class-specific padding chosen only on validation board 10. Classifier crops retain padding 12. Padding candidates were 4, 6, 8, 10, 12, 14, 16, 18, 20 and 24 pixels at the resized resolution.

The detection metric is mean average precision at IoU 0.50 with correct class and one-to-one matching. It includes missed defects and false detections. Region classification accuracy is a different measure and is not substituted for detection mAP. The five represented classes are open, short, mousebite, spur and copper. This experiment does not evaluate missing-hole or pin-hole.

## Reproduce

Download the original `PCB_DATASET.zip` from the [PKU dataset source](https://robotics.pkusz.edu.cn/resources/datasetENG/). The archive includes `images`, `Annotations` and `PCB_USED` directories. Keep the data local; its source limits its use to academic research.

Use Python 3.12 in a separate environment, then run from this folder:

```sh
python -m pip install -r requirements.txt
python reference_experiment.py prepare --archive /path/to/PCB_DATASET.zip --data reference-data
python reference_experiment.py train --data reference-data --output new-run --device mps --epochs 15
```

The fixed second training phase starts from the first phase's validation-selected checkpoint, trains 15 more epochs and reduces the learning rate:

```sh
python reference_experiment.py train --data reference-data --output new-run/refinement --device mps --epochs 15 --initialize new-run/best.pt --learning-rate .0001
```

Use `--device cpu` on computers without Apple Silicon. On supported NVIDIA hardware use `--device cuda`. Training downloads general ImageNet weights from TorchVision. Exact training trajectories can differ across devices.

Calibrate each phase's validation-selected checkpoint on validation data. Select the checkpoint and calibration with the higher validation mAP, then evaluate the selected pair on test data. Never select between models using their test results.

```sh
python reference_experiment.py calibrate --data reference-data --weights best.pt --output calibration
python reference_experiment.py evaluate --data reference-data --weights best.pt --calibration calibration.json --split test
```

The recorded `best.pt` and `calibration.json` can be evaluated directly without retraining. Raw datasets are not committed. `results.json`, histories and logs document the recorded experiments.

## Inspect an image pair

```sh
python reference_detector.py --test /path/to/defective.jpg --reference /path/to/normal.JPG --weights best.pt --calibration calibration.json --output prediction.jpg
```

The display confidence threshold defaults to 0.25. Evaluation uses all retained defect proposals and their class probabilities. The normal template must share the camera view and alignment. The script does not align arbitrary new image pairs automatically.

The separate DeepPCB detector and its original checkpoint remain in `../runs/train`. A source-specific detector is used for PKU; this experiment does not establish that one shared model reaches 90% on both datasets.

Sources: [PKU dataset](https://robotics.pkusz.edu.cn/resources/datasetENG/), [TorchVision MobileNetV3](https://docs.pytorch.org/vision/stable/models/mobilenetv3.html), [OpenCV](https://docs.opencv.org/4.x/), [Ultralytics metrics implementation](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/utils/metrics.py).

## Original ROI experiment results

The selected phase is `roi-cnn-refined`. Validation mAP@0.50 is 97.27%; held-out PKU test mAP@0.50 is **84.58%** on 100 images. DeepPCB's separately trained detector remains at **95.90%** on 500 official test images. **The 90% target is not met on both datasets.**

| PKU defect class | Test AP@0.50 |
|---|---:|
| open | 94.87% |
| short | 42.06% |
| mousebite | 99.47% |
| spur | 90.82% |
| copper | 95.69% |

Short-circuit defects have the weakest test performance. The 97.27% validation result came from one validation board and did not generalize to the two held-out designs. More epochs at the lower learning rate did not establish a 90% test result.

The completed 20-epoch reference-assisted YOLO comparison scored **87.11% test mAP@0.50** (79.59% precision, 82.40% recall; mAP@0.50–0.95 46.15%). Its best validation mAP was 70.47%. This is reported as a comparison; model selection still uses validation scores. Its checkpoint, epoch history and log are in `yolo-comparison/`. Reproduce it after data preparation with `python reference_yolo.py --data reference-data --device mps --epochs 20`.


## Later inference comparisons

The [recorded inference trials](tta/) preserve the frozen YOLO checkpoint and all original splits. Class-adaptive augmentation reached **87.73% test mAP@0.50 / 45.63% mAP@0.50–0.95**, compared with the original YOLO result of 87.11% / 46.15%. Thus the best observed AP@0.50 increased, while stricter AP fell slightly. Uniform augmentation reached 85.83%; a further validation-selected box calibration fell to 70.45% on test and is rejected. The 90% target remains unmet. These are subsequent exploratory comparisons on an already-examined benchmark, not independent confirmation. Matching normal references are still required.
