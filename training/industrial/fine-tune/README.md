# Additional training and the selected ensemble

PCB-IND v4 contains 4,789 original 300 × 300 AOI crops: 3,833 training, 478 validation and 478 test. No new images or synthetic copies were counted as extra independent data. The eight native classes and audited split are unchanged.

## Training and selection

We fine-tuned our original 40-epoch YOLOv8n checkpoint for **15 additional epochs**, using 416-pixel training inputs, batch 16, seed 42 and AdamW at learning rate 0.0002. Mild colour/geometric augmentation was used, without mosaic or mixup. Inverse training-class-frequency weights raised to power 0.5 emphasized rare classes. This was local Apple M4/MPS training. Elapsed wall time includes laptop inactivity intervals.

Maximum validation mAP@0.50–0.95 selected **follow-up epoch 13**. The saved checkpoint achieved 82.78% / 58.06% standalone validation mAP. [results.csv](results.csv), [args.yaml](args.yaml), [result.json](result.json), [training-summary.log](training-summary.log) and [best.pt](best.pt) preserve this experiment. The initial checkpoint hash is recorded.

We compared five fixed inference protocols at resize 320 and 416, using validation only. The [recorded plan](plan.json) explains that it was written while training was already in progress, after two validation controls. A replacement had to exceed **both** published validation measures, then maximize stricter mAP. The strongest horizontal follow-up raised mAP@0.50 to 84.97% but reduced stricter mAP to 59.06%; therefore the standalone follow-up was rejected. No standalone test evaluation was run. [All comparisons](validation-comparison.json) and the [decision](selection.json) are retained.

| Resize | Views | Validation mAP@0.50 | Validation mAP@0.50–0.95 |
|---|---|---:|---:|
| 320 | identity | 82.39% | 56.36% |
| 320 | horizontal | 82.58% | 57.92% |
| 320 | flips | 82.21% | 57.08% |
| 320 | rotations | 78.05% | 53.09% |
| 320 | dihedral | 79.11% | 53.82% |
| 416 | identity | 83.23% | 57.44% |
| 416 | horizontal | 84.97% | 59.06% |
| 416 | flips | 84.39% | 58.33% |
| 416 | rotations | 82.21% | 55.72% |
| 416 | dihedral | 82.31% | 56.02% |

We then recorded one **subsequent exploratory ensemble comparison**, rather than changing that rejection rule. Original and horizontal views from the original checkpoint (resize 320, canvas 352) and the new checkpoint (resize 416, canvas 448) contribute four equal-weight score votes. Confidence-weighted box fusion uses the existing IoU 0.55, followed by class-aware NMS. Boxes are first mapped to the original 300 × 300 crop. No weight or threshold search was used. The [ensemble plan](ensemble-plan.json) records this follow-up.

## Measured comparison

| Measure | Original single view | Original horizontal views | Two-checkpoint ensemble |
|---|---:|---:|---:|
| Validation mAP@0.50 | 82.59% | 83.87% | 85.91% |
| Validation mAP@0.50–0.95 | 58.18% | 59.28% | 60.75% |
| Test mAP@0.50 | 72.77% | 74.22% | 75.53% |
| Test mAP@0.50–0.95 | 51.96% | 52.99% | 54.50% |

The ensemble passed both validation requirements before evaluation on all **478 official test images / 547 boxes**. Test precision is 72.28% and recall 70.81%, at the evaluator's precision–recall operating point. Full per-class results are in [ensemble-result.json](ensemble-result.json). These are detection mAP measures, not classification accuracy. The ensemble uses four forward passes instead of the previous two.

**The test set was already examined for the baseline and horizontal-view method. This is a reused benchmark comparison, not fresh independent confirmation.** No test images entered training or validation selection. The requested 90% target across all datasets remains unmet. In particular, the open-defect test class has only 14 boxes. The report remains the earlier baseline study; this update focuses on code.

## Run without retraining

From the repository root, with OpenCV and NumPy installed:

```sh
python training/industrial/ensemble.py /path/to/300-by-300-image.jpg --output prediction.png
```

The command loads the ready-to-use FP32 exports in `../multiview/model.onnx` and [model.onnx](model.onnx); no PyTorch or model conversion is needed for inference. The notebook embeds smaller FP16 copies and reruns the same one-image code. Both copies were checked on 16 validation images; the ensemble's displayed class multisets agreed on all 16. Full benchmark values above use FP32.

With the separate training environment and prepared dataset, reproduce the full benchmark:

```sh
python training/industrial/evaluate_multiview.py --ensemble --split test
python training/industrial/evaluate_multiview.py --ensemble --split val
```

Add `--data /path/to/data.yaml` for a different local dataset location. Results go into new local directories under `../multiview/runs/`; `run.json` records both model hashes, image count and input sizes. The ensemble protocol is fixed, so combining it with `--select` or different inference settings is rejected.

## Reproduce fine-tuning

First prepare PCB-IND and install `training/requirements.txt`, as described in the parent README. Then:

```sh
PYTORCH_ENABLE_MPS_FALLBACK=1 python training/industrial/finetune.py --device mps
```

Use `--device cpu` when needed, or add `--data /path/to/data.yaml`. This script trains and validates only, selects its checkpoint by validation mAP@0.50–0.95, and never evaluates test. It preserves existing runs by incrementing their directories. Resume an interrupted run with `--resume path/to/last.pt` and the matching data path.

To reproduce both validation sweeps, export the follow-up checkpoint at canvas 352 and 448, then run `evaluate_multiview.py --split val --select --resize 320` or `416` with `--model /path/to/corresponding-export.onnx`. To recreate the deployed fine-tuned component:

```sh
python training/industrial/export_onnx.py --checkpoint training/industrial/fine-tune/best.pt --fp32 --size 448 --output training/industrial/fine-tune/model.onnx
```

Re-exporting may change ONNX metadata and its file hash; the published frozen exports reproduce the recorded benchmark. The normal notebook run needs no export tools.

## Checks

```sh
python -m unittest discover -s training/industrial -p 'test_*.py'
```

Nine OpenCV-only tests cover input padding, RGB order, inverse transforms, fusion, independent votes, class-aware suppression and combining different model resolutions in original image coordinates. Three additional training-metric checks run when training dependencies are installed. Notebook checks and public benchmark reproduction are recorded in `verification.json`.

Dataset: [Hao Yan, PCB-IND v4, CC BY 4.0](https://doi.org/10.5281/zenodo.19723114). Initial model and library terms are described in the project README. Raw datasets, temporary exports and training caches remain outside Git.
