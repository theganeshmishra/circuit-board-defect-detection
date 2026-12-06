# PCB-IND v4 local training and evaluation

This additional dataset contains **4,789 unique 300 × 300 image patches**. These are regions captured by an industrial automated optical inspection system, rather than 4,789 distinct full circuit boards.

| Official split | Images | Valid defect boxes |
|---|---:|---:|
| Train | 3,833 | 4,746 |
| Validation | 478 | 638 |
| Test | 478 | 547 |
| Total | 4,789 | 5,931 |

The eight native classes, in ID order 0–7, are mouse_bite, missing_copper, scratch, spurious_copper, copper_burr, stain, short and open. The release's `classes.json` is used as the authority. These differ from our previous six-class DeepPCB model and must not be silently remapped.

## Preparation and checks

From the repository root, using the training environment:

```sh
python training/prepare_industrial_data.py
```

The script downloads the pinned v4 archive, verifies the publisher's MD5 checksum and extracts only its YOLO-format image set. COCO and VOC copies are not counted again. It preserves the official split, checks image decoding, dimensions, class IDs and normalized box values, and records image hashes in [manifest.csv](manifest.csv). Raw files stay local under `training/industrial/dataset/` and are excluded from Git.

To reuse an existing archive or choose another local destination:

```sh
python training/prepare_industrial_data.py --archive /path/to/PCB-IND-v4.zip --output /path/to/empty-dataset-directory
```

All 4,789 images decoded successfully. No exact decoded-image duplicates or filename-prefix overlaps were found between splits. Prefixes are grouping proxies, not verified board identities; this check does not establish board independence or rule out near duplicates.

One invalid zero-height box was excluded from `val/5799_t_038.txt`. That image and its four valid boxes were retained. The excluded row is absent from the release's corresponding COCO annotations, too. [data_summary.json](data_summary.json) records the exact excluded YOLO row and the per-class counts. All other YOLO annotations are preserved.

## Improved inference code

The latest [three-checkpoint profile](larger/) reaches **76.15% test mAP@0.50 and 55.58% mAP@0.50–0.95** on the reused benchmark, after a 60-epoch larger-model trial. The notebook demonstrates this profile; the report remains the original baseline study. The [previous two-checkpoint ensemble](fine-tune/) remains reproducible.


The [multiview implementation](multiview/) improves the reused industrial benchmark from **72.77% to 74.22% mAP@0.50**, using the same checkpoint. It runs original and horizontally flipped views, reverses the image transformation and merges matching predictions. Validation selected this method before testing. The original single-view training evidence below remains the baseline. The report describes that earlier study.

## Completed local training

YOLOv8n completed **40 epochs**, initialized from general COCO weights. Training was interrupted after two epochs and resumed. Validation mAP@0.50–0.95 selected **epoch 40**. Test was not used for training or checkpoint selection.

| Official test measure | Result |
|---|---:|
| Precision | 74.05% |
| Recall | 68.00% |
| mAP@0.50 | 72.77% |
| mAP@0.50–0.95 | 51.96% |

Full class results and environment versions are in [result.json](result.json). [results.csv](results.csv), [args.yaml](args.yaml) and [training-summary.log](training-summary.log) preserve the run. [best.pt](best.pt) is the selected original checkpoint; [model.onnx](model.onnx) is a ready-to-use OpenCV export. Its numerical agreement was checked on 16 validation images, with details in `result.json`. Reported mAP is from the original checkpoint, rather than a recomputation by the notebook demo.

To reproduce training from the repository root, after preparation:

```sh
python -m pip install -r training/requirements.txt
PYTORCH_ENABLE_MPS_FALLBACK=1 python training/train_industrial.py --device mps
```

Use `--device cpu` on a CPU machine. An interrupted run can be resumed using `--resume path/to/last.pt` together with its data configuration (`--data path/to/data.yaml`). The saved checkpoint retains the planned epoch count and optimizer state.

To recompute all official test metrics from the saved checkpoint, after preparing the dataset:

```sh
python training/industrial/evaluate.py --device mps
```

Optional ONNX re-export (unnecessary for Run All): install `training/industrial/export-requirements.txt`, then run `training/industrial/export_onnx.py`.

Run the exported model on a 300 × 300 colour crop without PyTorch:

```sh
python training/industrial/predict_onnx.py /path/to/image.jpg --output prediction.png
python -m unittest discover -s training/industrial -p 'test_*.py'
```

The notebook embeds the latest ensemble exports and a credited example, so it works as a single executable file. [validation-history.png](validation-history.png) plots validation only. [example_selection.json](example_selection.json) records the first-filename selection rule for illustrated test cases, without selecting for prediction success.

## Limits

The eight native classes differ from our DeepPCB detector. Scores must be reported separately from earlier datasets and localization F1. These crops do not include normal reference templates, so the original reference-assisted pipeline cannot be applied directly. AOI crops can place defects near their centres; crop-level detection does not establish full-board search performance. Open defects have just 101 training and 14 test boxes. No claim of 90% performance across all datasets is made.

## Attribution

Hao Yan, Fujian Polytechnic Normal University. *PCB-IND: Industrial Printed Circuit Board Surface Defect Dataset for Object Detection*, v4 release. [Zenodo dataset and licence](https://doi.org/10.5281/zenodo.19723114), **CC BY 4.0**. [Associated Scientific Data paper](https://doi.org/10.1038/s41597-026-07684-4).

The image files are unchanged. The sole annotation exclusion is documented above. Retain this attribution and the change notice when sharing the prepared data.
