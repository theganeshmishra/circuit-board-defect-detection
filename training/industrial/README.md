# PCB-IND v4: prepared industrial dataset

This additional dataset contains **4,789 unique 300 × 300 image patches**, within the requested 4,000–5,000 range. These are regions captured by an industrial automated optical inspection system, rather than 4,789 distinct full circuit boards. The larger DsPCBSD+ dataset is excluded.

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

## Training status and limits

**Prepared and checked; not yet trained or evaluated.** Existing DeepPCB and PKU scores are unchanged and do not describe PCB-IND. A separate eight-class detector needs training, checkpoint selection using validation only, and one final held-out test evaluation. No 90% result is claimed.

The original reference-assisted pipeline also requires matching normal images, which this release does not supply. AOI crops can place defects near the centre; results on these crops would not establish full-board inspection performance. Open defects have only 101 training boxes and 14 test boxes, so class-specific uncertainty matters.

## Attribution

Hao Yan, Fujian Polytechnic Normal University. *PCB-IND: Industrial Printed Circuit Board Surface Defect Dataset for Object Detection*, v4 release. [Zenodo dataset and licence](https://doi.org/10.5281/zenodo.19723114), **CC BY 4.0**. [Associated Scientific Data paper](https://doi.org/10.1038/s41597-026-07684-4).

The image files are unchanged. The sole annotation exclusion is documented above. Retain this attribution and the change notice when sharing the prepared data.
