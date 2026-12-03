"""Download, validate and prepare PCB-IND v4, preserving its official splits.

Requires NumPy and OpenCV (included in training/requirements.txt).
Only the YOLO copy is used; COCO/VOC copies do not count as extra images.
"""

import argparse
import csv
import hashlib
import json
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np


URL = "https://zenodo.org/api/records/19723114/files/PCB-IND_v4.zip/content"
MD5 = "1325f8dffeb73bef4db34fbd22b31ec5"
CLASSES = ["mouse_bite", "missing_copper", "scratch", "spurious_copper",
           "copper_burr", "stain", "short", "open"]
COUNTS = {"train": 3833, "val": 478, "test": 478}
HERE = Path(__file__).resolve().parent


def checksum(path):
    digest = hashlib.md5()  # Publisher's download checksum; not for security.
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare(archive, output, evidence):
    if checksum(archive) != MD5:
        raise ValueError("Archive does not match the published PCB-IND v4 checksum.")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose an empty output directory to avoid mixing datasets.")
    counts, boxes, shapes = Counter(), Counter(), Counter()
    hashes, prefixes = defaultdict(list), defaultdict(set)
    rows, excluded = [], []
    with ZipFile(archive) as source:
        mapping = json.loads(source.read("classes.json"))
        if mapping["classes"] != [{"id": i, "name": name}
                                  for i, name in enumerate(CLASSES)]:
            raise ValueError("Unexpected class map; refusing to relabel the dataset.")
        for split in COUNTS:
            names = sorted(n for n in source.namelist()
                           if n.startswith("YOLO/images/" + split + "/")
                           and n.lower().endswith((".jpg", ".jpeg", ".png")))
            if len(names) != COUNTS[split]:
                raise ValueError("Unexpected image count in " + split)
            for name in names:
                filename = Path(name).name
                if name != "YOLO/images/" + split + "/" + filename:
                    raise ValueError("Unexpected archive path: " + name)
                stem = Path(filename).stem
                raw = source.read(name)
                image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                if image is None or image.shape != (300, 300, 3):
                    raise ValueError("Unreadable image or unexpected dimensions: " + name)
                pixel_hash = hashlib.sha256(image.tobytes()).hexdigest()
                hashes[pixel_hash].append(split + "/" + filename)
                # A filename prefix is a grouping proxy, not a verified board ID.
                prefixes[stem.rsplit("_", 1)[0]].add(split)
                label_name = "YOLO/labels/" + split + "/" + stem + ".txt"
                kept = []
                for line_number, line in enumerate(source.read(label_name).decode().splitlines(), 1):
                    if not line.strip():
                        continue
                    values = line.split()
                    if len(values) != 5:
                        raise ValueError("Malformed label: " + label_name)
                    class_id = int(values[0])
                    box = np.array([float(v) for v in values[1:]])
                    if not 0 <= class_id < len(CLASSES) or not np.isfinite(box).all():
                        raise ValueError("Invalid class/coordinates: " + label_name)
                    if not (box >= 0).all() or not (box <= 1).all():
                        raise ValueError("Coordinates outside normalized range: " + label_name)
                    if not (box[2:] > 0).all():
                        # The release contains one zero-height validation box.
                        # Keep all other labels; record exactly what was excluded.
                        excluded.append({"file": label_name, "line_number": line_number,
                                         "label": line, "reason": "zero box width or height"})
                        continue
                    kept.append(line)
                    boxes[(split, class_id)] += 1
                image_path = output / "images" / split / filename
                label_path = output / "labels" / split / (stem + ".txt")
                image_path.parent.mkdir(parents=True, exist_ok=True)
                label_path.parent.mkdir(parents=True, exist_ok=True)
                image_path.write_bytes(raw)
                label_path.write_text("\n".join(kept) + ("\n" if kept else ""))
                counts[split] += 1
                shapes["300x300x3"] += 1
                rows.append({"split": split, "file": filename, "width": 300, "height": 300,
                             "boxes": len(kept), "image_sha256": hashlib.sha256(raw).hexdigest(),
                             "decoded_pixels_sha256": pixel_hash})
        for name in ["README.md", "classes.json"]:
            (output / ("SOURCE-README.md" if name == "README.md" else name)).write_bytes(source.read(name))
    duplicates = [v for v in hashes.values() if len(v) > 1]
    crossing = {k: sorted(v) for k, v in prefixes.items() if len(v) > 1}
    summary = {
        "dataset": "PCB-IND", "version": "v4", "status": "prepared; no training or new accuracy claimed",
        "source": "https://doi.org/10.5281/zenodo.19723114", "download_url": URL,
        "paper": "https://doi.org/10.1038/s41597-026-07684-4", "license": "CC-BY-4.0",
        "archive_md5": MD5, "images": sum(counts.values()), "unique_decoded_images": len(hashes),
        "official_split": dict(counts), "image_shapes": dict(shapes),
        "classes": {str(i): name for i, name in enumerate(CLASSES)},
        "valid_boxes_by_split_and_class": {
            s: {name: boxes[(s, i)] for i, name in enumerate(CLASSES)} for s in COUNTS},
        "valid_boxes": sum(boxes.values()), "excluded_annotations": excluded,
        "exact_duplicate_groups": duplicates, "cross_split_filename_prefixes": crossing,
        "filename_prefix_count": len(prefixes),
        "limitations": ["Images are 300x300 AOI region crops, not distinct full boards.",
                        "Filename prefixes are proxies; board independence is not established.",
                        "Exact-pixel checking does not rule out near duplicates.",
                        "Eight native classes differ from the previous six-class model.",
                        "No matching normal references are supplied for the reference-assisted pipeline."]}
    evidence.mkdir(parents=True, exist_ok=True)
    with (evidence / "manifest.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (evidence / "data_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    # Absolute local path makes Ultralytics independent of its working directory.
    yaml = "path: " + json.dumps(str(output.resolve())) + "\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n"
    yaml += "".join("  %d: %s\n" % (i, name) for i, name in enumerate(CLASSES))
    (output / "data.yaml").write_text(yaml)
    if duplicates or crossing:
        raise ValueError("Possible split contamination found; inspect data_summary.json before training.")
    print("Prepared %d unique images: %s; %d valid boxes; %d excluded annotations."
          % (len(hashes), dict(counts), sum(boxes.values()), len(excluded)))
    print("Local data:", output.resolve())
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=HERE / "industrial" / "PCB-IND-v4.zip")
    parser.add_argument("--output", type=Path, default=HERE / "industrial" / "dataset")
    parser.add_argument("--evidence", type=Path, default=HERE / "industrial")
    args = parser.parse_args()
    if not args.archive.exists():
        args.archive.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.archive.with_suffix(".download")
        print("Downloading PCB-IND v4 (about 97 MiB)...", flush=True)
        urllib.request.urlretrieve(URL, temporary)
        if checksum(temporary) != MD5:
            temporary.unlink()
            raise ValueError("Download checksum mismatch; retry the download.")
        temporary.rename(args.archive)
    prepare(args.archive, args.output, args.evidence)


if __name__ == "__main__":
    main()
