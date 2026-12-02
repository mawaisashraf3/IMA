"""Prepare a small lane-labelled BDD100K subset from a versioned mirror."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import random

from PIL import Image

from ima_lanes.data import audit, convert, save_manifest
from scripts.prepare_tusimple_subset import fetch_with


REPO = "dronefreak/BDD100K"
REVISION = "8815413186fa94069e0ea8a384453476d576dda8"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--host", default="https://huggingface.co")
    parser.add_argument("--system-curl", action="store_true")
    parser.add_argument("--counts", type=int, nargs=3, default=(32, 12, 12))
    args = parser.parse_args()
    host = args.host.rstrip("/")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    base = f"{host}/datasets/{REPO}/resolve/{REVISION}"
    rng = random.Random(713)
    groups = set()
    provenance, manifests = {}, {}

    def get(url, limit=2 * 1024**2):
        return fetch_with(url, limit, args.system_curl)

    def get_frame(label):
        label_blob = get(f"{base}/{label}")
        row = json.loads(label_blob)
        image = label.replace("data/labels/", "data/images_100k/", 1).replace(".json", ".jpg")
        row.update(image=image, group=PurePosixPath(label).stem.split("-")[0])
        blob = get(f"{base}/{image}")
        with Image.open(BytesIO(blob)) as jpeg:
            if jpeg.format != "JPEG" or jpeg.size != (1280, 720):
                raise ValueError(f"Invalid BDD100K frame: {image}")
            jpeg.verify()
        path = root / image
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(blob)
        return row, {"image": image, "annotation": label, "group": row["group"],
                     "image_sha256": hashlib.sha256(blob).hexdigest(),
                     "annotation_sha256": hashlib.sha256(label_blob).hexdigest()}

    for split, native, count in zip(("train", "val", "test"), ("train", "val", "val"), args.counts):
        tree = f"{host}/api/datasets/{REPO}/tree/{REVISION}/data/labels/100k/{native}/shard_000?limit=500"
        labels = [item["path"] for item in json.loads(get(tree)) if item["path"].endswith(".json")]
        rng.shuffle(labels)
        chosen = []
        for label in labels:
            path = PurePosixPath(label)
            if path.parent.as_posix() != f"data/labels/100k/{native}/shard_000" or ".." in path.parts:
                raise ValueError(f"Unexpected label path: {label}")
            group = path.stem.split("-")[0]
            if group in groups:
                continue
            groups.add(group)
            chosen.append(label)
            if len(chosen) == count:
                break
        if len(chosen) != count:
            raise ValueError(f"Insufficient distinct filename groups for {split}")
        with ThreadPoolExecutor(max_workers=8) as executor:
            loaded = list(executor.map(get_frame, chosen))
        annotation = root / f"native-{split}.json"
        annotation.write_text(json.dumps([row for row, _ in loaded]), encoding="utf-8")
        manifests[split] = list(convert(root, annotation, "bdd", "auto"))
        save_manifest(root / f"ima-{split}.jsonl", manifests[split])
        provenance[split] = {"source_split": native, "frames": [meta for _, meta in loaded]}
        print(f"Verified {len(loaded)} {split} frames", flush=True)
    audit(root, manifests)
    (root / "provenance.json").write_text(json.dumps({"source": base, "selection_seed": 713,
                                                      "splits": provenance}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
