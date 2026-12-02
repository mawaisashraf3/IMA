"""Acquire a small CULane subset from native split lists and a file-level mirror."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import random
from urllib.error import HTTPError
from urllib.parse import quote
from zipfile import ZipFile, is_zipfile

from PIL import Image

from ima_lanes.data import audit, convert, save_manifest
from scripts.prepare_tusimple_subset import fetch_with


MIRROR = "https://www.kaggle.com/api/v1/datasets/download/manideep1108/culane"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--counts", type=int, nargs=3, default=(24, 10, 12))
    parser.add_argument("--system-curl", action="store_true")
    parser.add_argument("--split-cache", type=Path, help="Local native train/val/test list bytes or single-file ZIPs")
    parser.add_argument("--validation-from-train", action="store_true")
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    rng = random.Random(713)
    manifests, provenance = {}, {}
    used_groups = set()

    def unpack(raw, path, limit):
        stream = BytesIO(raw)
        if is_zipfile(stream):
            with ZipFile(stream) as archive:
                candidates = [member for member in archive.infolist() if not member.is_dir()]
                if len(candidates) != 1 or candidates[0].file_size > limit:
                    raise ValueError(f"Unexpected ZIP payload: {path}")
                raw = archive.read(candidates[0])
        return raw

    def get(path, limit=4 * 1024**2):
        raw = fetch_with(f"{MIRROR}/{quote(path, safe='')}", limit, args.system_curl)
        return unpack(raw, path, limit)

    def get_frame(path, split):
        relative = PurePosixPath(path)
        image_resource = f"CULane/{relative.parts[0]}/{path}"
        image = get(image_resource)
        with Image.open(BytesIO(image)) as jpg:
            if jpg.format != "JPEG" or jpg.size != (1640, 590):
                raise ValueError(f"Unexpected image geometry: {path}")
            jpg.verify()
        annotation = relative.with_suffix(".lines.txt").as_posix()
        label_resource = (f"CULane/annotations_new/{annotation}" if split != "test"
                          else f"CULane/{relative.parts[0]}/{annotation}")
        try:
            label = get(label_resource)
        except (FileNotFoundError, HTTPError) as error:
            if split != "test" or getattr(error, "code", 404) != 404:
                raise
            label_resource = f"CULane/annotations_new/{annotation}"
            label = get(label_resource)
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(image)
        target.with_suffix(".lines.txt").write_bytes(label)
        return {"image": path, "image_resource": image_resource, "label_resource": label_resource,
                "image_sha256": hashlib.sha256(image).hexdigest(),
                "label_sha256": hashlib.sha256(label).hexdigest()}

    for split, count in zip(("train", "val", "test"), args.counts):
        list_split = "train" if split == "val" and args.validation_from_train else split
        source = f"CULane/list/list/{list_split}.txt"
        cached = (args.split_cache / f"{list_split}.txt") if args.split_cache else None
        limit = 8 * 1024**2
        native = unpack(cached.read_bytes(), source, limit) if cached and cached.is_file() else get(source, limit)
        frames = [line.split()[0].lstrip("/") for line in native.decode("utf-8-sig").splitlines() if line.strip()]
        rng.shuffle(frames)
        selected = []
        for frame in frames:
            relative = PurePosixPath(frame)
            group = relative.parent.as_posix()
            if len(relative.parts) != 3 or ".." in relative.parts or relative.suffix != ".jpg":
                raise ValueError(f"Invalid CULane source path: {frame}")
            if group in used_groups:
                continue
            used_groups.add(group)
            selected.append(frame)
            if len(selected) == count:
                break
        if len(selected) != count:
            raise ValueError(f"Insufficient independent CULane clips for {split}")
        with ThreadPoolExecutor(max_workers=12) as pool:
            evidence = list(pool.map(lambda path: get_frame(path, split), selected))
        local = root / f"{split}.txt"
        local.write_text("\n".join(selected) + "\n", encoding="utf-8")
        # CULane has no clear/adverse flag in the native list, so disable paired fog.
        manifests[split] = list(convert(root, local, "culane", "adverse"))
        save_manifest(root / f"ima-{split}.jsonl", manifests[split])
        provenance[split] = {"list": source, "list_sha256": hashlib.sha256(native).hexdigest(),
                             "frames": evidence}
        print(f"Verified {len(selected)} {split} frames", flush=True)
    audit(root, manifests)
    (root / "provenance.json").write_text(json.dumps({"source": MIRROR, "selection_seed": 713,
                                                      "splits": provenance}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
