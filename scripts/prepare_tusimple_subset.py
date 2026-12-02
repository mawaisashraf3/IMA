"""Fetch a deterministic sample of annotated TuSimple frames with provenance."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import random
import subprocess
from urllib.parse import quote
from urllib.error import HTTPError
from urllib.request import urlopen

from PIL import Image

from ima_lanes.data import convert, save_manifest


FILES = {"train": "label_data_0313.json", "val": "label_data_0601.json", "test": "test_label.json"}
REVISION = "06f7204c1deaa2326d28469881efa9d2d222b4c9"


def fetch_with(url, limit, system_curl):
    if system_curl:
        response = subprocess.run(["curl", "--fail", "--silent", "--show-error", "--location",
                                   "--max-time", "35", "--retry", "1", "--max-filesize", str(limit), url],
                                  capture_output=True)
        if response.returncode:
            reason = response.stderr.decode(errors="replace").strip()
            if response.returncode == 22 and "404" in reason:
                raise FileNotFoundError(url)
            raise OSError(f"{url}: {reason}")
        result = response.stdout
    else:
        with urlopen(url, timeout=45) as response:
            result = response.read(limit + 1)
    if len(result) > limit:
        raise ValueError(f"File exceeds byte limit: {url}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--host", default="https://huggingface.co")
    parser.add_argument("--counts", type=int, nargs=3, default=(128, 32, 64))
    parser.add_argument("--seed", type=int, default=713)
    parser.add_argument("--system-curl", action="store_true", help="Use curl and its system trust store")
    args = parser.parse_args()
    base = f"{args.host.rstrip('/')}/datasets/dotblue/TuSimple/resolve/{REVISION}"
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    provenance = {"source": base, "selection_seed": args.seed, "splits": {}}
    rng = random.Random(args.seed)
    for (split, source), count in zip(FILES.items(), args.counts, strict=True):
        blob = fetch_with(f"{base}/{source}", 8 * 1024**2, args.system_curl)
        native = [json.loads(line) for line in blob.splitlines() if line.strip()]
        candidates = rng.sample(range(len(native)), len(native))

        def get_frame(index):
            name = native[index]["raw_file"]
            relative = PurePosixPath(name)
            path = (root / relative).resolve()
            if not path.is_relative_to(root) or relative.suffix != ".jpg":
                raise ValueError(f"Unexpected native TuSimple path: {name}")
            url = f"{base}/{quote(name)}"
            try:
                image = fetch_with(url, 2 * 1024**2, args.system_curl)
            except FileNotFoundError:
                return None
            except HTTPError as error:
                if error.code == 404:
                    return None
                raise
            with Image.open(BytesIO(image)) as jpeg:
                if jpeg.format != "JPEG" or jpeg.size != (1280, 720):
                    raise ValueError(f"Unexpected image geometry or encoding: {name}")
                jpeg.verify()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(image)
            return {"native_index": index, "image": name, "sha256": hashlib.sha256(image).hexdigest()}

        frames, missing = [], []
        with ThreadPoolExecutor(max_workers=12) as pool:
            offset = 0
            while len(frames) < count and offset < len(candidates):
                batch = candidates[offset:offset + min(24, count - len(frames))]
                offset += len(batch)
                for index, frame in zip(batch, pool.map(get_frame, batch), strict=True):
                    if frame is None:
                        missing.append(index)
                    else:
                        frames.append(frame)
        if len(frames) != count:
            raise ValueError(f"Mirror provides only {len(frames)} of {count} requested {split} frames")
        frames.sort(key=lambda frame: frame["native_index"])
        chosen = [frame["native_index"] for frame in frames]
        native_manifest = root / f"{split}.jsonl"
        save_manifest(native_manifest, (native[i] for i in chosen))
        save_manifest(root / f"ima-{split}.jsonl", convert(root, native_manifest, "tusimple", "clear"))
        provenance["splits"][split] = {"labels": source, "sha256": hashlib.sha256(blob).hexdigest(),
                                       "frames": frames, "missing_native_indices": missing}
        print(f"Verified {len(frames)} {split} frames", flush=True)
    (root / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
