"""Dataset adapters, split audit, deterministic augmentation, and row targets."""

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


def json_lines(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8-sig").splitlines()
            if line.strip()]


def save_manifest(path, records):
    Path(path).write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in records),
                          encoding="utf-8")


def convert(root, annotation, kind, domain):
    root, annotation = Path(root), Path(annotation)
    if kind == "tusimple":
        for row in json_lines(annotation):
            image = row["raw_file"]
            lanes = [[[x, y] for x, y in zip(lane, row["h_samples"], strict=True) if x >= 0]
                     for lane in row["lanes"]]
            yield dict(image=image, group=str(Path(image).parent.as_posix()),
                       lanes=lanes, domain=domain)
    elif kind == "culane":
        for line in annotation.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            image = line.split()[0].lstrip("/")
            label = (root / image).with_suffix(".lines.txt")
            lanes = []
            for curve in label.read_text().splitlines():
                values = list(map(float, curve.split()))
                lanes.append(list(zip(values[::2], values[1::2], strict=True)))
            yield dict(image=image, group=Path(image).parent.as_posix(),
                       lanes=lanes, domain=domain)
    elif kind == "bdd":
        for row in json.loads(annotation.read_text(encoding="utf-8-sig")):
            lanes = []
            for label in row.get("labels", []):
                if label["category"] not in ("lane", "lane marking"):
                    continue
                for poly in label.get("poly2d", []):
                    vertices = poly["vertices"]
                    if not poly.get("types") or any(t != "L" for t in poly["types"]):
                        raise ValueError("Convert curved BDD annotations to sampled polylines first")
                    lanes.append(vertices)
            yield dict(image=row["name"], group=row.get("videoName") or row["name"],
                       lanes=lanes, domain=domain)
    else:
        raise ValueError("unknown source format")


def image_path(root, value):
    path = (root / value).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Image path escapes data root: {value}")
    return path


def audit(root, manifests):
    groups, paths, hashes = {}, {}, {}
    for split, records in manifests.items():
        if not records:
            raise ValueError(f"Empty split: {split}")
        for row in records:
            group = row.get("group")
            if not isinstance(group, str) or not group.strip():
                raise ValueError("Each record needs an acquisition group")
            if row.get("domain") not in ("clear", "adverse"):
                raise ValueError("Domain must be clear or adverse")
            if groups.setdefault(group, split) != split:
                raise ValueError(f"Acquisition group crosses splits: {group}")
            path = image_path(root, row["image"])
            if path in paths:
                raise ValueError(f"Repeated image path: {path}")
            paths[path] = split
            with Image.open(path) as original:
                rgb = original.convert("RGB")
                digest = hashlib.sha256(repr(rgb.size).encode() + rgb.tobytes()).digest()
            if hashes.setdefault(digest, split) != split:
                raise ValueError(f"Decoded image crosses splits: {path}")


def targets(lanes, width, height, rows, slots, flip):
    curves = []
    for lane in lanes:
        pts = np.asarray(lane, dtype=np.float64)
        if pts.size == 0:
            continue
        if pts.ndim != 2 or pts.shape[1] != 2 or not np.isfinite(pts).all():
            raise ValueError("Each lane must be a finite list of [x, y] pairs")
        pts = pts[(pts[:, 0] >= 0) & (pts[:, 0] <= width - 1)
                  & (pts[:, 1] >= 0) & (pts[:, 1] <= height - 1)]
        if len(pts) < 2:
            continue
        x, y = pts[:, 0] / (width - 1), pts[:, 1] / (height - 1)
        if flip:
            x = 1 - x
        unique, inverse = np.unique(y, return_inverse=True)
        if len(unique) < 2:
            continue
        x = np.bincount(inverse, weights=x) / np.bincount(inverse)
        sample = np.interp(rows, unique, x, left=np.nan, right=np.nan)
        if np.isfinite(sample).any():
            curves.append((float(x[-1]), sample))
    curves.sort(key=lambda item: item[0])
    if len(curves) > slots:
        raise ValueError(f"{len(curves)} visible lanes exceed {slots} slots; reconfigure slots")
    values = np.full((slots, len(rows)), np.nan, dtype=np.float32)
    for k, (_, sample) in enumerate(curves):
        values[k] = sample
    return np.nan_to_num(values), np.isfinite(values)


def make_fog(clean, rng):
    y = np.linspace(0, 1, clean.shape[1], dtype=np.float32)
    depth = (0.2 + 0.8 * (1 - y))[:, None]
    t = np.broadcast_to(np.exp(-rng.uniform(0.35, 1.8) * depth), clean[:1].shape).copy()
    air = rng.uniform(0.7, 0.95, (3, 1, 1)).astype(np.float32)
    return clean * t + air * (1 - t), t, air


class LaneData(Dataset):
    def __init__(self, root, records, cfg, training=False, stress=False):
        self.root, self.records, self.cfg = Path(root), records, cfg
        self.training, self.stress, self.epoch = training, stress, 0
        self.rows = torch.linspace(0.35, 0.98, cfg["rows"]).numpy()

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        path = image_path(self.root, record["image"])
        cfg = self.cfg
        rng = np.random.default_rng([cfg["seed"], self.epoch, index])
        flip = self.training and rng.random() < cfg["flip_probability"]
        with Image.open(path) as original:
            w, h = original.size
            pil = original.convert("RGB").resize((cfg["width"], cfg["height"]), Image.Resampling.BILINEAR)
        clean = np.asarray(pil, dtype=np.float32).transpose(2, 0, 1) / 255
        if flip:
            clean = clean[:, :, ::-1].copy()
        x, mask = targets(record["lanes"], w, h, self.rows, cfg["slots"], flip)
        clear = record["domain"] == "clear"
        paired = clear and (self.stress or (self.training and rng.random() < cfg["fog_probability"]))
        image, trans, air = clean, np.ones_like(clean[:1]), np.zeros((3, 1, 1), np.float32)
        if paired:
            image, trans, air = make_fog(clean, rng)
        return dict(image=image, clear=clean, x=x, mask=mask, transmission=trans,
                    air=air, paired=paired, identity=clear and not paired, name=record["image"])


def image_tensor(path, cfg):
    with Image.open(path) as img:
        rgb = img.convert("RGB").resize((cfg["width"], cfg["height"]), Image.Resampling.BILINEAR)
    return torch.from_numpy(np.asarray(rgb, np.float32).copy()).permute(2, 0, 1) / 255
