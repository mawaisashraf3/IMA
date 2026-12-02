"""Exact contiguous support decoding and validation-only policy selection."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .data import LaneData, audit, json_lines
from .experiment import decode, restore_checkpoint, write_json
from .metrics import frame_counts, summarize


THRESHOLDS = (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70)
PENALTIES = (0.0, 0.5, 1.0)


def contiguous_support(prob, location, scale, threshold, scale_penalty):
    """Maximize contiguous additive support utility with minimum length two."""
    if not 0 < threshold < 1 or scale_penalty not in PENALTIES:
        raise ValueError("Invalid support profile parameters")
    if prob.shape != location.shape or prob.shape != scale.shape or prob.ndim != 2:
        raise ValueError("Expected aligned slot-by-row predictions")
    p = np.clip(prob.astype(np.float64), 1e-6, 1 - 1e-6)
    offset = np.log(threshold / (1 - threshold))
    evidence = np.log(p / (1 - p)) - offset - scale_penalty * (scale / 0.04 - 1)
    transitions = 0.5 * np.maximum(np.abs(np.diff(location, axis=1)) / 0.08 - 1, 0)
    mask = np.zeros_like(p, dtype=bool)
    for lane, (scores, edges) in enumerate(zip(evidence, transitions, strict=True)):
        start = 0
        current = -np.inf
        best = 0.0
        interval = (0, 0)
        for end, cost in enumerate(edges, 1):
            pair = scores[end - 1] + scores[end] - cost
            extension = current + scores[end] - cost
            if pair > extension:
                start = end - 1
                current = pair
            else:
                current = extension
            if current > best:
                best, interval = current, (start, end + 1)
        mask[lane, interval[0]:interval[1]] = True
    return mask


def choose_profile(candidates):
    return max(candidates, key=lambda row: (row["f1"] if row["f1"] is not None else -1,
                                            -abs(round(100 * row["threshold"]) - 50),
                                            -row["scale_penalty"], row["threshold"]))


@torch.inference_mode()
def evaluate_support(checkpoint, root, validation, test, output, device="cpu"):
    checkpoint = Path(checkpoint)
    provenance = json.loads(checkpoint.with_name("provenance.json").read_bytes())
    paths = {"val": Path(validation), "test": Path(test)}
    manifest_sha = {k: hashlib.sha256(v.read_bytes()).hexdigest() for k, v in paths.items()}
    for key, digest in manifest_sha.items():
        if provenance["manifests"].get(key, {}).get("sha256") != digest:
            raise ValueError(f"{key} manifest differs from the training run")
    records = {key: json_lines(path) for key, path in paths.items()}
    audit(Path(root), records)
    model, checkpoint_meta = restore_checkpoint(checkpoint, device)

    def predict_split(split, stress=False):
        data = LaneData(root, records[split], model.cfg, stress=stress)
        cache = []
        for i in range(len(data)):
            sample = data[i]
            image = torch.from_numpy(sample["image"])[None].to(device)
            x, p, b, _ = decode(model(image))
            cache.append((sample, x, p, b))
        return cache

    def score(cache, tau, penalty=None):
        totals = np.zeros(3, dtype=int)
        support_rows, interior_gaps = 0, 0
        for sample, x, p, b in cache:
            mask = (p >= tau) if penalty is None else contiguous_support(p, x, b, tau, penalty)
            totals += frame_counts(sample["x"], sample["mask"], x, mask)
            support_rows += int(mask.sum())
            interior_gaps += int(np.sum((np.cumsum(mask, axis=1) > 0)
                                        & (np.cumsum(mask[:, ::-1], axis=1)[:, ::-1] > 0)
                                        & ~mask))
        return dict(**summarize(totals), support_rows=support_rows, interior_gaps=interior_gaps)

    validation_cache = predict_split("val")
    grid = [dict(threshold=tau, scale_penalty=penalty, **score(validation_cache, tau, penalty))
            for tau in THRESHOLDS for penalty in PENALTIES]
    selected = choose_profile(grid)
    tests = {}
    for stress in (False, True):
        cache = predict_split("test", stress)
        tests["stress" if stress else "observed"] = {
            "fixed": score(cache, 0.50),
            "same_cutoff": score(cache, selected["threshold"]),
            "contiguous": score(cache, selected["threshold"], selected["scale_penalty"]),
            "fogged_frames": int(sum(row[0]["paired"] for row in cache)),
        }
    result = dict(checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                  manifest_sha256=manifest_sha, configuration=model.cfg, epoch=checkpoint_meta["epoch"],
                  frames={k: len(v) for k, v in records.items()}, validation=grid, selected=selected,
                  test=tests, device=device)
    write_json(output, result)
    return result
