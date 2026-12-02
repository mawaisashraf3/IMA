"""Audit checkpointed lane predictions with row and instance diagnostics."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .data import LaneData, audit, json_lines
from .experiment import decode, restore_checkpoint
from .metrics import frame_counts, summarize


def grouped_bootstrap(groups, samples=2000, seed=2026):
    """Use acquisition groups as sampling units and recompute pooled F1."""
    rows = np.asarray(list(groups.values()), dtype=np.int64)
    rng = np.random.default_rng(seed)
    draws = rows[rng.integers(len(rows), size=(samples, len(rows)))].sum(axis=1)
    denom = 2 * draws[:, 0] + draws[:, 1] + draws[:, 2]
    valid = denom > 0
    f1 = 2 * draws[valid, 0] / denom[valid]
    return {
        "groups": len(rows),
        "replicates": samples,
        "valid_replicates": int(valid.sum()),
        "f1_percentiles": np.quantile(f1, [0.025, 0.975]).tolist() if len(f1) else None,
    }


@torch.inference_mode()
def checkpoint_diagnostics(checkpoint, root, validation, test, device="cpu"):
    checkpoint = Path(checkpoint)
    source = json.loads(checkpoint.with_name("provenance.json").read_bytes())
    paths = {"val": Path(validation), "test": Path(test)}
    digests = {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in paths.items()}
    for key, digest in digests.items():
        if source["manifests"].get(key, {}).get("sha256") != digest:
            raise ValueError(f"{key} manifest does not match training provenance")
    records = {key: json_lines(path) for key, path in paths.items()}
    audit(Path(root), records)
    model, saved = restore_checkpoint(checkpoint, device)
    result = {}
    for split, stress in (("val", False), ("test", False), ("test", True)):
        data = LaneData(root, records[split], model.cfg, stress=stress)
        confusion = np.zeros((2, 2), dtype=np.int64)
        groups = {}
        coverage = np.zeros(4, dtype=np.int64)
        valid_rows = 0
        absolute_error = 0.0
        confidence = np.zeros((10, 3), dtype=np.float64)
        fogged = 0
        for index in range(len(data)):
            sample = data[index]
            x, p, b, pred = decode(model(torch.from_numpy(sample["image"])[None].to(device)))
            target = sample["mask"]
            fogged += int(sample["paired"])
            confusion += np.bincount(2 * target.astype(int).ravel() + pred.ravel(),
                                     minlength=4).reshape(2, 2)
            count = frame_counts(sample["x"], target, x, pred)
            group = records[split][index]["group"]
            groups.setdefault(group, np.zeros(3, dtype=np.int64))
            groups[group] += count
            error = np.abs(x - sample["x"])[target]
            scale = b[target]
            absolute_error += error.sum()
            valid_rows += len(error)
            coverage += [int((error <= scale * m).sum()) for m in (0.5, 1., 2., 3.)]
            bucket = np.minimum(9, np.floor(10 * p).astype(int)).ravel()
            confidence[:, 0] += np.bincount(bucket, minlength=10)
            confidence[:, 1] += np.bincount(bucket, weights=p.ravel(), minlength=10)
            confidence[:, 2] += np.bincount(bucket, weights=target.ravel(), minlength=10)
        key = f"{split}-{'fog' if stress else 'observed'}"
        result[key] = {
            "frames": len(data), "generated_fog_frames": fogged,
            "metrics": summarize(sum(groups.values())),
            "row_confusion": confusion.tolist(), "row_count": int(confusion.sum()),
            "slot_mae": float(absolute_error / valid_rows) if valid_rows else None,
            "scale_multiples": [0.5, 1, 2, 3],
            "scale_coverage": (coverage / valid_rows).tolist() if valid_rows else None,
            "labelled_rows": valid_rows,
            "confidence_bin_count_score_sum_positive_sum": confidence.tolist(),
            "bootstrap": grouped_bootstrap(groups),
        }
    return {"checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "epoch": saved["epoch"], "manifest_sha256": digests, "diagnostics": result}
