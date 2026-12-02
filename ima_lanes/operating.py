"""Select a lane-presence operating point using validation matches only."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .data import LaneData, audit, json_lines
from .experiment import decode, restore_checkpoint, write_json
from .metrics import frame_counts, summarize


GRID = tuple(i / 20 for i in range(1, 20))


def choose_threshold(candidates):
    """Maximize pooled F1, then prefer proximity to 0.5 and the higher cutoff."""
    return max(candidates, key=lambda row: (row['f1'] if row['f1'] is not None else -1,
                                             -abs(round(row['threshold'] * 20) - 10), row['threshold']))


@torch.inference_mode()
def compare_operating_points(checkpoint, root, validation, test, output, device='cpu'):
    checkpoint = Path(checkpoint)
    provenance = json.loads(checkpoint.with_name('provenance.json').read_bytes())
    manifests = {'val': Path(validation), 'test': Path(test)}
    digests = {split: hashlib.sha256(path.read_bytes()).hexdigest() for split, path in manifests.items()}
    for split, digest in digests.items():
        if provenance['manifests'].get(split, {}).get('sha256') != digest:
            raise ValueError(f'{split} manifest differs from the checkpoint run provenance')
    records = {split: json_lines(path) for split, path in manifests.items()}
    audit(Path(root), records)
    model, saved = restore_checkpoint(checkpoint, device)

    def score(data, thresholds):
        counts = np.zeros((len(thresholds), 3), dtype=np.int64)
        for sample in data:
            image = torch.from_numpy(sample['image'])[None].to(device)
            x, p, _, _ = decode(model(image))
            for i, threshold in enumerate(thresholds):
                counts[i] += frame_counts(sample['x'], sample['mask'], x, p >= threshold)
        return [dict(threshold=threshold, **summarize(row))
                for threshold, row in zip(thresholds, counts, strict=True)]

    validation_scores = score(LaneData(root, records['val'], model.cfg), GRID)
    selected = choose_threshold(validation_scores)
    cutoffs = (0.5, selected['threshold'])
    observed, tuned = score(LaneData(root, records['test'], model.cfg), cutoffs)
    result = dict(checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                  manifest_sha256=digests, frames={k: len(v) for k, v in records.items()},
                  configuration=model.cfg, selected_epoch=saved['epoch'], device=device,
                  selection='validation F1, then nearest 0.5, then higher cutoff',
                  validation=validation_scores, selected=selected,
                  test={'fixed': observed, 'selected': tuned})
    write_json(output, result)
    return result
