"""Deterministic instance matching on a common normalised row grid."""

import numpy as np


def frame_counts(truth_x, truth_valid, x, valid, tolerance=0.025):
    """At least two rows per curve; maximum-cardinality bipartite matching."""
    gt = np.flatnonzero(truth_valid.sum(axis=1) >= 2)
    preds = np.flatnonzero(valid.sum(axis=1) >= 2)
    edges = {}
    for i in gt:
        scored = []
        for j in preds:
            common = truth_valid[i] & valid[j]
            close = common & (np.abs(truth_x[i] - x[j]) <= tolerance)
            union = (truth_valid[i] | valid[j]).sum()
            score = close.sum() / union
            if score >= 0.5:
                scored.append((score, j))
        edges[i] = [j for _, j in sorted(scored, key=lambda pair: (-pair[0], pair[1]))]
    matches = {}

    def augment(i, visited):
        for j in edges[i]:
            if j not in visited:
                visited.add(j)
                if j not in matches or augment(matches[j], visited):
                    matches[j] = i
                    return True
        return False

    for i in gt:
        augment(i, set())
    return np.array([len(matches), len(preds) - len(matches), len(gt) - len(matches)], dtype=int)


def summarize(counts):
    tp, fp, fn = map(int, counts)
    return dict(tp=tp, fp=fp, fn=fn,
                precision=tp / (tp + fp) if tp + fp else None,
                recall=tp / (tp + fn) if tp + fn else None,
                f1=2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None)
