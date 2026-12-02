"""Run paired feature removals over fixed manifests and independently trained seeds."""

import argparse
import json
from pathlib import Path

import numpy as np

from ima_lanes.experiment import evaluate, train, write_json


def main():
    parser = argparse.ArgumentParser()
    for name in ("config", "root", "train", "val", "test", "runs"):
        parser.add_argument(name)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be distinct")
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8-sig"))
    manifests = {key: getattr(args, key) for key in ("train", "val", "test")}
    base = Path(args.runs)
    base.mkdir(parents=True, exist_ok=False)
    variants = {"full": {}, "uniform": {"adaptive_fusion": False},
                "bypass": {"restore": False}, "constant_scale": {"learn_scale": False}}
    scores = {}
    for variant, changes in variants.items():
        scores[variant] = {}
        for seed in args.seeds:
            path = base / f"{variant}-{seed}"
            train({**cfg, **changes, "seed": seed}, args.root, manifests, path, args.device)
            scores[variant][seed] = evaluate(path / "best.pt", args.root, args.test,
                                             path / "clear.json", args.device)["metrics"]["f1"]
    pairs = {}
    for variant in variants:
        if variant == "full":
            continue
        deltas = [scores["full"][seed] - scores[variant][seed] for seed in args.seeds
                  if scores["full"][seed] is not None and scores[variant][seed] is not None]
        pairs[variant] = {"paired_deltas": deltas,
                          "mean": float(np.mean(deltas)) if deltas else None,
                          "sd": float(np.std(deltas, ddof=1)) if len(deltas) > 1 else None}
    write_json(base / "summary.json", {"scores": scores, "paired": pairs,
                                       "metric": "common-grid instance F1"})


if __name__ == "__main__":
    main()
