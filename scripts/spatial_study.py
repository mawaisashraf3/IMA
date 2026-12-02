"""Run paired spatial and moment heads under a common acquisition protocol."""

import argparse
import json
from pathlib import Path

from ima_lanes.data import json_lines
from ima_lanes.experiment import evaluate, train, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "root", "train", "val", "test", "runs"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    base = json.loads(args.config.read_text(encoding="utf-8-sig"))
    manifests = {key: getattr(args, key) for key in ("train", "val", "test")}
    evaluations = [("val", False), ("test", False)]
    if any(row["domain"] == "clear" for row in json_lines(manifests["test"])):
        evaluations.append(("test", True))
    args.runs.mkdir(parents=True, exist_ok=False)
    summary = []
    for seed in args.seeds:
        for decoder in ("spatial", "moments"):
            run = args.runs / f"{decoder}-{seed}"
            cfg = dict(base, seed=seed, decoder=decoder)
            print(f"Training {run.name}", flush=True)
            train(cfg, args.root, manifests, run, args.device)
            for split, stress in evaluations:
                condition = "fog" if stress else "observed"
                stem = f"{split}-{condition}"
                result = evaluate(run / "best.pt", args.root, manifests[split], run / f"{stem}.json",
                                  args.device, stress, run / stem if split == "test" else None)
                summary.append({"seed": seed, "decoder": decoder, "split": split,
                                "condition": condition, **{k: v for k, v in result.items()
                                                             if k not in {"per_frame", "configuration"}}})
                write_json(args.runs / "summary.json", summary)


if __name__ == "__main__":
    main()
