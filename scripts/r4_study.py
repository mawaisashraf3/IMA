"""Reproduce, archive and visualize the R4 structured-support experiments."""
import argparse
import json
from pathlib import Path
from shutil import copy2

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ima_lanes.diagnostics import checkpoint_diagnostics
from ima_lanes.experiment import train, write_json
from ima_lanes.structured import evaluate_support


CONFIGS = {"tusimple": "TuSimple", "bdd": "BDD100K"}


def prepare(case, execute):
    root = Path("data") / f"r4-{case}"
    run = Path("runs") / f"r4-{case}"
    out = Path("results/r4/expanded") / case
    cfg = json.loads(Path(f"configs/r4-{case}.json").read_bytes())
    manifests = {s: root / f"ima-{s}.jsonl" for s in ("train", "val", "test")}
    if execute:
        train(cfg, root, manifests, run, "cpu")
    history = [json.loads(line) for line in (run / "history.jsonl").read_text().splitlines()]
    if [r["epoch"] for r in history] != list(range(1, cfg["epochs"] + 1)):
        raise ValueError(f"Training for {case} is incomplete")
    saved = json.loads((run / "provenance.json").read_bytes())
    if saved["configuration"] != cfg:
        raise ValueError(f"The saved training configuration for {case} differs from the release")
    out.mkdir(parents=True, exist_ok=True)
    for name in ("history.jsonl", "provenance.json"):
        copy2(run / name, out / name)
    copy2(root / "provenance.json", out / "dataset-provenance.json")
    result = evaluate_support(run / "best.pt", root, manifests["val"], manifests["test"], out / "support.json")
    diagnostic = checkpoint_diagnostics(run / "best.pt", root, manifests["val"], manifests["test"])
    for block, name in (("observed", "test-observed"), ("stress", "test-fog")):
        fixed = result["test"][block]["fixed"]
        if any(fixed[key] != diagnostic["diagnostics"][name]["metrics"][key] for key in ("tp", "fp", "fn")):
            raise ValueError(f"Fixed-cutoff replay differs for {case}/{block}")
    write_json(out / "diagnostics.json", diagnostic)


def figures():
    folder = Path("figures")
    assets = Path("results/r4")
    labels, profiles = [], []
    for prefix, lab in (("tusimple-expanded", "TuSimple"), ("bdd-pilot", "BDD100K")):
        for head in ("spatial", "moments"):
            file = assets / "structured" / f"{prefix}-{head}.json"
            profiles.append(json.loads(file.read_bytes()))
            labels.append(f"{lab}\n{head.capitalize()}")
    for case, title in CONFIGS.items():
        p = assets / "expanded" / case / "support.json"
        profiles.append(json.loads(p.read_bytes()))
        labels.append(f"{title}\nExpanded")
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, axes = plt.subplots(2, 1, figsize=(8.6, 6), layout="constrained", sharex=True)
    x = np.arange(len(labels))
    for ax, condition in zip(axes, ("observed", "stress"), strict=True):
        for i, (key, title, color) in enumerate((
            ("fixed", "Independent, cutoff 0.50", "#1f627f"),
            ("same_cutoff", "Independent, selected cutoff", "#a59d5d"),
            ("contiguous", "Contiguous support", "#a74832"),
        )):
            score = [sample["test"][condition][key]["f1"] for sample in profiles]
            ax.bar(x + (i - 1) * .25, score, width=.23, label=title, color=color)
        ax.set_ylabel("Instance F1")
        ax.set_title("Observed images" if condition == "observed" else "Generated-fog stress protocol")
        ax.grid(axis="y", alpha=.2)
    axes[0].legend(frameon=False, ncol=3, fontsize=8)
    axes[-1].set_xticks(x, labels)
    save(fig, folder, "r4-support-comparison")

    fig, axes = plt.subplots(2, 2, figsize=(7.8, 5.5), layout="constrained")
    for i, (case, label) in enumerate(CONFIGS.items()):
        root = assets / "expanded" / case
        history = [json.loads(line) for line in (root / "history.jsonl").read_text().splitlines()]
        selected = json.loads((root / "support.json").read_bytes())["epoch"]
        epochs = [row["epoch"] for row in history]
        for j, suffix in enumerate(("", "_row_balanced_accuracy")):
            ax = axes[i, j]
            ax.plot(epochs, [row["train" + suffix] for row in history], color="#1f627f", label="Train")
            ax.plot(epochs, [row["val" + suffix] for row in history], "--", color="#a74832", label="Validation")
            ax.axvline(selected, color="#505661", alpha=.65, linestyle=":", label="Selected epoch")
            ax.set(title=label, xlabel="Epoch", ylabel="Objective" if j == 0 else "Row balanced accuracy")
            if j:
                ax.set_ylim(0, 1)
            ax.grid(alpha=.2)
    axes[0, 0].legend(frameon=False, fontsize=8)
    save(fig, folder, "r4-expanded-learning")


def save(fig, folder, stem):
    fig.savefig(folder / (stem + ".png"), dpi=300)
    fig.savefig(folder / (stem + ".pdf"))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("case", choices=(*CONFIGS, "figures"))
    ap.add_argument("--train", action="store_true", help="Train before archiving the selected checkpoint")
    args = ap.parse_args()
    if args.case == "figures":
        figures()
    else:
        prepare(args.case, args.train)


if __name__ == "__main__":
    main()
