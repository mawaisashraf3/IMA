"""Package the long-run campaign and regenerate its publication figures."""
import argparse
import json
from pathlib import Path
from shutil import copy2

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ima_lanes.diagnostics import checkpoint_diagnostics
from ima_lanes.experiment import write_json


CASES = {"tusimple-expanded": "TuSimple", "bdd-pilot": "BDD100K"}
HEADS = {"spatial": "#176587", "moments": "#aa4828"}


def package(runs, data, results, device):
    compiled = []
    for case, label in CASES.items():
        root = data / case
        (results / case).mkdir(parents=True, exist_ok=True)
        copy2(root / "provenance.json", results / case / "dataset-provenance.json")
        for head in HEADS:
            run = runs / f"r3-{case}" / f"{head}-42"
            prov = json.loads((run / "provenance.json").read_bytes())
            history = [json.loads(line) for line in (run / "history.jsonl").read_text().splitlines()]
            if [r["epoch"] for r in history] != list(range(1, prov["configuration"]["epochs"] + 1)):
                raise ValueError(f"Missing epochs in {run}")
            out = results / case / head
            out.mkdir(parents=True, exist_ok=True)
            for file in run.glob("*.json*"):
                copy2(file, out / file.name)
            report = checkpoint_diagnostics(run / "best.pt", root, root / "ima-val.jsonl",
                                            root / "ima-test.jsonl", device)
            for condition, outcomes in report["diagnostics"].items():
                original = json.loads((run / f"{condition}.json").read_bytes())
                if original["metrics"] != outcomes["metrics"]:
                    raise ValueError(f"Diagnostic replay differs from evaluation in {run}/{condition}")
            report.update(dataset=label, head=head)
            write_json(out / "diagnostics.json", report)
            compiled.append((report, history))
    return compiled


def load_reports(results):
    gathered = []
    for case in CASES:
        for head in HEADS:
            root = results / case / head
            report = json.loads((root / "diagnostics.json").read_bytes())
            history = [json.loads(row) for row in (root / "history.jsonl").read_text().splitlines()]
            gathered.append((report, history))
    return gathered


def save(fig, folder, name):
    fig.savefig(folder / f"{name}.png", dpi=300, facecolor="white")
    fig.savefig(folder / f"{name}.pdf", facecolor="white")
    plt.close(fig)


def figures(records, output):
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.labelsize": 9})
    fig, axes = plt.subplots(2, 2, figsize=(8, 5.4), layout="constrained")
    for i, (_, title) in enumerate(CASES.items()):
        for report, history in records:
            if report["dataset"] != title:
                continue
            head = report["head"]
            for split, style in (("train", "-"), ("val", "--")):
                xs = [x["epoch"] for x in history]
                label = f"{head.capitalize()} · {split}"
                axes[i, 0].plot(xs, [x[split] for x in history], style, color=HEADS[head], label=label)
                axes[i, 1].plot(xs, [x[f"{split}_row_balanced_accuracy"] for x in history], style,
                                color=HEADS[head], label=label)
            axes[i, 0].axvline(report["epoch"], color=HEADS[head], alpha=.25, linewidth=1)
        for ax in axes[i]:
            ax.set(xlabel="Epoch", title=title)
            ax.grid(alpha=.2)
        axes[i, 0].set_ylabel("Training objective")
        axes[i, 1].set_ylabel("Row balanced accuracy")
        axes[i, 1].set_ylim(0, 1)
    axes[0, 0].legend(fontsize=7, ncol=2)
    save(fig, output, "r3-learning")

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), layout="constrained")
    for i, (report, _) in enumerate(records):
        test = report["diagnostics"]["test-observed"]
        fog = report["diagnostics"]["test-fog"]
        for ax, key, axis_name in ((axes[0], "f1", "Instance F1"), (axes[1], "slot_mae", "Ordered-slot MAE")):
            for offset, record, color in ((-.18, test, "#176587"), (.18, fog, "#cc8847")):
                value = record["metrics"][key] if key == "f1" else record[key]
                ax.bar(i + offset, value, width=.34, color=color, label=("Observed" if offset < 0 else "Stress") if i == 0 else None)
                ax.text(i + offset, value, f"{value:.3f}", va="bottom", ha="center", fontsize=7)
            ax.set_xticks(range(len(records)), [x[0]["dataset"] + "\n" + x[0]["head"].capitalize() for x in records])
            ax.set_ylabel(axis_name)
            ax.grid(axis="y", alpha=.22)
            ax.margins(y=.22)
    axes[0].legend(frameon=False)
    save(fig, output, "r3-holdouts")

    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.5), layout="constrained")
    for ax, (report, _) in zip(axes.ravel(), records, strict=True):
        counts = np.asarray(report["diagnostics"]["test-observed"]["row_confusion"])
        fractions = np.divide(counts, counts.sum(axis=1, keepdims=True), out=np.zeros_like(counts, dtype=float), where=counts.sum(axis=1, keepdims=True)!=0)
        ax.imshow(fractions, vmin=0, vmax=1, cmap="Blues")
        ax.set(title=report["dataset"] + " · " + report["head"].capitalize(), xlabel="Predicted",
               ylabel="Annotated", xticks=[0,1], yticks=[0,1], xticklabels=["Absent","Present"],
               yticklabels=["Absent","Present"])
        for i, j in np.ndindex((2,2)):
            ax.text(j, i, f"{counts[i,j]:,}\n{fractions[i,j]:.1%}", ha="center", va="center",
                    color="white" if fractions[i,j] > .55 else "#172b39")
    save(fig, output, "r3-row-confusion")

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5), layout="constrained")
    for ax, label in zip(axes, CASES.values(), strict=True):
        grid = np.linspace(0, 3, 101)
        ax.plot(grid, 1 - np.exp(-grid), "--", color="#6b7175", label="Laplace reference")
        for report, _ in records:
            if report["dataset"] == label:
                row = report["diagnostics"]["test-observed"]
                ax.plot(row["scale_multiples"], row["scale_coverage"], "o-", color=HEADS[report["head"]],
                        label=report["head"].capitalize())
        ax.set(title=label, xlabel="Multiple of predicted scale", ylabel="Observed coverage", ylim=(0, 1.04))
        ax.legend(frameon=False, fontsize=8)
        ax.grid(alpha=.2)
    save(fig, output, "r3-scale-coverage")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--results", type=Path, default=Path("results/r3"))
    p.add_argument("--figures", type=Path, default=Path("figures"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--from-records", action="store_true")
    a = p.parse_args()
    records = load_reports(a.results) if a.from_records else package(a.runs, a.data, a.results, a.device)
    figures(records, a.figures)


if __name__ == "__main__":
    main()
