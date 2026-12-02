"""Seeded optimisation, atomic checkpoints, held-out evaluation and overlays."""

import hashlib
import json
from pathlib import Path
import platform
import random
import time

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.utils.data import DataLoader

from .config import validate
from .data import LaneData, audit, image_tensor, json_lines
from .metrics import frame_counts, summarize
from .model import RowLaneNet, objective
from .tracking import RowTracker, reliability


def seed_runtime(cfg):
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(cfg["threads"])
    torch.use_deterministic_algorithms(True, warn_only=True)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def train(cfg, root, manifests, run, device):
    validate(cfg)
    seed_runtime(cfg)
    records = {name: json_lines(path) for name, path in manifests.items()}
    audit(Path(root), records)
    run = Path(run)
    run.mkdir(parents=True, exist_ok=False)
    write_json(run / "provenance.json", {
        "configuration": cfg, "versions": {"torch": torch.__version__, "python": platform.python_version(),
                                           "numpy": np.__version__},
        "device": str(device), "platform": platform.platform(),
        "manifests": {key: {"sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                             "frames": len(records[key])} for key, path in manifests.items()},
    })
    model = RowLaneNet(cfg).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.01)
    warmup = cfg.get("warmup_epochs", 0)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=cfg["epochs"] - warmup)
    if warmup:
        ramp = torch.optim.lr_scheduler.LinearLR(optimiser, start_factor=0.2, total_iters=warmup)
        schedule = torch.optim.lr_scheduler.SequentialLR(optimiser, [ramp, schedule], milestones=[warmup])
    datasets = {key: LaneData(root, records[key], cfg, training=(key == "train"))
                for key in ("train", "val")}
    loaders = {key: DataLoader(data, batch_size=cfg["batch_size"], shuffle=(key == "train"),
                               generator=torch.Generator().manual_seed(cfg["seed"]))
               for key, data in datasets.items()}
    best = float("inf")
    updates = 0
    for epoch in range(cfg["epochs"]):
        epoch_results = {}
        learning_rate = optimiser.param_groups[0]["lr"]
        datasets["train"].epoch = epoch
        for key, loader in loaders.items():
            training = key == "train"
            model.train(training)
            total = 0.0
            confusion = torch.zeros(4, dtype=torch.int64, device=device)
            with torch.set_grad_enabled(training):
                for batch in loader:
                    batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
                    output = model(batch["image"])
                    loss = objective(output, batch)
                    if cfg.get("row_metrics"):
                        truth = batch["mask"]
                        present = output["logits"].detach() >= 0
                        confusion += torch.stack(((~truth & ~present).sum(), (~truth & present).sum(),
                                                  (truth & ~present).sum(), (truth & present).sum()))
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Nonfinite loss at epoch {epoch + 1} ({key})")
                    if training:
                        optimiser.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                        optimiser.step()
                        updates += 1
                    total += loss.item() * len(batch["image"])
            epoch_results[key] = total / len(datasets[key])
            if cfg.get("row_metrics"):
                tn, fp, fn, tp = confusion.tolist()
                epoch_results[f"{key}_row_accuracy"] = (tp + tn) / (tp + tn + fp + fn)
                epoch_results[f"{key}_row_balanced_accuracy"] = (
                    (tp / (tp + fn) + tn / (tn + fp)) / 2 if tp + fn and tn + fp else None
                )
        schedule.step()
        with (run / "history.jsonl").open("a", encoding="utf-8") as log:
            print(json.dumps({"epoch": epoch + 1, "updates": updates, "learning_rate": learning_rate,
                              **epoch_results}), file=log)
        if epoch_results["val"] < best:
            best = epoch_results["val"]
            temp = run / "best.tmp"
            torch.save({"weights": model.state_dict(), "configuration": cfg,
                        "epoch": epoch + 1, "val_loss": best}, temp)
            temp.replace(run / "best.pt")


def restore_checkpoint(checkpoint, device):
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    cfg = saved["configuration"]
    validate(cfg)
    seed_runtime(cfg)
    model = RowLaneNet(cfg).to(device)
    model.load_state_dict(saved["weights"])
    model.eval()
    return model, saved


def decode(pred, threshold=0.5):
    p = pred["logits"].sigmoid()[0].cpu().numpy()
    x = pred["x"][0].cpu().numpy()
    b = pred["scale"][0].cpu().numpy()
    return x, p, b, p >= threshold


def draw_overlay(path, image, rows, curves):
    pil = Image.fromarray((image.transpose(1, 2, 0).clip(0, 1) * 255).astype("uint8"))
    draw = ImageDraw.Draw(pil)
    for x, valid, color in curves:
        for lane, present in zip(x, valid):
            for j in np.flatnonzero(present[:-1] & present[1:]):
                draw.line([(float(lane[i] * (pil.width - 1)), float(rows[i] * (pil.height - 1)))
                           for i in (j, j + 1)], fill=color, width=2)
    pil.save(path)


def synchronise(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def evaluate(checkpoint, root, manifest, out, device, stress=False, overlays=None):
    model, saved = restore_checkpoint(checkpoint, device)
    data = LaneData(root, json_lines(manifest), model.cfg, stress=stress)
    if not len(data):
        raise ValueError("Evaluation requires at least one frame")
    if overlays:
        Path(overlays).mkdir(parents=True, exist_ok=True)
    rows, latencies, errors, scores, scales = [], [], [], [], []
    cached_image = torch.from_numpy(data[0]["image"]).unsqueeze(0).to(device)
    for _ in range(3):
        model(cached_image)
    synchronise(device)
    for i in range(len(data)):
        batch = data[i]
        image = torch.from_numpy(batch["image"])[None].to(device)
        synchronise(device)
        started = time.perf_counter()
        x, p, b, valid = decode(model(image))
        synchronise(device)
        latencies.append((time.perf_counter() - started) * 1000)
        counts = frame_counts(batch["x"], batch["mask"], x, valid)
        error = np.abs(batch["x"] - x)[batch["mask"]]
        errors.extend(error)
        scales.extend(b[batch["mask"]])
        scores.append(reliability(p, b, valid))
        rows.append(dict(image=batch["name"], group=data.records[i]["group"],
                         counts=counts.tolist(), labeled_rows=int(len(error)),
                         abs_error=float(error.sum())))
        if overlays and (counts[1] or counts[2]):
            draw_overlay(Path(overlays) / f"{i:05}.png", batch["image"], data.rows,
                         [(batch["x"], batch["mask"], (0, 255, 160)), (x, valid, (255, 100, 75))])
    result = dict(metrics=summarize(np.sum([r["counts"] for r in rows], axis=0)), frames=len(data),
                  ordered_slot_mae=float(np.mean(errors)) if errors else None,
                  mean_reliability=float(np.mean(scores)),
                  empirical_within_one_scale=float(np.mean(np.array(errors) <= scales)) if errors else None,
                  latency_ms_p50=float(np.median(latencies)), latency_ms_p95=float(np.quantile(latencies, 0.95)),
                  latency_scope="model and NumPy decode, preloaded batch one, three warm-ups",
                  parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                  configuration=model.cfg, selected_epoch=saved["epoch"], device=device,
                  synthetic_fog_stress=stress, per_frame=rows)
    write_json(out, result)
    return result


@torch.inference_mode()
def predict(checkpoint, paths, out, device, dt=None, overlays=None, support_profile=None):
    model, _ = restore_checkpoint(checkpoint, device)
    profile = None
    if support_profile is not None:
        from .structured import contiguous_support

        payload = json.loads(Path(support_profile).read_bytes())
        if payload["checkpoint_sha256"] != hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest():
            raise ValueError("The structured support profile was selected for different checkpoint bytes")
        profile = payload["selected"]
    tracker = RowTracker((model.cfg["slots"], model.cfg["rows"])) if dt is not None else None
    rows = model.rows.cpu().numpy()
    if overlays:
        Path(overlays).mkdir(parents=True, exist_ok=True)
    results = []
    for i, path in enumerate(paths):
        image = image_tensor(path, model.cfg)
        x, prob, scale, valid = decode(model(image[None].to(device)))
        if profile is not None:
            valid = contiguous_support(prob, x, scale, profile["threshold"], profile["scale_penalty"])
        fresh = valid
        if tracker is not None:
            x, fresh = tracker.step(x, prob, scale, dt, eligible=valid)
            valid = np.isfinite(x)
        points = [[{"x": float(v), "y": float(y), "fresh": bool(f), "scale": float(b) if f else None}
                   for v, y, show, f, b in zip(lane, rows, mask, update, uncertainty) if show]
                  for lane, mask, update, uncertainty in zip(x, valid, fresh, scale)]
        results.append(dict(image=str(path), lanes=points, reliability=reliability(prob, scale, fresh)))
        if overlays:
            draw_overlay(Path(overlays) / f"{i:05}.png", image.numpy(), rows,
                         [(x, valid, (255, 100, 75))])
    write_json(out, results)
