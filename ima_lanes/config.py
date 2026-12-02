"""Validate experiment settings before allocating a model or touching outputs."""

import math


def validate(cfg):
    limits = {"height": 4, "width": 4, "rows": 2, "slots": 1, "channels": 2,
              "epochs": 1, "batch_size": 1, "threads": 1, "seed": 0}
    for key, minimum in limits.items():
        value = cfg.get(key)
        if type(value) is not int or value < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")
    warmup = cfg.get("warmup_epochs", 0)
    if type(warmup) is not int or not 0 <= warmup < cfg["epochs"]:
        raise ValueError("warmup_epochs must be an integer in [0, epochs)")
    if type(cfg.get("row_metrics", False)) is not bool:
        raise ValueError("row_metrics must be a boolean")
    for key in ("restore", "adaptive_fusion", "learn_scale"):
        if type(cfg.get(key)) is not bool:
            raise ValueError(f"{key} must be a boolean")
    for key in ("fog_probability", "flip_probability"):
        value = cfg.get(key)
        if type(value) not in (int, float) or not 0 <= value <= 1:
            raise ValueError(f"{key} must be between zero and one")
    lr = cfg.get("lr")
    if type(lr) not in (int, float) or not math.isfinite(lr) or lr <= 0:
        raise ValueError("lr must be finite and positive")
    if cfg.get("decoder", "moments") not in {"spatial", "moments"}:
        raise ValueError("decoder must be spatial or moments")
    bins = cfg.get("horizontal_bins", 8)
    if type(bins) is not int or bins < 2:
        raise ValueError("horizontal_bins must be an integer >= 2")
    if cfg.get("backbone") not in {"compact", "swin_t"}:
        raise ValueError("backbone must be compact or swin_t")
