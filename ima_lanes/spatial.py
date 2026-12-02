"""Spatially grounded decoding and auxiliary geometric supervision."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class SpatialHead(nn.Module):
    """Attend to horizontal feature samples with a separate query per lane slot."""

    def __init__(self, channels, slots, bins):
        super().__init__()
        self.slots = slots
        self.context = nn.Conv1d(channels, channels, 3, padding=1)
        self.keys = nn.Conv2d(channels, channels, 1)
        self.query = nn.Parameter(torch.empty(slots, channels))
        nn.init.normal_(self.query, std=0.02)
        self.anchor_offset = nn.Linear(channels, slots)
        nn.init.zeros_(self.anchor_offset.weight)
        nn.init.zeros_(self.anchor_offset.bias)
        self.readout = nn.Sequential(nn.Linear(2 * channels, channels), nn.GELU(),
                                     nn.Linear(channels, 2))
        self.slot_bias = nn.Parameter(torch.zeros(slots, 2))
        self.register_buffer("grid", torch.linspace(0, 1, bins))
        self.register_buffer("anchors", torch.linspace(0.2, 0.8, slots))

    def forward(self, features):
        context = F.gelu(self.context(features.mean(-1))).transpose(1, 2)
        queries = context[:, None] + self.query[None, :, None]
        keys = self.keys(features)
        affinity = torch.einsum("bkjc,bcjd->bkjd", queries, keys) / math.sqrt(keys.shape[1])
        anchor = (self.anchors.logit() + self.anchor_offset(context)).sigmoid().transpose(1, 2)
        logits = affinity - 0.5 * ((self.grid - anchor[..., None]) / 0.15).square()
        distribution = logits.softmax(-1)
        x = (distribution * self.grid).sum(-1)
        attended = torch.einsum("bkjd,bcjd->bkjc", distribution, features)
        joint = torch.cat((attended, context[:, None].expand_as(attended)), -1)
        presence, spread = (self.readout(joint) + self.slot_bias[None, :, None]).unbind(-1)
        return presence, x, spread, logits


def spatial_loss(pred, batch):
    """Interpolate targets over adjacent bins and compare visible row increments."""

    logits, x, mask = pred["spatial_logits"], batch["x"], batch["mask"]
    scaled = x * (logits.shape[-1] - 1)
    lower = scaled.floor().long()
    upper = (lower + 1).clamp(max=logits.shape[-1] - 1)
    weight = scaled - lower
    log_prob = logits.log_softmax(-1)
    lower_logp = log_prob.gather(-1, lower[..., None]).squeeze(-1)
    upper_logp = log_prob.gather(-1, upper[..., None]).squeeze(-1)
    cross_entropy = -((1 - weight) * lower_logp + weight * upper_logp)
    visible_pairs = mask[..., 1:] & mask[..., :-1]
    slope = F.smooth_l1_loss(pred["x"].diff(), x.diff(), reduction="none", beta=0.02)
    return (0.15 * (cross_entropy * mask).sum() / mask.sum().clamp(min=1)
            + 0.5 * (slope * visible_pairs).sum() / visible_pairs.sum().clamp(min=1))
