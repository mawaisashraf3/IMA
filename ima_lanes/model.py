"""Bounded restoration, shifted-window encoding, and rowwise scale fusion."""

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models.swin_transformer import SwinTransformer, swin_t

from .spatial import SpatialHead, spatial_loss


def resize(x, size):
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


class Restore(nn.Module):
    """Estimate one transmission per pixel and three global airlight values."""

    floor = 0.15

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(16, 16, 3, stride=2, padding=1, groups=16),
            nn.Conv2d(16, 16, 1), nn.GELU(),
        )
        self.local = nn.Conv2d(16, 2, 1)
        self.air = nn.Linear(16, 3)
        with torch.no_grad():
            self.local.bias.copy_(torch.tensor([2.0, -1.0]))

    def forward(self, image):
        features = self.features(image)
        t_raw, gate = resize(self.local(features), image.shape[-2:]).sigmoid().split(1, 1)
        transmission = self.floor + (1 - self.floor) * t_raw
        air = self.air(features.mean((-2, -1))).sigmoid()[:, :, None, None]
        recovered = (air + (image - air) / transmission).clamp(0, 1)
        enhanced = torch.lerp(image, recovered, gate)
        return enhanced, transmission, air


class RowLaneNet(nn.Module):
    """Predict presence, horizontal coordinate and Laplace scale per ordered slot."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        if cfg["backbone"] == "compact":
            swin = SwinTransformer(
                patch_size=[4, 4], embed_dim=16, depths=[2, 2, 2, 2],
                num_heads=[1, 2, 4, 8], window_size=[4, 4],
                stochastic_depth_prob=0.0,
            )
            dims = (16, 32, 64, 128)
        elif cfg["backbone"] == "swin_t":
            swin = swin_t(weights=None)
            dims = (96, 192, 384, 768)
        else:
            raise ValueError("backbone must be compact or swin_t")
        self.encoder, self.final_norm = swin.features, swin.norm
        self.restore = Restore() if cfg["restore"] else None
        width = cfg["channels"]
        self.project = nn.ModuleList(nn.Conv2d(d, width, 1) for d in dims)
        self.score = nn.ModuleList(nn.Conv1d(width + 1, 1, 1) for _ in dims)
        for score in self.score:
            nn.init.zeros_(score.weight)
            nn.init.zeros_(score.bias)
        if not cfg["adaptive_fusion"]:
            self.score.requires_grad_(False)
        self.horizontal_bins = cfg.get("horizontal_bins", 8)
        self.spatial = cfg.get("decoder", "moments") == "spatial"
        if self.spatial:
            self.head = SpatialHead(width, cfg["slots"], self.horizontal_bins)
        else:
            self.head = nn.Sequential(
                nn.Conv1d(width, width, 3, padding=1), nn.GELU(),
                nn.Conv1d(width, cfg["slots"] * 3, 1),
            )
        if not self.spatial and not cfg["learn_scale"]:
            with torch.no_grad():
                self.head[-1].weight[2::3].zero_()
                self.head[-1].bias[2::3].zero_()
        rows = torch.linspace(0.35, 0.98, cfg["rows"])
        self.register_buffer("rows", rows)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

    def pool_rows(self, feature):
        # Grid coordinates use pixel endpoints. Horizontal locations are retained
        # in a fixed number of spatial bins, then mixed with a shared projection.
        y = 2 * self.rows - 1
        x = torch.linspace(-1, 1, self.horizontal_bins, device=feature.device, dtype=feature.dtype)
        yy, xx = torch.meshgrid(y.to(feature.dtype), x, indexing="ij")
        grid = torch.stack((xx, yy), -1).expand(feature.shape[0], -1, -1, -1)
        return F.grid_sample(feature, grid, align_corners=True, padding_mode="border")

    def forward(self, image):
        if self.restore is None:
            enhanced, transmission, air = image, torch.ones_like(image[:, :1]), None
        else:
            enhanced, transmission, air = self.restore(image)
        feat = (enhanced - self.mean) / self.std
        visibility = self.pool_rows(transmission).mean(-1)
        levels, scores = [], []
        for index, stage in enumerate(self.encoder):
            feat = stage(feat)
            if index not in (1, 3, 5, 7):
                continue
            level = index // 2
            tokens = self.final_norm(feat) if index == 7 else feat
            projected = self.project[level](tokens.permute(0, 3, 1, 2))
            samples = self.pool_rows(projected)
            levels.append(samples)
            if self.cfg["adaptive_fusion"]:
                scores.append(self.score[level](torch.cat((samples.mean(-1), visibility), dim=1)))
        if scores:
            weights = torch.cat(scores, dim=1).softmax(dim=1)
        else:
            weights = visibility.new_full((image.shape[0], 4, len(self.rows)), 0.25)
        pooled = sum(feature * weights[:, i:i+1, :, None] for i, feature in enumerate(levels))
        spatial_logits = None
        if self.spatial:
            z, location, b_raw, spatial_logits = self.head(pooled)
        else:
            x = torch.linspace(-1, 1, pooled.shape[-1], device=pooled.device, dtype=pooled.dtype)
            split = pooled.shape[1] // 2
            row_features = torch.cat((pooled[:, :split].mean(-1), (pooled[:, split:] * x).mean(-1)), 1)
            raw = self.head(row_features).reshape(image.shape[0], self.cfg["slots"], 3, -1)
            z, x_raw, b_raw = raw.unbind(dim=2)
            location = x_raw.sigmoid()
        scale = 0.005 + 0.145 * b_raw.sigmoid()
        if not self.cfg["learn_scale"]:
            scale = torch.full_like(scale, 0.04)
        return dict(logits=z, x=location, scale=scale, transmission=transmission,
                    enhanced=enhanced, air=air, weights=weights, spatial_logits=spatial_logits)


def objective(pred, batch):
    mask = batch["mask"]
    lane = F.binary_cross_entropy_with_logits(pred["logits"], mask.float(), reduction="none")
    presence = (lane * (1 + mask.float())).mean()
    position = ((pred["x"] - batch["x"]).abs() / pred["scale"] + (2 * pred["scale"]).log())
    geometry = (position * mask).sum() / mask.sum().clamp(min=1)
    total = presence + 0.25 * geometry
    if pred.get("spatial_logits") is not None:
        total = total + spatial_loss(pred, batch)
    if pred["air"] is not None:
        paired = batch["paired"]
        count = paired.sum().clamp(min=1)
        errors = (
            (pred["enhanced"] - batch["clear"]).abs().mean((1, 2, 3))
            + (pred["transmission"] - batch["transmission"]).abs().mean((1, 2, 3))
            + 0.25 * (pred["air"] - batch["air"]).abs().mean((1, 2, 3))
        )
        identity = (pred["enhanced"] - batch["clear"]).abs().mean((1, 2, 3))
        clear = batch["identity"]
        total = total + 0.5 * (errors * paired).sum() / count
        total = total + 0.1 * (identity * clear).sum() / clear.sum().clamp(min=1)
    return total
