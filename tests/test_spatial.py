"""Regressions for bounded position, absent-row masks and native curve decoding."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from ima_lanes.annotations import sample_path
from ima_lanes.data import convert
from ima_lanes.spatial import SpatialHead, spatial_loss


class SpatialTests(unittest.TestCase):
    def test_spatial_output_and_masked_gradients(self):
        head = SpatialHead(channels=6, slots=2, bins=8)
        z, position, spread, logits = head(torch.randn(1, 6, 3, 8))
        self.assertEqual(z.shape, (1, 2, 3))
        self.assertEqual(spread.shape, z.shape)
        self.assertTrue(torch.all((position >= 0) & (position <= 1)))
        target = torch.tensor([[[0., 1., 0.5], [0., 0., 0.]]])
        prediction = dict(x=position, spatial_logits=logits)
        loss = spatial_loss(prediction, dict(x=target, mask=torch.zeros_like(target, dtype=torch.bool)))
        self.assertEqual(loss.item(), 0)
        loss = spatial_loss(prediction, dict(x=target, mask=torch.ones_like(target, dtype=torch.bool)))
        loss.backward()
        self.assertTrue(torch.isfinite(head.query.grad).all())
        self.assertGreater(head.query.grad.abs().sum().item(), 0)

    def test_bezier_and_bdd_mirror_frame(self):
        vertices = [[0, 0], [3, 0], [3, 3], [0, 3]]
        curve = sample_path(vertices, "CCCL")
        self.assertEqual(len(curve), 13)
        self.assertEqual(curve[6], [2.25, 1.5])
        self.assertEqual(curve[-1], vertices[-1])
        native = [{"name": "frame", "image": "frame.jpg", "group": "drive",
                   "attributes": {"weather": "rainy"}, "frames": [{"objects": [
                       {"category": "lane/single white", "poly2d": [a + [b] for a, b in zip(vertices, "CCCL")]},
                       {"category": "lane/crosswalk", "poly2d": [[0, 0, "L"], [2, 0, "L"]]},
                   ]}]}]
        with TemporaryDirectory() as temp:
            annotation = Path(temp) / "native.json"
            annotation.write_text(json.dumps(native), encoding="utf-8")
            result = list(convert(temp, annotation, "bdd", "auto"))[0]
        self.assertEqual(result, dict(image="frame.jpg", group="drive", domain="adverse", lanes=[curve]))
