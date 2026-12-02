import unittest

import numpy as np
import torch

from ima_lanes.advisory import plan, policy, verify
from ima_lanes.metrics import frame_counts
from ima_lanes.model import RowLaneNet, objective
from ima_lanes.tracking import RowTracker, reliability


class Components(unittest.TestCase):
    def test_fusion_and_finite_empty_geometry(self):
        torch.set_num_threads(2)
        cfg = dict(backbone="compact", channels=16, slots=3, rows=8, restore=True,
                   adaptive_fusion=True, learn_scale=True)
        model = RowLaneNet(cfg)
        image = torch.rand(1, 3, 64, 96)
        pred = model(image)
        self.assertEqual(tuple(pred["x"].shape), (1, 3, 8))
        self.assertTrue(torch.allclose(pred["weights"].sum(1), torch.ones(1, 8)))
        batch = dict(mask=torch.zeros_like(pred["logits"], dtype=torch.bool),
                     x=torch.zeros_like(pred["x"]), paired=torch.tensor([False]),
                     identity=torch.tensor([True]), clear=image,
                     air=torch.zeros_like(pred["air"]), transmission=torch.ones_like(pred["transmission"]))
        loss = objective(pred, batch)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()

    def test_instance_matching_does_not_double_count(self):
        x = np.array([[0.3, 0.3], [0.3, 0.3]])
        valid = np.ones_like(x, dtype=bool)
        np.testing.assert_equal(frame_counts(x[:1], valid[:1], x, valid), [1, 1, 0])

    def test_tracker_expires_and_predictions_are_stale(self):
        tracker = RowTracker((1, 1))
        x, b, p = map(np.array, ([[0.4]], [[0.02]], [[1.0]]))
        tracker.step(x, p, b, 1 / 30)
        for age in (1, 2, 3):
            state, fresh = tracker.step(x, p * 0, b, 1 / 30)
            self.assertEqual(int(np.isfinite(state).sum()), int(age <= 2))
            self.assertEqual(reliability(p, b, fresh), 0.0)

    def test_verifier_rejects_relaxation_and_preserves_review(self):
        base = policy(0.25)
        env, status = verify('{"speed_kmh":20,"allow_lane_change":true}', base)
        self.assertEqual((env, status), (base, "attempted relaxation"))
        env, status = verify('{"speed_kmh":0,"allow_lane_change":false}', base)
        self.assertEqual(status, "accepted")
        self.assertEqual(plan(env, 1.2)["action"], "review")
