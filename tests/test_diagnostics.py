"""Test acquisition-group uncertainty summaries."""

import unittest

from ima_lanes.diagnostics import grouped_bootstrap


class TestGroupedBootstrap(unittest.TestCase):
    def test_single_group_preserves_pooled_score(self):
        result = grouped_bootstrap({"clip": (2, 1, 3)}, samples=16)
        self.assertEqual(result["valid_replicates"], 16)
        self.assertEqual(result["f1_percentiles"], [0.5, 0.5])

    def test_no_lane_denominator_is_undefined(self):
        result = grouped_bootstrap({"empty": (0, 0, 0)}, samples=16)
        self.assertEqual(result["valid_replicates"], 0)
        self.assertIsNone(result["f1_percentiles"])
