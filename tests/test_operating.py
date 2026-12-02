"""Check deterministic tie resolution independently of image inference."""

import unittest

from ima_lanes.operating import choose_threshold


class OperatingPointTests(unittest.TestCase):
    def test_prefers_higher_of_equal_distance_cutoffs(self):
        candidates = [dict(threshold=0.45, f1=0.3), dict(threshold=0.55, f1=0.3),
                      dict(threshold=0.50, f1=0.29)]
        self.assertEqual(choose_threshold(candidates)['threshold'], 0.55)

    def test_all_undefined_defaults_to_midpoint(self):
        steps = [dict(threshold=value, f1=None) for value in (0.25, 0.50, 0.75)]
        self.assertEqual(choose_threshold(steps)['threshold'], 0.50)
