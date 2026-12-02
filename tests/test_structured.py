"""Check the linear-time support decoder against exhaustive intervals."""

import unittest

import numpy as np

from ima_lanes.structured import contiguous_support, choose_profile


class StructuredSupportTests(unittest.TestCase):
    def test_recurrence_matches_exhaustive_utility(self):
        rng = np.random.default_rng(9)
        probability = rng.uniform(0.08, 0.92, (35, 10))
        location = rng.uniform(0, 1, probability.shape)
        scale = rng.uniform(0.01, 0.12, probability.shape)
        result = contiguous_support(probability, location, scale, 0.5, 0.5)
        for p, x, b, mask in zip(probability, location, scale, result, strict=True):
            evidence = np.log(p / (1 - p)) - 0.5 * (b / 0.04 - 1)
            move = 0.5 * np.maximum(np.abs(np.diff(x)) / 0.08 - 1, 0)
            best = (0.0, 0, 0)
            for end in range(2, len(p) + 1):
                for start in range(end - 1):
                    utility = evidence[start:end].sum() - move[start:end - 1].sum()
                    if utility > best[0]:
                        best = utility, start, end
            expected = np.zeros(len(p), dtype=bool)
            expected[best[1]:best[2]] = True
            np.testing.assert_equal(mask, expected)

    def test_ties_prefer_midpoint_and_lower_penalty(self):
        records = [dict(f1=0.0, threshold=0.4, scale_penalty=0.0),
                   dict(f1=0.0, threshold=0.5, scale_penalty=0.5),
                   dict(f1=0.0, threshold=0.5, scale_penalty=0.0)]
        self.assertIs(choose_profile(records), records[2])
