import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
import sector_ref


def planted(seed, n=3000, lo=10, width=5, delta=0.03):
    ring = sector_ref.WHEELS["eu"]
    rng = np.random.default_rng(seed)
    p = np.full(37, 1 / 37)
    mask = np.ones(37, dtype=bool)
    mask[lo:lo + width] = False
    p[lo:lo + width] += delta
    p[mask] -= width * delta / mask.sum()
    return [ring[i] for i in rng.choice(37, size=n, p=p)]


class Ring(unittest.TestCase):
    def test_ring_is_a_permutation_of_pockets(self):
        self.assertEqual(sorted(sector_ref.WHEELS["eu"]), sorted(str(i) for i in range(37)))
        self.assertEqual(len(sector_ref.WHEELS["us"]), 38)
        self.assertIn("00", sector_ref.WHEELS["us"])

    def test_arc_wraps_and_has_no_repeats(self):
        ring = sector_ref.WHEELS["eu"]
        arc = sector_ref._arc(ring, len(ring) - 1, 3)
        self.assertEqual(arc[0], ring[-1])
        self.assertEqual(arc[1], ring[0])
        self.assertEqual(len(set(arc)), 3)

    def test_widths_filtered_by_expected_count(self):
        self.assertEqual(sector_ref.widths_for(10, 37), [])
        self.assertEqual(sector_ref.widths_for(1000, 37), [3, 5, 7, 9])


class Statistic(unittest.TestCase):
    def test_uniform_counts_give_zero(self):
        counts = np.full(37, 10, dtype=np.int64)
        llr, w, _ = sector_ref._scan(counts, 370, 37, [5])
        self.assertAlmostEqual(llr, 0.0)
        self.assertEqual(w, 5)

    def test_planted_arc_is_located(self):
        ring = sector_ref.WHEELS["eu"]
        counts = np.full(37, 10, dtype=np.int64)
        for i in range(10, 15):
            counts[i] = 40
        llr, w, start = sector_ref._scan(counts, 370 + 150, 37, [5])
        self.assertEqual(w, 5)
        self.assertEqual(start, 10)
        self.assertGreater(llr, 0)
        self.assertEqual(len(set(sector_ref._arc(ring, start, w))), 5)

    def test_power_on_planted_arc(self):
        ring = sector_ref.WHEELS["eu"]
        test = sector_ref.sector_test(planted(11), "eu", np.random.default_rng(3), 399)
        self.assertEqual(test["test"], "sector")
        self.assertLess(test["p"], 0.05)
        self.assertGreaterEqual(test["arc_width"], 5)
        self.assertGreater(test["delta_pp"], 0)
        offset = (ring.index(test["arc_start"]) - 10) % 37
        self.assertLessEqual(min(offset, 37 - offset), 2)

    def test_uniform_does_not_alarm(self):
        ring = sector_ref.WHEELS["eu"]
        rng = np.random.default_rng(5)
        values = [ring[i] for i in rng.integers(37, size=3000)]
        self.assertGreater(sector_ref.sector_test(values, "eu", np.random.default_rng(3), 399)["p"], 0.10)

    def test_reproducible(self):
        ring = sector_ref.WHEELS["eu"]
        values = [ring[i] for i in np.random.default_rng(1).integers(37, size=500)]
        one = sector_ref.sector_test(values, "eu", np.random.default_rng(9), 199)
        two = sector_ref.sector_test(values, "eu", np.random.default_rng(9), 199)
        self.assertEqual(one, two)

    def test_all_counts_equal_gives_p_one(self):
        ring = sector_ref.WHEELS["eu"]
        test = sector_ref.sector_test(list(ring) * 5, "eu", np.random.default_rng(4), 199)
        self.assertEqual(test["p"], 1.0)


class FixedArc(unittest.TestCase):
    def test_reports_its_own_pockets(self):
        ring = sector_ref.WHEELS["eu"]
        test = sector_ref.arc_test(list(ring) * 20, "eu", "0", 5, np.random.default_rng(2), 199)
        self.assertEqual(test["arc_start"], "0")
        self.assertEqual(len(test["arc_pockets"]), 5)
        self.assertIn("0", test["arc_pockets"])
        self.assertEqual(test["inside"], 100)

    def test_unknown_pocket(self):
        with self.assertRaises(ValueError):
            sector_ref.arc_test(["0"], "eu", "99", 5, np.random.default_rng(2), 9)

    def test_detects_planted_fixed_arc(self):
        ring = sector_ref.WHEELS["eu"]
        test = sector_ref.arc_test(planted(12), "eu", ring[10], 5, np.random.default_rng(2), 399)
        self.assertLess(test["p"], 0.05)


if __name__ == "__main__":
    unittest.main()

