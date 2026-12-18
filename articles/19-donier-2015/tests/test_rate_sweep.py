import csv
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from rate_sweep import crossing, distances, error


class RateSweepTest(unittest.TestCase):
    def test_reference_rates(self):
        with (ROOT / 'report/assembly/experiment.csv').open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([int(row['r']) for row in rows], [1, 10])
        for row in rows:
            self.assertAlmostEqual(error(float(row['r'])),
                                   float(row['relative_error_at_q_reference']), places=8)

    def test_crossing(self):
        r = crossing()
        self.assertLess(error(r - .01), .10)
        self.assertGreater(error(r + .01), .10)
        self.assertAlmostEqual(r, crossing(128), places=7)

    def test_corrected_crossing(self):
        r = crossing(corrected=True)
        self.assertTrue(8 < r < 9)
        self.assertAlmostEqual(r, crossing(128, corrected=True), places=7)
        full, _, corrected = distances(r)
        self.assertAlmostEqual(corrected / full, 1.1, places=8)

    def test_curvature_grid(self):
        for r in range(1, 11):
            for q in (0.0001, 0.001, 0.01):
                full, linear, corrected = distances(r, q=q)
                self.assertLess(abs(corrected - full), abs(linear - full))
                for a, b in zip((full, linear, corrected), distances(r, 128, q)):
                    self.assertAlmostEqual(a, b, places=9)
