import csv
import math
import unittest
from pathlib import Path

from inverse_beta import beta, crossing, initial, scan, tilt


class TestResponse(unittest.TestCase):
    def test_reference(self):
        self.assertEqual(beta(1, 45, 16, 8), 0)
        self.assertAlmostEqual(beta(2, 45, 16, 4), 0.005009336740640862, places=13)
        self.assertAlmostEqual(beta(2, 45, 16, 8), 0.005267834262263475, places=13)
        with self.assertRaises(ValueError):
            crossing(2, 45, 16, 80)

    def test_fixed_k_derivative(self):
        for m, t, r in [(1, 25, 16), (2, 45, 16), (2.22, 13, 16), (2.3, 40, 18)]:
            d0 = initial(m, t, r)[2]
            for k in (4, 8, 13):
                def log_power(delta):
                    _, _, d, r2, _ = crossing(m, t+math.degrees(delta), r, k, d0)
                    return math.log(d*r2)
                h = 1e-5
                fd = (log_power(h)-log_power(-h))/(2*h*r*r)
                self.assertAlmostEqual(beta(m, t, r, k), fd, delta=2e-11)

    def test_scan(self):
        rows = list(scan())
        with Path(__file__).with_name('scan.csv').open() as f:
            expected = list(csv.reader(f))[1:]
        self.assertEqual([row[0] for row in rows], [14, 15, 16, 17, 18])
        self.assertEqual(len(rows), len(expected))
        for row, saved in zip(rows, expected):
            self.assertEqual(len(row), len(saved))
            for value, text in zip(row, saved):
                self.assertAlmostEqual(value, float(text), delta=1e-8)
            for k, b in zip((4, 8), row[3:5]):
                self.assertAlmostEqual(b/beta(2, 45, 16, k), 1., delta=1e-10)
        self.assertAlmostEqual(tilt(2, 45, 16), .9627289955780164)


if __name__ == '__main__':
    unittest.main()
