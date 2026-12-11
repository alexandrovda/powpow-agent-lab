import unittest
from datetime import datetime, timedelta, timezone

from modules.snowfall.snowfall import accumulated_snowfall as snow

T = datetime(2026, 1, 1, tzinfo=timezone.utc)


def series(*entries):
    return [(T + timedelta(hours=h), rate) for h, rate in entries]


class SnowfallTests(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(snow([]), 0)

    def test_empty_bounded(self):
        with self.assertRaises(ValueError):
            snow([], start=T)

    def test_single(self):
        self.assertEqual(snow([(T, 3)]), 0)

    def test_single_outside(self):
        with self.assertRaises(ValueError):
            snow([(T, 3)], end=T + timedelta(seconds=1))

    def test_constant(self):
        self.assertEqual(snow(series((0, 2), (3, 2))), 6)

    def test_linear(self):
        self.assertEqual(snow(series((0, 0), (2, 4))), 4)

    def test_irregular(self):
        self.assertEqual(snow(series((0, 0), (1, 2), (4, 4))), 10)

    def test_partial_segment(self):
        self.assertEqual(snow(series((0, 0), (4, 8)), start=T + timedelta(hours=1), end=T + timedelta(hours=3)), 8)

    def test_cross_segments(self):
        self.assertEqual(snow(series((0, 0), (2, 4), (4, 0)), start=T + timedelta(hours=1), end=T + timedelta(hours=3)), 6)

    def test_zero_width(self):
        self.assertEqual(snow(series((0, 2), (1, 3)), start=T, end=T), 0)

    def test_exact_endpoint(self):
        self.assertEqual(snow(series((0, 2), (1, 4), (2, 0)), end=T + timedelta(hours=1)), 3)

    def test_start_only(self):
        self.assertEqual(snow(series((0, 2), (2, 2)), start=T + timedelta(hours=1)), 2)

    def test_microseconds(self):
        self.assertAlmostEqual(snow([(T, 3600), (T + timedelta(microseconds=500000), 3600)]), .5)

    def test_generator(self):
        self.assertEqual(snow(iter(series((0, 1), (2, 1)))), 2)

    def test_zero_rates(self):
        self.assertEqual(snow(series((0, 0), (5, 0))), 0)

    def test_duplicate_and_unsorted(self):
        for h in (0, -1):
            with self.subTest(h=h), self.assertRaises(ValueError):
                snow(series((0, 1), (h, 2)))

    def test_invalid_rate_values(self):
        for rate in (-1, float('nan'), float('inf'), -float('inf'), 10**1000):
            with self.subTest(rate=str(rate)), self.assertRaises(ValueError):
                snow([(T, rate)])

    def test_invalid_rate_types(self):
        for rate in (True, '2', None, 1j):
            with self.subTest(rate=rate), self.assertRaises(TypeError):
                snow([(T, rate)])

    def test_invalid_timestamp(self):
        for timestamp in (T.replace(tzinfo=None), T.astimezone(timezone(timedelta(hours=1)))):
            with self.subTest(timestamp=timestamp), self.assertRaises(ValueError):
                snow([(timestamp, 1)])

    def test_timestamp_type(self):
        with self.assertRaises(TypeError):
            snow([('2026-01-01', 1)])

    def test_invalid_bounds(self):
        for bounds in ({'start': T - timedelta(seconds=1)}, {'end': T + timedelta(hours=3)}, {'start': T + timedelta(hours=2), 'end': T}, {'end': T.replace(tzinfo=None)}):
            with self.subTest(bounds=bounds), self.assertRaises(ValueError):
                snow(series((0, 1), (2, 1)), **bounds)

    def test_malformed_pairs(self):
        for sample in (None, (T,), (T, 1, 2)):
            with self.subTest(sample=sample), self.assertRaises(TypeError):
                snow([sample])

    def test_validation_outside_requested_interval(self):
        with self.assertRaises(ValueError):
            snow(series((0, 1), (1, 1), (2, -1)), end=T)

    def test_overflow(self):
        with self.assertRaises(ValueError):
            snow(series((0, 1e308), (10, 1e308)))

    def test_additivity(self):
        points = series((0, 1), (1.5, 5), (5, 2))
        middle = T + timedelta(hours=2)
        self.assertAlmostEqual(snow(points), snow(points, end=middle) + snow(points, start=middle))


if __name__ == '__main__':
    unittest.main()
