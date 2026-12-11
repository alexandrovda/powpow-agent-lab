import unittest
from datetime import datetime, timedelta, timezone

from modules.wind.wind import analyze_wind


class WindTests(unittest.TestCase):
    def series(self, *pairs):
        origin = datetime(2026, 1, 1, tzinfo=timezone.utc)
        return [(origin + timedelta(seconds=t), v) for t, v in pairs]

    def test_empty(self):
        result = analyze_wind([], 5)
        self.assertIsNone(result.time_weighted_mean)
        self.assertIsNone(result.maximum_speed)
        self.assertEqual((result.duration_seconds, result.exceedance_seconds), (0, 0))

    def test_single(self):
        result = analyze_wind(self.series((0, 9)), 5)
        self.assertEqual((result.time_weighted_mean, result.maximum_speed), (9, 9))
        self.assertEqual(result.exceedance_seconds, 0)
        self.assertEqual(result.duration_seconds, 0)

    def test_irregular_weighting(self):
        result = analyze_wind(self.series((0, 0), (2, 10), (10, 10)), 5)
        self.assertEqual(result.time_weighted_mean, 9)
        self.assertEqual(result.exceedance_seconds, 9)
        self.assertEqual(result.duration_seconds, 10)

    def test_maximum_interior(self):
        self.assertEqual(analyze_wind(self.series((0, 1), (2, 12), (4, 3)), 5).maximum_speed, 12)

    def test_constant_above(self):
        result = analyze_wind(self.series((0, 8), (7, 8)), 5)
        self.assertEqual(result.time_weighted_mean, 8)
        self.assertEqual(result.exceedance_seconds, 7)

    def test_constant_equal(self):
        self.assertEqual(analyze_wind(self.series((0, 5), (7, 5)), 5).exceedance_seconds, 0)

    def test_below(self):
        self.assertEqual(analyze_wind(self.series((0, 1), (7, 4)), 5).exceedance_seconds, 0)

    def test_rising_crossing(self):
        self.assertEqual(analyze_wind(self.series((0, 0), (10, 10)), 3).exceedance_seconds, 7)

    def test_falling_crossing(self):
        self.assertEqual(analyze_wind(self.series((0, 10), (10, 0)), 3).exceedance_seconds, 7)

    def test_equal_start(self):
        self.assertEqual(analyze_wind(self.series((0, 5), (10, 10)), 5).exceedance_seconds, 10)

    def test_equal_end(self):
        self.assertEqual(analyze_wind(self.series((0, 10), (10, 5)), 5).exceedance_seconds, 10)

    def test_peak_only_equal(self):
        self.assertEqual(analyze_wind(self.series((0, 0), (2, 5), (7, 0)), 5).exceedance_seconds, 0)

    def test_threshold_plateau(self):
        result = analyze_wind(self.series((0, 10), (2, 5), (6, 5), (9, 10)), 5)
        self.assertEqual(result.exceedance_seconds, 5)

    def test_microseconds(self):
        result = analyze_wind(self.series((0, 0), (0.000002, 10)), 5)
        self.assertAlmostEqual(result.exceedance_seconds, 0.000001)
        self.assertEqual(result.time_weighted_mean, 5)

    def test_generator(self):
        self.assertEqual(analyze_wind(iter(self.series((0, 2), (3, 4))), 0).time_weighted_mean, 3)

    def test_zero_speeds(self):
        result = analyze_wind(self.series((0, 0), (3, 0)), 0)
        self.assertEqual(result.maximum_speed, 0)
        self.assertEqual(result.exceedance_seconds, 0)

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            analyze_wind(self.series((0, 1), (0, 2)), 5)

    def test_unsorted(self):
        with self.assertRaises(ValueError):
            analyze_wind(self.series((2, 1), (0, 2)), 5)

    def test_naive_timestamp(self):
        with self.assertRaises(ValueError):
            analyze_wind([(datetime(2026, 1, 1), 2)], 5)

    def test_non_utc_timestamp(self):
        with self.assertRaises(ValueError):
            analyze_wind([(datetime(2026, 1, 1, tzinfo=timezone(timedelta(hours=3))), 2)], 5)

    def test_invalid_timestamp_type(self):
        with self.assertRaises(ValueError):
            analyze_wind([('2026-01-01T00:00:00Z', 2)], 5)

    def test_invalid_speeds(self):
        for value in [-1, float('nan'), float('inf'), -float('inf'), True, '2', None, 10**400]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                analyze_wind(self.series((0, 1), (1, value)), 5)

    def test_invalid_threshold_even_when_empty(self):
        for value in [-1, float('nan'), float('inf'), True, '2', None]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                analyze_wind([], value)

    def test_malformed_pairs(self):
        for sample in [None, (), (1,), (1, 2, 3)]:
            with self.subTest(sample=sample), self.assertRaises(ValueError):
                analyze_wind([sample], 5)

    def test_noniterable(self):
        with self.assertRaises(ValueError):
            analyze_wind(None, 5)

    def test_large_finite_speeds(self):
        result = analyze_wind(self.series((0, 1e308), (2, 1e308)), 0)
        self.assertEqual(result.time_weighted_mean, 1e308)
        self.assertEqual(result.exceedance_seconds, 2)


if __name__ == '__main__':
    unittest.main()
