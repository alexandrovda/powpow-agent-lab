import unittest
import sys
import random
from fractions import Fraction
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


    def test_w1_constant_maximum_irregular(self):
        times = [0, 8577302, 8959233, 9402862, 17418552]
        result = analyze_wind(self.series(*[(t, sys.float_info.max) for t in times]), 0)
        self.assertEqual(result.time_weighted_mean, sys.float_info.max)
        self.assertEqual(result.maximum_speed, sys.float_info.max)
        self.assertEqual(result.exceedance_seconds, times[-1])
        self.assertEqual(result.duration_seconds, times[-1])

    def test_w2_constant_smallest_subnormal(self):
        result = analyze_wind(self.series((0, 5e-324), (1, 5e-324)), 0)
        self.assertEqual(result.time_weighted_mean, 5e-324)
        self.assertEqual(result.maximum_speed, 5e-324)
        self.assertEqual(result.exceedance_seconds, 1)

    def test_extreme_means_against_exact_vertex_weights(self):
        rng = random.Random(26)
        values = [0.0, 5e-324, 1e-323, sys.float_info.min,
                  1.0, 1e308, sys.float_info.max]
        origin = datetime(2026, 1, 1, tzinfo=timezone.utc)
        for case in range(500):
            gaps = [rng.randint(1, 10000000) for _ in range(rng.randint(1, 20))]
            speeds = [rng.choice(values) for _ in range(len(gaps) + 1)]
            times = [0]
            for gap in gaps:
                times.append(times[-1] + gap)
            samples = [(origin + timedelta(microseconds=t), v)
                       for t, v in zip(times, speeds)]
            # Independent vertex weights: each interior sample touches two intervals.
            weights = [gaps[0]] + [a + b for a, b in zip(gaps, gaps[1:])] + [gaps[-1]]
            expected = float(sum((Fraction(v) * w for v, w in zip(speeds, weights)),
                                 Fraction()) / (2 * sum(gaps)))
            with self.subTest(case=case):
                result = analyze_wind(samples, 0)
                self.assertEqual(result.time_weighted_mean, expected)
                self.assertLessEqual(min(speeds), result.time_weighted_mean)
                self.assertLessEqual(result.time_weighted_mean, max(speeds))

    def test_constant_extremes_full_datetime_range(self):
        for speed in [0.0, 5e-324, sys.float_info.min, sys.float_info.max]:
            with self.subTest(speed=speed):
                result = analyze_wind([(datetime.min.replace(tzinfo=timezone.utc), speed),
                                       (datetime.max.replace(tzinfo=timezone.utc), speed)], 0)
                self.assertEqual(result.time_weighted_mean, speed)


if __name__ == '__main__':
    unittest.main()
