import unittest
from datetime import datetime, timedelta, timezone

from modules.thaw.thaw import find_thaw_periods


class ThawTests(unittest.TestCase):
    origin = datetime(2026, 1, 1, tzinfo=timezone.utc)

    def series(self, values, hours=None):
        if hours is None:
            hours = range(len(values))
        return [(self.origin + timedelta(hours=h), v) for h, v in zip(hours, values)]

    def bounds(self, values, hours=None):
        return [((p.start-self.origin).total_seconds()/3600,
                 (p.end-self.origin).total_seconds()/3600)
                for p in find_thaw_periods(self.series(values, hours))]

    def test_empty(self):
        self.assertEqual(find_thaw_periods([]), [])

    def test_single_positive(self):
        self.assertEqual(self.bounds([2]), [])

    def test_single_negative(self):
        self.assertEqual(self.bounds([-2]), [])

    def test_all_negative(self):
        self.assertEqual(self.bounds([-3, -1, -2]), [])

    def test_all_zero(self):
        self.assertEqual(self.bounds([0, 0, 0]), [])

    def test_positive_merges(self):
        self.assertEqual(self.bounds([1, 2, 3]), [(0, 2)])

    def test_rising_crossing(self):
        self.assertEqual(self.bounds([-1, 3]), [(0.25, 1)])

    def test_falling_crossing(self):
        self.assertEqual(self.bounds([3, -1]), [(0, 0.75)])

    def test_irregular_intervals(self):
        self.assertEqual(self.bounds([-2, 2, -6], [0, 6, 10]), [(3, 7)])

    def test_zero_touch_splits(self):
        self.assertEqual(self.bounds([1, 0, 1]), [(0, 1), (1, 2)])

    def test_zero_plateau(self):
        self.assertEqual(self.bounds([1, 0, 0, 1]), [(0, 1), (2, 3)])

    def test_zero_boundaries(self):
        self.assertEqual(self.bounds([0, 1, 0]), [(0, 2)])

    def test_multiple_periods(self):
        self.assertEqual(self.bounds([-1, 1, -1, 1, -1]), [(0.5, 1.5), (2.5, 3.5)])

    def test_duration_and_utc(self):
        period = find_thaw_periods(self.series([1, 1], [0, 5]))[0]
        self.assertEqual(period.duration, timedelta(hours=5))
        self.assertIs(period.start.tzinfo, timezone.utc)

    def test_duplicate_and_unsorted(self):
        for hours in ([0, 0], [1, 0]):
            with self.subTest(hours=hours), self.assertRaises(ValueError):
                find_thaw_periods(self.series([1, 2], hours))

    def test_invalid_temperature(self):
        for value in (True, '1', None, complex(1), float('nan'), float('inf'), -float('inf'), 10**400):
            with self.subTest(value=value), self.assertRaises(ValueError):
                find_thaw_periods([(self.origin, value)])

    def test_invalid_timestamp(self):
        for timestamp in ('2026-01-01', self.origin.replace(tzinfo=None),
                          self.origin.astimezone(timezone(timedelta(hours=1)))):
            with self.subTest(timestamp=timestamp), self.assertRaises(ValueError):
                find_thaw_periods([(timestamp, 1)])

    def test_invalid_pair(self):
        for sample in (None, (), (self.origin,), (self.origin, 1, 2)):
            with self.subTest(sample=sample), self.assertRaises(ValueError):
                find_thaw_periods([sample])

    def test_generator(self):
        self.assertEqual(len(find_thaw_periods(iter(self.series([1, 2])))), 1)

    def test_extreme_temperatures(self):
        self.assertEqual(self.bounds([-1e308, 1e308]), [(0.5, 1)])

    def test_microsecond_crossing(self):
        points = [(self.origin, -1), (self.origin + timedelta(microseconds=6), 2)]
        self.assertEqual(find_thaw_periods(points)[0].start,
                         self.origin + timedelta(microseconds=2))


if __name__ == '__main__':
    unittest.main()
