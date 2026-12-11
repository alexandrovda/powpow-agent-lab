"""Detect strictly positive intervals of a piecewise-linear temperature series."""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import math
from numbers import Real
from typing import Iterable


@dataclass(frozen=True)
class ThawPeriod:
    """Boundary timestamps (UTC) and elapsed duration within observations."""

    start: datetime
    end: datetime

    @property
    def duration(self) -> timedelta:
        return self.end - self.start


def find_thaw_periods(
    samples: Iterable[tuple[datetime, Real]],
) -> list[ThawPeriod]:
    """Return positive components; zero touches split components.

    Require strictly increasing aware UTC timestamps and finite real temperatures.
    Empty and single-point inputs return no periods, after validation.
    Boundaries are rounded to datetime's microsecond resolution.
    """
    points = []
    for index, sample in enumerate(samples):
        try:
            timestamp, temperature = sample
        except (TypeError, ValueError) as exc:
            raise ValueError(f"sample {index}: expected timestamp/temperature pair") from exc
        if not isinstance(timestamp, datetime):
            raise ValueError(f"sample {index}: timestamp must be datetime")
        if timestamp.utcoffset() != timedelta(0):
            raise ValueError(f"sample {index}: timestamp must be aware UTC")
        timestamp = timestamp.astimezone(timezone.utc)
        if points and timestamp <= points[-1][0]:
            raise ValueError("timestamps must be strictly increasing")
        if isinstance(temperature, bool) or not isinstance(temperature, Real):
            raise ValueError(f"sample {index}: temperature must be a finite real number")
        try:
            temperature = float(temperature)
        except (OverflowError, ValueError) as exc:
            raise ValueError(f"sample {index}: temperature is not representable") from exc
        if not math.isfinite(temperature):
            raise ValueError(f"sample {index}: temperature must be finite")
        points.append((timestamp, temperature))

    periods = []
    for (left, a), (right, b) in zip(points, points[1:]):
        if a <= 0 and b <= 0:
            continue
        start, end = left, right
        if a < 0 or b < 0:
            # Scaling avoids overflow for opposite, very large temperatures.
            scale = max(abs(a), abs(b))
            fraction = (abs(a) / scale) / (abs(a) / scale + abs(b) / scale)
            crossing = left + (right - left) * fraction
            if a < 0:
                start = crossing
            else:
                end = crossing
        if start == end:
            continue  # Positive interval below timestamp resolution.
        if periods and a > 0 and periods[-1].end == start:
            periods[-1] = ThawPeriod(periods[-1].start, end)
        else:
            periods.append(ThawPeriod(start, end))
    return periods
