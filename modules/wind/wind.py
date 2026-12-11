"""Statistics for a piecewise-linear wind-speed series in UTC."""

from dataclasses import dataclass
from datetime import datetime, timedelta
from fractions import Fraction
import math
from numbers import Real
from typing import Iterable


@dataclass(frozen=True)
class WindStatistics:
    """Speeds use the input unit; durations are expressed in seconds."""

    time_weighted_mean: float | None
    maximum_speed: float | None
    exceedance_seconds: float
    duration_seconds: float


def _number(value: Real, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite nonnegative real number")
    try:
        result = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name} is outside the supported numeric range") from exc
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"{name} must be a finite nonnegative real number")
    return result


def analyze_wind(
    samples: Iterable[tuple[datetime, Real]], threshold: Real
) -> WindStatistics:
    """Validate and analyze strictly increasing UTC (timestamp, speed) pairs.

    No extrapolation is performed outside the first and last observations.
    Invalid input raises ValueError. Input order is preserved, never sorted.
    """
    limit = _number(threshold, "threshold")
    points = []
    try:
        iterator = iter(samples)
    except TypeError as exc:
        raise ValueError("samples must be an iterable of pairs") from exc
    for sample in iterator:
        try:
            timestamp, speed = sample
        except (TypeError, ValueError) as exc:
            raise ValueError("each sample must contain timestamp and speed") from exc
        if not isinstance(timestamp, datetime):
            raise ValueError("timestamps must be UTC datetime objects")
        if timestamp.utcoffset() != timedelta(0):
            raise ValueError("timestamps must be timezone-aware UTC")
        speed = _number(speed, "speed")
        if points and timestamp <= points[-1][0]:
            raise ValueError("timestamps must be strictly increasing")
        points.append((timestamp, speed))
    if not points:
        return WindStatistics(None, None, 0.0, 0.0)
    maximum = max(speed for _, speed in points)
    if len(points) == 1:
        return WindStatistics(points[0][1], maximum, 0.0, 0.0)
    duration = (points[-1][0] - points[0][0]).total_seconds()
    weighted_speed = Fraction()
    duration_microseconds = 0
    exceedances = []
    for (start, a), (end, b) in zip(points, points[1:]):
        seconds = (end - start).total_seconds()
        delta = end - start
        microseconds = ((delta.days * 86400 + delta.seconds) * 1000000
                        + delta.microseconds)
        # Exact trapezoid accumulation avoids both intermediate overflow and
        # premature underflow; round only the final bounded mean to float.
        weighted_speed += (Fraction(a) + Fraction(b)) * microseconds
        duration_microseconds += microseconds
        if a > limit and b > limit:
            fraction = 1.0
        elif a <= limit and b <= limit:
            fraction = 0.0
        else:
            high, low = max(a, b), min(a, b)
            fraction = (high - limit) / (high - low)
        exceedances.append(seconds * fraction)
    return WindStatistics(float(weighted_speed / (2 * duration_microseconds)), maximum,
                          math.fsum(exceedances), duration)
