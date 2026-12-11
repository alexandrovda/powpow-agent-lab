"""Integrate fresh snowfall intensity (cm/hour) on UTC observations."""

from datetime import datetime, timedelta
from math import fsum, isfinite
from numbers import Real


def _timestamp(value):
    if not isinstance(value, datetime):
        raise TypeError("timestamps must be datetime objects")
    if value.tzinfo is None or value.utcoffset() != timedelta(0):
        raise ValueError("timestamps must be timezone-aware UTC")
    return value


def accumulated_snowfall(samples, *, start=None, end=None):
    """Return snowfall in cm between inclusive UTC bounds.

    Samples are strictly increasing (datetime, nonnegative finite cm/hour)
    pairs. Bounds default to coverage endpoints; extrapolation is forbidden.
    Empty input returns zero only without bounds. A single point covers only
    that instant. Invalid types raise TypeError; invalid values raise ValueError.
    """
    points = []
    for sample in samples:
        try:
            timestamp, intensity = sample
        except (TypeError, ValueError) as exc:
            raise TypeError("each sample must be a timestamp/intensity pair") from exc
        _timestamp(timestamp)
        if isinstance(intensity, bool) or not isinstance(intensity, Real):
            raise TypeError("intensity must be a real number")
        try:
            intensity = float(intensity)
        except OverflowError as exc:
            raise ValueError("intensity must be finite") from exc
        if not isfinite(intensity) or intensity < 0:
            raise ValueError("intensity must be finite and nonnegative")
        if points and timestamp <= points[-1][0]:
            raise ValueError("timestamps must be strictly increasing")
        points.append((timestamp, intensity))
    if start is not None:
        _timestamp(start)
    if end is not None:
        _timestamp(end)
    if not points:
        if start is not None or end is not None:
            raise ValueError("empty series has no interval coverage")
        return 0.0
    start = points[0][0] if start is None else start
    end = points[-1][0] if end is None else end
    if start > end:
        raise ValueError("start must not exceed end")
    if start < points[0][0] or end > points[-1][0]:
        raise ValueError("interval must lie inside observation coverage")
    areas = []
    for (t0, r0), (t1, r1) in zip(points, points[1:]):
        left, right = max(start, t0), min(end, t1)
        if left >= right:
            continue
        seconds = (t1 - t0).total_seconds()
        a = (left - t0).total_seconds() / seconds
        b = (right - t0).total_seconds() / seconds
        left_rate = (1 - a) * r0 + a * r1
        right_rate = (1 - b) * r0 + b * r1
        area = (left_rate / 2 + right_rate / 2) * ((right - left).total_seconds() / 3600)
        if not isfinite(area):
            raise ValueError("accumulation exceeds floating-point range")
        areas.append(area)
    try:
        total = fsum(areas)
    except OverflowError as exc:
        raise ValueError("accumulation exceeds floating-point range") from exc
    if not isfinite(total):
        raise ValueError("accumulation exceeds floating-point range")
    return total
