"""Blend gym totals with verified attendance from comparable weekly hours."""

from collections.abc import Iterable
from datetime import datetime, timedelta, timezone
from math import floor
from pathlib import Path
from statistics import median

from server.reclive.actual_hours import CHICAGO, HourWindow
from server.reclive.facility_schedule import parse_utc_timestamp
from .verification_observations import _hour_status
from .verification_report import read_state


Attendance = dict[tuple[int, datetime], int]


def load_weekly_attendance(directory: Path, *, as_of: datetime) -> Attendance:
    try:
        records = read_state(directory)["records"]
    except (OSError, ValueError, AttributeError):
        return {}

    oldest = as_of - timedelta(days=22)
    counts: Attendance = {}
    conflicts: set[tuple[int, datetime]] = set()
    for row in records:
        if not isinstance(row, dict) or row.get("status") not in ("scored", "no_forecast"):
            continue
        facility_id, count = row.get("facilityId"), row.get("actualCount")
        if type(facility_id) is not int or facility_id <= 0 or type(count) is not int or count < 0:
            continue
        try:
            start = parse_utc_timestamp(row.get("hourStart"))
            checked = parse_utc_timestamp(row.get("evaluatedAt"))
        except OverflowError:
            continue
        if start is None or checked is None or not oldest <= start < as_of:
            continue
        if start.minute or start.second or start.microsecond or not start + timedelta(hours=1) <= checked <= as_of:
            continue
        key = (facility_id, start)
        if key in counts and counts[key] != count:
            conflicts.add(key)
        counts[key] = count
    return {key: count for key, count in counts.items() if key not in conflicts}


def _weekly_median(attendance: Attendance, facility_id: int, hour: datetime) -> int | float | None:
    local = hour.astimezone(CHICAGO)
    samples = []
    for weeks in (1, 2, 3):
        prior = local - timedelta(weeks=weeks)
        # An ambiguous or skipped wall-clock hour cannot be matched uniquely.
        if prior.replace(fold=0).utcoffset() != prior.replace(fold=1).utcoffset():
            continue
        count = attendance.get((facility_id, prior.astimezone(timezone.utc)))
        if count is not None:
            samples.append(count)
    return median(samples) if samples else None


def blend_facility_series(
    series: Iterable[list[dict[str, object]]],
    *,
    attendance: Attendance,
    facility_id: int,
    capacity: int,
    schedule: list[dict] | None,
    as_of: datetime,
    boundary_starts: Iterable[datetime],
) -> int:
    """Update the chart and the visit windows with the same hourly baseline."""
    if not attendance or capacity <= 0 or not schedule:
        return 0
    boundaries = {
        t.astimezone(timezone.utc).replace(minute=0, second=0, microsecond=0)
        for t in boundary_starts
    }
    baselines: dict[datetime, int | float | None] = {}
    adjusted: set[datetime] = set()
    for rows in series:
        for row in rows:
            start = parse_utc_timestamp(row.get("hourStart"))
            count = row.get("expectedTotal")
            if start is None or type(count) is not int:
                continue
            hour = start.replace(minute=0, second=0, microsecond=0)
            if hour <= as_of or hour in boundaries:
                continue
            if hour not in baselines:
                value = _weekly_median(attendance, facility_id, hour)
                if value is not None and _hour_status(schedule, HourWindow(hour, hour + timedelta(hours=1))) != "ready":
                    value = None
                baselines[hour] = value
            reference = baselines[hour]
            if reference is None:
                continue
            new_count = min(capacity, max(0, floor((count + 3 * reference) / 4 + 0.5)))
            change = new_count - count
            row["expectedTotal"] = new_count
            for key in ("expectedTotalP10", "expectedTotalP50", "expectedTotalP90"):
                bound = row.get(key)
                if type(bound) is int:
                    row[key] = min(capacity, max(0, bound + change))
            adjusted.add(hour)
    return len(adjusted)
