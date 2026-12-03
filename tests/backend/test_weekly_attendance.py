import json
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo


CHICAGO = ZoneInfo("America/Chicago")
TARGET = datetime(2026, 11, 5, 17, tzinfo=CHICAGO)
ISSUED = TARGET - timedelta(hours=2)
SCHEDULE = [{"title": "Building Hours", "rows": [{"label": "Thursday", "hours": "4pm - 6:45pm"}]}]


def prior(weeks):
    return (TARGET - timedelta(weeks=weeks)).astimezone(timezone.utc)


def snapshot(start, count, *, facility=1656, status="scored", evaluated=None):
    return {"facilityId": facility, "hourStart": start.isoformat(), "actualCount": count,
            "status": status, "evaluatedAt": (evaluated or start + timedelta(hours=1, minutes=7)).isoformat()}


def point(at, count=200):
    return {"hourStart": at.isoformat(), "expectedTotal": count,
            "expectedTotalP10": count - 20, "expectedTotalP50": count, "expectedTotalP90": count + 20}


def test_history_only_uses_verified_values_known_at_the_cutoff(tmp_path):
    from server.reclive.forecasting.weekly_attendance import load_weekly_attendance

    known = prior(1)
    conflicting = prior(2)
    late = prior(3)
    state = {"schemaVersion": 1, "records": [
        snapshot(known, 100), snapshot(known, 100, status="no_forecast"),
        snapshot(known, 130, evaluated=ISSUED + timedelta(minutes=1)),
        snapshot(conflicting, 120), snapshot(conflicting, 140),
        snapshot(late, 150, evaluated=ISSUED + timedelta(minutes=1)),
        snapshot(known, 10, facility=1186, status="insufficient_actual"),
        snapshot(late, 0, facility=1186, status="no_forecast"),
        snapshot(known, 20, facility=1186, evaluated=known + timedelta(minutes=59)),
    ]}
    (tmp_path / "verification-state.json").write_text(json.dumps(state))

    assert load_weekly_attendance(tmp_path, as_of=ISSUED) == {(1656, known): 100, (1186, late): 0}


def test_invalid_or_missing_history_gives_an_empty_fallback(tmp_path):
    from server.reclive.forecasting.weekly_attendance import load_weekly_attendance

    assert load_weekly_attendance(tmp_path, as_of=ISSUED) == {}
    path = tmp_path / "verification-state.json"
    for contents in ("truncated", "[]", '{"schemaVersion":2,"records":[]}'):
        path.write_text(contents)
        assert load_weekly_attendance(tmp_path, as_of=ISSUED) == {}


def test_same_local_hour_blend_updates_chart_and_visit_windows_in_sync():
    from server.reclive.forecasting.weekly_attendance import blend_facility_series

    # Halloween weekend changed UTC offsets. The comparable hour is still 5 p.m. in Madison.
    assert prior(1).hour != TARGET.astimezone(timezone.utc).hour
    attendance = {(1656, prior(1)): 90, (1656, prior(2)): 100, (1656, prior(3)): 240}
    chart = [point(TARGET + timedelta(minutes=offset)) for offset in (0, 15, 30, 45)]
    windows = [point(TARGET), point(TARGET + timedelta(minutes=30))]
    adjusted = blend_facility_series(
        (chart, windows), attendance=attendance, facility_id=1656, capacity=250,
        schedule=SCHEDULE, as_of=ISSUED, boundary_starts=(),
    )

    assert adjusted == 1
    assert [row["expectedTotal"] for row in chart] == [125] * 4
    assert windows == chart[::2]
    assert chart[0]["expectedTotalP10"] == 105
    assert chart[0]["expectedTotalP50"] == 125
    assert chart[0]["expectedTotalP90"] == 145


def test_blend_preserves_past_partial_boundary_and_unknown_hours():
    from server.reclive.forecasting.weekly_attendance import blend_facility_series

    history = {(1656, prior(1)): 100, (1656, prior(1) + timedelta(hours=1)): 110}
    for as_of, schedule, boundaries in (
        (TARGET + timedelta(minutes=1), SCHEDULE, ()),
        (ISSUED, SCHEDULE, (TARGET,)),
        (ISSUED, [], ()),
    ):
        chart = [point(TARGET + timedelta(minutes=30)), point(TARGET + timedelta(hours=1))]
        assert blend_facility_series(
            (chart,), attendance=history, facility_id=1656, capacity=250,
            schedule=schedule, as_of=as_of, boundary_starts=boundaries,
        ) == 0
        assert [row["expectedTotal"] for row in chart] == [200, 200]


def test_missing_matching_attendance_preserves_model_counts():
    from server.reclive.forecasting.weekly_attendance import blend_facility_series

    chart = [point(TARGET)]
    assert blend_facility_series(
        (chart,), attendance={(1186, prior(1)): 90}, facility_id=1656, capacity=250,
        schedule=SCHEDULE, as_of=ISSUED, boundary_starts=(),
    ) == 0
    assert chart[0]["expectedTotal"] == 200
