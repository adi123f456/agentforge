"""Unit tests for the pure-Python cron parser, validator, and scheduler."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from app.automations.scheduler import (
    CronValidationError,
    describe_cron,
    next_run_time,
    parse_cron,
    preview_next_runs,
    validate_cron,
)


def test_parse_valid_cron_expressions_and_aliases() -> None:
    schedule = parse_cron("*/15 9-17 * JAN-DEC MON-FRI")
    assert 0 in schedule.minutes and 45 in schedule.minutes
    assert 9 in schedule.hours and 17 in schedule.hours and 18 not in schedule.hours
    assert schedule.days_of_week == frozenset({1, 2, 3, 4, 5})
    assert schedule.months == frozenset(range(1, 13))

    daily = parse_cron("@daily")
    assert daily.minutes == frozenset({0})
    assert daily.hours == frozenset({0})

    sunday_seven = parse_cron("0 12 * * 7")
    assert sunday_seven.days_of_week == frozenset({0})

    weekend_wrap = parse_cron("0 8 * * 5-7")
    assert weekend_wrap.days_of_week == frozenset({5, 6, 0})


@pytest.mark.parametrize(
    "expr",
    [
        "",
        "* * *",
        "* * * * * *",
        "60 * * * *",
        "* 24 * * *",
        "* * 32 * *",
        "* * * 13 *",
        "* * * * 8",
        "*/0 * * * *",
        "10-5 * * * *",
        "abc * * * *",
        "*/bad * * * *",
    ],
)
def test_validate_cron_rejects_invalid_expressions(expr: str) -> None:
    ok, error = validate_cron(expr)
    assert ok is False
    assert error is not None


def test_next_run_time_and_preview_are_strictly_increasing() -> None:
    base = datetime(2026, 6, 15, 10, 7, 30, tzinfo=timezone.utc)
    nxt = next_run_time("*/15 * * * *", after=base)
    assert nxt == datetime(2026, 6, 15, 10, 15, 0, tzinfo=timezone.utc)

    runs = preview_next_runs("0 9 * * MON-FRI", count=5, after=datetime(2026, 6, 19, 10, 0, tzinfo=timezone.utc))
    assert len(runs) == 5
    # Friday 2026-06-19 10:00 -> next weekday is Monday 2026-06-22 09:00
    assert runs[0] == datetime(2026, 6, 22, 9, 0, 0, tzinfo=timezone.utc)
    assert runs[1] == datetime(2026, 6, 23, 9, 0, 0, tzinfo=timezone.utc)
    assert all(runs[i] < runs[i + 1] for i in range(len(runs) - 1))


def test_next_run_time_impossible_calendar_date_raises() -> None:
    with pytest.raises(CronValidationError, match="No matching run time"):
        next_run_time("0 0 31 2 *", after=datetime(2026, 1, 1, tzinfo=timezone.utc), max_years=1)


def test_describe_cron() -> None:
    assert "hour" in describe_cron("@hourly").lower()
    assert "15 minutes" in describe_cron("*/15 * * * *").lower()
    assert "09:30 UTC" in describe_cron("30 9 * * *")
    assert "Weekdays at 08:00 UTC" == describe_cron("0 8 * * 1-5")
