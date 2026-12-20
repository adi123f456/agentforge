"""Lightweight pure-Python cron expression parser, validator, and previewer.

Supports standard 5-field cron expressions (``minute hour day month weekday``)
plus common aliases (``@hourly``, ``@daily``, ``@weekly``, ``@monthly``,
``@yearly``), wildcards, lists, ranges, step intervals, and month/weekday
names. Designed to validate and preview schedules without requiring a heavy
external daemon dependency.
"""

from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

ALIASES: dict[str, str] = {
    "@yearly": "0 0 1 1 *",
    "@annually": "0 0 1 1 *",
    "@monthly": "0 0 1 * *",
    "@weekly": "0 0 * * 0",
    "@daily": "0 0 * * *",
    "@midnight": "0 0 * * *",
    "@hourly": "0 * * * *",
}

MONTH_NAMES: dict[str, int] = {
    "JAN": 1,
    "FEB": 2,
    "MAR": 3,
    "APR": 4,
    "MAY": 5,
    "JUN": 6,
    "JUL": 7,
    "AUG": 8,
    "SEP": 9,
    "OCT": 10,
    "NOV": 11,
    "DEC": 12,
}

WEEKDAY_NAMES: dict[str, int] = {
    "SUN": 0,
    "MON": 1,
    "TUE": 2,
    "WED": 3,
    "THU": 4,
    "FRI": 5,
    "SAT": 6,
}


class CronValidationError(ValueError):
    """Raised when a cron schedule expression is syntactically or logically invalid."""


@dataclass(frozen=True)
class CronSchedule:
    """Parsed 5-field cron schedule with expanded integer matching sets."""

    expression: str
    minutes: frozenset[int]
    hours: frozenset[int]
    days_of_month: frozenset[int]
    months: frozenset[int]
    days_of_week: frozenset[int]
    dom_wildcard: bool
    dow_wildcard: bool

    def matches(self, dt: datetime) -> bool:
        """Return True if a datetime matches this cron schedule."""
        if dt.month not in self.months:
            return False
        if dt.hour not in self.hours or dt.minute not in self.minutes:
            return False

        # Python weekday(): Monday=0..Sunday=6; cron: Sunday=0..Saturday=6
        cron_dow = (dt.weekday() + 1) % 7
        dom_match = dt.day in self.days_of_month
        dow_match = cron_dow in self.days_of_week

        if not self.dom_wildcard and not self.dow_wildcard:
            return dom_match or dow_match
        if not self.dom_wildcard:
            return dom_match
        if not self.dow_wildcard:
            return dow_match
        return True


def _parse_value(
    token: str,
    minimum: int,
    maximum: int,
    *,
    names: dict[str, int] | None = None,
    allow_seven_as_zero: bool = False,
) -> int:
    raw = token.strip().upper()
    if names and raw in names:
        return names[raw]
    try:
        value = int(raw)
    except ValueError as exc:
        raise CronValidationError(f"Invalid cron value {token!r}.") from exc

    if allow_seven_as_zero and value == 7:
        return 0
    if value < minimum or value > maximum:
        raise CronValidationError(
            f"Cron value {value} out of allowed range [{minimum}, {maximum}]."
        )
    return value


def _parse_field(
    field: str,
    minimum: int,
    maximum: int,
    *,
    field_name: str,
    names: dict[str, int] | None = None,
    allow_seven_as_zero: bool = False,
) -> tuple[frozenset[int], bool]:
    cleaned = field.strip()
    if not cleaned:
        raise CronValidationError(f"Cron {field_name} field must not be empty.")

    is_wildcard = cleaned == "*"
    values: set[int] = set()

    for part in cleaned.split(","):
        part = part.strip()
        if not part:
            raise CronValidationError(f"Empty element in cron {field_name} field {field!r}.")

        if "/" in part:
            range_part, step_part = part.split("/", 1)
            try:
                step = int(step_part)
            except ValueError as exc:
                raise CronValidationError(
                    f"Invalid step value {step_part!r} in {field_name} field."
                ) from exc
            if step <= 0:
                raise CronValidationError(
                    f"Step value in {field_name} field must be positive, got {step}."
                )
        else:
            range_part = part
            step = 1

        if range_part == "*":
            start, end = minimum, maximum
        elif "-" in range_part:
            start_tok, end_tok = range_part.split("-", 1)
            start = _parse_value(
                start_tok,
                minimum,
                maximum,
                names=names,
                allow_seven_as_zero=allow_seven_as_zero,
            )
            end = _parse_value(
                end_tok,
                minimum,
                maximum,
                names=names,
                allow_seven_as_zero=allow_seven_as_zero,
            )
            if allow_seven_as_zero and end_tok.strip() == "7" and start > 0:
                end = 7
            if start > end:
                raise CronValidationError(
                    f"Inverted range {range_part!r} in cron {field_name} field."
                )
        else:
            val = _parse_value(
                range_part,
                minimum,
                maximum,
                names=names,
                allow_seven_as_zero=allow_seven_as_zero,
            )
            if step > 1:
                start, end = val, maximum
            else:
                values.add(val)
                continue

        for candidate in range(start, end + 1, step):
            normalized = 0 if (allow_seven_as_zero and candidate == 7) else candidate
            if minimum <= normalized <= maximum:
                values.add(normalized)

    if not values:
        raise CronValidationError(f"Cron {field_name} field {field!r} matched no valid values.")
    return frozenset(values), is_wildcard


def parse_cron(expression: str) -> CronSchedule:
    """Parse and validate a 5-field cron expression or alias."""
    raw = expression.strip()
    if not raw:
        raise CronValidationError("Cron expression must not be empty.")

    expanded = ALIASES.get(raw.lower(), raw)
    fields = expanded.split()
    if len(fields) != 5:
        raise CronValidationError(
            f"Expected 5 cron fields (minute hour dom month dow), got {len(fields)} in {expression!r}."
        )

    minutes, _ = _parse_field(fields[0], 0, 59, field_name="minute")
    hours, _ = _parse_field(fields[1], 0, 23, field_name="hour")
    days_of_month, dom_wildcard = _parse_field(fields[2], 1, 31, field_name="day_of_month")
    months, _ = _parse_field(fields[3], 1, 12, field_name="month", names=MONTH_NAMES)
    days_of_week, dow_wildcard = _parse_field(
        fields[4],
        0,
        6,
        field_name="day_of_week",
        names=WEEKDAY_NAMES,
        allow_seven_as_zero=True,
    )

    return CronSchedule(
        expression=raw,
        minutes=minutes,
        hours=hours,
        days_of_month=days_of_month,
        months=months,
        days_of_week=days_of_week,
        dom_wildcard=dom_wildcard,
        dow_wildcard=dow_wildcard,
    )


def validate_cron(expression: str) -> tuple[bool, str | None]:
    """Return ``(is_valid, error_message)`` for a cron expression."""
    try:
        parse_cron(expression)
        return True, None
    except CronValidationError as exc:
        return False, str(exc)


def _ensure_utc(dt: datetime | None) -> datetime:
    if dt is None:
        return datetime.now(timezone.utc)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def next_run_time(
    expression: str,
    *,
    after: datetime | None = None,
    max_years: int = 4,
) -> datetime:
    """Compute the next UTC run time strictly after ``after`` for ``expression``."""
    schedule = parse_cron(expression)
    base = _ensure_utc(after)
    candidate = (base + timedelta(minutes=1)).replace(second=0, microsecond=0)
    limit = base + timedelta(days=366 * max_years)

    sorted_hours = sorted(schedule.hours)
    sorted_minutes = sorted(schedule.minutes)
    min_hour = sorted_hours[0]
    min_minute = sorted_minutes[0]

    while candidate <= limit:
        if candidate.month not in schedule.months:
            year = candidate.year + (1 if candidate.month == 12 else 0)
            month = 1 if candidate.month == 12 else candidate.month + 1
            candidate = datetime(year, month, 1, min_hour, min_minute, tzinfo=timezone.utc)
            continue

        last_day = calendar.monthrange(candidate.year, candidate.month)[1]
        if candidate.day > last_day:
            year = candidate.year + (1 if candidate.month == 12 else 0)
            month = 1 if candidate.month == 12 else candidate.month + 1
            candidate = datetime(year, month, 1, min_hour, min_minute, tzinfo=timezone.utc)
            continue

        cron_dow = (candidate.weekday() + 1) % 7
        dom_match = candidate.day in schedule.days_of_month
        dow_match = cron_dow in schedule.days_of_week

        if not schedule.dom_wildcard and not schedule.dow_wildcard:
            day_ok = dom_match or dow_match
        elif not schedule.dom_wildcard:
            day_ok = dom_match
        elif not schedule.dow_wildcard:
            day_ok = dow_match
        else:
            day_ok = True

        if not day_ok:
            candidate = (candidate + timedelta(days=1)).replace(
                hour=min_hour,
                minute=min_minute,
                second=0,
                microsecond=0,
            )
            continue

        if candidate.hour not in schedule.hours:
            next_hours = [h for h in sorted_hours if h > candidate.hour]
            if next_hours:
                candidate = candidate.replace(hour=next_hours[0], minute=min_minute)
            else:
                candidate = (candidate + timedelta(days=1)).replace(
                    hour=min_hour,
                    minute=min_minute,
                )
            continue

        if candidate.minute not in schedule.minutes:
            next_minutes = [m for m in sorted_minutes if m > candidate.minute]
            if next_minutes:
                candidate = candidate.replace(minute=next_minutes[0])
            else:
                next_hours = [h for h in sorted_hours if h > candidate.hour]
                if next_hours:
                    candidate = candidate.replace(hour=next_hours[0], minute=min_minute)
                else:
                    candidate = (candidate + timedelta(days=1)).replace(
                        hour=min_hour,
                        minute=min_minute,
                    )
            continue

        return candidate

    raise CronValidationError(
        f"No matching run time found for cron expression {expression!r} within {max_years} years."
    )


def preview_next_runs(
    expression: str,
    count: int = 5,
    *,
    after: datetime | None = None,
) -> list[datetime]:
    """Return the next ``count`` UTC run timestamps for ``expression``."""
    safe_count = max(1, min(count, 20))
    runs: list[datetime] = []
    cursor = _ensure_utc(after)
    for _ in range(safe_count):
        nxt = next_run_time(expression, after=cursor)
        runs.append(nxt)
        cursor = nxt
    return runs


def describe_cron(expression: str) -> str:
    """Produce a concise human-readable summary of a validated cron expression."""
    raw = expression.strip().lower()
    friendly = {
        "@hourly": "Every hour on the hour (UTC)",
        "@daily": "Every day at 00:00 UTC",
        "@midnight": "Every day at 00:00 UTC",
        "@weekly": "Every Sunday at 00:00 UTC",
        "@monthly": "First day of every month at 00:00 UTC",
        "@yearly": "Every January 1st at 00:00 UTC",
        "@annually": "Every January 1st at 00:00 UTC",
    }
    if raw in friendly:
        return friendly[raw]

    schedule = parse_cron(expression)
    expanded = expression.strip().split()
    minute_field, hour_field, dom_field, month_field, dow_field = expanded
    if minute_field.startswith("*/") and hour_field == "*" and dom_field == "*" and dow_field == "*":
        return f"Every {minute_field[2:]} minutes (UTC)"
    if len(schedule.minutes) == 1 and len(schedule.hours) == 1 and dom_field == "*" and month_field == "*":
        m = next(iter(schedule.minutes))
        h = next(iter(schedule.hours))
        if dow_field == "*":
            return f"Daily at {h:02d}:{m:02d} UTC"
        if dow_field == "1-5":
            return f"Weekdays at {h:02d}:{m:02d} UTC"
    return f"Cron schedule '{schedule.expression}' (UTC)"
