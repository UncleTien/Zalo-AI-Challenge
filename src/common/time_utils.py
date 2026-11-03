"""Vietnamese relative-time parsing and datetime normalization helpers."""

from __future__ import annotations

import re
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo


DEFAULT_TIMEZONE = "Asia/Ho_Chi_Minh"
_HOUR_PATTERN = re.compile(r"^sau\s+(\d+)\s*(?:tiếng|giờ)$")
_VN_DIGITS = {
    "một": 1, "mot": 1, "hai": 2, "ba": 3, "bốn": 4, "bon": 4,
    "năm": 5, "nam": 5, "sáu": 6, "sau": 6, "bảy": 7, "bay": 7,
    "tám": 8, "tam": 8, "chín": 9, "chin": 9, "mười": 10, "muoi": 10,
    "mười một": 11, "muoi mot": 11, "mười hai": 12, "muoi hai": 12,
}
_RUOI_RE = re.compile(r"^(\d{1,2}|[a-zà-ỹ]+(?:\s+[a-zà-ỹ]+)?)\s+rưỡi(?:\s+(sáng|trưa|chiều|tối))?$", re.IGNORECASE)
_GIO_BUOI_RE = re.compile(r"^(\d{1,2}|[a-zà-ỹ]+(?:\s+[a-zà-ỹ]+)?)\s+giờ\s+(sáng|trưa|chiều|tối)$", re.IGNORECASE)
_NUA_TIENG_RE = re.compile(r"^nửa\s+tiếng(?:\s+nữa)?$", re.IGNORECASE)
_PHONE_GUARD = re.compile(r"\d{7,15}")
_MONEY_GUARD = re.compile(r"\d+\s*(?:đồng|vnd|k\b|tr\b|triệu|ngàn|nghìn)", re.IGNORECASE)


def _is_phone_or_money(text: str) -> bool:
    return bool(_PHONE_GUARD.search(text) or _MONEY_GUARD.search(text))


def _parse_vn_number(value: str) -> int | None:
    value = value.strip().lower()
    if value.isdigit():
        number = int(value)
        return number if 0 <= number <= 24 else None
    return _VN_DIGITS.get(value)


def _apply_buoi(hour: int, buoi: str | None) -> int:
    if buoi is None:
        return hour
    if buoi == "sáng":
        return hour % 12
    if buoi == "trưa":
        return 12
    if buoi == "chiều":
        return hour + 12 if hour < 12 else hour
    if buoi == "tối":
        return 0 if hour == 12 else (hour + 12 if hour < 12 else hour)
    return hour


def _timezone(name: str) -> ZoneInfo:
    try:
        return ZoneInfo(name)
    except Exception as exc:  # pragma: no cover - platform timezone database issue
        raise ValueError(f"unknown timezone: {name}") from exc


def _parse_current_time(current_time: str, timezone: str) -> datetime:
    value = current_time.strip()
    if value.endswith("Z"):
        value = value[:-1] + "+00:00"
    parsed = datetime.fromisoformat(value)
    target_zone = _timezone(timezone)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=target_zone)
    return parsed.astimezone(target_zone)


def parse_relative_time(expression: str, current_time: str, timezone: str) -> str | None:
    """Convert a small set of Vietnamese relative expressions to ISO-8601.

    Unknown expressions return ``None`` so callers can preserve the original
    natural-language value instead of silently changing its meaning.
    """

    if not isinstance(expression, str):
        return None
    text = " ".join(expression.strip().lower().split())
    text = text.strip(" .,!?;:")
    if not text:
        return None

    if _is_phone_or_money(text):
        return None

    now = _parse_current_time(current_time, timezone)
    if _NUA_TIENG_RE.fullmatch(text):
        result = now + timedelta(minutes=30)
    elif (match := _RUOI_RE.fullmatch(text)):
        hour = _parse_vn_number(match.group(1))
        if hour is None:
            return None
        result = now.replace(hour=_apply_buoi(hour, match.group(2)), minute=30, second=0, microsecond=0)
    elif (match := _GIO_BUOI_RE.fullmatch(text)):
        hour = _parse_vn_number(match.group(1))
        if hour is None:
            return None
        result = now.replace(hour=_apply_buoi(hour, match.group(2)), minute=0, second=0, microsecond=0)
    elif text == "mai":
        result = now + timedelta(days=1)
    elif text in {"ngày kia", "ngay kia"}:
        result = now + timedelta(days=2)
    elif text in {"hôm nay", "hom nay"}:
        result = now
    elif text in {"tối nay", "toi nay"}:
        result = now.replace(hour=19, minute=0, second=0, microsecond=0)
    elif text in {"tuần tới", "tuan toi", "tuần sau", "tuan sau"}:
        result = now + timedelta(days=7)
    else:
        match = _HOUR_PATTERN.fullmatch(text)
        if not match:
            return None
        result = now + timedelta(hours=int(match.group(1)))

    return result.isoformat()


def normalize_datetime(dt_str: str) -> str:
    """Return an ISO-8601 datetime with an explicit timezone suffix.

    Naive values are interpreted in the project timezone. Existing offsets are
    preserved; the function only normalizes representation, not the instant.
    """

    if not isinstance(dt_str, str) or not dt_str.strip():
        raise ValueError("dt_str must be a non-empty string")

    value = dt_str.strip()
    if value.endswith("Z"):
        value = value[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"invalid ISO-8601 datetime: {dt_str!r}") from exc

    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=_timezone(DEFAULT_TIMEZONE))
    return parsed.isoformat()
