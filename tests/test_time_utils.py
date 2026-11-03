from src.common.time_utils import normalize_datetime, parse_relative_time


CURRENT = "2026-11-28T07:10:00+07:00"


def test_parse_vietnamese_relative_times() -> None:
    assert parse_relative_time("mai", CURRENT, "Asia/Ho_Chi_Minh") == "2026-11-29T07:10:00+07:00"
    assert parse_relative_time("ngày kia", CURRENT, "Asia/Ho_Chi_Minh") == "2026-11-30T07:10:00+07:00"
    assert parse_relative_time("tối nay", CURRENT, "Asia/Ho_Chi_Minh") == "2026-11-28T19:00:00+07:00"
    assert parse_relative_time("sau 2 tiếng", CURRENT, "Asia/Ho_Chi_Minh") == "2026-11-28T09:10:00+07:00"
    assert parse_relative_time("không xác định", CURRENT, "Asia/Ho_Chi_Minh") is None


def test_normalize_datetime_adds_timezone() -> None:
    assert normalize_datetime("2026-11-28T07:10:00") == "2026-11-28T07:10:00+07:00"
    assert normalize_datetime("2026-11-28T00:10:00Z") == "2026-11-28T00:10:00+00:00"


def test_new_vietnamese_clock_patterns() -> None:
    assert parse_relative_time("5 rưỡi sáng", CURRENT, "Asia/Ho_Chi_Minh") == "2026-11-28T05:30:00+07:00"
    assert parse_relative_time("7 rưỡi tối", CURRENT, "Asia/Ho_Chi_Minh") == "2026-11-28T19:30:00+07:00"
    assert parse_relative_time("chín giờ sáng", CURRENT, "Asia/Ho_Chi_Minh") == "2026-11-28T09:00:00+07:00"
    assert parse_relative_time("3 giờ chiều", CURRENT, "Asia/Ho_Chi_Minh") == "2026-11-28T15:00:00+07:00"
    assert parse_relative_time("nửa tiếng nữa", CURRENT, "Asia/Ho_Chi_Minh") == "2026-11-28T07:40:00+07:00"


def test_time_guards_do_not_rewrite_phone_or_money() -> None:
    assert parse_relative_time("0901234567", CURRENT, "Asia/Ho_Chi_Minh") is None
    assert parse_relative_time("100k", CURRENT, "Asia/Ho_Chi_Minh") is None
