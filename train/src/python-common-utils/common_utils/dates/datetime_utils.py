from __future__ import annotations

from datetime import datetime


def now_local() -> datetime:
    return datetime.now()


def to_ymd(value: datetime) -> str:
    return value.strftime("%Y-%m-%d")


def format_datetime(value: datetime, fmt: str = "%Y-%m-%d %H:%M:%S") -> str:
    return value.strftime(fmt)


def parse_ymd(value: str) -> datetime:
    return datetime.strptime(value, "%Y-%m-%d")
