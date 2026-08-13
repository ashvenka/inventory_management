from __future__ import annotations

from datetime import date, datetime, timezone

import pandas as pd


def now() -> datetime:
    return datetime.now(tz=timezone.utc)


def timestamp() -> str:
    return now().isoformat(timespec="seconds")


def today() -> date:
    return now().date()


def business_today() -> pd.Timestamp:
    return pd.Timestamp(today())
