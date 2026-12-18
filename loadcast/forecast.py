"""Forecasts a day for every operator with the model in use, and keeps it for later scoring.

    python -m loadcast.forecast [YYYY-MM-DD]      default: tomorrow
"""
import sys

import pandas as pd

from .common import ZONES, connect
from .features import build, read, usable
from .registry import champion

SCHEMA = """
CREATE TABLE IF NOT EXISTS loadcast.forecasts (
    ba text, hour timestamptz, source text,          -- "live-v3": made ahead of time by model version 3; "backtest": replayed
    mw real NOT NULL, made_at timestamptz NOT NULL DEFAULT now(), PRIMARY KEY (ba, hour, source));
ALTER TABLE loadcast.forecasts ADD COLUMN IF NOT EXISTS p10 real, ADD COLUMN IF NOT EXISTS p90 real;    -- the likely range
"""


def _f(v):
    return None if v is None else float(v)


def features_for(ba, day):
    """The model inputs for one operator's day, as they stood when the forecast was made."""
    zone = ZONES[ba]
    end = (day + pd.Timedelta(days=1)).tz_localize(zone).tz_convert("UTC")
    x = build(ba, *read(ba, since=str((day - pd.Timedelta(days=60)).date())), until=end)
    return usable(x[x["day"] == day])


def forecast(day: pd.Timestamp, model, version: str) -> dict[str, int]:
    made = {}
    with connect(autocommit=True) as db:
        db.execute(SCHEMA)
        for ba, zone in ZONES.items():
            x = features_for(ba, day)
            if x.empty:
                made[ba] = 0
                continue
            level = x["level_7d"].to_numpy()
            mw = model.ratio(x) * level
            lo, hi = (r * level for r in model.ranges.ratio(x)) if hasattr(model, "ranges") else ([None] * len(x),) * 2
            ahead = pd.Timestamp.now("UTC") < day.tz_localize(zone)
            with db.cursor() as cur:      # a forecast made ahead of time is never rewritten after the fact
                cur.executemany("""INSERT INTO loadcast.forecasts (ba, hour, source, mw, p10, p90) VALUES (%s, %s, %s, %s, %s, %s)
                    ON CONFLICT (ba, hour, source) DO UPDATE SET mw = excluded.mw, p10 = excluded.p10, p90 = excluded.p90, made_at = now()
                    WHERE now() < forecasts.hour""",
                                [(ba, h.to_pydatetime(), f"live-v{version}" if ahead else f"late-v{version}", float(v), _f(a), _f(b))
                                 for h, v, a, b in zip(x.index, mw, lo, hi)])
            made[ba] = len(x)
    return made


if __name__ == "__main__":
    now = champion()
    if now is None:
        sys.exit("No model yet: run python -m loadcast.train")
    day = pd.Timestamp(sys.argv[1]) if len(sys.argv) > 1 else pd.Timestamp.now("America/New_York").tz_localize(None).normalize() + pd.Timedelta(days=1)
    made = forecast(day, now[0], now[2])
    print(day.date(), "version", now[2], made)
    if not all(made.values()):
        sys.exit("Some operators are missing recent demand or weather forecasts.")
