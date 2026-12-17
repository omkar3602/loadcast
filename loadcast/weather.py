"""Weather forecasts as they stood a day or two ahead (Open-Meteo), so training never sees weather nobody knew yet.

    python -m loadcast.weather        fetch what's missing, up to two days from now
"""
import time
from datetime import date, datetime, timedelta, timezone

import pandas as pd
import requests

from .common import CITIES, connect

PAST = "https://previous-runs-api.open-meteo.com/v1/forecast"
VARS = {"temperature_2m": "temp", "dew_point_2m": "dew", "shortwave_radiation": "sun", "wind_speed_10m": "wind"}
START = date(2024, 2, 1)

SCHEMA = """
CREATE SCHEMA IF NOT EXISTS loadcast;
CREATE TABLE IF NOT EXISTS loadcast.weather_forecast (
    ba text, hour timestamptz, days_ahead smallint, temp real, dew real, sun real, wind real,
    temp_min real, temp_max real,            -- coldest and warmest of the operator's cities
    PRIMARY KEY (ba, hour, days_ahead));
"""


def get(params):
    for attempt in range(5):
        r = requests.get(PAST, params=params, timeout=120)
        if r.status_code != 429 and r.status_code < 500:
            r.raise_for_status()
            return r.json()
        time.sleep(20 * (attempt + 1))
    r.raise_for_status()


def fetch(ba: str, start: date, end: date) -> pd.DataFrame:
    """Mean over the operator's cities, for forecasts made one and two days before each hour."""
    cities = CITIES[ba]
    got = get({"latitude": ",".join(str(a) for a, _ in cities), "longitude": ",".join(str(b) for _, b in cities),
               "hourly": ",".join(f"{v}_previous_day{n}" for v in VARS for n in (1, 2)), "start_date": start, "end_date": end})
    frames = []
    for city in got if isinstance(got, list) else [got]:
        h = city["hourly"]
        for n in (1, 2):
            frames.append(pd.DataFrame({"hour": pd.to_datetime(h["time"], utc=True), "days_ahead": n, **{c: h[f"{v}_previous_day{n}"] for v, c in VARS.items()}}))
    df = pd.concat(frames).dropna(subset=["temp"])
    g = df.groupby(["hour", "days_ahead"])
    out = g[list(VARS.values())].mean().join(g["temp"].agg(temp_min="min", temp_max="max")).reset_index()
    out.insert(0, "ba", ba)
    return out


def main():
    with connect(autocommit=True) as db:
        db.execute(SCHEMA)
        last = dict(db.execute("SELECT ba, max(hour)::date FROM loadcast.weather_forecast GROUP BY ba").fetchall())
        end = datetime.now(timezone.utc).date() + timedelta(days=2)
        for ba in CITIES:
            start = max(last.get(ba, START) - timedelta(days=3), START)     # the last few days were still filling in
            while start <= end:
                stop = min(start + timedelta(days=180), end)
                df = fetch(ba, start, stop).astype(object).where(lambda d: d.notna(), None)
                with db.transaction(), db.cursor() as cur:
                    cur.execute("DELETE FROM loadcast.weather_forecast WHERE ba = %s AND hour >= %s AND hour < %s", (ba, start, stop + timedelta(days=1)))
                    with cur.copy("COPY loadcast.weather_forecast (ba, hour, days_ahead, temp, dew, sun, wind, temp_min, temp_max) FROM STDIN") as copy:
                        for row in df[["ba", "hour", "days_ahead", "temp", "dew", "sun", "wind", "temp_min", "temp_max"]].itertuples(index=False):
                            copy.write_row(row)
                print(ba, start, stop, len(df), flush=True)
                start = stop + timedelta(days=1)


if __name__ == "__main__":
    main()
