"""One row per operator and hour of the target day, using only what was known at 10:00 the day before.

Known by then: demand up to the midnight that started that day (EIA publishes a day's figures the next morning), and
weather forecasts already made. Everything below is built from those two, plus the calendar.
"""
import holidays
import numpy as np
import pandas as pd

from .common import ISSUE_HOUR, ZONES, connect

WEATHER = ["temp", "dew", "sun", "wind", "temp_min", "temp_max"]
FEATURES = ["hour", "dow", "doy_sin", "doy_cos", "holiday", "day_after_holiday", "weekend", *WEATHER, "cooling", "heating", "temp_24h", "temp_48h",
            "lag_2d", "lag_3d", "lag_7d", "lag_14d", "same_hour_7d", "level_2d", "level_7d", "temp_vs_7d", "cooling_vs_7d", "heating_vs_7d"]


def read(ba: str, since: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    since = since or "2024-01-01"
    with connect() as db:
        g = pd.DataFrame(db.execute("SELECT hour_end - interval '1 hour', demand_mw, forecast_mw FROM marts.fct_grid_hourly WHERE ba = %s AND hour_end > %s ORDER BY 1",
                                    (ba, since)).fetchall(), columns=["hour", "demand", "operator"])
        w = pd.DataFrame(db.execute(f"SELECT hour, days_ahead, {', '.join(WEATHER)} FROM loadcast.weather_forecast WHERE ba = %s AND hour >= %s ORDER BY 1",
                                    (ba, since)).fetchall(), columns=["time", "days_ahead", *WEATHER])
    g["hour"], w["time"] = pd.to_datetime(g["hour"], utc=True), pd.to_datetime(w["time"], utc=True)
    return g.set_index("hour").astype(float), w


def build(ba: str, grid: pd.DataFrame, weather: pd.DataFrame, until: pd.Timestamp | None = None) -> pd.DataFrame:
    zone = ZONES[ba]
    end = max(grid.index.max(), until) if until is not None else grid.index.max()
    idx = pd.date_range(grid.index.min(), end, freq="h", tz="UTC")
    d = grid.reindex(idx)
    local = idx.tz_convert(zone)
    day = local.tz_localize(None).normalize()

    # Weather: the forecast made one day before the hour was out by 10:00 only for hours up to 10:00; later hours
    # have to use the one made two days before.
    one, two = (weather[weather.days_ahead == n].set_index("time")[WEATHER].reindex(idx) for n in (1, 2))
    early = np.asarray(local.hour <= ISSUE_HOUR)[:, None]
    w = pd.DataFrame(np.where(early & one.notna().to_numpy(), one, two), index=idx, columns=WEATHER)

    x = pd.DataFrame(index=idx)
    x["ba"], x["day"], x["hour"], x["dow"] = ba, day, local.hour, local.day_of_week
    x["doy_sin"], x["doy_cos"] = np.sin(2 * np.pi * local.day_of_year / 365.25), np.cos(2 * np.pi * local.day_of_year / 365.25)
    us = holidays.US(years=range(2023, 2029))
    dates = pd.Series(day.date, index=idx)
    x["holiday"] = dates.isin(us).astype(int)
    x["day_after_holiday"] = (dates - pd.Timedelta(days=1)).isin(us).astype(int)
    x["weekend"] = (x["dow"] >= 5).astype(int)
    x[WEATHER] = w
    x["cooling"], x["heating"] = (w["temp"] - 18).clip(lower=0), (16 - w["temp"]).clip(lower=0)
    x["temp_24h"], x["temp_48h"] = w["temp"].rolling(24, min_periods=12).mean(), w["temp"].rolling(48, min_periods=24).mean()

    # Demand: same clock hour on earlier days, so a clock change doesn't shift the pattern. The newest usable day is two before.
    clock = pd.DataFrame({"day": day, "hour": local.hour, "demand": d["demand"].to_numpy(), "temp": w["temp"].to_numpy(),
                          "cooling": x["cooling"].to_numpy(), "heating": x["heating"].to_numpy()})
    table = {c: clock.pivot_table(index="day", columns="hour", values=c, aggfunc="mean").reindex(pd.date_range(day.min(), day.max(), freq="D")) for c in ("demand", "temp", "cooling", "heating")}

    def back(t, n):
        return t.shift(n).stack().reindex(pd.MultiIndex.from_arrays([day, local.hour])).to_numpy()

    def past_week(t):
        return back(t.rolling(7, min_periods=4).mean(), 2)

    dem = table["demand"]
    # Days whose reports are incomplete would bias a daily mean, so a day needs 20 hours to count.
    daily = dem.mean(axis=1).where(dem.notna().sum(axis=1) >= 20)
    for n in (2, 3, 7, 14):
        x[f"lag_{n}d"] = back(dem, n)
    x["same_hour_7d"] = past_week(dem)
    x["level_2d"] = daily.shift(2).reindex(day).to_numpy()
    x["level_7d"] = daily.rolling(7, min_periods=4).mean().shift(2).reindex(day).to_numpy()
    for c in ("temp", "cooling", "heating"):
        x[f"{c}_vs_7d"] = x[c] - past_week(table[c])

    # Models predict the ratio to the recent level, so one model works while demand grows.
    for c in ("lag_2d", "lag_3d", "lag_7d", "lag_14d", "same_hour_7d", "level_2d"):
        x[c] = x[c] / x["level_7d"]
    x["demand"], x["operator"] = d["demand"], d["operator"]
    x["operator_ratio"] = d["operator"].to_numpy() / x["level_7d"].to_numpy()     # only used by the "with operator" experiment
    x["target"] = x["demand"] / x["level_7d"]
    x["last_week"] = x["lag_7d"] * x["level_7d"]
    # The operator's forecast with its own recent average error taken out, also only from days already reported.
    both = d.dropna()
    ratio = both["demand"].groupby(both.index.tz_convert(zone).tz_localize(None).normalize()).sum() / both["operator"].groupby(both.index.tz_convert(zone).tz_localize(None).normalize()).sum()
    x["operator_fixed"] = x["operator"] * ratio.asfreq("D").rolling(28, min_periods=14).mean().shift(2).reindex(day).to_numpy()
    return x


def usable(x: pd.DataFrame) -> pd.DataFrame:
    return x.dropna(subset=["temp", "same_hour_7d", "level_7d", "temp_vs_7d"])
