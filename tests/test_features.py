"""The one thing that must hold: nothing from after 10:00 the day before may reach a forecast."""
import numpy as np
import pandas as pd

from loadcast.features import FEATURES, WEATHER, build


def made_up(days=40):
    idx = pd.date_range("2026-02-15", periods=24 * days, freq="h", tz="UTC")      # covers the March clock change
    rng = np.random.default_rng(1)
    grid = pd.DataFrame({"demand": 20000 + 3000 * np.sin(idx.hour / 24 * 2 * np.pi) + rng.normal(0, 300, len(idx))}, index=idx)
    grid["operator"] = grid["demand"] * 1.1
    grid.index.name = "hour"
    w = pd.concat([pd.DataFrame({"time": idx, "days_ahead": n, **{c: rng.normal(10, 5, len(idx)) for c in WEATHER}}) for n in (1, 2)])
    return grid, w


def test_nothing_from_the_future_reaches_a_forecast():
    grid, w = made_up()
    target = pd.Timestamp("2026-03-12")
    midnight_before = (target - pd.Timedelta(days=1)).tz_localize("America/New_York")
    issued = midnight_before + pd.Timedelta(hours=10)
    before = build("NYIS", grid, w)

    g2, w2 = grid.copy(), w.copy()
    g2.loc[g2.index >= midnight_before, "demand"] = 1.0                            # wreck everything not yet reported
    made = w2["time"] - pd.to_timedelta(w2["days_ahead"], unit="D")
    w2.loc[made > issued, WEATHER] = -99.0                                         # and every forecast not yet made
    after = build("NYIS", g2, w2)

    cols = FEATURES + ["level_7d", "last_week", "operator_fixed"]
    a, b = before[before.day == target][cols], after[after.day == target][cols]
    assert len(a) == 24 and a.notna().all().all()
    pd.testing.assert_frame_equal(a, b)


def test_lags_follow_the_clock_not_the_hour_count():
    grid, w = made_up()
    x = build("NYIS", grid, w)
    noon = lambda d: x[(x.day == d) & (x.hour == 12)].iloc[0]       # noqa: E731
    assert np.isclose(noon("2026-03-09").lag_2d * noon("2026-03-09").level_7d, noon("2026-03-07").demand)     # clocks changed on the 8th
    assert np.isclose(x["operator_fixed"].dropna(), x.loc[x["operator_fixed"].notna(), "demand"]).all()         # a steady 10% bias is removed
