"""Walks through time the way production would: at each month's start, train on everything before it, then forecast it.

    python -m loadcast.backtest 2025-07 2025-12     the period for choosing settings
    python -m loadcast.backtest 2026-01 2026-12     the test period, run once the settings are fixed
"""
import sys
from pathlib import Path

import pandas as pd

from .common import ZONES
from .features import build, read, usable
from .features import FEATURES
from .models import Neural, Ranges, Trees

OUT = Path(__file__).parents[1] / ".local"
MODELS = ["lightgbm", "neural", "blend"]
OTHERS = ["last_week", "operator", "operator_fixed"]


def dataset():
    return usable(pd.concat([build(ba, *read(ba)) for ba in ZONES]))


def walk(x: pd.DataFrame, first: str, last: str, with_operator=False) -> pd.DataFrame:
    parts = []
    for month in pd.period_range(first, last, freq="M"):
        start = month.start_time
        # Two days' gap: the last day reported when the month's first forecast is made.
        train, test = x[x["day"] < start - pd.Timedelta(days=1)], x[(x["day"] >= start) & (x["day"] <= month.end_time)].copy()
        trees = Trees(features=FEATURES + ["operator_ratio"]) if with_operator else Trees()
        for m in (trees, Neural()):
            test[m.name] = m.fit(train).ratio(test) * test["level_7d"]
        test["blend"] = test[["lightgbm", "neural"]].mean(axis=1)
        lo, hi = Ranges().fit(train).ratio(test)
        test["p10"], test["p90"] = lo * test["level_7d"], hi * test["level_7d"]
        parts.append(test)
        print(month, len(train), len(test), flush=True)
    return pd.concat(parts)


def score(p: pd.DataFrame, by="ba") -> pd.DataFrame:
    """Mean absolute percentage error, only on hours where every method has a forecast."""
    p = p.dropna(subset=["demand", *MODELS, *OTHERS])
    err = p[MODELS + OTHERS].sub(p["demand"], axis=0).abs().div(p["demand"], axis=0) * 100
    return err.groupby(p[by]).mean().assign(hours=p.groupby(by).size())


def ranges(p: pd.DataFrame, by="ba") -> pd.DataFrame:
    """How often the actual fell inside the 10–90% range (should be near 80%), and how wide the range was."""
    p = p.dropna(subset=["demand", "p10", "p90"])
    inside = ((p["demand"] >= p["p10"]) & (p["demand"] <= p["p90"])).astype(float)
    width = (p["p90"] - p["p10"]) / p["demand"] * 100
    return pd.DataFrame({"coverage": inside.groupby(p[by]).mean() * 100, "width_pct": width.groupby(p[by]).mean()})


if __name__ == "__main__":
    first, last = sys.argv[1:3]
    op = "--with-operator" in sys.argv
    preds = walk(dataset(), first, last, op)
    OUT.mkdir(exist_ok=True)
    preds.drop(columns=["target"]).to_parquet(OUT / f"backtest_{first}_{last}{'_op' if op else ''}.parquet")
    s = score(preds)
    print(s.round(2).to_string())
    print("mean of operators\n" + s.drop(columns="hours").mean().round(2).to_string())
    r = ranges(preds)
    print(r.round(1).to_string(), "\nall:", r.mean().round(1).to_dict())
