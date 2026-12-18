"""Retrains, and replaces the model in use only if the new one is at least as good.

    python -m loadcast.train            train, compare, promote if it earns it
    python -m loadcast.train --force    promote regardless

Both are judged on days neither has seen: everything since the current model was trained, 28 days at most.
"""
import argparse

import mlflow
import numpy as np
import pandas as pd

from .backtest import dataset
from .features import FEATURES, WEATHER
from .models import PARAMS, Blend, Ranges
from .registry import champion, experiment, register

HOLDOUT, LEAST = 28, 14      # days
MARGIN = 1.02                # a new model may be up to 2% worse (relative): it has seen more recent data


def mape(model, x) -> pd.Series:
    x = x.dropna(subset=["demand"])
    err = np.abs(model.ratio(x) * x["level_7d"].to_numpy() / x["demand"].to_numpy() - 1) * 100
    return pd.Series(err).groupby(x["ba"].to_numpy()).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    x = dataset()
    x = x[x["demand"].notna()]
    last, now = x["day"].max(), champion()
    seen = pd.Timestamp(now[1]["trained_through"]) if now else None
    days = min(HOLDOUT, (last - seen).days) if now else HOLDOUT
    if now and days < LEAST and not args.force:
        print(f"The current model was trained {days} days ago; {LEAST} new days are needed to judge a new one fairly.")
        return
    cut = last - pd.Timedelta(days=max(days, LEAST))
    held = x[x["day"] > cut]
    experiment("retraining")
    with mlflow.start_run():
        mlflow.log_params({**PARAMS, "features": len(FEATURES), "train_rows": int((x["day"] <= cut).sum()), "holdout_days": (last - cut).days})
        new = mape(Blend().fit(x[x["day"] <= cut]), held)
        mlflow.log_metrics({"mape_new": new.mean(), **{f"mape_new_{ba}": v for ba, v in new.items()}})
        fair = now and seen <= cut
        old = mape(now[0], held) if fair else None
        if fair:
            mlflow.log_metric("mape_current", old.mean())
        better = old is None or new.mean() <= old.mean() * MARGIN
        print(f"new {new.mean():.2f}%" + (f", current {old.mean():.2f}%" if fair else ", no fair comparison"), flush=True)
        mlflow.set_tag("promoted", str(bool(better or args.force)))
        if not (better or args.force):
            print("Kept the current model.")
            return
        final = Blend().fit(x)       # the one put to use learns from the held-out days too
        final.ranges = Ranges().fit(x)
        info = {"trained_through": str(last.date()), "holdout_mape": new.round(3).to_dict(),
                # for input drift: what the model saw, by month, since weather is seasonal
                "inputs": {f"{ba}-{m}": {c: np.nanquantile(g[c], np.linspace(0, 1, 11)).round(3).tolist() for c in [*WEATHER, "level_2d"]}
                           for (ba, m), g in x.groupby(["ba", x["day"].dt.month])}}
        print("Now using version", register(final, info))


if __name__ == "__main__":
    main()
