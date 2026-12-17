"""Turns a finished backtest into what the dashboard shows, and records it in MLflow.

    python -m loadcast.publish 2026-01 2026-12
"""
import json
import sys
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

from .backtest import MODELS, OTHERS, OUT, score
from .common import NAMES, connect
from .forecast import SCHEMA
from .registry import experiment


def main(first, last):
    p = pd.read_parquet(OUT / f"backtest_{first}_{last}.parquet")
    s = score(p)
    mean = s.drop(columns="hours").mean()
    beat = int((s["blend"] < s["operator"]).sum())
    name = lambda m: pd.Period(m).strftime("%B %Y")       # noqa: E731
    text = (f"Replayed month by month, training only on earlier data. LoadCast beat the operator’s own forecast in {beat} of {len(s)} regions. "
            "“Bias removed” corrects the operator for its average error over the previous weeks, which is a fairer comparison where it measures demand differently, as California does.")
    rows = [{"name": NAMES[ba], **r.round(3).to_dict()} for ba, r in s[MODELS + OTHERS].iterrows()] + [{"name": "Average of regions", **mean.round(3).to_dict()}]
    (Path(__file__).parent / "results.json").write_text(json.dumps({"period": f"{name(first)} to {name(last)}", "text": text, "hours": int(s["hours"].sum()), "rows": rows}, indent=1, ensure_ascii=False))
    with connect(autocommit=True) as db:
        db.execute(SCHEMA)
        with db.transaction(), db.cursor() as cur:
            cur.execute("DELETE FROM loadcast.forecasts WHERE source = 'backtest'")
            with cur.copy("COPY loadcast.forecasts (ba, hour, source, mw) FROM STDIN") as copy:
                for h, ba, v in zip(p.index, p["ba"], p["blend"]):
                    if np.isfinite(v):
                        copy.write_row([ba, h.to_pydatetime(), "backtest", float(v)])
    experiment("backtests")
    with mlflow.start_run(run_name=f"{first} to {last}"):
        mlflow.log_metrics({f"mape_{m}": v for m, v in mean.items()})
        mlflow.log_metrics({f"mape_{m}_{ba}": s.loc[ba, m] for m in MODELS + OTHERS for ba in s.index})
    print(s.round(2).to_string(), "\n", mean.round(2).to_dict())


if __name__ == "__main__":
    main(*sys.argv[1:3])
