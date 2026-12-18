"""Turns a finished backtest into what the dashboard shows, and records it in MLflow.

    python -m loadcast.publish 2026-01 2026-12
"""
import json
import sys
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

from .backtest import MODELS, OTHERS, OUT, ranges, score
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
    extra, metrics = [], {}
    if "p10" in p:
        r = ranges(p)
        extra.append(f"The likely range held the actual demand {r['coverage'].mean():.0f}% of the time (aim: 80%), "
                     f"and was on average {r['width_pct'].mean():.0f}% of demand wide.")
        metrics |= {"range_coverage": r["coverage"].mean(), "range_width_pct": r["width_pct"].mean()}
    op_file = OUT / f"backtest_{first}_{last}_op.parquet"
    if op_file.exists():
        so = score(pd.read_parquet(op_file))
        extra.append(f"Given the operator’s own forecast as one more input (assuming it is out by 10:00 the day before), "
                     f"LightGBM’s error falls to {so['lightgbm'].mean():.2f}%, against {so['operator'].mean():.2f}% for the operators.")
        metrics |= {"mape_lightgbm_with_operator": so["lightgbm"].mean()}
    rows = [{"name": NAMES[ba], **r.round(3).to_dict()} for ba, r in s[MODELS + OTHERS].iterrows()] + [{"name": "Average of regions", **mean.round(3).to_dict()}]
    (Path(__file__).parent / "results.json").write_text(json.dumps({"period": f"{name(first)} to {name(last)}", "text": text, "extra": " ".join(extra), "hours": int(s["hours"].sum()), "rows": rows}, indent=1, ensure_ascii=False))
    with connect(autocommit=True) as db:
        db.execute(SCHEMA)
        with db.transaction(), db.cursor() as cur:
            cur.execute("DELETE FROM loadcast.forecasts WHERE source = 'backtest'")
            with cur.copy("COPY loadcast.forecasts (ba, hour, source, mw, p10, p90) FROM STDIN") as copy:
                for h, ba, v, lo, hi in zip(p.index, p["ba"], p["blend"], p.get("p10", np.nan), p.get("p90", np.nan)):
                    if np.isfinite(v):
                        copy.write_row([ba, h.to_pydatetime(), "backtest", float(v), *(float(z) if np.isfinite(z) else None for z in (lo, hi))])
    experiment("backtests")
    with mlflow.start_run(run_name=f"{first} to {last}"):
        mlflow.log_metrics({f"mape_{m}": v for m, v in mean.items()} | metrics)
        mlflow.log_metrics({f"mape_{m}_{ba}": s.loc[ba, m] for m in MODELS + OTHERS for ba in s.index})
    print(s.round(2).to_string(), "\n", mean.round(2).to_dict())


if __name__ == "__main__":
    main(*sys.argv[1:3])
