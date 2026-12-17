"""Is the model still good? Compares recent errors with what was measured before, and recent inputs with the training data.

    python -m loadcast.monitor              prints the report; exit code 3 means "retrain"
"""
import sys

import numpy as np
import pandas as pd

from .common import ZONES, connect
from .features import WEATHER, build, read, usable
from .registry import champion

DAYS = 14
ERROR_LIMIT = 1.5        # times the error measured when the model was accepted
PSI_LIMIT = 0.25         # the usual line for "clearly different"


def psi(recent: np.ndarray, edges: list[float]) -> float:
    """Population stability index against the training deciles."""
    edges = np.unique(edges)
    if len(edges) < 3:
        return 0.0
    expected = np.full(len(edges) - 1, 1 / (len(edges) - 1))
    share = np.histogram(np.clip(recent, edges[0], edges[-1]), edges)[0] / max(len(recent), 1)
    share = np.clip(share, 1e-3, None)
    return float(((share - expected) * np.log(share / expected)).sum())


def recent_errors() -> pd.Series:
    with connect() as db:
        rows = db.execute("""SELECT f.ba, avg(abs(f.mw - g.demand_mw) / g.demand_mw) * 100
            FROM loadcast.forecasts f JOIN marts.fct_grid_hourly g ON g.ba = f.ba AND g.hour_end = f.hour + interval '1 hour'
            WHERE f.source LIKE 'live-%%' AND g.demand_mw IS NOT NULL AND f.hour > now() - make_interval(days => %s)
            GROUP BY f.ba HAVING count(*) >= 72""", (DAYS,)).fetchall()
    return pd.Series(dict(rows), dtype=float)


def report() -> pd.DataFrame:
    now = champion()
    if now is None:
        raise SystemExit("No model yet: run python -m loadcast.train")
    info, errors, out = now[1], recent_errors(), []
    for ba in ZONES:
        x = usable(build(ba, *read(ba, since=str((pd.Timestamp.now() - pd.Timedelta(days=60)).date()))))
        x = x[x["day"] > x["day"].max() - pd.Timedelta(days=DAYS)]
        edges = info["inputs"].get(f"{ba}-{x['day'].max().month}", {})
        shift = {c: psi(x[c].dropna().to_numpy(), e) for c, e in edges.items()}
        worst = max(shift, key=shift.get) if shift else None
        usual, recent = info["holdout_mape"].get(ba), errors.get(ba)
        out.append({"ba": ba, "usual_error": usual, "recent_error": recent, "error_drift": recent is not None and recent > usual * ERROR_LIMIT,
                    "most_shifted": worst, "psi": round(shift[worst], 2) if worst else None, "input_shift": bool(worst and shift[worst] > PSI_LIMIT)})
    return pd.DataFrame(out).set_index("ba")


if __name__ == "__main__":
    r = report()
    print(r.to_string())
    # Two weeks of unusual weather shifts the inputs without making the model wrong, so only errors call for retraining.
    sys.exit(3 if r["error_drift"].any() else 0)
