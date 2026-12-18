"""Forecast API and dashboard:  uvicorn loadcast.api:app --port 8200"""
import json
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

from .common import NAMES, ZONES, connect
from .forecast import SCHEMA

HERE = Path(__file__).parent


@asynccontextmanager
async def lifespan(_):
    with connect(autocommit=True) as db:
        db.execute(SCHEMA)
    yield


app = FastAPI(title="LoadCast", lifespan=lifespan)

# A forecast really made ahead of time beats a late one, which beats a replayed one.
BEST = """SELECT DISTINCT ON (hour) hour, mw, source, p10, p90 FROM loadcast.forecasts WHERE ba = %(ba)s AND hour >= %(a)s AND hour < %(b)s
          ORDER BY hour, array_position(ARRAY['live', 'late', 'backtest'], split_part(source, '-', 1)), made_at DESC"""


@app.get("/health")
def health():
    with connect() as db:
        db.execute("SELECT 1")
    return {"ok": True}


@app.get("/api/regions")
def regions():
    with connect() as db:
        rows = db.execute("""SELECT ba, min(hour), max(hour) FROM loadcast.forecasts GROUP BY ba""").fetchall()
        have = {ba: [db.execute("SELECT (%s::timestamptz AT TIME ZONE %s)::date", (t, ZONES[ba])).fetchone()[0] for t in (a, b)] for ba, a, b in rows}
    return [{"id": ba, "name": NAMES[ba], "first": have[ba][0], "last": have[ba][1]} for ba in ZONES if ba in have]


@app.get("/api/forecast/{ba}")
def forecast(ba: str, day: date):
    if ba not in ZONES:
        raise HTTPException(404, "unknown region")
    with connect() as db:
        a, b = db.execute("SELECT %(d)s::date::timestamp AT TIME ZONE %(z)s, (%(d)s::date + 1)::timestamp AT TIME ZONE %(z)s", {"d": day, "z": ZONES[ba]}).fetchone()
        rows = db.execute(f"""SELECT f.hour, to_char(f.hour AT TIME ZONE %(z)s, 'HH24:MI'), f.mw, f.source, g.forecast_mw, g.demand_mw, f.p10, f.p90
            FROM ({BEST}) f LEFT JOIN marts.fct_grid_hourly g ON g.ba = %(ba)s AND g.hour_end = f.hour + interval '1 hour' ORDER BY f.hour""",
                          {"ba": ba, "a": a, "b": b, "z": ZONES[ba]}).fetchall()
    if not rows:
        raise HTTPException(404, "no forecast for that day")

    def error(i):
        both = [(r[i], r[5]) for r in rows if r[i] is not None and r[5] is not None]
        return round(sum(abs(p - t) / t for p, t in both) / len(both) * 100, 2) if len(both) >= 20 else None

    return {"region": NAMES[ba], "day": day, "source": rows[0][3], "error": {"loadcast": error(2), "operator": error(4)},
            "hours": [{"time": t, "loadcast": round(m), "operator": o and round(o), "actual": d and round(d), "low": lo and round(lo), "high": hi and round(hi)}
                      for _, t, m, _, o, d, lo, hi in rows]}


@app.get("/api/explain/{ba}")
def explain(ba: str, day: date):
    """What drove the forecast for the day's peak hour, from the model in use (LightGBM's SHAP values)."""
    import pandas as pd
    from .forecast import features_for
    from .registry import champion
    if ba not in ZONES:
        raise HTTPException(404, "unknown region")
    now = champion()
    if now is None:
        raise HTTPException(404, "no model yet")
    x = features_for(ba, pd.Timestamp(day))
    if x.empty:
        raise HTTPException(404, "no inputs for that day")
    trees = now[0].parts[0]
    peak = int(np_argmax(trees.ratio(x)))
    level = float(x["level_7d"].iloc[peak])
    return {"hour": x.index[peak].tz_convert(ZONES[ba]).strftime("%H:%M"), "level_mw": round(level), "version": now[2],
            "drivers": [{"input": f, "mw": round(c * level)} for f, c in trees.explain(x.iloc[[peak]])[0]]}


def np_argmax(a):
    import numpy as np
    return np.argmax(a)


@app.get("/api/results")
def results():
    f = HERE / "results.json"
    if not f.exists():
        raise HTTPException(404, "run the backtest first")
    return json.loads(f.read_text())


@app.get("/")
def page():
    return FileResponse(HERE / "static/index.html")
