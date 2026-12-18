# LoadCast

Day-ahead electricity demand forecasts for six US grid operators (PJM, MISO, ERCOT, CAISO, NYISO, ISO-NE), compared hour by hour with each operator's own published forecast.

It reads hourly demand from the [GridWatch](https://github.com/omkar3602/gridwatch) warehouse (EIA-930) and archived day-ahead weather forecasts from Open-Meteo, so it only uses what was actually known at 10:00 local time the day before, the same as a real forecast.

![LoadCast dashboard: tomorrow's forecast for PJM with its likely range and what drove the peak](docs/dashboard.png)

## Architecture

```mermaid
flowchart LR
  GW[("GridWatch<br>Postgres: hourly demand")] --> F[features]
  OM["Open-Meteo<br>archived day-ahead weather"] --> F
  F --> T["train<br>LightGBM per operator<br>+ shared PyTorch net<br>+ quantile ranges (CQR)"]
  T -->|champion / challenger| ML[("MLflow registry")]
  ML --> FC["forecast<br>tomorrow, 24 h x 6 regions"]
  FC --> DB[("loadcast schema")]
  DB --> API["FastAPI + dashboard<br>forecast, range, SHAP drivers"]
  MON["monitor<br>PSI drift, recent error"] -->|retrain if needed| T
  BT["walk-forward backtest"] --> DB
```

## Results (walk-forward, January to December 2026)

The model was retrained at the start of each month on earlier data only. Settings were chosen on July to December 2025 and then fixed before the 2026 test was run once.

| Region | LoadCast | Operator | Operator, bias removed | Same as last week |
|---|---|---|---|---|
| CAISO | **3.15%** | 9.13% | 9.99% | 7.75% |
| ERCOT | 2.40% | **1.68%** | 1.71% | 7.68% |
| ISO-NE | 4.03% | 3.16% | **2.98%** | 11.01% |
| MISO | 2.07% | 2.51% | **1.54%** | 6.87% |
| NYISO | 3.08% | 2.65% | **1.98%** | 9.28% |
| PJM | **2.44%** | 3.51% | 3.32% | 8.36% |
| **Average** | **2.86%** | 3.77% | 3.59% | 8.49% |

Mean absolute percentage error over about 50,000 operator-hours. LoadCast is the average of a LightGBM model per operator and one PyTorch network shared across all of them (3.04% and 3.02% alone).

**Ranges.** Each forecast hour also has a 10th–90th percentile range: LightGBM quantile models, widened per operator by conformal calibration on the last 60 days of training data. In 2026, actual demand fell inside the range 80.0% of the time (target 80%), with an average width of 10.7% of demand. Without calibration, coverage on the late-2025 tuning period was only 53.7%.

**Using the operator's forecast as an input.** Feeding each operator's own forecast into LightGBM cuts its 2026 error from 3.04% to 2.04%, against the operators' 3.77%. The headline table leaves it out, so LoadCast stays an independent forecast.

**Why a forecast looks the way it does.** `/api/explain/{ba}?day=` lists the five inputs that moved the peak hour most (LightGBM SHAP values), and the dashboard shows them under the chart.

Caveats: the backtest uses demand as revised today, not as first reported; the operators' publication time is assumed; CAISO's figure probably reflects a different definition of demand rather than a bad forecast.

## How it runs

```
scripts/setup.sh                         # venv, packages, Airflow's database
python -m loadcast.weather               # archived weather forecasts (resumable)
python -m loadcast.backtest 2026-01 2026-12 && python -m loadcast.publish 2026-01 2026-12
python -m loadcast.train                 # champion/challenger in the MLflow registry
python -m loadcast.forecast              # tomorrow, stored as live-vN
python -m loadcast.monitor               # PSI drift and recent error; exit 3 means retrain
uvicorn loadcast.api:app --port 8200     # API and dashboard
scripts/schedule.sh run|on|off|status    # the Airflow DAG once, or daily (off by default)
```

The daily DAG refreshes GridWatch and the weather, forecasts tomorrow, then checks for drift and retrains when needed. A new model replaces the champion only if it beats it on the last 28 days.

Stack: Python, LightGBM, PyTorch, MLflow, PostgreSQL, Airflow 3, FastAPI.

Weather data by [Open-Meteo.com](https://open-meteo.com/), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Demand data: U.S. Energy Information Administration (EIA-930), public domain.
