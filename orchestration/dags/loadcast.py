"""Daily: refresh the data, forecast tomorrow, check for drift, retrain if errors have grown or it's the first of the month."""
import os
from datetime import datetime, timedelta

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG

HOME, GRID = os.environ["LOADCAST_HOME"], os.environ["GRIDWATCH_HOME"]
RETRY = {"retries": 3, "retry_delay": timedelta(minutes=10)}


def step(name, command, folder=HOME, **kw):
    return BashOperator(task_id=name, bash_command=f"cd {folder} && {command}", **kw)


with DAG("loadcast_daily", schedule="30 17 * * *", start_date=datetime(2026, 12, 1), catchup=False, max_active_runs=1):
    database = step("start_database", "(./scripts/db.sh psql -d gridwatch -c 'select 1' || ./scripts/db.sh start)", GRID)
    grid = step("refresh_grid", ".venv/bin/python -m pipeline.load && cd transform && DBT_PROFILES_DIR=. ../.venv/bin/dbt build", GRID, **RETRY)
    weather = step("refresh_weather", ".venv/bin/python -m loadcast.weather", **RETRY)
    forecast = step("forecast_tomorrow", ".venv/bin/python -m loadcast.forecast")
    # Exit code 3 from the monitor means errors have grown.
    retrain = step("check_and_retrain", 'R=0; .venv/bin/python -m loadcast.monitor || R=$?; '
                   'if [ $R = 3 ] || [ "$(date +%d)" = 01 ]; then .venv/bin/python -m loadcast.train; elif [ $R != 0 ]; then exit $R; fi')
    database >> [grid, weather] >> forecast >> retrain
