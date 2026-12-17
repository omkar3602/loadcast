#!/bin/bash
# Runs Airflow with its home inside this project. AIRFLOW points at any Airflow 3 install.
cd "$(dirname "$0")/.."
export AIRFLOW_HOME="$PWD/orchestration/.airflow" AIRFLOW__CORE__DAGS_FOLDER="$PWD/orchestration/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES=False LOADCAST_HOME="$PWD" GRIDWATCH_HOME="${GRIDWATCH_HOME:-$PWD/../gridwatch}"
exec "${AIRFLOW:-../workouts-dashboard/.venv-airflow/bin/airflow}" "$@"
