"""Airflow DAGs for the retail demand forecasting platform.

* ``retail_demand_daily``   - 05:00 daily : ETL -> data quality -> refresh Power BI marts -> reload API
* ``retail_demand_retrain`` - Mon 03:00   : ETL -> data quality -> train XGBoost+LSTM -> gate/promote
                                            -> refresh Power BI marts -> reload API

Every task shells out to the project CLI (``python -m retail_forecast <cmd>``), so the exact same
code path is used by Airflow, CI and developers. Heavy ML dependencies live in an isolated virtualenv
(``RF_PYTHON``), which avoids dependency conflicts with Airflow itself.
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator

PY = os.environ.get("RF_PYTHON", "python")
CLI = f"{PY} -m retail_forecast --log-level INFO"
API_URL = os.environ.get("RF_API_URL", "http://api:8000")
ENV = {"RF_PROJECT_ROOT": os.environ.get("RF_PROJECT_ROOT", "/opt/project")}

DEFAULT_ARGS = {
    "owner": "data-science",
    "depends_on_past": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
    "retry_exponential_backoff": True,
    "max_retry_delay": timedelta(minutes=30),
    "execution_timeout": timedelta(hours=2),
    "email_on_failure": False,   # set True + configure SMTP, or add an on_failure_callback to Slack/Teams
}


def _task(dag: DAG, task_id: str, command: str, **kw) -> BashOperator:
    return BashOperator(task_id=task_id, bash_command=command, env=ENV, append_env=True, dag=dag, **kw)


def _build(dag_id: str, schedule: str, retrain: bool, description: str) -> DAG:
    with DAG(
        dag_id=dag_id,
        description=description,
        default_args=DEFAULT_ARGS,
        start_date=datetime(2026, 1, 1),
        schedule=schedule,
        catchup=False,
        max_active_runs=1,
        tags=["retail", "forecasting", "mlops"],
        doc_md=__doc__,
    ) as dag:
        etl = _task(dag, "extract_transform_load", f"{CLI} etl")
        dq = _task(dag, "validate_data_quality", f"{CLI} validate")
        export = _task(dag, "export_powerbi_marts", f"{CLI} export-bi")
        reload_api = _task(dag, "reload_api_models", f"{CLI} reload-api --url {API_URL} --soft",
                           retries=0)
        etl >> dq
        if retrain:
            train = _task(dag, "train_and_register", f"{CLI} train", execution_timeout=timedelta(hours=4))
            dq >> train >> export
        else:
            dq >> export
        export >> reload_api
    return dag


retail_demand_daily = _build("retail_demand_daily", "0 5 * * *", False,
                             "Daily ETL, data-quality gate, Power BI mart refresh")
retail_demand_retrain = _build("retail_demand_retrain", "0 3 * * 1", True,
                               "Weekly retraining with champion/challenger promotion gate")
