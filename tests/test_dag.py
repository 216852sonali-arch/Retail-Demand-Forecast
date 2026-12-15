from pathlib import Path

import pytest

pytest.importorskip("airflow.models")
from airflow.models import DagBag  # noqa: E402

DAGS = Path(__file__).resolve().parents[1] / "orchestration" / "dags"


def _order(dag):
    return [t.task_id for t in dag.topological_sort()]


def test_dags_import_cleanly():
    bag = DagBag(dag_folder=str(DAGS), include_examples=False)
    assert not bag.import_errors
    assert {"retail_demand_daily", "retail_demand_retrain"} <= set(bag.dag_ids)


def test_retrain_dag_order_and_safety():
    bag = DagBag(dag_folder=str(DAGS), include_examples=False)
    assert not bag.import_errors, bag.import_errors

    dag = bag.dags.get("retail_demand_retrain")
    assert dag is not None, "DAG 'retail_demand_retrain' was not loaded"
    order = _order(dag)
    assert (order.index("extract_transform_load") < order.index("validate_data_quality")
            < order.index("train_and_register") < order.index("export_powerbi_marts")
            < order.index("reload_api_models"))
    assert dag.catchup is False and dag.max_active_runs == 1
    daily_dag = bag.dags.get("retail_demand_daily")
    assert daily_dag is not None, "DAG 'retail_demand_daily' was not loaded"

    assert "train_and_register" not in _order(daily_dag)
