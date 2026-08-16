"""
Automated ALS retraining DAG -- closes the loop between live app
ratings and served recommendations (Finding 31), running on a schedule
rather than requiring a human to manually run retrain_als.py + call
/admin/reload-model every time.

Deliberately kept separate from amazon_recs_pipeline.py (which
re-downloads/reprocesses the full historical dataset) -- this DAG only
touches the small, fast-changing app_ratings table and the already-
processed historical Parquet file, so it is cheap enough to run
frequently.
"""
import sys
sys.path.insert(0, "/opt/airflow")

from datetime import datetime
from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.bash import BashOperator

default_args = {
    "owner": "amazon_recs",
    "retries": 1,
    "retry_delay": 120,
}


def _retrain_als():
    from src.models.retrain_als import run
    run()


with DAG(
    dag_id="retrain_als_pipeline",
    description="Retrain ALS on historical + live app ratings, then hot-reload the serving model",
    default_args=default_args,
    schedule="@hourly",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    tags=["amazon-recs", "ml", "retraining"],
) as dag:

    retrain = PythonOperator(task_id="retrain_als", python_callable=_retrain_als)

    reload_model = BashOperator(
        task_id="reload_serving_model",
        # host.docker.internal resolves to the host machine from inside
        # a Docker container on Windows/Mac -- lets this task reach the
        # uvicorn server running directly on Windows, outside Docker.
        bash_command="curl -X POST http://host.docker.internal:8000/admin/reload-model",
    )

    retrain >> reload_model