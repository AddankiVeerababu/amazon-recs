"""
Amazon Reviews Recommender -- full pipeline DAG.

ingest -> validate_raw -> preprocess -> load_to_postgres (3 tasks) -> dbt run -> dbt snapshot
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
    "retry_delay": 300,
}


def _ingest():
    from src.data.ingest import run
    run()


def _validate_raw():
    from src.data.validate import run
    run()


def _preprocess():
    from src.data.preprocess import run
    run()


def _load_dim_movie():
    from src.data.load_to_postgres import load_dim_movie
    load_dim_movie()


def _load_dim_user():
    from src.data.load_to_postgres import load_dim_user
    load_dim_user()


def _load_fact_ratings():
    from src.data.load_to_postgres import load_fact_ratings
    load_fact_ratings()


with DAG(
    dag_id="amazon_recs_pipeline",
    description="Ingest -> validate -> preprocess -> load -> dbt run -> dbt snapshot",
    default_args=default_args,
    schedule="@weekly",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    tags=["amazon-recs", "data-eng"],
) as dag:

    ingest = PythonOperator(task_id="ingest", python_callable=_ingest)
    validate_raw = PythonOperator(task_id="validate_raw", python_callable=_validate_raw)
    preprocess = PythonOperator(task_id="preprocess", python_callable=_preprocess)

    load_dim_movie = PythonOperator(task_id="load_dim_movie", python_callable=_load_dim_movie)
    load_dim_user = PythonOperator(task_id="load_dim_user", python_callable=_load_dim_user)
    load_fact_ratings = PythonOperator(task_id="load_fact_ratings", python_callable=_load_fact_ratings)

    dbt_run = BashOperator(
        task_id="dbt_run",
        bash_command="cd /opt/airflow/amazon_recs_dbt && dbt run",
    )
    dbt_snapshot = BashOperator(
        task_id="dbt_snapshot",
        bash_command="cd /opt/airflow/amazon_recs_dbt && dbt snapshot",
    )

    ingest >> validate_raw >> preprocess
    preprocess >> load_dim_movie >> load_dim_user >> load_fact_ratings
    load_fact_ratings >> dbt_run >> dbt_snapshot