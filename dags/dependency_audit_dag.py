from datetime import datetime

from airflow.decorators import dag
from airflow.operators.bash import BashOperator


@dag(
    dag_id="weekly_dependency_security_audit",
    start_date=datetime(2026, 1, 1),
    schedule="0 8 * * 1",
    catchup=False,
    tags=["security", "dependencies"],
)
def weekly_dependency_security_audit():
    BashOperator(
        task_id="audit_requirements",
        bash_command="pip-audit -r /opt/airflow/requirements.txt",
    )


weekly_dependency_security_audit()