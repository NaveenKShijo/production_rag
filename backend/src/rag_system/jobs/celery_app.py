from celery import Celery

from rag_system.config import get_settings

app = Celery("rag", broker=get_settings().redis_url, include=["rag_system.jobs.tasks"])
app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    worker_prefetch_multiplier=1,
    broker_transport_options={"visibility_timeout": 7200},
    broker_connection_retry_on_startup=True,
    task_publish_retry=False,
)
