"""Private Google Cloud Storage objects; authentication uses ADC."""
from google.cloud import storage

from rag_system.config import get_settings


def bucket():
    name = get_settings().gcs_bucket
    if not name:
        raise ValueError("GCS_BUCKET must be configured")
    return storage.Client().bucket(name)


def upload(object_name: str, content: bytes, content_type: str | None) -> None:
    bucket().blob(object_name).upload_from_string(
        content, content_type=content_type or "application/octet-stream", if_generation_match=0
    )


def download(object_name: str, generation: str | None = None) -> bytes:
    return bucket().blob(object_name, generation=int(generation) if generation else None).download_as_bytes()


def delete(object_name: str) -> None:
    from google.api_core.exceptions import NotFound

    try:
        bucket().blob(object_name).delete()
    except NotFound:
        pass
