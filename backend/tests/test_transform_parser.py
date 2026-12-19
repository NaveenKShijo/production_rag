from uuid import uuid4

import httpx
import pytest

from rag_system.ingestion.parser import (
    IngestionConfigurationError,
    TransformJobFailedError,
    TransformSubmissionUnknownError,
    UnstructuredParser,
)


def make_parser(handler):
    return UnstructuredParser(
        api_key="test-key",
        api_url="https://transform.test/api/v2/",
        transform_client_factory=lambda **kwargs: httpx.AsyncClient(
            transport=httpx.MockTransport(handler), **kwargs
        ),
    )


@pytest.mark.asyncio
async def test_transform_submits_saves_and_polls_with_table_and_page_metadata():
    events = []

    def handle(request):
        assert request.headers["unstructured-api-key"] == "test-key"
        assert request.url.params["include"] == "table_html"
        if request.method == "POST":
            events.append("submit")
            assert request.url.path == "/api/v2/parse"
            assert b'name="input"' in request.content
            assert b'name="output"' in request.content
            assert b"elements" in request.content
            return httpx.Response(202, json={"id": "job-1", "status": "queued"})
        events.append("poll")
        assert request.url.path == "/api/v2/jobs/job-1"
        assert request.url.params["output"] == "elements"
        return httpx.Response(200, json={
            "status": "completed",
            "result": {"elements": [
                {"type": "Title", "text": "Revenue", "metadata": {"page_number": 1}},
                {"type": "Table", "text": "10", "metadata": {
                    "page_number": 2, "text_as_html": "<table><tr><td>10</td></tr></table>"
                }},
            ]},
        })

    saved = []

    async def save(job):
        events.append("save")
        saved.append(job)

    elements = await make_parser(handle).parse("report.pdf", b"pdf bytes", save_job=save)

    assert events == ["submit", "save", "poll"]
    assert saved == [{"id": "job-1", "api_url": "https://transform.test/api/v2"}]
    assert elements[1].section_title == "Revenue"
    assert elements[1].page_number == 2
    assert elements[1].text.startswith("<table>")


@pytest.mark.asyncio
async def test_transform_resumes_a_saved_job_without_resubmission():
    def handle(request):
        assert request.method == "GET"
        assert request.url.path == "/api/v2/jobs/existing-job"
        return httpx.Response(200, json={
            "status": "completed",
            "result": {"elements": [{"type": "Text", "text": "Resumed"}]},
        })

    elements = await make_parser(handle).parse(
        "report.pdf", b"pdf bytes",
        saved_job={"id": "existing-job", "api_url": "https://transform.test/api/v2"},
    )
    assert elements[0].text == "Resumed"


@pytest.mark.asyncio
async def test_transform_resubmits_after_a_saved_result_has_expired():
    calls = []
    saved = []

    def handle(request):
        calls.append(request.method)
        if request.method == "GET":
            return httpx.Response(410)
        return httpx.Response(200, json={
            "id": "new-job", "status": "completed",
            "elements": [{"type": "Text", "text": "New result"}],
        })

    async def save(job):
        saved.append(job)

    elements = await make_parser(handle).parse(
        "report.pdf", b"pdf bytes",
        saved_job={"id": "expired", "api_url": "https://transform.test/api/v2"},
        save_job=save,
    )
    assert calls == ["GET", "POST"]
    assert saved == [None, {"id": "new-job", "api_url": "https://transform.test/api/v2"}]
    assert elements[0].text == "New result"


@pytest.mark.asyncio
async def test_transform_rejects_bad_credentials_without_resubmitting():
    parser = make_parser(lambda request: httpx.Response(401, json={"detail": "Invalid key"}))
    with pytest.raises(IngestionConfigurationError, match="rejected the API key"):
        await parser.parse("report.pdf", b"pdf bytes")


@pytest.mark.asyncio
async def test_legacy_partition_rejects_bad_credentials_as_a_configuration_error():
    from unstructured_client.models.errors import SDKError

    class FakeClient:
        def __init__(self, **kwargs):
            self.general = self

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def partition_async(self, *, request):
            raise SDKError("Invalid key", httpx.Response(401, text="Invalid key"))

    parser = UnstructuredParser(
        api_key="test-key", api_url="https://legacy.test", client_factory=FakeClient
    )
    with pytest.raises(IngestionConfigurationError, match="rejected the API key"):
        await parser.parse("report.pdf", b"pdf bytes")


@pytest.mark.asyncio
async def test_transform_stops_when_submission_outcome_is_unknown():
    def handle(request):
        raise httpx.ReadTimeout("response was lost", request=request)

    with pytest.raises(TransformSubmissionUnknownError, match="may have created a job"):
        await make_parser(handle).parse("report.pdf", b"pdf bytes")


@pytest.mark.asyncio
async def test_transform_rejects_incomplete_pages_and_clears_finished_job():
    saved = []

    def handle(request):
        return httpx.Response(200, json={
            "id": "job-2", "status": "completed_with_warnings",
            "elements": [{"type": "Text", "text": "partial"}],
            "failed_pages": [{"page_number": 2}],
        })

    async def save(job):
        saved.append(job)

    with pytest.raises(TransformJobFailedError, match="every page"):
        await make_parser(handle).parse("report.pdf", b"pdf bytes", save_job=save)
    assert saved[-1] is None


@pytest.mark.parametrize("error_type", [TransformSubmissionUnknownError, IngestionConfigurationError])
def test_celery_does_not_retry_uncertain_submission_or_bad_credentials(monkeypatch, error_type):
    from rag_system.jobs import tasks

    async def fail(_):
        raise error_type("cannot proceed")

    monkeypatch.setattr(tasks, "run", fail)
    monkeypatch.setattr(tasks.ingest_document, "retry", lambda **kwargs: pytest.fail("retried"))
    with pytest.raises(error_type):
        tasks.ingest_document.run(str(uuid4()))
