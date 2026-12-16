"""
Cloud Tasks integration:
the fetch service queues AI recipe generation, and the generate service
verifies that requests came from the configured Cloud Tasks service account.
"""
import json
import threading
import time

import requests
from google.api_core.exceptions import AlreadyExists
from google.auth.transport import requests as google_requests
from google.cloud import tasks_v2
from google.oauth2 import id_token
from google.protobuf import duration_pb2

from shared import config
from shared import logger


_client = None


def _get_client():
    global _client

    if _client is None:
        _client = tasks_v2.CloudTasksClient()

    return _client


def enqueue_generation(job):
    """
    Create one task per batch.

    The Cloud Tasks task name uses document_id/batch_id for idempotency.
    Logs always use the original journey request_id.
    """

    request_id = job["request_id"]
    batch_id = job.get("document_id") or request_id

    if config.LOCAL_MODE:
        logger.info(
            request_id,
            "enqueue",
            "LOCAL_MODE: scheduling generate service call.",
            batch_id=batch_id,
        )

        threading.Thread(
            target=_local_call_generate,
            args=(job,),
            daemon=True,
        ).start()

        return

    client = _get_client()

    parent = client.queue_path(
        config.PROJECT_ID,
        config.TASKS_LOCATION,
        config.TASKS_QUEUE,
    )

    task = tasks_v2.Task(
        name=client.task_path(
            config.PROJECT_ID,
            config.TASKS_LOCATION,
            config.TASKS_QUEUE,
            batch_id,
        ),
        http_request=tasks_v2.HttpRequest(
            http_method=tasks_v2.HttpMethod.POST,
            url=config.WORKER_URL,
            headers={
                "Content-Type": "application/json"
            },
            body=json.dumps(job).encode(),
            oidc_token=tasks_v2.OidcToken(
                service_account_email=config.TASKS_SERVICE_ACCOUNT,
                audience=config.WORKER_URL,
            ),
        ),
        dispatch_deadline=duration_pb2.Duration(
            seconds=config.TASK_DEADLINE_SECONDS
        ),
    )

    try:
        client.create_task(
            parent=parent,
            task=task,
        )

        logger.info(
            request_id,
            "enqueue",
            "Cloud Task created.",
            batch_id=batch_id,
            missing=job["missing"],
        )

    except AlreadyExists:
        # A duplicate create for the same batch is idempotent.
        logger.info(
            request_id,
            "enqueue",
            "Cloud Task already exists for this batch.",
            batch_id=batch_id,
        )


def _local_call_generate(job):
    """
    LOCAL_MODE only: call the generate service after the fetch response
    has had a short opportunity to return.
    """

    request_id = job["request_id"]
    batch_id = job.get("document_id") or request_id

    time.sleep(0.2)

    try:
        response = requests.post(
            config.LOCAL_WORKER_URL,
            json=job,
            timeout=config.TASK_DEADLINE_SECONDS,
        )

        # Do not log response.text: it may contain generated recipe content.
        logger.info(
            request_id,
            "enqueue",
            "LOCAL_MODE: generate service responded.",
            batch_id=batch_id,
            status_code=response.status_code,
        )

        response.raise_for_status()

    except requests.RequestException as exc:
        logger.error(
            request_id,
            "enqueue",
            "LOCAL_MODE: could not successfully call generate service.",
            exc=True,
            error_code="LOCAL_GENERATE_CALL_FAILED",
            error_type=type(exc).__name__,
            batch_id=batch_id,
        )


def is_from_cloud_tasks(request):
    """Verify the OIDC token and service-account identity."""

    if config.LOCAL_MODE:
        return True

    header = request.headers.get("Authorization", "")

    if not header.startswith("Bearer "):
        return False

    try:
        claims = id_token.verify_oauth2_token(
            header.removeprefix("Bearer "),
            google_requests.Request(),
            audience=config.WORKER_URL,
        )

    except ValueError:
        return False

    return (
        claims.get("email") == config.TASKS_SERVICE_ACCOUNT
        and claims.get("email_verified")
    )


def retry_count(request):
    """Cloud Tasks sends retry number 0 on the first attempt."""

    try:
        return int(
            request.headers.get(
                "X-CloudTasks-TaskRetryCount",
                "0",
            )
        )
    except (TypeError, ValueError):
        return 0


def is_last_attempt(request):
    return (
        retry_count(request) + 1
        >= config.MAX_TASK_ATTEMPTS
    )
