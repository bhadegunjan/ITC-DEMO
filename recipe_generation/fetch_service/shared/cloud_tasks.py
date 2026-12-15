"""
Cloud Tasks: the fetch service hands the AI generation job to the generate service
(itc-recipe-generate), and the generate service checks that calls really come from Cloud Tasks.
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
    Create one task per batch. The task is named after the batch's document ID
    (abc123, abc123-r2, ...), so a second task for the same batch is rejected.
    """
    # One task per round: the name is the round's document ID (abc123, abc123-r2, ...)
    request_id = job.get("document_id") or job["request_id"]

    if config.LOCAL_MODE:
        # Act like Cloud Tasks: call the generate service in the background after a short delay.
        logger.info(request_id, "enqueue", "LOCAL_MODE: calling the generate service in the background",
                    url=config.LOCAL_WORKER_URL)
        threading.Thread(target=_local_call_generate, args=(job,), daemon=True).start()
        return

    client = _get_client()
    parent = client.queue_path(config.PROJECT_ID, config.TASKS_LOCATION, config.TASKS_QUEUE)
    task = tasks_v2.Task(
        name=client.task_path(
            config.PROJECT_ID, config.TASKS_LOCATION, config.TASKS_QUEUE, request_id
        ),
        http_request=tasks_v2.HttpRequest(
            http_method=tasks_v2.HttpMethod.POST,
            url=config.WORKER_URL,
            headers={"Content-Type": "application/json"},
            body=json.dumps(job).encode(),
            oidc_token=tasks_v2.OidcToken(
                service_account_email=config.TASKS_SERVICE_ACCOUNT,
                audience=config.WORKER_URL,
            ),
        ),
        dispatch_deadline=duration_pb2.Duration(seconds=config.TASK_DEADLINE_SECONDS),
    )
    try:
        client.create_task(parent=parent, task=task)
        logger.info(request_id, "enqueue", "Cloud Task created", missing=job["missing"])
    except AlreadyExists:
        logger.info(request_id, "enqueue", "Cloud Task already exists for this request; not created again")


def _local_call_generate(job):
    """LOCAL_MODE only: wait until the frontend has its answer, then POST to the generate service."""
    time.sleep(0.2)   # like Cloud Tasks: start just after the frontend got its answer
    try:
        response = requests.post(config.LOCAL_WORKER_URL, json=job, timeout=config.TASK_DEADLINE_SECONDS)
        logger.info(job.get("document_id") or job["request_id"], "enqueue", "LOCAL_MODE: the generate service answered",
                    status_code=response.status_code, body=response.text.strip())
    except requests.RequestException:
        logger.error(job.get("document_id") or job["request_id"], "enqueue", "LOCAL_MODE: could not reach the generate service", exc=True)


def is_from_cloud_tasks(request):
    """True only if the call carries a valid OIDC token from our Cloud Tasks service account."""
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
    return claims.get("email") == config.TASKS_SERVICE_ACCOUNT and claims.get("email_verified")


def retry_count(request):
    """Cloud Tasks sends the retry number (0 on the first try)."""
    return int(request.headers.get("X-CloudTasks-TaskRetryCount", "0"))


def is_last_attempt(request):
    return retry_count(request) + 1 >= config.MAX_TASK_ATTEMPTS
