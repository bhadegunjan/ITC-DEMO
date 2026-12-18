"""
Send AI recipes to the webhook service (recipe-webhook-delivery, POST /deliver), which
delivers them to the frontend.

Body (the format the webhook service accepts):
    {"delivery_id": "<batch id: abc123 or abc123-r2>",   # unique per batch -> dedupe on their side
     "request_id": "abc123",
     "recipe_document_id": "<same batch id>",            # Firestore generated_recipes document
                                                          # (they write webhook_status into it)
     "recipe_response": { ...Response 2: Status, Flag, round, counts, results... }}

Auth (both optional, set in .env.generate.yaml):
  WEBHOOK_API_KEY       sent in the WEBHOOK_API_KEY_HEADER header (default X-API-Key)
  WEBHOOK_USE_ID_TOKEN  true = send a Google ID token (for a private Cloud Run webhook)
"""
import requests
from google.auth.transport import requests as google_requests
from google.oauth2 import id_token

from shared import config

_session = requests.Session()        # reuses connections between calls (faster)


def body(payload, delivery_id):
    """Wrap Response 2 the way the webhook service expects it."""
    return {"delivery_id": delivery_id, "request_id": payload.get("request_id"),
            "recipe_document_id": delivery_id, "recipe_response": payload}


def send(payload, delivery_id):
    """POST the AI recipes. Returns the HTTP status code; raises on network errors or non-2xx
    (the error includes the webhook's reply, e.g. which fields it rejected)."""
    if not config.WEBHOOK_URL:
        raise RuntimeError("WEBHOOK_URL is not set")
    headers = {"Content-Type": "application/json"}
    if config.WEBHOOK_API_KEY:
        headers[config.WEBHOOK_API_KEY_HEADER] = config.WEBHOOK_API_KEY
    if config.WEBHOOK_USE_ID_TOKEN:
        token = id_token.fetch_id_token(google_requests.Request(), config.WEBHOOK_URL)
        headers["Authorization"] = f"Bearer {token}"
    response = _session.post(config.WEBHOOK_URL, json=body(payload, delivery_id), headers=headers,
                             timeout=config.WEBHOOK_TIMEOUT_SECONDS)
    if response.status_code >= 400:
        # Do not include the response body: downstream services may echo recipe data
        # or other sensitive payload content in error responses.
        raise RuntimeError(f"Webhook returned HTTP {response.status_code}")
    return response.status_code