"""
Firestore (database: webhookdb) - only AI-generated recipes are stored.

Collection `generated_recipes`, ONE document per batch of a request:
  first request                   -> generated_recipes/{request_id}
  "Generate more" round 2, 3, 4   -> generated_recipes/{request_id}-r2, -r3, -r4
Each document holds all AI recipes of that round (Response 2) plus:
  request_id:     the original request_id (same for every round)
  round:          1, 2, 3 or 4
  webhook_status: null   -> updated later by the webhook service
  created_at:     server timestamp
and the review fields, as columns of the document (updated later by the review process):
  is_active: true, status: "PENDING_APPROVAL", datastore_uploaded: false,
  approved_at: null, datastore_document_id: null
"""
from google.api_core.exceptions import AlreadyExists
from google.cloud import firestore

from shared import config

_db = None


def _get_db():
    global _db
    if _db is None:
        _db = firestore.Client(project=config.PROJECT_ID or None, database=config.FIRESTORE_DATABASE)
    return _db


def warm_up():
    _get_db()


def doc_id(request_id, round_no):
    """Document ID (also the Cloud Task name) for one round of a request."""
    return request_id if round_no == 1 else f"{request_id}-r{round_no}"


def _doc(document_id):
    return _get_db().collection(config.GENERATED_COLLECTION).document(document_id)


def recipes_exist(document_id):
    """True if this round's AI recipes are already saved (duplicate Cloud Task delivery)."""
    return _doc(document_id).get().exists


def _review_fields():
    """Review/approval fields stored on every batch document (new dict each time)."""
    return {
        "is_active": True,
        "status": "PENDING_APPROVAL",
        "datastore_uploaded": False,
        "approved_at": None,
        "datastore_document_id": None,
    }


def save_generated(document_id, ai_response):
    """
    Save all AI recipes of one round in one document.
    Returns False if the document already exists (nothing is overwritten).
    """
    try:
        _doc(document_id).create({
            **ai_response,
            **_review_fields(),
            "webhook_status": None,
            "created_at": firestore.SERVER_TIMESTAMP,
        })
        return True
    except AlreadyExists:
        return False