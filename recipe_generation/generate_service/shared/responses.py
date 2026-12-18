"""
Build every JSON response in the format of the request/response sheet.
"""
import uuid
from urllib.parse import quote


def _first(value):
    """Datastore stores some fields as one-item lists: ["Salli Boti"] -> "Salli Boti"."""
    if isinstance(value, list):
        return value[0] if value else ""
    return value or ""


def question(items):
    return f"{', '.join(items)} ingredients"


# ---------- Datastore recipes (Response 1) ----------

def thumbnail(recipe):
    """{url, alt} from thumbnailImage; spaces in the URL encoded; None if missing."""
    image = recipe.get("thumbnailImage") or {}
    url = (image.get("fileReference") or "").strip()
    if not url:
        return None
    alt = (image.get("alt") or "").strip() or _first(recipe.get("recipeTitle"))
    return {"url": quote(url, safe=":/?=&%()"), "alt": alt}


def recipe_id(recipe):
    return str(_first(recipe.get("pageUid")))


def datastore_recipe(recipe):
    """Only what the frontend needs to show the card: id, title, thumbnail."""
    return {
        "recipe_id": recipe_id(recipe),
        "recipeTitle": _first(recipe.get("recipeTitle")),
        "thumbnail": thumbnail(recipe),
    }


def datastore_response(request_id, items, matches, requested_count, round_no=1, next_source="datastore"):
    """
    Response 1. `next_source` tells the frontend where the NEXT "Generate more" goes:
      "datastore" - this batch was filled from the datastore; there may be more matches
      "llm"       - the datastore ran out; later batches come from the LLM only
    The frontend sends it back unchanged with the next "Generate more" request.
    """
    results = [datastore_recipe(r) for r in matches]
    return {
        "question": question(items),
        "request_id": request_id,
        "round": round_no,
        "Status": "complete" if len(results) >= requested_count else "partial",
        "Flag": "Existing-Datastore",
        "next_source": next_source,
        "requested_count": requested_count,
        "existing_count": len(results),
        "generated_count": 0,
        "total_count": len(results),
        "results": results,
    }


# ---------- AI recipes (Response 2) ----------

def ai_recipe(recipe):
    """Gemini's recipe -> sheet format, with a new ID like AI-3F9A21C4."""
    return {
        "recipe_id": f"AI-{uuid.uuid4().hex[:8].upper()}",
        "Title": recipe["title"],
        "Cooking Time": recipe["cooking_time"],
        "Diet": recipe["diet"],
        "Difficulty": recipe["difficulty"],
        "Ingredients": recipe["ingredients"],
        "Description": recipe["description"],
        "Instructions to Cook": recipe["instructions"],
        "thumbnail": None,
    }


def ai_response(request_id, items, recipes, requested_count, existing_count, round_no=1):
    """Response 2: all AI recipes of one round of one request, as stored in Firestore."""
    results = [ai_recipe(r) for r in recipes]
    return {
        "question": question(items),
        "request_id": request_id,
        "round": round_no,
        "Status": "completed" if existing_count + len(results) >= requested_count else "partial",
        "Flag": "AI-generated",
        "requested_count": requested_count,
        "existing_count": existing_count,
        "generated_count": len(results),
        "total_count": existing_count + len(results),
        "results": results,
    }


# ---------- Errors ----------

def invalid_request(request_id, message):
    return {
        "request_id": request_id,
        "status": "error",
        "error": {"code": "INVALID_REQUEST", "message": message},
    }
