"""
Vertex AI Search: find candidate recipes in the datastore.
Returns each recipe's structData as a plain dict (same shape as recipes_corrected.jsonl).
"""
from itertools import islice

from google.api_core.client_options import ClientOptions
from google.cloud import discoveryengine_v1 as discoveryengine
from google.protobuf.json_format import MessageToDict

from shared import config

_client = None


def _get_client():
    global _client
    if _client is None:
        options = None
        if config.SEARCH_LOCATION != "global":
            options = ClientOptions(
                api_endpoint=f"{config.SEARCH_LOCATION}-discoveryengine.googleapis.com"
            )
        _client = discoveryengine.SearchServiceClient(client_options=options)
    return _client


def warm_up():
    """Create the client (and its connection) early so the first search is not slower."""
    try:
        _get_client()
    except Exception:
        pass


def search_recipes(query, limit):
    """Return up to `limit` recipes (structData dicts), most relevant first."""
    request = discoveryengine.SearchRequest(
        serving_config=config.SERVING_CONFIG,
        query=query,
        page_size=limit,
    )
    results = _get_client().search(request)

    recipes = []
    for result in islice(results, limit):
        document = MessageToDict(result.document._pb)
        recipe = document.get("structData")
        if recipe:
            recipes.append(recipe)
    return recipes
