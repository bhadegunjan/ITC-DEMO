"""
Vertex AI Search: retrieve candidate recipe documents from the configured datastore.
Returns each document's structData as a plain Python dictionary.
"""
from itertools import islice

from google.api_core.client_options import ClientOptions
from google.cloud import discoveryengine_v1 as discoveryengine
from google.protobuf.json_format import MessageToDict

from shared import config


_client = None

# Regional endpoint hostnames from Google's Discovery Engine API endpoint metadata.
# Confirm that the datastore itself was created in the matching location.
_SEARCH_ENDPOINTS = {
    "global": None,
    "us": "us-discoveryengine.googleapis.com",
    "eu": "eu-discoveryengine.googleapis.com",
    "in": "discoveryengine.in.rep.googleapis.com",
}


def _get_client():
    global _client

    if _client is None:
        location = config.SEARCH_LOCATION

        if location not in _SEARCH_ENDPOINTS:
            raise ValueError(
                f"Unsupported SEARCH_LOCATION '{location}'. "
                f"Configured locations: {', '.join(_SEARCH_ENDPOINTS)}"
            )

        endpoint = _SEARCH_ENDPOINTS[location]

        options = (
            ClientOptions(api_endpoint=endpoint)
            if endpoint
            else None
        )

        _client = discoveryengine.SearchServiceClient(
            client_options=options
        )

    return _client


def warm_up():
    """Create the client early; request-time search errors are handled by handler.py."""
    try:
        _get_client()
    except Exception:
        # Warm-up is best-effort. The actual search call will report failures.
        pass


def search_recipes(query, limit):
    """Return up to `limit` candidate recipes, ordered by Vertex AI Search relevance."""

    if (
        not isinstance(limit, int)
        or isinstance(limit, bool)
        or not 1 <= limit <= 100
    ):
        raise ValueError(
            "Search limit must be a whole number between 1 and 100."
        )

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

        if isinstance(recipe, dict):
            recipes.append(recipe)

    return recipes
