"""itc-recipe-fetch entry point (deploy with --function fetch_recipes)."""
import functions_framework


@functions_framework.http
def fetch_recipes(request):
    from recipe_fetch import handler
    return handler.handle(request)
