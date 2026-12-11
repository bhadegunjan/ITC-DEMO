"""
Entry points for the two Cloud Run services. The whole folder is deployed for both;
each entry point loads only its own service's code.

    itc-recipe-fetch     --function fetch_recipes      code in recipe_fetch/
    itc-recipe-generate  --function generate_recipes   code in recipe_generate/
    shared code (settings, logging, matching, responses, Cloud Tasks)  in shared/
"""
import functions_framework


@functions_framework.http
def fetch_recipes(request):
    from recipe_fetch import handler
    return handler.handle(request)


@functions_framework.http
def generate_recipes(request):
    from recipe_generate import handler
    return handler.handle(request)
