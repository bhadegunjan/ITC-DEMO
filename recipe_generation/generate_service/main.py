"""itc-recipe-generate entry point (deploy with --function generate_recipes)."""
import functions_framework


@functions_framework.http
def generate_recipes(request):
    from recipe_generate import handler
    return handler.handle(request)
