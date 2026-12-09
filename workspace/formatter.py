def print_recipe(recipe, servings, ingredients):
    print(f"Recipe: {recipe['name']}")
    print(f"Servings: {servings}")
    print("Ingredients:")
    for ingredient in ingredients:
        print(f"- {ingredient['quantity']} {ingredient['unit']} {ingredient['name']}")
    print(f"Total ingredients: {len(ingredients)}")
