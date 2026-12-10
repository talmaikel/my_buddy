def print_recipe(recipe, servings, ingredients):
    print(f"Recipe: {recipe['name']}")
    print(f"Servings: {servings}")
    print("Ingredients:")
    for ingredient in ingredients:        
        note = f" ({ingredient['note']})" if 'note' in ingredient else ''
        print(f"- {ingredient['quantity']} {ingredient['unit']} {ingredient['name']}{note}")
    print(f"Total ingredients: {len(ingredients)}")
