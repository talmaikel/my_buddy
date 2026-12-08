import json
import sys
import argparse

def load_recipe(file_path):
    with open(file_path, 'r') as file:
        return json.load(file)

def scale_ingredients(ingredients, original_servings, target_servings, metric=False):
    scaling_factor = target_servings / original_servings
    scaled_ingredients = []
    
    to_ml = {
        'tbsp': 15,
        'tbs': 15,
        'tsp': 5,
        'cup': 240,
        'oz': 29.5735,
        'pt': 473.176,
        'qt': 946.353,
    }

    for ingredient in ingredients:
        quantity = ingredient['quantity'] * scaling_factor
        unit = ingredient['unit']

        if metric and unit in to_ml:
            quantity *= to_ml[unit]
            unit = 'ml'

        quantity = round(quantity, 2)
        if float(quantity).is_integer():
            quantity = int(quantity)

        scaled_ingredients.append({
            'name': ingredient['name'],
            'quantity': quantity,
            'unit': unit
        })
    
    return scaled_ingredients

def print_recipe(recipe, servings, ingredients):
    print(f"Recipe: {recipe['name']}")
    print(f"Servings: {servings}")
    print("Ingredients:")
    for ingredient in ingredients:
        print(f"- {ingredient['quantity']} {ingredient['unit']} {ingredient['name']}")
    print(f"Total ingredients: {len(ingredients)}")

def main():
    parser = argparse.ArgumentParser(description='Scale a recipe.')
    parser.add_argument('recipe_file', help='Path to the recipe JSON file')
    parser.add_argument('--servings', type=int, default=None, help='Number of servings to scale to')
    parser.add_argument('--metric', action='store_true', help='Convert measurements to metric (ml)')
    parser.add_argument('--sort', action='store_true', help='Sort ingredients alphabetically by name')
    parser.add_argument('--count', action='store_true', help='Print only the number of ingredients')
    
    args = parser.parse_args()
    
    recipe = load_recipe(args.recipe_file)
    
    original_servings = recipe['servings']
    target_servings = args.servings if args.servings is not None else original_servings

    if args.sort:
        recipe['ingredients'].sort(key=lambda x: x['name'])
    
    scaled_ingredients = scale_ingredients(recipe['ingredients'], original_servings, target_servings, args.metric)
    
    if args.count:
        print(len(scaled_ingredients))
    else:
        print_recipe(recipe, target_servings, scaled_ingredients)

if __name__ == '__main__':
    main()
