import argparse
from loader import load_recipe
from scaler import scale_ingredients
from formatter import print_recipe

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
