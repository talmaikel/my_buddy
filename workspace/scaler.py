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
