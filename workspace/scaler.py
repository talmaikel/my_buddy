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
    to_g = {
        'lb': 453.592,
    }

    for ingredient in ingredients:
        quantity = ingredient['quantity'] * scaling_factor
        unit = ingredient['unit']

        if metric and unit in to_ml:
            quantity *= to_ml[unit]
            unit = 'ml'
        elif metric and unit in to_g:
            quantity *= to_g[unit]
            unit = 'g'

        quantity = round(quantity, 2)
        if float(quantity).is_integer():
            quantity = int(quantity)

        scaled = {
            'name': ingredient['name'],
            'quantity': quantity,
            'unit': unit
        }
        if 'note' in ingredient:
            scaled['note'] = ingredient['note']
        scaled_ingredients.append(scaled)

    return scaled_ingredients
