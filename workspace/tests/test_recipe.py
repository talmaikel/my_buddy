"""Unit tests for recipe.py. Run from inside workspace/: python -m pytest -q"""

import json
import sys

import pytest

import recipe

# A copy of samples/shakshuka.json (the workspace does not depend on files outside it).
SHAKSHUKA = {
    "name": "Shakshuka",
    "servings": 4,
    "ingredients": [
        {"name": "eggs", "quantity": 6, "unit": "piece"},
        {"name": "crushed tomatoes", "quantity": 800, "unit": "g"},
        {"name": "onion", "quantity": 1, "unit": "piece"},
        {"name": "olive oil", "quantity": 2, "unit": "tbsp"},
        {"name": "sweet paprika", "quantity": 1, "unit": "tsp"},
        {"name": "cumin", "quantity": 0.5, "unit": "tsp"},
    ],
}


@pytest.fixture
def run(tmp_path, monkeypatch, capsys):
    """Run the program on the shakshuka recipe with the given options and return its output lines."""
    path = tmp_path / "shakshuka.json"
    path.write_text(json.dumps(SHAKSHUKA))

    def run_with(*options):
        monkeypatch.setattr(sys, "argv", ["recipe.py", str(path), *options])
        recipe.main()
        return capsys.readouterr().out.splitlines()

    return run_with


def ingredient_lines(output):
    return [line for line in output if line.startswith("- ")]


def test_default_servings_keep_original_quantities(run):
    output = run()
    assert output[:3] == ["Recipe: Shakshuka", "Servings: 4", "Ingredients:"]
    assert ingredient_lines(output) == [
        "- 6 piece eggs",
        "- 800 g crushed tomatoes",
        "- 1 piece onion",
        "- 2 tbsp olive oil",
        "- 1 tsp sweet paprika",
        "- 0.5 tsp cumin",
    ]


def test_more_servings_scale_quantities_up(run):
    output = run("--servings", "8")
    assert "Servings: 8" in output
    assert "- 12 piece eggs" in output
    assert "- 1600 g crushed tomatoes" in output


def test_fewer_servings_scale_quantities_down(run):
    output = run("--servings", "2")
    assert "- 3 piece eggs" in output
    assert "- 0.25 tsp cumin" in output


def test_metric_converts_tbsp_to_15_ml(run):
    assert "- 30 ml olive oil" in run("--metric")


def test_metric_converts_tsp_to_5_ml(run):
    output = run("--metric")
    assert "- 5 ml sweet paprika" in output
    assert "- 2.5 ml cumin" in output


def test_metric_converts_after_scaling(run):
    assert "- 60 ml olive oil" in run("--servings", "8", "--metric")


def test_metric_leaves_other_units_unchanged(run):
    output = run("--metric")
    assert "- 6 piece eggs" in output
    assert "- 800 g crushed tomatoes" in output


def test_quantities_are_rounded_to_two_decimals():
    flour = [{"name": "flour", "quantity": 1, "unit": "cup"}]
    [scaled] = recipe.scale_ingredients(flour, original_servings=3, target_servings=1)
    assert scaled["quantity"] == 0.33


def test_whole_numbers_are_printed_without_decimal_point(run):
    # 6 eggs * 2/4 is the float 3.0 before formatting.
    output = run("--servings", "2")
    assert "- 3 piece eggs" in output
    assert not any(".0 " in line for line in output)


def test_sort_orders_ingredients_by_name(run):
    names = [line.split(" ", 3)[3] for line in ingredient_lines(run("--sort"))]
    assert names == ["crushed tomatoes", "cumin", "eggs", "olive oil", "onion", "sweet paprika"]


def test_total_ingredients_is_printed_last(run):
    assert run()[-1] == "Total ingredients: 6"


def test_count_prints_only_the_number_of_ingredients(run):
    assert run("--count") == ["6"]
