"""Acceptance test of the demo program, run from outside the workspace.

    python -m pytest -q acceptance
    MY_BUDDY_PROGRAM_DIR=/path/to/program python -m pytest -q acceptance
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

PROGRAM_DIR = Path(os.getenv("MY_BUDDY_PROGRAM_DIR") or Path(__file__).resolve().parent / ".." / "workspace").resolve()

PANCAKES = {
    "name": "Pancakes",
    "servings": 4,
    "ingredients": [
        {"name": "flour", "quantity": 3, "unit": "lb", "note": "sifted"},
        {"name": "butter", "quantity": 2, "unit": "tbsp", "note": "melted"},
        {"name": "eggs", "quantity": 2, "unit": "piece"},
    ],
}


@pytest.fixture
def recipe_file(tmp_path):
    path = tmp_path / "pancakes.json"
    path.write_text(json.dumps(PANCAKES))
    return path


def ingredient_lines(recipe_file, *options):
    """Run the program as a user would and return the ingredient lines it prints."""
    result = subprocess.run(
        [sys.executable, "recipe.py", str(recipe_file), *options],
        cwd=PROGRAM_DIR, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    return [line for line in result.stdout.splitlines() if line.startswith("- ")]


def test_half_the_servings_in_metric(recipe_file):
    assert ingredient_lines(recipe_file, "--servings", "2", "--metric") == [
        "- 680.39 g flour (sifted)",
        "- 15 ml butter (melted)",
        "- 1 piece eggs",
    ]


def test_half_the_servings_in_original_units(recipe_file):
    assert ingredient_lines(recipe_file, "--servings", "2") == [
        "- 1.5 lb flour (sifted)",
        "- 1 tbsp butter (melted)",
        "- 1 piece eggs",
    ]
