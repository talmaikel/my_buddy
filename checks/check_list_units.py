"""Check for the --list-units change used in `my_buddy compare`.

Run it from inside a copy of the workspace (compare does this). It runs recipe.py on the
shakshuka sample and checks the exact output, not only the exit code.
"""

import subprocess
import sys
from pathlib import Path

SAMPLE = Path(__file__).resolve().parent.parent / "samples" / "shakshuka.json"
EXPECTED = ["g", "piece", "tbsp", "tsp"]

result = subprocess.run(
    [sys.executable, "recipe.py", str(SAMPLE), "--list-units"],
    capture_output=True, text=True, timeout=10,
)
lines = result.stdout.split()
if result.returncode != 0 or lines != EXPECTED:
    print(f"expected {EXPECTED}, got {lines} (exit {result.returncode}) {result.stderr.strip()}")
    sys.exit(1)
print("ok: --list-units prints", " ".join(lines))
