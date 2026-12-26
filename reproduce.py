"""Run offline checks using the frozen numeric inputs; no API calls or models."""
from pathlib import Path
import subprocess
import sys
root = Path(__file__).resolve().parent
for args in [
    [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
    [sys.executable, "analysis/paired/check_pairs.py"],
    [sys.executable, "analysis/frozen/check.py"],
]:
    subprocess.run(args, cwd=root, check=True)
subprocess.run([sys.executable, "-m", "unittest", "-v", "test_study"], cwd=root / "experiments" / "main", check=True)
print("PASS: original study tests, reference scorer, paired numeric checks and frozen predictor diagnostics.")
