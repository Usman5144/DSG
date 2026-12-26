import importlib.util
from pathlib import Path
import random
import unittest
from dsg import exact_dsg

spec = importlib.util.spec_from_file_location("original_core", Path(__file__).resolve().parents[1] / "experiments/main/core.py")
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)

class OriginalEquivalence(unittest.TestCase):
    def test_random_nonempty_routes(self):
        rng = random.Random(43)
        for _ in range(200):
            units = list("ABCDE")
            routes = [rng.sample(units, rng.randint(1,5)) for _ in range(rng.randint(1,7))]
            p = {u:rng.random() for u in units}
            self.assertAlmostEqual(core.union_prob(routes,p), exact_dsg(routes,p), places=12)
