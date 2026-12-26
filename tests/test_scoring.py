import itertools
import json
import math
from pathlib import Path
import unittest
from dsg import exact_dsg, independent_union, canonical_routes


def enumerate_event(routes, p):
    units = tuple(sorted(set().union(*routes))) if routes else ()
    total = 0.0
    for flags in itertools.product((0, 1), repeat=len(units)):
        active = {u for u, flag in zip(units, flags) if flag}
        if any(set(r) <= active for r in routes):
            total += math.prod(p[u] if flag else 1-p[u] for u, flag in zip(units, flags))
    return total


class TestDSG(unittest.TestCase):
    def test_overlap(self):
        p = {'a': .5, 'b': .6, 'c': .7}
        r = [('a', 'b'), ('a', 'c')]
        self.assertAlmostEqual(exact_dsg(r, p), .5*(.6+.7-.6*.7))
        self.assertAlmostEqual(independent_union(r,p)-exact_dsg(r,p), .5*.5*.6*.7)

    def test_disjoint(self):
        r = [(0,1),(2,3)]
        p = [.4,.7,.8,.9]
        self.assertAlmostEqual(exact_dsg(r,p), independent_union(r,p))

    def test_canonicalization(self):
        r = [(0,1),(0,1),(0,1,2)]
        self.assertEqual(canonical_routes(r), frozenset({frozenset({0,1})}))
        self.assertAlmostEqual(exact_dsg(r,[.4,.7,.8]),.28)

    def test_edge_cases(self):
        self.assertEqual(exact_dsg([],{}),0)
        self.assertEqual(exact_dsg([[]],{}),1)
        self.assertEqual(exact_dsg([[0]],[0]),0)
        self.assertEqual(exact_dsg([[0]],[1]),1)
        with self.assertRaises(ValueError):
            exact_dsg([[0]],[float('nan')])

    def test_archived_extracts(self):
        # Exhaustively enumerate the observed, small, de-identified route families.
        observations = json.loads((Path(__file__).resolve().parents[1] /
                        'analysis/frozen/extracts.json').read_text())
        self.assertEqual(len(observations),600)
        for _,_,_,p,_,routes in observations:
            self.assertAlmostEqual(exact_dsg(routes,p), enumerate_event(routes,p), places=10)
            self.assertLessEqual(exact_dsg(routes,p), independent_union(routes,p) + 1e-10)


if __name__ == '__main__':
    unittest.main()
