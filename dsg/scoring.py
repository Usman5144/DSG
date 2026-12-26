"""Reference implementation reconstructed from the manuscript's recurrence.

Each route is a set of required evidence units. Units are independent Bernoulli
variables, but completion events of overlapping routes need not be independent.
This implementation consumes already estimated retention probabilities.
"""
from functools import lru_cache
from math import isfinite, prod
from collections import Counter


def canonical_routes(routes):
    """Deduplicate routes and remove strict supersets."""
    unique = frozenset(frozenset(route) for route in routes)
    return frozenset(r for r in unique if not any(s < r for s in unique))


def _validate(routes, probabilities):
    values = {}
    for route in routes:
        for unit in route:
            p = float(probabilities[unit])
            if not isfinite(p) or not 0 <= p <= 1:
                raise ValueError(f"Invalid retention probability for unit {unit!r}")
            values[unit] = p
    return values


def exact_dsg(routes, probabilities):
    """P(at least one complete route), using exact weighted model counting."""
    routes = canonical_routes(routes)
    p = _validate(routes, probabilities)

    @lru_cache(maxsize=None)
    def visit(family):
        if not family:
            return 0.0
        if frozenset() in family:
            return 1.0
        counts = Counter(u for route in family for u in route)
        u = max(counts, key=lambda v: (counts[v], repr(v)))
        retained = canonical_routes(r - {u} for r in family)
        omitted = frozenset(r for r in family if u not in r)
        return p[u] * visit(retained) + (1 - p[u]) * visit(omitted)

    return visit(routes)


def independent_union(routes, probabilities):
    """Route-independent approximation, on the same canonical routes."""
    routes = canonical_routes(routes)
    p = _validate(routes, probabilities)
    return 1 - prod(1 - prod(p[u] for u in route) for route in routes)
