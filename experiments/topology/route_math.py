"""New topology diagnostics from existing unit marginals. No neural scoring.
Input normalization must be mapped to the verified task/result JSONL schema before use."""
import itertools, math
from statistics import mean

def minimal_routes(routes):
    raw={frozenset(r) for r in routes}
    if not raw or any(not r for r in raw): raise ValueError("Nonempty routes required")
    return sorted([r for r in raw if not any(s<r for s in raw)],key=lambda s:tuple(sorted(s)))

def summarize(routes,p):
    routes=minimal_routes(routes)
    units=sorted(set.union(*(set(r) for r in routes)))
    if len(units)>12 or len(routes)>12: raise ValueError("Outside frozen study limits")
    if set(units)-set(p): raise ValueError("Missing marginal")
    if any(not math.isfinite(p[u]) or not 0<=p[u]<=1 for u in units):
        raise ValueError("Invalid probability")
    exact=0.
    for bits in itertools.product((0,1),repeat=len(units)):
        active={u for u,b in zip(units,bits) if b}
        if any(r<=active for r in routes):
            exact+=math.prod(p[u] if b else 1-p[u] for u,b in zip(units,bits))
    scores=[math.prod(p[u] for u in r) for r in routes]
    naive=1-math.prod(1-x for x in scores)
    pairs=list(itertools.combinations(routes,2))
    j=[len(a&b)/len(a|b) for a,b in pairs]
    # For independent Bernoulli unit events, monotone route events are positively associated;
    # max route probability <= union <= independent-route approximation.
    if not max(scores)-1e-10 <= exact <= naive+1e-10:
        raise AssertionError("Inconsistent union probability")
    return dict(units=len(units),routes=len(routes),min_route_size=min(map(len,routes)),
                max_route_size=max(map(len,routes)),
                shared_units=sum(sum(u in r for r in routes)>1 for u in units),
                overlapping_route_pairs=sum(bool(a&b) for a,b in pairs),
                max_jaccard=max(j,default=0.),mean_jaccard=mean(j) if j else 0.,
                max_route=max(scores),naive_union=naive,exact_union=exact,
                overlap_gap=max(0.,naive-exact))

if __name__=="__main__":
    p=dict(a=.5,b=.5,c=.5,d=.5)
    s=summarize([["a","b"],["a","c"]],p)
    assert abs(s["exact_union"]-.375)<1e-12 and abs(s["naive_union"]-.4375)<1e-12
    s=summarize([["a","b"],["c","d"]],p)
    assert abs(s["exact_union"]-.4375)<1e-12 and s["overlap_gap"]<1e-12
    s=summarize([["a"],["a","b"],["a"]],p)
    assert s["routes"]==1 and s["exact_union"]==.5 and s["overlap_gap"]==0.
    assert summarize([["a","b"],["a","c"]],dict(a=1,b=1,c=0))["exact_union"]==1
    print("PASS four illustrative topology tests. No study rows accessed.")
