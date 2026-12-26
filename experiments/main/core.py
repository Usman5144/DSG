"""Frozen, dependency-light data selection and certificate metrics."""
import hashlib, json, itertools, math, re, functools, random
from pathlib import Path

def stable(x): return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False)
def digest(x): return hashlib.sha256(stable(x).encode()).hexdigest()
def filehash(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
def readlines(p):
    with open(p,encoding='utf8') as f:
        for l in f:
            if l.strip(): yield json.loads(l)
def write_json(p,x):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True); t=p.with_suffix(p.suffix+'.tmp'); t.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8');t.replace(p)
def write_jsonl(p,rows):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True); t=p.with_suffix(p.suffix+'.tmp')
    with t.open('w',encoding='utf8') as f:
        for r in rows: f.write(stable(r)+'\n')
    t.replace(p)
def minimize(routes):
    sets=sorted(set(frozenset(x) for x in routes if x),key=lambda s:(len(s),sorted(s)))
    out=[]
    for s in sets:
        if not any(t<=s for t in out): out.append(s)
    return [sorted(s) for s in out]
def pair_shape(routes):
    """Gold-structure eligibility, independent of any model/reader outputs."""
    routes=minimize(routes); u=sorted(set().union(*map(set,routes))) if routes else []
    if not 2<=len(routes)<=12 or not 2<=len(u)<=12: return False
    for r in routes:
        if len(r)>4: continue
        if any(not any(set(t)<=set(a) for t in routes) for a in itertools.combinations(u,len(r))): return True
    return False

def text_pair(routes,units):
    """Closest length equal-count pair; no downstream labels or model results used."""
    if not pair_shape(routes): return None
    u=sorted(set().union(*map(set,routes))); cand=[]
    for r in routes:
        if len(r)>4: continue
        n=sum(len(units[x].split()) for x in r)
        for a in itertools.combinations(u,len(r)):
            if any(set(t)<=set(a) for t in routes): continue
            m=sum(len(units[x].split()) for x in a)
            if min(m,n)==0 or max(m,n)/min(m,n)>1.5: continue
            cand.append((abs(m-n)/max(m,n),digest([r,a]),list(r),list(a)))
    if not cand: return None
    _,_,a,b=min(cand); return {'complete':a,'incomplete':b}

def union_prob(routes, probs):
    """Exact monotone DNF event probability under an explicit independence approximation."""
    routes=tuple(tuple(r) for r in minimize(routes))
    if not routes: return 0.
    if any(not math.isfinite(v) or v<0 or v>1 for v in probs.values()): raise ValueError('probability outside [0,1]')
    if not set().union(*map(set,routes))<=set(probs): raise ValueError('missing probability')
    @functools.lru_cache(None)
    def solve(rs):
        if not rs: return 0.
        if () in rs: return 1.
        counts={x:sum(x in r for r in rs) for r in rs for x in r}
        v=min(counts,key=lambda x:(-counts[x],x)); p=probs[v]
        on=[tuple(x for x in r if x!=v) for r in rs]
        off=[r for r in rs if v not in r]
        def norm(a): return ((),) if () in a else tuple(tuple(r) for r in minimize(a))
        return p*solve(norm(on))+(1-p)*solve(norm(off))
    return min(1.,max(0.,solve(routes)))

def structural(routes,p):
    rs=[list(r) for r in routes]; ps=list(p.values());
    if not ps or not rs: raise ValueError('empty evidence')
    products=[math.prod(p[x] for x in r) for r in rs]
    return {'cfr':sum(ps)/len(ps),'all_entail':int(all(v>=.5 for v in ps)),
            'hard_recall':sum(v>=.5 for v in ps)/len(ps),
            'fever_complete':int(any(all(p[x]>=.5 for x in r) for r in rs)),
            'max_route_mean':max(sum(p[x] for x in r)/len(r) for r in rs),
            'max_route_min':max(min(p[x] for x in r) for r in rs),
            'max_route_product':max(products),
            'naive_route_union':1-math.prod(1-q for q in products),
            'flat_product':math.prod(ps), 'dsg_soft':union_prob(rs,p),
            'min_p':min(ps),'max_p':max(ps),'n_units':len(ps),'n_routes':len(rs),
            'min_route_size':min(map(len,rs))}

def normalize_wiki(t):
    for a,b in {'-LRB-':'(','-RRB-':')','-LSB-':'[','-RSB-':']','-LCB-':'{','-RCB-':'}'}.items(): t=t.replace(a,b)
    return re.sub(r'\s+',' ',t).strip()
def passage(ids,units): return '\n'.join(units[x] for x in sorted(ids))
def task_record(dataset,split,ident,claim,label,routes,all_units,documents):
    routes=minimize(routes)
    if not routes: return None
    gold=sorted(set().union(*map(set,routes)))
    if not 1<=len(gold)<=12 or len(routes)>12 or any(x not in all_units or not all_units[x].strip() for x in gold): return None
    # Reject duplicate literal unit texts to prevent extractive coverage ambiguity.
    if len({all_units[x].casefold() for x in gold})!=len(gold): return None
    if sum(len(all_units[x].split()) for x in gold)>200 or len(claim.split())>60: return None
    units={x:all_units[x] for x in gold}; words=sum(len(v.split()) for v in units.values()); distractors=[]
    for x in sorted(set(all_units)-set(gold),key=lambda x:digest([ident,x])):
        t=all_units[x]
        if not t.strip() or t.casefold() in {v.casefold() for v in units.values()} or len(t.split())<4: continue
        if words+len(t.split())>240: continue
        units[x]=t; words+=len(t.split()); distractors.append(x)
        if len(distractors)==3: break
    return {'id':f'{dataset}:{ident}','dataset':dataset,'split':split,'claim':claim,'label':label,
            'routes':routes,'gold_ids':gold,'units':units,'documents':sorted(documents),
            'pair':text_pair(routes,units),'distractors':distractors}

def select_tasks(records,limit,pair_quota,used):
    """One claim per document across and within splits; no model-outcome selection."""
    result=[]; used=set(used); ids=set(); claims=set()
    def add(pool,n):
        for t in pool:
            if n<=0 or len(result)>=limit: break
            c=t['claim'].strip().casefold()
            if t['id'] in ids or c in claims or set(t['documents'])&used: continue
            result.append(t); ids.add(t['id']); claims.add(c);used.update(t['documents']);n-=1
    ranked=sorted(records,key=lambda t:digest(['DSG-FULL-v1',t['id']]))
    # Balance support/refute in pair stratum, then fill without replacing shortfalls by outcomes.
    for label in ('entailment','contradiction'):
        add((t for t in ranked if t['pair'] and t['label']==label),pair_quota//2)
    add((t for t in ranked if t['pair']),max(0,pair_quota-len(result)))
    for label in ('entailment','contradiction'):
        add((t for t in ranked if t['label']==label),max(0,limit//2-sum(t['label']==label for t in result)))
    add(ranked,limit-len(result));return result,used
