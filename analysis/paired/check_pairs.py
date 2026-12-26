"""Recompute the manuscript's retrospective selection results from anonymous differences.
This script uses only pairs.json and evidence.json, never prompts or reader models.
"""
from pathlib import Path
import json
import numpy as np

root = Path(__file__).resolve().parent
d = json.loads((root / 'evidence.json').read_text())
pairs = json.loads((root / 'pairs.json').read_text())

def check(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-11)

def interval(x, samples):
    return [x.mean(), *np.quantile(x[samples].mean(axis=1), (0.025, 0.975))]

for panel, expected in [('main',210), ('struct',150)]:
    rows = pairs[panel]
    n = len(rows)
    assert n == expected
    rng = np.random.default_rng(20261220)
    ix = rng.integers(0, n, (2000, n))
    # Each row contains a complete and incomplete version of one claim.
    plus = np.array([r['yes'] for r in rows])
    minus = np.array([r['no'] for r in rows])
    assert set(np.unique(np.vstack((plus, minus)))) == {0,1}
    diffs = {k: np.array([r['diff'][k] for r in rows]) for k in rows[0]['diff']}
    preference = {k: (1+np.sign(v))/2 for k,v in diffs.items()}
    for k, scores in preference.items():
        stats = d['pair'][panel][k]
        check(interval(scores, ix), stats[:3])
        check(interval(preference['raw_dsg']-scores, ix), stats[3:6])
        assert int(sum(scores==1)) == stats[6]
        assert int(sum(scores==0.5)) == stats[7]
    for col, reader in enumerate(('reader1_correct','reader2_correct')):
        y, z = plus[:,col], minus[:,col]
        # Direct lookup in both branches, averaging tied decisions.
        acc = {k: np.where(v>0,y,np.where(v<0,z,(y+z)/2)) for k,v in diffs.items()}
        acc.update(random=(y+z)/2,annotated=y)
        stats = d['selectors'][panel][reader]
        for k, values in acc.items():
            check(interval(values,ix),stats[k]['acc'])
            for name, base in [('vs_uniform','random'),('vs_mean','raw_cfr'),('vs_max','raw_max_route')]:
                check(interval(values-acc[base],ix),stats[k][name])
            if k in diffs:
                check(0.5*np.sign(diffs[k])*(y-z),values-acc['random'])
        print(panel,reader,'paired gain, pp',round(100*(y-z).mean(),3))
        for k in ('raw_max_route','raw_dsg'):
            print(k,'accuracy and gain vs uniform, pp (95% interval)',
                  np.round(100*np.r_[acc[k].mean(),stats[k]['vs_uniform']],3))
    units = np.array([r['units'] for r in rows])
    masks = [np.sign(diffs['brief_words'])==q for q in (-1,0,1)] + [units==1,units>1]
    for j, mask in enumerate(masks):
        m = int(mask.sum())
        ids = rng.integers(0,m,(2000,m))
        part = d['length'][panel][j]
        assert m == part[0]
        for col in range(2):
            check(interval((plus-minus)[mask,col],ids),part[col+1])
print('PASS. All paired preferences, selector results, intervals and subgroups agree.')
