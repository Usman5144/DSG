#!/usr/bin/env python3
"""Read frozen predictions only. No generation, neural scoring, refits, or writes to source."""
import argparse, hashlib, io, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

SHA = "8a5574fec3e5b823616936eea10b903880867950cbdabe90ac6850f035458c56"
SEED = 20261218
B = 2000
KEY = ["reader", "response_id", "task_id", "dataset", "generator", "correct"]
REF = "learned_flat"

def verify(path):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SHA, "Wrong archive bytes"
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None, "CRC error"
        m = json.loads(z.read("consolidation_manifest.json"))
        for n, h in m["files"].items():
            assert hashlib.sha256(z.read(n)).hexdigest() == h, n
        df = pd.read_csv(io.BytesIO(z.read("heldout_predictions.csv")))
    assert len(m["files"]) == 18
    assert len(df) == 7774 and not df.duplicated(["reader", "response_id"]).any()
    assert set(df.reader) == {"reader1", "reader2"}
    assert set(df.correct) == {0, 1}
    assert set(df.groupby("reader").size()) == {3887}
    assert set(df.groupby("reader").task_id.nunique()) == {400}
    assert set(df.groupby("reader").generator.nunique()) == {10}
    assert len(df[["response_id","task_id","dataset","generator"]].drop_duplicates()) == 3887
    metrics = [x for x in df if x not in KEY]
    assert len(metrics) == 23 and np.isfinite(df[metrics]).all().all()
    assert ((df[metrics] >= 0) & (df[metrics] <= 1)).all().all()
    return df, metrics, m

def concordance(pos, neg):
    """Correct-vs-incorrect pair concordance; exact ties receive half credit."""
    d = np.asarray(pos)[:,None] - np.asarray(neg)[None,:]
    return float((d > 0).sum() + 0.5*(d == 0).sum()), int(d.size)

def test():
    assert concordance([.5,.7], [.5,.6]) == (2.5,4)
    assert concordance([.1],[.9]) == (0,1)
    assert concordance([.9],[.1]) == (1,1)
    print("PASS synthetic concordance tests")

def diagnostic(df, metrics):
    results, stability = [], []
    for reader in sorted(df.reader.unique()):
        d = df[df.reader == reader]
        for domain in ("all","fever","scifact"):
            g=d if domain=="all" else d[d.dataset==domain]
            tasks=list(g.groupby("task_id",sort=True))
            counts=np.zeros(len(tasks),dtype=int)
            wins=np.zeros((len(tasks),len(metrics)))
            for j, (_, t) in enumerate(tasks):
                p, n = t[t.correct==1], t[t.correct==0]
                for k, metric in enumerate(metrics):
                    wins[j,k], counts[j] = concordance(p[metric],n[metric])
            eligible=counts>0
            assert eligible.any()
            # Resample from all observed task clusters (including tasks without discordance).
            rng=np.random.default_rng(SEED)
            ids=rng.integers(0,len(tasks),size=(B,len(tasks)))
            boot_counts=counts[ids].sum(axis=1)
            valid=boot_counts>0
            boot_wins=wins[ids].sum(axis=1)
            boot=np.divide(boot_wins[valid],boot_counts[valid,None])
            reference=metrics.index(REF)
            for k, metric in enumerate(metrics):
                pooled=roc_auc_score(g.correct,g[metric])
                within=wins[:,k].sum()/counts.sum()
                total_pairs=int(g.correct.sum())*int((g.correct==0).sum())
                # AUC = weighted same-task and different-task positive-negative concordance.
                across=(pooled*total_pairs-wins[:,k].sum())/(total_pairs-counts.sum())
                delta=within-wins[:,reference].sum()/counts.sum()
                lo,hi=np.percentile(boot[:,k], [2.5,97.5])
                dlo,dhi=np.percentile(boot[:,k]-boot[:,reference],[2.5,97.5])
                results.append(dict(reader=reader,dataset=domain,metric=metric,rows=len(g),
                    positive=int(g.correct.sum()),tasks=len(tasks),mixed_outcome_tasks=int(eligible.sum()),
                    within_task_pairs=int(counts.sum()),all_pos_neg_pairs=total_pairs,
                    pooled_auc=pooled,same_task_pair_auc=within,
                    same_task_auc_macro=float((wins[eligible,k]/counts[eligible]).mean()),
                    different_task_pair_auc=across,delta_same_task_vs_flat=delta,
                    same_task_ci95_low=lo,same_task_ci95_high=hi,delta_ci95_low=dlo,
                    delta_ci95_high=dhi,valid_bootstrap=int(valid.sum())))
            for a,b in [("learned_dsg","learned_flat"),("learned_dsg","learned_naive_union"),("dsg_soft","naive_route_union")]:
                v=(g[a]-g[b]).abs()
                stability.append(dict(reader=reader,dataset=domain,score_a=a,score_b=b,n=len(g),
                    spearman=float(spearmanr(g[a],g[b]).statistic),mean_abs_prob_delta=float(v.mean()),
                    median_abs_prob_delta=float(v.median()),p95_abs_prob_delta=float(v.quantile(.95)),
                    max_abs_prob_delta=float(v.max()),count_abs_delta_gt_0_01=int((v>.01).sum()),
                    classification_disagreements_at_half=int(((g[a]>=.5)!=(g[b]>=.5)).sum())))
    return pd.DataFrame(results),pd.DataFrame(stability)

def main():
    p=argparse.ArgumentParser();p.add_argument("--archive",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args(); test();df,metrics,m=verify(a.archive)
    if a.out.exists() and any(a.out.iterdir()): raise SystemExit("Refusing to overwrite nonempty output")
    a.out.mkdir(parents=True,exist_ok=True)
    r,s=diagnostic(df,metrics)
    r.to_csv(a.out/"within_task_concordance.csv",index=False)
    s.to_csv(a.out/"prediction_similarity.csv",index=False)
    wide=df.pivot(index=["response_id","task_id","dataset","generator"],columns="reader",values="correct").reset_index()
    c=wide.groupby(["reader1","reader2"]).size().rename("n").reset_index()
    c.to_csv(a.out/"reader_agreement.csv",index=False)
    report={"archive_sha256":SHA,"archive_files_verified":18,"archive_crc":"PASS",
            "code_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "seed":SEED,"bootstrap_draws":B,"protocol":"post-hoc descriptive, nominal 95% paired task-cluster CIs; no multiplicity correction; fixed original predictions; no claims of confirmatory significance",
            "scores":"saved calibrated probabilities; not raw unit scores; compare correctness ranking, not physical graph overlap",
            "within_task":"only positive-v-negative natural response pairs for the same task; ties half; pair-weighted primary diagnostic, unweighted mixed-task macro also reported; different generators can still differ systematically",
            "numpy":np.__version__,"pandas":pd.__version__}
    (a.out/"diagnostic_manifest.json").write_text(json.dumps(report,indent=2)+"\n")
    print("PASS archive SHA, CRC, 18 file SHA256, 3887 responses / reader, 400 tasks, 10 generators")
    print(r[(r.dataset=="all")&r.metric.isin(["word_count","sentence_nli_precision","cfr","dsg_soft","learned_flat","learned_naive_union","learned_dsg"])][["reader","metric","mixed_outcome_tasks","within_task_pairs","pooled_auc","same_task_pair_auc","same_task_auc_macro","delta_same_task_vs_flat","delta_ci95_low","delta_ci95_high"]].to_string(index=False))
    print(s[s.dataset=="all"].to_string(index=False))
    print(c.to_string(index=False))
if __name__=="__main__": main()
