"""Recalculate exploratory, paired comparisons from saved model outputs. Python 3.11+."""
import csv
import gzip
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE if (HERE / "predictions.csv.gz").exists() else HERE.parent / "MonTree-50k-epoch5/targeted/evaluation"
SOURCE = ROOT / "predictions.csv.gz"
SHA = "573a9dcbe2f147142ce0558a314905ecb6cdeb6a0e2f2d64a000c3c988016e45"
with SOURCE.open("rb") as f:
    assert hashlib.file_digest(f, "sha256").hexdigest() == SHA


def margin(row, which="baseline"):
    return float(row[which + "_logit1"]) - float(row[which + "_logit0"])


def pairs():
    models = {"xlmr": {}, "mbert": {}}
    with gzip.open(SOURCE, "rt", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            k = r["split"], r["dataset"], r["id"]
            model = models[r["model"]]
            assert k not in model
            for fold in ("baseline", "candidate"):
                assert math.isfinite(margin(r, fold))
                assert int(r[fold + "_prediction"]) == (margin(r, fold) > 0)
            model[k] = r
    assert models["xlmr"].keys() == models["mbert"].keys()
    for (split, corpus, ident), x in models["xlmr"].items():
        m = models["mbert"][split, corpus, ident]
        assert all(x[field] == m[field] for field in
                   ("label", "pair_sha256", "source_id", "shares_training_sentence", "matches_training_pair"))
        a, b = margin(x), margin(m)
        yield dict(split=split, dataset=corpus, id=ident, pair_sha256=x["pair_sha256"],
                   label=int(x["label"]), unseen=int(x["shares_training_sentence"] == "0"),
                   xlmr_margin=a, mbert_margin=b, mean_margin=(a+b)/2,
                   xlmr=int(a>0), mbert=int(b>0), xlmr_extra=int(margin(x,"candidate")>0),
                   mean_logits=int(a+b>0))


def tune(dev):
    # Evaluate every decision boundary on validation only. Ties prefer proximity to zero.
    assert all(r["split"] == "validation" and r["dataset"] == "paws" for r in dev)
    steps = Counter()
    correct = sum(r["label"] for r in dev)
    for r in dev:
        steps[r["xlmr_margin"]] += 1 - 2*r["label"]
    candidates = [(correct, math.nextafter(min(steps), -math.inf)),
                  (sum(r["xlmr"] == r["label"] for r in dev), 0.)]
    for t in sorted(steps):
        correct += steps[t]
        candidates.append((correct,t))
    return max(candidates, key=lambda p:(p[0],-abs(p[1])))[1]


def exact(w, l):
    n, k = w + l, min(w,l)
    if not n:
        return 1.
    term = tail = math.comb(n,k)
    for i in range(k,0,-1):
        term = term * i // (n-i+1)
        tail += term
    return min(1., 2 * tail / (1 << n))


def summarize(rows, title, method):
    n = len(rows)
    by = Counter((r["label"],r[method]) for r in rows)
    tn, fp, fn, tp = (by[k] for k in [(0,0),(0,1),(1,0),(1,1)])
    fixed = sum(r["xlmr"] != r["label"] == r[method] for r in rows)
    lost = sum(r["xlmr"] == r["label"] != r[method] for r in rows)
    assert tp+tn == sum(r["xlmr"]==r["label"] for r in rows)+fixed-lost
    return dict(group=title, method=method, pairs=n, correct=tp+tn, acc_pct=round(100*(tp+tn)/n,6),
                delta_pp=round(100*(fixed-lost)/n,6), tn=tn,fp=fp,fn=fn,tp=tp,
                fpr_pct=round(100*fp/(tn+fp),6),fnr_pct=round(100*fn/(tp+fn),6),
                fixed_vs_xlmr=fixed, lost_vs_xlmr=lost,
                mcnemar_exact_unadjusted=("" if method=="xlmr" or
                     (title=="PAWS_dev" and method=="xlmr_dev_cut") else f"{exact(fixed,lost):.12g}"))


def write_csv(name, rows):
    with (HERE / name).open("w",encoding="utf-8-sig",newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


all_rows = list(pairs())
dev = [r for r in all_rows if r["split"]=="validation"]
test = [r for r in all_rows if r["split"]=="test"]
assert len(dev)==7149 and len(test)==19000 and len(all_rows)==26149
assert {r["pair_sha256"] for r in dev}.isdisjoint(r["pair_sha256"] for r in test)
threshold = tune(dev)
for r in all_rows:
    r["xlmr_dev_cut"] = int(r["xlmr_margin"]>threshold)
groups = {"all_test":test, "PAWS_dev":dev}
groups.update({k:[r for r in test if r["dataset"]==k] for k in ("paws","mn60k","montree")})
groups["unseen_subset"] = [r for r in test if r["unseen"]]
assert list(map(len,groups.values()))==[19000,7149,8000,6000,5000,9127]
methods = ["xlmr","mbert","xlmr_extra","xlmr_dev_cut","mean_logits"]
summary=[summarize(s,k,m) for k,s in groups.items() for m in methods]
assert [r["correct"] for r in summary[:5]]==[17122,17009,16880,17098,17307]
write_csv("scores.csv",summary)
write_csv("paired_decisions.csv",all_rows)
meta=dict(input_sha256=SHA, threshold_from_paws_dev=threshold, zero_margin_decision=0,
          ensemble="Equal mean of the two original 5-epoch logit vectors, then argmax",
          ties={k:sum(r["mean_margin"]==0 for r in s) for k,s in groups.items()},
          unique_ordered_test_pair_hashes=len({r["pair_sha256"] for r in test}),
          note="Exploratory. All test groups are drawn from the same 19,000 benchmark rows.")
(HERE / "rules.json").write_text(json.dumps(meta,indent=2)+"\n", encoding="utf8")
for r in summary:
    if r["method"] == "mean_logits" or r["group"]=="all_test":
        print(r["group"],r["method"],r["correct"],r["acc_pct"],r["fixed_vs_xlmr"],r["lost_vs_xlmr"])
