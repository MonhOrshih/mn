"""Verify the class weights and a numerical example of weighted CE. No model needed."""
from pathlib import Path
from math import exp, log, isclose
import json

def loss_sum(batch, weights):
    loss = denom = 0.0
    for y, z0, z1 in batch:
        m = max(z0,z1)
        w = weights[y]
        loss += w * ((m - (z0,z1)[y]) + log(exp(z0-m) + exp(z1-m)))
        denom += w
    return loss, denom

models = json.loads((Path(__file__).resolve().parent.parent/'D07'/'actual_models.json').read_text('utf-8'))
example = [(0,1.6,-0.2), (1,0.9,-1.1), (1,0.6,0.7)]
for name in ['mbert','xlmr','gemma2']:
    record = models[name]['training']
    n = record['signature']['labels_0_1']
    weights = [sum(n)/(2*c) for c in n]
    if not all(isclose(w,z) for w,z in zip(weights,record['class_weights'])):
        raise ValueError(name)
    s, d = loss_sum(example,weights)
    parts = [loss_sum(b,weights) for b in (example[:1],example[1:])]
    if not isclose(s/d,sum(a for a,b in parts)/sum(b for a,b in parts)):
        raise ArithmeticError(name)
    print(name,'class coefficients:',weights,'illustrative loss:',s/d)
