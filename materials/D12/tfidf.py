"""Character TF-IDF functions from the original D12 evaluation.

Use fit_idf(calibration_rows) for the 15 retained calibration rows, then
similarity(row, idf) for each retained row. Rows must have text1 and text2.
No corpus text or learned weights are included in this public package.
"""
import math
import unicodedata
from collections import Counter


def normalized(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def grams(text):
    text = normalized(text)
    return Counter(text[i:i+n] for n in (3,4,5) for i in range(len(text)-n+1))


def fit_idf(rows):
    df, count = Counter(), 0
    for row in rows:
        for key in ('text1','text2'):
            df.update(grams(row[key]).keys())
            count += 1
    return {gram:math.log((1+count)/(1+frequency))+1 for gram,frequency in sorted(df.items())}


def vector(text, idf):
    weights = {g:n*idf[g] for g,n in grams(text).items() if g in idf}
    norm = math.sqrt(sum(w*w for w in weights.values()))
    return {g:w/norm for g,w in weights.items()} if norm else {}


def similarity(row, idf):
    first, second = vector(row['text1'],idf), vector(row['text2'],idf)
    return max(0.0,min(1.0,sum(weight*second.get(gram,0.0) for gram,weight in first.items())))
