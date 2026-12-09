"""Explainability for the linear model (word + char TF-IDF → LinearSVC).

The decision score of a linear model is exactly
    score_k(x) = intercept_k + Σ_f  x_f · coef_kf
so each feature's contribution is x_f · coef_kf. To show *words*, every
feature contribution is shared among the words of the poem that produced it:
  * word uni/bigram  → split equally between its words
  * char_wb n-gram   → split between the words that contain it, in proportion
                       to how many times each word generates it.
The word contributions therefore still sum exactly to score − intercept.
"""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from .config import EMOTIONS
from .modeling import linear_svc


def _parts(pipe):
    ct = pipe.named_steps["features"]
    return ct, ct.named_transformers_["word"], ct.named_transformers_["char"], linear_svc(pipe)


def top_features(pipe, n: int = 15) -> pd.DataFrame:
    """Global view: the n highest positive coefficients per emotion."""
    ct, wv, cv, svc = _parts(pipe)
    names = np.concatenate([["w:" + f for f in wv.get_feature_names_out()],
                            ["c:" + f for f in cv.get_feature_names_out()]])
    rows = []
    for k, e in enumerate(EMOTIONS):
        top = np.argsort(svc.coef_[k])[::-1][:n]
        rows += [{"emotion": e, "rank": r + 1, "feature": names[i][2:],
                  "type": "word" if names[i][0] == "w" else "char", "weight": svc.coef_[k, i]}
                 for r, i in enumerate(top)]
    return pd.DataFrame(rows)


def _char_wb_ngrams(word: str, lo: int, hi: int) -> Counter:
    """Same n-grams as sklearn's analyzer='char_wb' for one word."""
    w, out = f" {word} ", Counter()
    for n in range(lo, hi + 1):
        offset = 0
        out[w[offset:offset + n]] += 1
        while offset + n < len(w):
            offset += 1
            out[w[offset:offset + n]] += 1
        if offset == 0:
            break
    return out


def word_contributions(pipe, row: dict, class_idx: int) -> dict:
    """row: dict with text_clean / text_nostop (e.g. from prepare_text).
    Returns score, intercept and the contribution of each word type
    (summed over its occurrences)."""
    ct, wv, cv, svc = _parts(pipe)
    X = ct.transform(pd.DataFrame([row])).tocsr()
    coef, b = svc.coef_[class_idx], svc.intercept_[class_idx]
    n_word = len(wv.vocabulary_)
    word_names, char_names = wv.get_feature_names_out(), cv.get_feature_names_out()

    freq = Counter(row["text_clean"].split())
    lo, hi = cv.ngram_range
    grams = {w: _char_wb_ngrams(w, lo, hi) for w in freq}
    contrib = defaultdict(float)
    for j, x in zip(X.indices, X.data):
        c = x * coef[j]
        if j < n_word:
            toks = word_names[j].split()
            for t in toks:
                contrib[t] += c / len(toks)
        else:
            g = char_names[j - n_word]
            owners = {w: grams[w][g] * freq[w] for w in grams if grams[w][g]}
            tot = sum(owners.values())
            for w, k in owners.items():
                contrib[w] += c * k / tot
    score = float((X @ coef)[0] + b)
    return {"score": score, "intercept": float(b), "contrib": dict(contrib)}


def token_contributions(pipe, row: dict, class_idx: int) -> list[tuple[str, float]]:
    """Per token of text_clean, in reading order (word-type total / occurrences)."""
    res = word_contributions(pipe, row, class_idx)
    toks = row["text_clean"].split()
    freq = Counter(toks)
    return [(t, res["contrib"].get(t, 0.0) / freq[t]) for t in toks]
