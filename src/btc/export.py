"""Compact export of the main model (TF-IDF + logistic regression) for the project page.

The full model has tens of thousands of features x 26 classes, too much for a web page. So:

1. `fit_compact` keeps the N_FEATURES features with the largest absolute weight (in any class)
   in the full model and refits the same TF-IDF + logistic regression on that vocabulary only
   (training data only; the TF-IDF norm is then exact for the smaller vocabulary);
2. `export` writes its idf values and the class weights with |w| >= W_MIN, rounded to 2 digits.

The page re-implements the scikit-learn text analysers in JavaScript (site/scorer.js);
`score_compact` below is the same algorithm in Python. The pipeline reports how often the
compact model agrees with the full one, in distribution and on the shift set.
"""
from __future__ import annotations

import re
import unicodedata

import numpy as np

N_FEATURES = 2000
W_MIN = 0.3
_TOKEN = re.compile(r"(?u)\b\w\w+\b")
_WS = re.compile(r"\s\s+")


def preprocess(s: str) -> str:
    s = "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))
    return s.lower()


def word_ngrams(text: str, lo: int = 1, hi: int = 2) -> list[str]:
    toks = _TOKEN.findall(preprocess(text))
    out = []
    for n in range(lo, hi + 1):
        out += [" ".join(toks[i:i + n]) for i in range(len(toks) - n + 1)]
    return out


def char_wb_ngrams(text: str, lo: int = 3, hi: int = 5) -> list[str]:
    """Same as scikit-learn's analyzer='char_wb'."""
    text = _WS.sub(" ", preprocess(text))
    out = []
    for w in text.split():
        w = f" {w} "
        for n in range(lo, hi + 1):
            off = 0
            out.append(w[off:off + n])
            while off + n < len(w):
                off += 1
                out.append(w[off:off + n])
            if off == 0:
                break
    return out


def fit_compact(full, X, y, n_features: int = N_FEATURES):
    """Refit the main model on the n_features strongest features of the fitted full model."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import FeatureUnion

    from .models import LR_C, TextLinear, model_text

    blocks = dict(full.tfidf_.transformer_list)
    names = [("word", n) for n in blocks["word"].get_feature_names_out()] + \
            [("char", n) for n in blocks["char"].get_feature_names_out()]
    order = np.argsort(-np.abs(full.clf_.coef_).max(axis=0), kind="stable")[:n_features]
    keep = [names[j] for j in order]
    common = dict(lowercase=True, strip_accents="unicode", dtype=np.float64)
    m = TextLinear("lr")
    m.tfidf_ = FeatureUnion([
        ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), vocabulary=sorted(n for b, n in keep if b == "word"), **common)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), vocabulary=sorted(n for b, n in keep if b == "char"), **common)),
    ])
    Z = m.tfidf_.fit_transform(model_text(X))
    m.clf_ = LogisticRegression(C=LR_C, max_iter=3000).fit(Z, np.asarray(y))
    m.classes_ = m.clf_.classes_
    return m


def export(model, T: float, n_features: int | None = None, w_min: float = W_MIN, digits: int | None = 2) -> dict:
    """model: a fitted models.TextLinear('lr'). n_features=None keeps every feature."""
    blocks = dict(model.tfidf_.transformer_list)
    W = model.clf_.coef_  # (K, F), columns = word block then char block
    names, idfs, block_of = [], [], []
    for bname in ("word", "char"):
        v = blocks[bname]
        vocab = v.get_feature_names_out()
        names += list(vocab)
        idfs += list(v.idf_)
        block_of += [bname] * len(vocab)
    strength = np.abs(W).max(axis=0)
    keep = np.argsort(-strength, kind="stable")[: W.shape[1] if n_features is None else min(n_features, W.shape[1])]
    rnd = (lambda x: round(float(x), digits)) if digits is not None else float
    out = {"classes": list(model.classes_), "T": T, "intercept": [rnd(b) for b in model.clf_.intercept_],
           "word": {}, "char": {}, "n_features": int(len(keep)), "w_min": w_min,
           "n_features_full": int(W.shape[1])}
    for j in sorted(keep):
        entry = [rnd(idfs[j])]
        for k in np.flatnonzero(np.abs(W[:, j]) >= w_min):
            entry += [int(k), rnd(W[k, j])]
        out[block_of[j]][names[j]] = entry  # kept even without weights: its idf enters the norm
    return out


def _block_vector(grams: list[str], table: dict) -> dict:
    counts: dict[str, int] = {}
    for g in grams:
        if g in table:
            counts[g] = counts.get(g, 0) + 1
    vec = {g: c * table[g][0] for g, c in counts.items()}
    norm = float(np.sqrt(sum(v * v for v in vec.values())))
    return {g: v / norm for g, v in vec.items()} if norm > 0 else {}


def score_compact(text: str, m: dict) -> np.ndarray:
    """Raw scores z (before temperature) of one model text ('<description> dir_c|dir_d')."""
    z = np.array(m["intercept"], dtype=float)
    for grams, table in ((word_ngrams(text), m["word"]), (char_wb_ngrams(text), m["char"])):
        for g, x in _block_vector(grams, table).items():
            e = table[g]
            for i in range(1, len(e), 2):
                z[e[i]] += e[i + 1] * x
    return z
