"""Models 2-4 (see docs/design.md, section 4) and the text preprocessing they share.

Every model takes a DataFrame with columns description, amount, direction and returns
*scores* (one column per category, in the order of `classes_`):
    LR   -> decision_function (log-odds up to a constant per row)
    SVM  -> decision_function (signed distances)
    HGB  -> log of predict_proba
Scores become calibrated probabilities with temperature scaling (calibration.py).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC

LR_C, SVM_C = 10.0, 0.5
SVD_COMPONENTS = 150
SEED = 0


def model_text(X: pd.DataFrame) -> list[str]:
    """Description + a direction token: 'PIX ENVIADO X' (debit) -> 'PIX ENVIADO X dir_d'."""
    return [f"{s} dir_{d.lower()}" for s, d in zip(X["description"], X["direction"])]


def make_tfidf() -> FeatureUnion:
    """Word 1-2-grams + character 3-5-grams inside word boundaries; each block L2-normalised."""
    common = dict(lowercase=True, strip_accents="unicode", min_df=2, dtype=np.float64)
    return FeatureUnion([
        ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), **common)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), **common)),
    ])


class TextLinear:
    """TF-IDF + a linear classifier (kind = 'lr' or 'svm')."""

    def __init__(self, kind: str):
        self.kind = kind

    def fit(self, X: pd.DataFrame, y) -> "TextLinear":
        self.tfidf_ = make_tfidf()
        Z = self.tfidf_.fit_transform(model_text(X))
        if self.kind == "lr":
            self.clf_ = LogisticRegression(C=LR_C, max_iter=3000)
        else:
            self.clf_ = LinearSVC(C=SVM_C, max_iter=10000, random_state=SEED)
        self.clf_.fit(Z, np.asarray(y))
        self.classes_ = self.clf_.classes_
        return self

    def scores(self, X: pd.DataFrame) -> np.ndarray:
        return self.clf_.decision_function(self.tfidf_.transform(model_text(X)))


class TextBoosting:
    """Gradient boosting on SVD(TF-IDF) + log(amount) + direction."""

    def fit(self, X: pd.DataFrame, y) -> "TextBoosting":
        self.tfidf_ = make_tfidf()
        self.svd_ = TruncatedSVD(n_components=SVD_COMPONENTS, random_state=SEED)
        F = self._dense(X, fit=True)
        self.clf_ = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=SEED)
        self.clf_.fit(F, np.asarray(y))
        self.classes_ = self.clf_.classes_
        return self

    def _dense(self, X: pd.DataFrame, fit: bool = False) -> np.ndarray:
        text = model_text(X)
        if fit:
            S = self.svd_.fit_transform(self.tfidf_.fit_transform(text))
        else:
            S = self.svd_.transform(self.tfidf_.transform(text))
        extra = np.column_stack([np.log1p(X["amount"].to_numpy()), (X["direction"] == "C").to_numpy(float)])
        return np.hstack([S, extra])

    def scores(self, X: pd.DataFrame) -> np.ndarray:
        return np.log(np.clip(self.clf_.predict_proba(self._dense(X)), 1e-12, 1.0))


def make(name: str):
    return {"lr": lambda: TextLinear("lr"), "svm": lambda: TextLinear("svm"), "hgb": TextBoosting}[name]()
