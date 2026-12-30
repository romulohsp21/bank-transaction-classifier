"""Temperature scaling, calibration error, and the confidence-tier policy (design sections 6-7)."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax

AUTO_PRECISION, HIGH_PRECISION = 0.99, 0.95
TIERS = ["auto", "high", "medium", "manual"]


def probs(scores: np.ndarray, T: float = 1.0) -> np.ndarray:
    """p = softmax(z / T), row by row."""
    return softmax(scores / T, axis=1)


def log_loss(scores: np.ndarray, y_idx: np.ndarray, T: float = 1.0) -> float:
    lp = log_softmax(scores / T, axis=1)
    return float(-lp[np.arange(len(y_idx)), y_idx].mean())


def fit_temperature(scores: np.ndarray, y_idx: np.ndarray) -> float:
    """The one scalar T that minimises the log-loss (searched on log T)."""
    res = minimize_scalar(lambda lt: log_loss(scores, y_idx, float(np.exp(lt))),
                          bounds=(np.log(0.01), np.log(100.0)), method="bounded", options={"xatol": 1e-6})
    return float(np.exp(res.x))


def ece(p: np.ndarray, y_idx: np.ndarray, bins: int = 15) -> float:
    """Expected calibration error on the top probability, equal-width bins."""
    top = p.max(axis=1)
    correct = (p.argmax(axis=1) == y_idx).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(top, edges[1:-1], right=True), 0, bins - 1)
    out = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            out += m.mean() * abs(correct[m].mean() - top[m].mean())
    return float(out)


def min_threshold(top: np.ndarray, correct: np.ndarray, target: float) -> float:
    """Smallest t such that the rows with top >= t have precision >= target.

    Rows are sorted by top probability, highest first; the cumulative precision at each
    distinct value is the precision of {top >= that value}.
    """
    order = np.argsort(-top, kind="stable")
    t_sorted, c_sorted = top[order], correct[order]
    cum_prec = np.cumsum(c_sorted) / np.arange(1, len(c_sorted) + 1)
    # last position of each distinct value (ties go in together)
    last = np.r_[t_sorted[1:] != t_sorted[:-1], True]
    ok = last & (cum_prec >= target)
    if not ok.any():
        return 1.0 + 1e-9  # nobody qualifies
    return float(t_sorted[ok].min())


def tiers(top: np.ndarray, pred_manual: np.ndarray, t_auto: float, t_high: float) -> np.ndarray:
    out = np.where(top >= t_auto, "auto", np.where(top >= t_high, "high", "medium")).astype(object)
    out[pred_manual] = "manual"
    return out


def coverage_precision(top: np.ndarray, correct: np.ndarray, eligible: np.ndarray, grid: np.ndarray):
    """For each threshold t: share of ALL rows auto-posted (eligible & top >= t) and their precision."""
    cov, prec = [], []
    n = len(top)
    for t in grid:
        m = eligible & (top >= t)
        cov.append(m.sum() / n)
        prec.append(correct[m].mean() if m.any() else np.nan)
    return np.array(cov), np.array(prec)
