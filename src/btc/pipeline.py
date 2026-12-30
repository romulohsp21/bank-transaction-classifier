"""End-to-end analysis: SYNTHETIC data -> CV and shift-set evaluation -> calibration -> tiers -> export.

    python run_all.py
Every output goes to results/ (tables, figures, headline.json, web_model.json) and the
synthetic data to data/synthetic/.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold

from . import calibration as cal
from . import export as ex
from .generate import N_SHIFT, N_TRAIN, SEED_SHIFT, SEED_TRAIN, generate, generate_all
from .models import make, model_text
from .rules import RuleClassifier
from .taxonomy import BY_CODE, CODES, MANUAL

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "synthetic"
RES = ROOT / "results"
TAB = RES / "tables"
FIG = RES / "figures"

LABELS = sorted(CODES)  # column order of every score matrix (= scikit-learn's classes_)
L_IDX = {c: i for i, c in enumerate(LABELS)}
MODELS = ["rules", "lr", "svm", "hgb"]
MODEL_NAMES = {"rules": "Keyword rules", "lr": "TF-IDF + logistic regression",
               "svm": "TF-IDF + linear SVM", "hgb": "Gradient boosting (SVD + amount)"}
CV_FOLDS, CV_SEED = 5, 0
GRID = np.unique(np.round(np.r_[np.linspace(0.20, 0.90, 71), np.linspace(0.90, 0.999, 100)], 4))


def _md(df: pd.DataFrame, path: Path, floatfmt: str = ".4f") -> None:
    """Small markdown table writer (no tabulate dependency)."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for r in df.itertuples(index=False):
        cells = [format(v, floatfmt) if isinstance(v, float) else str(v) for v in r]
        lines.append("| " + " | ".join(cells) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _save(df: pd.DataFrame, name: str, floatfmt: str = ".4f") -> None:
    df.to_csv(TAB / f"{name}.csv", index=False)
    _md(df, TAB / f"{name}.md", floatfmt)


def _onehot_scores(pred: list[str]) -> np.ndarray:
    S = np.zeros((len(pred), len(LABELS)))
    S[np.arange(len(pred)), [L_IDX[p] for p in pred]] = 1.0
    return S


def _fit_scores(name: str, Xtr: pd.DataFrame, ytr, Xte: pd.DataFrame) -> np.ndarray:
    if name == "rules":
        return _onehot_scores(RuleClassifier().fit(Xtr, ytr).predict(Xte))
    m = make(name).fit(Xtr, ytr)
    assert list(m.classes_) == LABELS
    return m.scores(Xte)


def cross_val_scores(name: str, X: pd.DataFrame, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Out-of-fold scores and the fold id of every row."""
    S = np.zeros((len(X), len(LABELS)))
    fold = np.zeros(len(X), dtype=int)
    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=CV_SEED)
    for k, (tr, va) in enumerate(skf.split(X, y)):
        S[va] = _fit_scores(name, X.iloc[tr], y[tr], X.iloc[va])
        fold[va] = k
    return S, fold


def metrics(y_true: list[str], y_pred: list[str]) -> dict:
    return {"accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0))}


def per_category_f1(y_true, y_pred) -> np.ndarray:
    return f1_score(y_true, y_pred, labels=LABELS, average=None, zero_division=0)


def _direction_ok(X: pd.DataFrame) -> np.ndarray:
    """(n, K) boolean: category k is compatible with the row's direction."""
    cat_dir = np.array([BY_CODE[c].direction for c in LABELS])
    d = X["direction"].to_numpy()[:, None]
    return (cat_dir[None, :] == d) | (cat_dir[None, :] == "B")


def run() -> dict:
    t0 = time.time()
    for d in (DATA, TAB, FIG):
        d.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ data
    train, shift = generate_all()
    train.to_csv(DATA / "synthetic_train.csv", index=False)
    shift.to_csv(DATA / "synthetic_shift.csv", index=False)
    ytr = train["category"].to_numpy()  # observed (noisy) labels: used for fitting
    yc_tr, yc_sh = train["category_clean"].tolist(), shift["category_clean"].tolist()  # for evaluation
    yi_tr = np.array([L_IDX[c] for c in yc_tr])
    yi_sh = np.array([L_IDX[c] for c in yc_sh])

    summ = pd.DataFrame({"category": CODES, "name_pt": [BY_CODE[c].pt for c in CODES],
                         "direction": [BY_CODE[c].direction for c in CODES]})
    summ["n_train"] = summ.category.map(train.category_clean.value_counts()).fillna(0).astype(int)
    summ["share_train"] = summ.n_train / len(train)
    summ["n_shift"] = summ.category.map(shift.category_clean.value_counts()).fillna(0).astype(int)
    summ["share_shift"] = summ.n_shift / len(shift)
    summ["manual_setup"] = summ.category.isin(MANUAL)
    _save(summ, "data_summary")
    smp = pd.concat([train.sample(30, random_state=1), shift.sample(10, random_state=1)])
    _md(smp[["group", "description", "direction", "amount", "category"]], TAB / "sample_rows_synthetic.md", ".2f")

    # ------------------------------------------------------------------ CV + shift
    scores_cv, scores_sh, folds = {}, {}, None
    for name in MODELS:
        t1 = time.time()
        scores_cv[name], folds = cross_val_scores(name, train, ytr)
        scores_sh[name] = _fit_scores(name, train, ytr, shift)
        print(f"   {name}: {time.time() - t1:.0f}s")

    rows, f1rows, fold_rows = [], [], []
    for name in MODELS:
        for split, S, yc, data in (("cv", scores_cv[name], yc_tr, train), ("shift", scores_sh[name], yc_sh, shift)):
            pred = [LABELS[i] for i in S.argmax(axis=1)]
            m = metrics(yc, pred)
            m_noisy = metrics(data["category"].tolist(), pred)
            rows.append({"model": name, "split": split, "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
                         "accuracy_noisy_labels": m_noisy["accuracy"]})
            for c, f, n in zip(LABELS, per_category_f1(yc, pred), [yc.count(c) for c in LABELS]):
                f1rows.append({"model": name, "split": split, "category": c, "f1": float(f), "support": n})
        pred_cv = np.array([LABELS[i] for i in scores_cv[name].argmax(axis=1)])
        for k in range(CV_FOLDS):
            mk = folds == k
            fold_rows.append({"model": name, "fold": k,
                              **metrics(list(np.array(yc_tr)[mk]), list(pred_cv[mk]))})
    summary = pd.DataFrame(rows)
    fold_df = pd.DataFrame(fold_rows)
    sd = fold_df.groupby("model")["macro_f1"].std()
    summary["cv_fold_sd_macro_f1"] = [float(sd[m]) if s == "cv" else np.nan for m, s in zip(summary.model, summary.split)]
    _save(summary, "metrics_summary")
    _save(fold_df, "cv_by_fold")
    f1df = pd.DataFrame(f1rows)
    _save(f1df, "per_category_f1")

    # confusion matrices of the main model
    for split, S, yc in (("cv", scores_cv["lr"], yc_tr), ("shift", scores_sh["lr"], yc_sh)):
        pred = [LABELS[i] for i in S.argmax(axis=1)]
        cm = confusion_matrix(yc, pred, labels=LABELS)
        pd.DataFrame(cm, index=LABELS, columns=LABELS).rename_axis("true \\ predicted").to_csv(TAB / f"confusion_lr_{split}.csv")
        off = [(LABELS[i], LABELS[j], int(cm[i, j])) for i in range(len(LABELS)) for j in range(len(LABELS))
               if i != j and cm[i, j] > 0]
        off = sorted(off, key=lambda r: -r[2])[:12]
        _save(pd.DataFrame(off, columns=["true", "predicted", "n"]), f"top_confusions_lr_{split}")

    # ------------------------------------------------------------------ calibration
    temps, cal_rows = {}, []
    for name in ("lr", "svm", "hgb"):
        T = cal.fit_temperature(scores_cv[name], yi_tr)
        temps[name] = T
        for split, S, yi in (("cv", scores_cv[name], yi_tr), ("shift", scores_sh[name], yi_sh)):
            cal_rows.append({"model": name, "split": split, "T": T,
                             "log_loss_raw": cal.log_loss(S, yi, 1.0), "log_loss_cal": cal.log_loss(S, yi, T),
                             "ece_raw": cal.ece(cal.probs(S, 1.0), yi), "ece_cal": cal.ece(cal.probs(S, T), yi)})
    _save(pd.DataFrame(cal_rows), "calibration")

    # ------------------------------------------------------------------ tiers (main model = lr)
    def tier_inputs(S, T, yi):
        P = cal.probs(S, T)
        top, pred = P.max(axis=1), P.argmax(axis=1)
        manual = np.isin(np.array(LABELS)[pred], list(MANUAL))
        return top, pred, pred == yi, manual

    thresholds, auto_rows = {}, []
    for name in ("lr", "svm", "hgb"):
        top, pred, corr, man = tier_inputs(scores_cv[name], temps[name], yi_tr)
        elig = ~man
        t_auto = cal.min_threshold(top[elig], corr[elig], cal.AUTO_PRECISION)
        t_high = cal.min_threshold(top[elig], corr[elig], cal.HIGH_PRECISION)
        thresholds[name] = {"t_auto": t_auto, "t_high": t_high}
        for split, S, yi in (("cv", scores_cv[name], yi_tr), ("shift", scores_sh[name], yi_sh)):
            tp, pr, co, mn = tier_inputs(S, temps[name], yi)
            m = (~mn) & (tp >= t_auto)
            auto_rows.append({"model": name, "split": split, "t_auto": t_auto, "auto_coverage": float(m.mean()),
                              "auto_precision": float(co[m].mean()) if m.any() else np.nan})
    _save(pd.DataFrame(auto_rows), "auto_tier_by_model")

    t_auto, t_high = thresholds["lr"]["t_auto"], thresholds["lr"]["t_high"]
    tier_rows, tcat_rows, curve = [], [], {"t": GRID}
    needed = {}
    for split, S, yi, yc in (("cv", scores_cv["lr"], yi_tr, yc_tr), ("shift", scores_sh["lr"], yi_sh, yc_sh)):
        top, pred, corr, man = tier_inputs(S, temps["lr"], yi)
        tr_ = cal.tiers(top, man, t_auto, t_high)
        for t in cal.TIERS:
            m = tr_ == t
            tier_rows.append({"split": split, "tier": t, "n": int(m.sum()), "share": float(m.mean()),
                              "precision": float(corr[m].mean()) if m.any() else np.nan})
        ycs = np.array(yc)
        for c in LABELS:
            mc = ycs == c
            tcat_rows.append({"split": split, "category": c, "n": int(mc.sum()),
                              **{t: float((tr_[mc] == t).mean()) for t in cal.TIERS},
                              "auto_precision": float(corr[mc & (tr_ == "auto")].mean()) if (mc & (tr_ == "auto")).any() else np.nan})
        cov, prec = cal.coverage_precision(top, corr, ~man, GRID)
        curve[f"coverage_{split}"], curve[f"precision_{split}"] = cov, prec
        needed[split] = cal.min_threshold(top[~man], corr[~man], cal.AUTO_PRECISION)
    tiers_df = pd.DataFrame(tier_rows)
    _save(tiers_df, "tiers_summary")
    _save(pd.DataFrame(tcat_rows), "tiers_by_category")
    curve_df = pd.DataFrame(curve)
    curve_df.to_csv(TAB / "coverage_precision_lr.csv", index=False)

    # ------------------------------------------------------------------ POST HOC: direction mask
    # Added after the first run (docs/design.md, section 10): a debit can never be a credit
    # category and vice versa, so scores of incompatible categories are set to -inf before the
    # softmax. Temperature and thresholds are re-fitted on the masked CV predictions only.
    ok_tr, ok_sh = _direction_ok(train), _direction_ok(shift)
    ph_rows, ph = [], {}
    for name in ("lr", "svm"):
        Scv = np.where(ok_tr, scores_cv[name], -1e9)
        Ssh = np.where(ok_sh, scores_sh[name], -1e9)
        T = cal.fit_temperature(Scv, yi_tr)
        top, pred, corr, man = tier_inputs(Scv, T, yi_tr)
        ta = cal.min_threshold(top[~man], corr[~man], cal.AUTO_PRECISION)
        ph[name] = {"T": T, "t_auto": ta}
        for split, S, yi, yc in (("cv", Scv, yi_tr, yc_tr), ("shift", Ssh, yi_sh, yc_sh)):
            tp, pr, co, mn = tier_inputs(S, T, yi)
            mk = (~mn) & (tp >= ta)
            mt = metrics(yc, [LABELS[i] for i in pr])
            row = {"model": name, "split": split, **mt, "T": T, "t_auto": ta, "auto_coverage": float(mk.mean()),
                   "auto_precision": float(co[mk].mean()) if mk.any() else np.nan}
            ph_rows.append(row)
            ph[name][split] = {k: row[k] for k in ("accuracy", "macro_f1", "auto_coverage", "auto_precision")}
    _save(pd.DataFrame(ph_rows), "posthoc_direction_mask")

    # ------------------------------------------------------------------ export for the page
    # The page reuses the main model's temperature and thresholds (not re-fitted for the compact model).
    full = make("lr").fit(train, ytr)
    compact = ex.fit_compact(full, train, ytr)
    web = ex.export(compact, temps["lr"])
    web["n_features_full"] = int(full.clf_.coef_.shape[1])
    web["t_auto"], web["t_high"] = t_auto, t_high
    web["manual"] = sorted(MANUAL)
    (RES / "web_model.json").write_text(json.dumps(web, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    fresh = generate(N_SHIFT, "train", SEED_TRAIN + 1000)  # new draws, training style: in-distribution check
    agree = {}
    for split, X in (("in_distribution", fresh), ("shift", shift)):
        z_full = full.scores(X).argmax(1)
        z_comp = np.array([ex.score_compact(t, web).argmax() for t in model_text(X)])
        agree[split] = float((z_full == z_comp).mean())
    z_comp_sh = np.array([ex.score_compact(t, web).argmax() for t in model_text(shift)])
    comp_acc = float((z_comp_sh == yi_sh).mean())

    # ------------------------------------------------------------------ figures
    _figures(curve_df, f1df, t_auto)

    # ------------------------------------------------------------------ headline
    def get(model, split, col):
        return float(summary[(summary.model == model) & (summary.split == split)][col].iloc[0])

    def tier(split, t, col="share"):
        return float(tiers_df[(tiers_df.split == split) & (tiers_df.tier == t)][col].iloc[0])

    H = {
        "synthetic": True,
        "data": {"n_train": N_TRAIN, "n_shift": N_SHIFT, "seed_train": SEED_TRAIN, "seed_shift": SEED_SHIFT,
                 "n_categories": len(CODES), "label_noise_rate_train": float(train.noisy.mean()),
                 "label_noise_rate_shift": float(shift.noisy.mean())},
        "metrics": {m: {s: {"accuracy": get(m, s, "accuracy"), "macro_f1": get(m, s, "macro_f1"),
                            "accuracy_noisy_labels": get(m, s, "accuracy_noisy_labels")}
                        for s in ("cv", "shift")} for m in MODELS},
        "cv_fold_sd_macro_f1": {m: float(sd[m]) for m in MODELS},
        "temperature": temps,
        "thresholds": {"lr": thresholds["lr"], "svm": thresholds["svm"], "hgb": thresholds["hgb"],
                       "lr_needed_for_99_on_shift": needed["shift"]},
        "tiers": {s: {t: {"share": tier(s, t), "precision": tier(s, t, "precision")} for t in cal.TIERS}
                  for s in ("cv", "shift")},
        "posthoc_direction_mask": ph,
        "web_model": {"n_features": web["n_features"], "n_features_full": web["n_features_full"],
                      "w_min": web["w_min"], "agreement_with_full_in_distribution": agree["in_distribution"],
                      "agreement_with_full_on_shift": agree["shift"],
                      "accuracy_on_shift": comp_acc},
        "hypotheses": {
            "H1_lr_beats_rules": ("supported" if all(get("lr", s, "macro_f1") > get("rules", s, "macro_f1") for s in ("cv", "shift"))
                                  else "mixed" if any(get("lr", s, "macro_f1") > get("rules", s, "macro_f1") for s in ("cv", "shift"))
                                  else "not supported"),
            "H3_auto_precision_shift_ge_98": "supported" if tier("shift", "auto", "precision") >= 0.98 else "not supported",
        },
        "generated": time.strftime("%Y-%m-%d"),
    }
    (RES / "headline.json").write_text(json.dumps(H, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"   pipeline done in {time.time() - t0:.0f}s")
    return H


def _figures(curve: pd.DataFrame, f1df: pd.DataFrame, t_auto: float) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for split, col, lab in (("cv", "#0f5c4d", "CV (out-of-fold)"), ("shift", "#c2541b", "Shift set")):
        ax.plot(curve[f"coverage_{split}"], curve[f"precision_{split}"], color=col, label=lab, lw=2)
        i = int(np.argmin(np.abs(curve.t - t_auto)))
        ax.plot(curve[f"coverage_{split}"].iloc[i], curve[f"precision_{split}"].iloc[i], "o", color=col)
    ax.axhline(0.99, color="grey", ls="--", lw=1)
    ax.set_xlabel("Share of transactions auto-posted")
    ax.set_ylabel("Precision of auto-posted")
    ax.set_title("Coverage vs precision (LR, calibrated) — SYNTHETIC data", fontsize=10)
    ax.legend(frameon=False)
    ax.set_ylim(0.85, 1.0)
    fig.tight_layout()
    fig.savefig(FIG / "coverage_precision.png", dpi=150)
    plt.close(fig)

    d = f1df[f1df.model == "lr"].pivot(index="category", columns="split", values="f1").sort_values("cv")
    fig, ax = plt.subplots(figsize=(6.4, 7))
    y = np.arange(len(d))
    ax.barh(y + 0.2, d["cv"], height=0.4, color="#0f5c4d", label="CV")
    ax.barh(y - 0.2, d["shift"], height=0.4, color="#c2541b", label="Shift set")
    ax.set_yticks(y, d.index, fontsize=8)
    ax.set_xlabel("F1")
    ax.set_title("Per-category F1, LR — SYNTHETIC data", fontsize=10)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "per_category_f1_lr.png", dpi=150)
    plt.close(fig)
