"""Results in results/ recompute from scratch, and the compact web scorer matches scikit-learn."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

from btc import calibration as cal
from btc import export as ex
from btc.generate import generate
from btc.models import make, model_text
from btc.taxonomy import CODES

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
needs_results = pytest.mark.skipif(not (RES / "headline.json").exists(), reason="run run_all.py first")


@pytest.fixture(scope="module")
def small():
    tr = generate(3000, "train", seed=1)
    te = generate(600, "shift", seed=2)
    m = make("lr").fit(tr, tr.category)
    return tr, te, m


def test_analysers_match_sklearn(small):
    _, te, m = small
    blocks = dict(m.tfidf_.transformer_list)
    wa, ca = blocks["word"].build_analyzer(), blocks["char"].build_analyzer()
    for t in model_text(te)[:200] + ["Pagamento à vista  ação dir_d", "a b dir_c"]:
        assert ex.word_ngrams(t) == wa(t)
        assert ex.char_wb_ngrams(t) == ca(t)


def test_full_export_reproduces_sklearn(small):
    _, te, m = small
    full = ex.export(m, 1.0, n_features=10 ** 9, w_min=0.0, digits=None)
    z = np.vstack([ex.score_compact(t, full) for t in model_text(te)])
    assert np.allclose(z, m.scores(te), atol=1e-8)


def test_compact_model_is_exact_in_python(small):
    """The refitted compact model, exported without rounding/pruning, scores exactly like scikit-learn."""
    tr, te, m = small
    c = ex.fit_compact(m, tr, tr.category, n_features=300)
    e = ex.export(c, 1.0, w_min=0.0, digits=None)
    assert len(e["word"]) + len(e["char"]) == 300
    z = np.vstack([ex.score_compact(t, e) for t in model_text(te)])
    assert np.allclose(z, c.scores(te), atol=1e-8)


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_js_scorer_matches_python(small, tmp_path):
    _, te, m = small
    web = ex.export(m, 1.3)
    texts = model_text(te)[:50] + ["PIX ENVIADO Ação dir_d"]
    (tmp_path / "m.json").write_text(json.dumps(web), encoding="utf-8")
    (tmp_path / "t.json").write_text(json.dumps(texts), encoding="utf-8")
    js = (f"const s=require({json.dumps(str(ROOT / 'site' / 'scorer.js'))});const fs=require('fs');"
          f"const M=JSON.parse(fs.readFileSync({json.dumps(str(tmp_path / 'm.json'))}));"
          f"const T=JSON.parse(fs.readFileSync({json.dumps(str(tmp_path / 't.json'))}));"
          "console.log(JSON.stringify(T.map(t=>s.btcScore(t,M))));")
    out = subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout
    zj = np.array(json.loads(out))
    zp = np.vstack([ex.score_compact(t, web) for t in texts])
    assert np.allclose(zj, zp, atol=1e-9)


def test_min_threshold_logic():
    top = np.array([0.99, 0.98, 0.97, 0.90, 0.80, 0.70])
    corr = np.array([1, 1, 1, 0, 1, 0], dtype=bool)
    assert cal.min_threshold(top, corr, 1.0) == 0.97
    assert cal.min_threshold(top, corr, 0.80) == 0.80
    assert cal.min_threshold(top, corr, 0.60) == 0.70  # 4/6 correct at t = 0.70


def test_temperature_reduces_log_loss():
    rng = np.random.default_rng(0)
    L = rng.normal(size=(20000, 5))  # true log-odds
    P = np.exp(L) / np.exp(L).sum(axis=1, keepdims=True)
    y = np.array([rng.choice(5, p=p) for p in P])
    S = 3 * L  # over-confident scores: the right temperature is about 3
    T = cal.fit_temperature(S, y)
    assert 2.7 < T < 3.3 and cal.log_loss(S, y, T) < cal.log_loss(S, y, 1.0)


@needs_results
def test_metrics_recompute_from_tables():
    """Per-category F1 (CV and shift) recomputed from the saved confusion matrices."""
    f1 = pd.read_csv(RES / "tables" / "per_category_f1.csv")
    summ = pd.read_csv(RES / "tables" / "metrics_summary.csv")
    H = json.loads((RES / "headline.json").read_text(encoding="utf-8"))
    for split in ("cv", "shift"):
        cm = pd.read_csv(RES / "tables" / f"confusion_lr_{split}.csv", index_col=0)
        labels = list(cm.index)
        assert sorted(labels) == sorted(CODES)
        y_true = np.repeat(np.arange(len(labels)), cm.sum(axis=1).to_numpy())
        y_pred = np.concatenate([np.repeat(np.arange(len(labels)), cm.iloc[i].to_numpy()) for i in range(len(labels))])
        mine = f1_score(y_true, y_pred, average=None, labels=range(len(labels)))
        saved = f1[(f1.model == "lr") & (f1.split == split)].set_index("category").loc[labels, "f1"].to_numpy()
        assert np.allclose(mine, saved, atol=1e-9)
        acc = np.trace(cm.to_numpy()) / cm.to_numpy().sum()
        row = summ[(summ.model == "lr") & (summ.split == split)].iloc[0]
        assert abs(acc - row.accuracy) < 1e-12
        assert abs(mine.mean() - row.macro_f1) < 1e-12
        assert abs(H["metrics"]["lr"][split]["macro_f1"] - row.macro_f1) < 1e-12


@needs_results
def test_tier_shares_sum_to_one():
    t = pd.read_csv(RES / "tables" / "tiers_summary.csv")
    for split, g in t.groupby("split"):
        assert abs(g.share.sum() - 1) < 1e-9
    bc = pd.read_csv(RES / "tables" / "tiers_by_category.csv")
    assert np.allclose(bc[["auto", "high", "medium", "manual"]].sum(axis=1), 1)


@needs_results
def test_thresholds_meet_target_in_cv():
    H = json.loads((RES / "headline.json").read_text(encoding="utf-8"))
    assert H["tiers"]["cv"]["auto"]["precision"] >= 0.99
    assert H["thresholds"]["lr"]["t_high"] <= H["thresholds"]["lr"]["t_auto"]
    assert H["synthetic"] is True
