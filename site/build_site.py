"""Build the GitHub Pages project page (docs/index.html) from results/ only.

    python site/build_site.py

Reads results/headline.json, results/web_model.json and a few results/tables/*.csv,
embeds the numbers as JSON, inlines site/style.css and site/scorer.js, and writes one
self-contained docs/index.html. Re-running it reproduces the page byte for byte.
Standard library + pandas only; no network access (KaTeX and fonts load from CDNs in
the reader's browser). All data behind the page are SYNTHETIC.
"""
from __future__ import annotations

import html
import json
import re
import sys
from pathlib import Path

import pandas as pd

AUTHOR = "Rômulo Henrique Sabino Pereira"
REPO = "bank-transaction-classifier"
GITHUB_URL = f"https://github.com/romulohsp21/{REPO}"
PAGE_URL = f"https://romulohsp21.github.io/{REPO}/"

SITE = Path(__file__).resolve().parent
ROOT = SITE.parent
RES = ROOT / "results"
TAB = RES / "tables"
OUT = ROOT / "docs" / "index.html"

sys.path.insert(0, str(ROOT / "src"))
from btc.taxonomy import BY_CODE, CODES  # noqa: E402  (names of the categories only)

MODELS = ["rules", "lr", "svm", "hgb"]
MODEL_PT = {"rules": "Regras", "lr": "Logística", "svm": "SVM", "hgb": "Boosting"}


# ---------------------------------------------------------------- formatting
def br(x: float, d: int = 2) -> str:
    """Brazilian number format: 1.234,56 ; negative with a true minus sign."""
    s = f"{abs(x):,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return ("−" if x < 0 and round(abs(x), d) != 0 else "") + s


def pct(x: float, d: int = 1) -> str:
    return br(100 * x, d) + "%"


def dia(iso: str) -> str:
    y, m, d = iso[:10].split("-")
    return f"{d}/{m}/{y}"


def esc(s: str) -> str:
    return html.escape(str(s), quote=True)


# ---------------------------------------------------------------- loading
def load() -> dict:
    H = json.loads((RES / "headline.json").read_text(encoding="utf-8"))
    web = json.loads((RES / "web_model.json").read_text(encoding="utf-8"))
    f1 = pd.read_csv(TAB / "per_category_f1.csv")
    tiers = pd.read_csv(TAB / "tiers_by_category.csv")
    curve = pd.read_csv(TAB / "coverage_precision_lr.csv")

    f1d = {m: {s: [round(float(f1[(f1.model == m) & (f1.split == s) & (f1.category == c)].f1.iloc[0]), 4)
                   for c in CODES] for s in ("cv", "shift")} for m in MODELS}
    sup = {s: [int(f1[(f1.model == "lr") & (f1.split == s) & (f1.category == c)].support.iloc[0]) for c in CODES]
           for s in ("cv", "shift")}
    tz = tiers[tiers.split == "shift"].set_index("category")
    tierd = {t: [round(float(tz.loc[c, t]), 4) for c in CODES] for t in ("auto", "high", "medium", "manual")}

    def col(name):
        return [None if pd.isna(v) else round(float(v), 5) for v in curve[name]]

    return {
        "H": H,
        "embed": {
            "cats": CODES, "names": [BY_CODE[c].pt for c in CODES], "dirs": [BY_CODE[c].direction for c in CODES],
            "models": MODELS, "model_pt": MODEL_PT, "f1": f1d, "support": sup, "tiers": tierd,
            "curve": {"t": [round(float(v), 4) for v in curve.t], "cov_cv": col("coverage_cv"),
                      "prec_cv": col("precision_cv"), "cov_sh": col("coverage_shift"), "prec_sh": col("precision_shift")},
            "t_auto": H["thresholds"]["lr"]["t_auto"], "t_high": H["thresholds"]["lr"]["t_high"],
            "web": web,
        },
    }


def kpis_html(H: dict) -> str:
    m, ti = H["metrics"], H["tiers"]
    cards = [
        ("Macro-F1 no conjunto deslocado", br(m["lr"]["shift"]["macro_f1"]),
         f"Regressão logística com TF-IDF; na validação cruzada: {br(m['lr']['cv']['macro_f1'])}. "
         f"Regras de palavra-chave: {br(m['rules']['shift']['macro_f1'])}."),
        ("Lançamento automático (deslocado)", pct(ti["shift"]["auto"]["share"], 0),
         f"das transações acima do limiar fixado na validação cruzada; precisão obtida "
         f"{pct(ti['shift']['auto']['precision'])} (meta: 99%; na validação cruzada: {pct(ti['cv']['auto']['share'], 0)} "
         f"com {pct(ti['cv']['auto']['precision'])})."),
        ("Queda fora da distribuição", br(m["lr"]["cv"]["accuracy"] * 100 - m["lr"]["shift"]["accuracy"] * 100, 1) + " p.p.",
         f"acurácia de {pct(m['lr']['cv']['accuracy'])} na validação cruzada para {pct(m['lr']['shift']['accuracy'])} "
         f"com nomes e modelos de descrição nunca vistos."),
    ]
    return "\n    ".join(
        f'<div class="kpi"><div class="label">{esc(a)}</div><div class="value">{esc(b)}</div>'
        f'<div class="note">{esc(c)}</div></div>' for a, b, c in cards)


def build(out: Path = OUT) -> Path:
    D = load()
    H = D["H"]
    m, ti, th, wm = H["metrics"], H["tiers"], H["thresholds"], H["web_model"]
    css = (SITE / "style.css").read_text(encoding="utf-8")
    js = (SITE / "scorer.js").read_text(encoding="utf-8")
    data_json = json.dumps(D["embed"], ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    needed = th["lr_needed_for_99_on_shift"]
    repl = {
        "__AUTHOR__": esc(AUTHOR), "__GITHUB__": GITHUB_URL, "__UPDATED__": dia(H["generated"]),
        "__KPIS__": kpis_html(H),
        "__F1_LR_CV__": br(m["lr"]["cv"]["macro_f1"]), "__F1_LR_SH__": br(m["lr"]["shift"]["macro_f1"]),
        "__F1_RULES_CV__": br(m["rules"]["cv"]["macro_f1"]), "__F1_RULES_SH__": br(m["rules"]["shift"]["macro_f1"]),
        "__F1_SVM_SH__": br(m["svm"]["shift"]["macro_f1"]), "__F1_HGB_SH__": br(m["hgb"]["shift"]["macro_f1"]),
        "__ACC_LR_CV__": pct(m["lr"]["cv"]["accuracy"]), "__ACC_LR_SH__": pct(m["lr"]["shift"]["accuracy"]),
        "__AUTO_CV__": pct(ti["cv"]["auto"]["share"], 0), "__AUTO_SH__": pct(ti["shift"]["auto"]["share"], 0),
        "__PAUTO_CV__": pct(ti["cv"]["auto"]["precision"]), "__PAUTO_SH__": pct(ti["shift"]["auto"]["precision"]),
        "__T_AUTO__": br(th["lr"]["t_auto"], 3), "__T_HIGH__": br(th["lr"]["t_high"], 3),
        "__T_NEEDED__": br(needed, 3) if needed <= 1 else "nenhum",
        "__TEMP__": br(H["temperature"]["lr"], 2),
        "__NOISE__": pct(H["data"]["label_noise_rate_train"]),
        "__N_TRAIN__": br(H["data"]["n_train"], 0), "__N_SHIFT__": br(H["data"]["n_shift"], 0),
        "__WEB_N__": br(wm["n_features"], 0), "__WEB_FULL__": br(wm["n_features_full"], 0),
        "__WEB_AGREE__": pct(wm["agreement_with_full_on_shift"], 0),
        "__WEB_AGREE_IN__": pct(wm["agreement_with_full_in_distribution"], 0),
        # post hoc (design section 10): direction mask
        "__PH_F1_SH__": br(H["posthoc_direction_mask"]["lr"]["shift"]["macro_f1"]),
        "__PH_ACC_SH__": pct(H["posthoc_direction_mask"]["lr"]["shift"]["accuracy"]),
        "__PH_PAUTO_SH__": pct(H["posthoc_direction_mask"]["lr"]["shift"]["auto_precision"]),
        "__H1__": {"supported": "confirmada", "mixed": "parcial", "not supported": "não confirmada"}[H["hypotheses"]["H1_lr_beats_rules"]],
        "__H3__": "confirmada" if H["hypotheses"]["H3_auto_precision_shift_ge_98"] == "supported" else "não confirmada",
    }
    page = TEMPLATE
    for key, val in repl.items():
        page = page.replace(key, val)
    leftover = re.findall(r"__[A-Z0-9_]+__", page.replace("__CSS__", "").replace("__DATA__", "").replace("__SCORER__", ""))
    assert not leftover, f"unfilled placeholders: {leftover}"
    # inlined blobs go last so their contents are never scanned for placeholders
    page = page.replace("__CSS__", css).replace("__SCORER__", js).replace("__DATA__", data_json)

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8", newline="\n")
    nojekyll = ROOT / "docs" / ".nojekyll"
    if out == OUT and not nojekyll.exists():
        nojekyll.write_text("", encoding="utf-8")
    return out


TEMPLATE = (SITE / "template.html").read_text(encoding="utf-8") if (SITE / "template.html").exists() else ""

if __name__ == "__main__":
    p = build()
    print(f"wrote {p} ({p.stat().st_size / 1024:.0f} KB)")
