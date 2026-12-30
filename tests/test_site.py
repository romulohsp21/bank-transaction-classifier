"""The project page builds from results/, shows the numbers in results/, and stays slim."""
from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
pytestmark = pytest.mark.skipif(not (RES / "headline.json").exists(), reason="run run_all.py first")


def _load_builder():
    # loaded by path: a module called "site" would clash with Python's own `site`
    spec = importlib.util.spec_from_file_location("build_site", ROOT / "site" / "build_site.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def page():
    b = _load_builder()
    html = b.build().read_text(encoding="utf-8")
    m = re.search(r'<script type="application/json" id="data">(.*?)</script>', html, re.S)
    assert m, "embedded JSON block not found"
    return b, html, json.loads(m.group(1))


@pytest.fixture(scope="module")
def H():
    return json.loads((RES / "headline.json").read_text(encoding="utf-8"))


def _section(html, sid):
    return html.split(f'id="{sid}"')[1].split("</section>")[0]


def test_files(page):
    assert (ROOT / "docs" / "index.html").stat().st_size > 20_000
    assert (ROOT / "docs" / ".nojekyll").exists()
    assert (ROOT / "docs" / "design.md").exists()


def test_style_and_scorer_inlined(page):
    _, html, _ = page
    assert (ROOT / "site" / "style.css").read_text(encoding="utf-8") in html
    assert (ROOT / "site" / "scorer.js").read_text(encoding="utf-8") in html
    shared = ROOT.parent / "_shared" / "site.css"  # present in the author's workspace, not in the repo
    if shared.exists():
        assert (ROOT / "site" / "style.css").read_bytes() == shared.read_bytes()


def test_embedded_data_equals_results(page, H):
    import pandas as pd

    _, _, d = page
    assert d["t_auto"] == H["thresholds"]["lr"]["t_auto"] and d["t_high"] == H["thresholds"]["lr"]["t_high"]
    web = json.loads((RES / "web_model.json").read_text(encoding="utf-8"))
    assert d["web"] == web
    f1 = pd.read_csv(RES / "tables" / "per_category_f1.csv")
    for i, c in enumerate(d["cats"]):
        v = f1[(f1.model == "lr") & (f1.split == "shift") & (f1.category == c)].f1.iloc[0]
        assert abs(d["f1"]["lr"]["shift"][i] - v) < 1e-4
    cur = pd.read_csv(RES / "tables" / "coverage_precision_lr.csv")
    assert len(d["curve"]["t"]) == len(cur)
    assert abs(sum(d["curve"]["cov_sh"]) - cur.coverage_shift.sum()) < 1e-3


def test_headline_numbers_shown(page, H):
    b, html, _ = page
    m, ti = H["metrics"], H["tiers"]
    for s in [b.br(m["lr"]["shift"]["macro_f1"]), b.br(m["lr"]["cv"]["macro_f1"]), b.br(m["rules"]["shift"]["macro_f1"]),
              b.pct(ti["shift"]["auto"]["share"], 0), b.pct(ti["shift"]["auto"]["precision"]),
              b.pct(ti["cv"]["auto"]["share"], 0), b.pct(ti["cv"]["auto"]["precision"]),
              b.br(H["thresholds"]["lr"]["t_auto"], 3)]:
        assert s in html, s


def test_page_is_slim(page):
    _, html, _ = page
    assert html.count('<div class="kpi">') == 3
    assert set(re.findall(r'<div class="panel[^"]*" id="([^"]+)"', html)) == {"p-thr", "p-cat", "p-try"}
    assert html.count('<div class="eq">') <= 4
    lim = _section(html, "limitacoes")
    assert lim.count("<li>") <= 5 and "callout warn" in lim
    assert "https://github.com/romulohsp21/bank-transaction-classifier#limitations" in lim
    refs = _section(html, "referencias")
    assert 3 <= refs.count("<li>") <= 5
    assert "licença MIT" in html and "Construído com assistência de IA (Claude)" in html
    assert len(html.encode("utf-8")) < 250_000


def test_synthetic_said_everywhere(page):
    _, html, _ = page
    assert "sintétic" in _section(html, "dados")
    assert "Todos os dados são sintéticos" in html
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "SYNTHETIC" in readme


def test_no_forbidden_names():
    """The repo never names the company the problem came from."""
    bad = re.compile("liz" + "ard", re.I)
    for p in ROOT.rglob("*"):
        if p.is_file() and p.suffix in {".py", ".md", ".html", ".js", ".json", ".csv", ".txt"} and "data" not in p.parts:
            assert not bad.search(p.read_text(encoding="utf-8", errors="ignore")), p


def test_replication_steps_name_files(page):
    _, html, _ = page
    rep = _section(html, "como-replicar")
    steps = re.findall(r"<li>(.*?)</li>", rep, re.S)
    assert 5 <= len(steps) <= 7
    for f in ["src/btc/taxonomy.py", "src/btc/generate.py", "src/btc/rules.py", "src/btc/models.py",
              "src/btc/pipeline.py", "src/btc/calibration.py", "src/btc/export.py", "site/scorer.js", "site/build_site.py"]:
        assert f in rep and (ROOT / f).exists(), f
    assert "python run_all.py" in rep


def test_build_is_reproducible(page):
    b, html, _ = page
    assert b.build().read_text(encoding="utf-8") == html
