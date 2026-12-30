"""The SYNTHETIC generator is reproducible and the shift set shares no names/templates with training."""
from __future__ import annotations

import pandas as pd
import pytest

from btc.generate import TEMPLATES, generate, generate_all
from btc.taxonomy import BY_CODE, CODES, allowed


@pytest.fixture(scope="module")
def data():
    return generate_all()


def test_reproducible():
    a = generate(800, "train", seed=7)
    b = generate(800, "train", seed=7)
    pd.testing.assert_frame_equal(a, b)
    assert not generate(800, "train", seed=8).equals(a)


def test_sizes_and_columns(data):
    tr, sh = data
    assert len(tr) == 20_000 and len(sh) == 5_000
    assert set(tr.category_clean) == set(CODES) and set(sh.category_clean) == set(CODES)
    for df in data:
        assert (df.amount > 0).all()
        assert df.description.str.upper().eq(df.description).all()
        assert df.description.map(lambda s: s.isascii()).all()


def test_directions_follow_taxonomy(data):
    for df in data:
        for c, d in zip(df.category_clean, df.direction):
            assert BY_CODE[c].direction in (d, "B")
        # noisy labels stay direction-compatible
        for c, d in zip(df.category, df.direction):
            assert c in allowed(d)


def test_label_noise_rate(data):
    tr, sh = data
    for df in (tr, sh):
        assert 0.02 < df.noisy.mean() < 0.04
        assert ((df.category != df.category_clean) == (df.noisy == 1)).all()


def test_no_shared_counterparts(data):
    tr, sh = data
    a, b = set(tr.counterpart) - {""}, set(sh.counterpart) - {""}
    assert a and b and not (a & b)
    # not even a shared name word (legal forms like LTDA excepted)
    words = lambda s: {w for n in s for w in n.split()} - {"LTDA", "ME", "EIRELI", "SA", "EPP", "DE", "DO", "CIA"}
    assert not (words(a) & words(b))


def test_no_shared_templates(data):
    tr, sh = data
    for c in CODES:
        assert not set(TEMPLATES[c]["train"]) & set(TEMPLATES[c]["shift"])
    all_train = {t for c in CODES for t in TEMPLATES[c]["train"]}
    all_shift = {t for c in CODES for t in TEMPLATES[c]["shift"]}
    assert not all_train & all_shift
    assert not set(tr.template) & set(sh.template)
    assert not set(tr.description) & set(sh.description)  # no identical description either
