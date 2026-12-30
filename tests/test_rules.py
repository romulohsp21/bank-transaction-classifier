"""The keyword rules must not peek at the shift set: no keyword may match only shift templates/names."""
from __future__ import annotations

import re

from btc import generate as g
from btc.rules import RULES


def _alternatives(pattern: str) -> list[str]:
    depth, cur, out = 0, "", []
    for ch in pattern:
        depth += ch == "("
        depth -= ch == ")"
        if ch == "|" and depth == 0:
            out.append(cur)
            cur = ""
        else:
            cur += ch
    return out + [cur]


def _texts(half: int) -> list[str]:
    tpl = [t for c in g.TEMPLATES.values() for t in c["train" if half == 0 else "shift"]]
    names = [w for lst in (g.COMPANY_WORDS, g.ACTIVITY_WORDS, g.ACQUIRERS, g.UTILITIES, g.TELECOMS, g.REALTY)
             for w in lst[half::2]]
    abbrev = (list(g.ABBREV) + [a for v in g.ABBREV.values() for a in v]) if half == 0 else []
    return tpl + names + abbrev


def test_no_rule_keyword_only_in_shift():
    train, shift = _texts(0), _texts(1)
    bad = []
    for pattern, cat, _ in RULES:
        for alt in _alternatives(pattern):
            rx = re.compile(alt)
            if any(rx.search(t) for t in shift) and not any(rx.search(t) for t in train):
                bad.append((cat, alt))
    assert not bad, bad
