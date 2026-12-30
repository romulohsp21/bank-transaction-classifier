"""Model 1: keyword rules (the baseline an analyst would write first).

An ordered list of (regex, category, direction). The first rule whose regex matches the
description and whose direction fits wins. If nothing matches, the most frequent category
of that direction in the training labels is returned.

Honesty note: the same person wrote these rules and the data generator, so in CV the rules
are favoured. No keyword may match only shift-set templates or names (checked by
tests/test_rules.py), so the shift set (new templates) stays a fair comparison.
"""
from __future__ import annotations

import re

import pandas as pd

# (pattern, category, direction: "C", "D" or "*")
RULES: list[tuple[str, str, str]] = [
    (r"MESMA TIT|CC PROPRIA|ENTRE CONTAS", "TRANSF_PROPRIA", "*"),
    (r"ESTORNO|\bEST\b|DEVOLU|DEVOLVID", "ESTORNO", "C"),
    (r"INTEGRALIZ|AUMENTO (DE )?CAPITAL|CAPITAL SOCIAL", "INTEGRALIZACAO_CAPITAL", "C"),
    (r"APORTE|EMPRESTIMO SOCIO", "APORTE_SOCIOS", "C"),
    (r"ANTECIP|ANTEC\b", "ANTECIPACAO", "C"),
    (r"LUCROS|DIVIDENDO", "DISTRIBUICAO_LUCROS", "D"),
    (r"PRO.?LABORE|RETIRADA", "RETIRADA_SOCIOS", "D"),
    (r"SALARI|FOLHA|FERIAS", "FOLHA", "D"),
    (r"\bDAS\b|SIMPLES", "SIMPLES", "D"),
    (r"DARF|IRPJ|CSLL|COFINS|\bPIS\b", "DARF", "D"),
    (r"\bGPS\b|INSS|PREVID", "INSS", "D"),
    (r"FGTS", "FGTS", "D"),
    (r"\bISS\b|ICMS|GARE|DARE\b", "ISS_ICMS", "D"),
    (r"\bIOF\b|JUROS|ENCARGO", "JUROS_IOF", "D"),
    (r"PARC(ELA)? ?EMPR|EMPREST|FINANC|PREST\b|CAPITAL (DE )?GIRO|AMORTIZ", "PARCELA_EMPRESTIMO", "D"),
    (r"LIB(ERACAO)? CRED|EMPREST|FINANC|CAPITAL (DE )?GIRO", "EMPRESTIMO_ENTRADA", "C"),
    (r"FATURA CARTAO|CARTAO CRED", "FATURA_CARTAO", "D"),
    (r"\bTAR\b|TARIFA|CESTA SERV|MANUT CONTA", "TARIFAS", "D"),
    (r"ALUGUEL|IMOBILIAR|IMOVE", "ALUGUEL", "D"),
    (r"ENERGIA|AGUA|LUZ", "UTILIDADES", "D"),
    (r"TELECOM|TELEFON|INTERNET", "TELECOM", "D"),
    (r"RESG|RESGATE|REND APLIC", "RESGATE_APLIC", "C"),
    (r"APLIC|INVEST|\bCDB\b|\bLCA\b|\bLCI\b", "APLICACAO", "D"),
    (r"CARTAO|VENDAS|\bPOS\b", "RECEB_CARTAO", "C"),
    (r"PIX|TED|DOC|BOLETO|COBRANCA|DEPOSITO|TRANSF|TITULO", "RECEB_CLIENTES", "C"),
    (r"PIX|TED|DOC|BOLETO|TITULO|FORNECEDOR", "FORNECEDORES", "D"),
]
_COMPILED = [(re.compile(p), c, d) for p, c, d in RULES]


class RuleClassifier:
    def fit(self, X: pd.DataFrame, y) -> "RuleClassifier":
        y = pd.Series(list(y), index=X.index)
        self.fallback_ = {d: y[X["direction"] == d].value_counts().idxmax() for d in ("C", "D")}
        return self

    def predict_one(self, desc: str, direction: str) -> str:
        for rx, cat, d in _COMPILED:
            if d in ("*", direction) and rx.search(desc):
                return cat
        return self.fallback_[direction]

    def predict(self, X: pd.DataFrame) -> list[str]:
        return [self.predict_one(s, d) for s, d in zip(X["description"], X["direction"])]
