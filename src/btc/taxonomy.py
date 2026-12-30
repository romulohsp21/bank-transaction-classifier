"""The 26 categories: a simplified chart of accounts for a small Brazilian company.

Each category has: a code, a Portuguese and an English name, the direction it can take
(C = credit / money in, D = debit / money out, B = both), a frequency weight (relative,
gives the class imbalance), the median amount in BRL and the log-normal spread of the
amount, and whether it is a rare corporate event that needs manual setup.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Category:
    code: str
    pt: str
    en: str
    direction: str  # "C", "D" or "B"
    weight: float
    median_amount: float
    sigma: float
    manual: bool = False


CATEGORIES: list[Category] = [
    # ---- money in
    Category("RECEB_CLIENTES", "Recebimento de clientes", "Customer receipts", "C", 17.0, 1800, 1.0),
    Category("RECEB_CARTAO", "Vendas em cartão (adquirente)", "Card acquirer settlements", "C", 9.0, 2500, 0.9),
    Category("ANTECIPACAO", "Antecipação de recebíveis", "Receivables prepayment", "C", 2.5, 9000, 0.8),
    Category("EMPRESTIMO_ENTRADA", "Entrada de empréstimo", "Loan disbursement", "C", 0.8, 60000, 0.8),
    Category("RESGATE_APLIC", "Resgate de aplicação", "Investment redemption", "C", 2.5, 8000, 1.0),
    Category("APORTE_SOCIOS", "Aporte de sócios", "Partner contribution", "C", 1.2, 10000, 0.9),
    Category("ESTORNO", "Estornos e devoluções", "Reversals and refunds", "C", 1.2, 300, 1.2),
    Category("INTEGRALIZACAO_CAPITAL", "Integralização de capital", "Capital paid in", "C", 0.3, 50000, 0.8, True),
    # ---- money out
    Category("FORNECEDORES", "Pagamento a fornecedores", "Supplier payments", "D", 16.0, 2200, 1.1),
    Category("FOLHA", "Folha de pagamento", "Payroll", "D", 7.0, 2600, 0.6),
    Category("RETIRADA_SOCIOS", "Pró-labore e retiradas", "Partner withdrawals", "D", 2.5, 6000, 0.7),
    Category("SIMPLES", "Simples Nacional (DAS)", "Simples Nacional tax", "D", 2.0, 3500, 0.8),
    Category("DARF", "Tributos federais (DARF)", "Federal taxes", "D", 2.5, 2800, 1.0),
    Category("INSS", "INSS / GPS", "Social security", "D", 1.5, 2200, 0.7),
    Category("FGTS", "FGTS", "Severance fund (FGTS)", "D", 1.5, 1400, 0.7),
    Category("ISS_ICMS", "Tributos estaduais e municipais", "State and city taxes", "D", 1.5, 1600, 0.9),
    Category("TARIFAS", "Tarifas bancárias", "Bank fees", "D", 8.0, 25, 0.9),
    Category("JUROS_IOF", "Juros e IOF", "Interest and IOF", "D", 3.0, 90, 1.1),
    Category("PARCELA_EMPRESTIMO", "Parcela de empréstimo", "Loan instalment", "D", 2.0, 4500, 0.7),
    Category("ALUGUEL", "Aluguel", "Rent", "D", 1.2, 5000, 0.5),
    Category("UTILIDADES", "Energia e água", "Electricity and water", "D", 2.5, 900, 0.8),
    Category("TELECOM", "Telefone e internet", "Phone and internet", "D", 1.5, 300, 0.6),
    Category("FATURA_CARTAO", "Fatura do cartão empresarial", "Company card bill", "D", 1.5, 4000, 0.8),
    Category("APLICACAO", "Aplicação financeira", "Investment", "D", 2.5, 10000, 1.0),
    Category("DISTRIBUICAO_LUCROS", "Distribuição de lucros", "Profit distribution", "D", 0.4, 30000, 0.8, True),
    # ---- either direction
    Category("TRANSF_PROPRIA", "Transferência entre contas próprias", "Own-account transfer", "B", 5.0, 7000, 1.0),
]

CODES: list[str] = [c.code for c in CATEGORIES]
BY_CODE: dict[str, Category] = {c.code: c for c in CATEGORIES}
MANUAL: frozenset[str] = frozenset(c.code for c in CATEGORIES if c.manual)


def allowed(direction: str) -> list[str]:
    """Categories compatible with a transaction direction ("C" or "D")."""
    return [c.code for c in CATEGORIES if c.direction in (direction, "B")]
