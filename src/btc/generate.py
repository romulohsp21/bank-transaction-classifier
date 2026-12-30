"""SYNTHETIC bank-statement generator (company accounts, Brazilian statement style).

Nothing here comes from a real bank, company or person. The generator writes one row per
transaction with:

    description      the statement text, as a bank would print it
    amount           BRL, always positive
    direction        "C" (credit, money in) or "D" (debit, money out)
    category         observed label (with ~3% label noise)
    category_clean   the label before noise (used for evaluation, as an "audited" label)
    template         the template the description came from (for leakage checks)
    counterpart      the invented counterpart name inserted, or "" if none
    noisy            1 if the observed label was flipped

Two groups share nothing but the taxonomy and the noise process:

* "train": training templates + the first half of every name list;
* "shift": a different set of templates (a "new bank's" style) + the second half of
  every name list. It measures how much is lost when descriptions look different.

How a row is made:
    1. draw a category from the frequency weights in taxonomy.py;
    2. draw a template of that category from the group's template list;
    3. fill the slots ({pj} company, {pf} person, {acq} card acquirer, {dt} date, ...);
    4. apply statement noise: abbreviations, random IDs and dates, truncation to the
       field width, double spaces; uppercase; no accents;
    5. draw an amount from the category's log-normal;
    6. flip the label to another category of the same direction with probability 3%.

Usage:
    from btc.generate import generate
    train = generate(20_000, "train", seed=20261230)
"""
from __future__ import annotations

import string
import unicodedata

import numpy as np
import pandas as pd

from .taxonomy import BY_CODE, CATEGORIES, CODES, allowed

LABEL_NOISE = 0.03
N_TRAIN, N_SHIFT = 20_000, 5_000
SEED_TRAIN, SEED_SHIFT = 20261230, 20261231

# --------------------------------------------------------------------------- name lists
# Every list is split in two halves: [0::2] -> train, [1::2] -> shift. All names are
# invented; person names are random combinations of common given names and surnames.
COMPANY_WORDS = """ALVORADA HORIZONTE PRIMAVERA ATLANTICO PIONEIRA ESTRELA AURORA BOAVISTA
SOLNASCENTE MONTEVERDE RIOAZUL PEDRABRANCA VALEDOURO CAMPOBELO SERRANA LITORANEA PLANALTO
CRISTAL ARCOIRIS OASIS MERIDIANO TROPICAL IPE JATOBA AROEIRA GIRASSOL CANDEIAS MIRANTE
BANDEIRANTE CORDILHEIRA NASCENTE CATAVENTO VERTENTE TERRANOVA RIOSUL CAPIXABA""".split()
ACTIVITY_WORDS = """COMERCIO DISTRIBUIDORA SERVICOS ALIMENTOS TRANSPORTES CONSTRUCOES EMBALAGENS
METALURGICA INFORMATICA PAPELARIA AUTOPECAS FARMACIA MATERIAIS LOGISTICA TEXTIL QUIMICA
ELETRICA HIDRAULICA GRAFICA PLASTICOS MOVEIS VIDRACARIA REFRIGERACAO LIMPEZA CONSULTORIA
TECNOLOGIA AGROPECUARIA CEREAIS LATICINIOS CARNES""".split()
LEGAL_FORMS = ["LTDA", "LTDA", "LTDA", "ME", "EIRELI", "SA", "EPP"]  # shared: legal forms are generic

FIRST_NAMES = """JOAO MARIA ANA CARLOS PAULO LUCIA PEDRO JULIANA MARCOS FERNANDA RAFAEL PATRICIA
LUCAS CAMILA BRUNO ALINE DIEGO LETICIA THIAGO RENATA GUSTAVO PRISCILA RODRIGO VANESSA
FELIPE TATIANA LEANDRO DANIELA EDUARDO SIMONE ANDRE CRISTINA FABIO LARISSA VITOR BEATRIZ
HENRIQUE MONICA SERGIO CAROLINA""".split()
SURNAMES = """SILVA SANTOS OLIVEIRA SOUZA LIMA PEREIRA FERREIRA COSTA RODRIGUES ALMEIDA NASCIMENTO
CARVALHO ARAUJO RIBEIRO GOMES MARTINS ROCHA BARBOSA MOREIRA MELO CARDOSO TEIXEIRA CORREIA
DIAS MENDES CASTRO PINTO MONTEIRO FREITAS NUNES VIEIRA BATISTA CAMPOS MOURA LOPES REIS""".split()

ACQUIRERS = ["PAGAMAX", "TAPPAY", "CARTONET", "MAQFACIL", "VENDIX", "PAYSUL", "CREDPOS", "LOJAPAG"]
UTILITIES = ["ENERGISUL", "AGUAS DO VALE", "LUZNORTE DISTRIB", "SANEAR CIA", "FORCA E LUZ OESTE",
             "HIDRO CENTRAL", "ELETRO LESTE", "AGUAS SERRANAS"]
TELECOMS = ["VOXNET TELECOM", "FIBRAMAIS", "CONECTA TELEFONIA", "SINALNET", "LINKAR TELECOM",
            "ONDAFIBRA", "TELEVIA", "NUVEMNET"]
REALTY = ["IMOBILIARIA", "GESTAO PATRIMONIAL", "ADM IMOVEIS", "LOCADORA PREDIAL"]
UFS = ["SP", "MG", "RJ", "PR", "SC", "RS", "BA", "GO", "PE", "CE", "ES", "MT"]
DARF_CODES = ["2089", "2372", "8109", "2172", "0561", "1708", "5952", "3208"]

# --------------------------------------------------------------------------- templates
# Slots: {pj} company  {pf} person  {any} company or person  {acq} acquirer  {util} utility
# {tel} telecom  {imob} real-estate company  {bank} 3-digit bank code  {dt} dd/mm
# {comp} mm/yyyy  {parc} instalment nn/nn  {num} digits  {id} alphanumeric id  {uf} state
# {darf} federal tax code  {f4} last 4 card digits
# A leading "C|" or "D|" fixes the direction (only needed for TRANSF_PROPRIA).
TEMPLATES: dict[str, dict[str, list[str]]] = {
    "RECEB_CLIENTES": {
        "train": ["PIX RECEBIDO {any}", "PIX RECEB {dt} {any}", "TED RECEBIDA {bank} {any}",
                  "DOC RECEBIDO {any}", "LIQUIDACAO COBRANCA {id}", "LIQ BOLETO {pj}",
                  "CRED COBRANCA BOLETO {num}", "DEPOSITO {any}", "TRANSF RECEBIDA {any}"],
        "shift": ["RECEBIMENTO PIX DE {any}", "CREDITO TRANSF PIX {any} CHAVE {id}",
                  "BAIXA TITULO COBRANCA {num} {pj}"],
    },
    "RECEB_CARTAO": {
        "train": ["CRED VENDAS {acq} DEBITO", "CRED {acq} CREDITO {num}", "{acq} VENDAS CARTAO {dt}",
                  "LIQUIDACAO {acq} {id}", "RECEB CARTAO {acq} PARC {parc}"],
        "shift": ["REPASSE ADQUIRENCIA {acq}", "{acq} PAGAMENTO LOJISTA {num}"],
    },
    "ANTECIPACAO": {
        "train": ["ANTECIPACAO RECEBIVEIS {acq}", "ANTECIP CARTAO {acq} {id}", "CRED ANTECIPACAO {num}",
                  "ANTECIPACAO DUPLICATAS {id}"],
        "shift": ["ADIANTAMENTO RECEBIVEIS {acq}", "DESCONTO DE TITULOS LIBERACAO {num}"],
    },
    "EMPRESTIMO_ENTRADA": {
        "train": ["LIB CRED CAPITAL GIRO {num}", "CREDITO EMPRESTIMO CONTRATO {num}",
                  "LIBERACAO FINANCIAMENTO {id}", "CRED LINHA CAPITAL DE GIRO {id}"],
        "shift": ["DESEMBOLSO OPERACAO CREDITO {num}", "CREDITO CONTRATO MUTUO BANCARIO {id}"],
    },
    "RESGATE_APLIC": {
        "train": ["RESGATE CDB {num}", "RESG AUTOMATICO INVEST", "RESGATE FUNDO DI {id}",
                  "REND APLIC AUTOMATICA", "RESG LCA {num}"],
        "shift": ["VENCIMENTO COMPROMISSADA {num}", "RETORNO INVESTIMENTO RENDA FIXA {id}"],
    },
    "APORTE_SOCIOS": {
        "train": ["PIX RECEBIDO {pf}", "APORTE SOCIO {pf}", "TED RECEBIDA {bank} {pf} APORTE",
                  "TRANSF RECEBIDA {pf} EMPRESTIMO SOCIO"],
        "shift": ["CREDITO PIX {pf} REF APORTE", "RECEBIMENTO PIX DE {pf}"],
    },
    "ESTORNO": {
        "train": ["ESTORNO {id}", "ESTORNO TARIFA {num}", "DEVOLUCAO PIX {any}", "EST DEB AUT {num}",
                  "TED DEVOLVIDA {any}"],
        "shift": ["REVERSAO LANCAMENTO {id}", "PIX DEVOLVIDO PELO RECEBEDOR {any}"],
    },
    "INTEGRALIZACAO_CAPITAL": {
        "train": ["INTEGRALIZACAO CAPITAL SOCIAL {pf}", "TED RECEBIDA {bank} {pf} AUMENTO CAPITAL",
                  "AUMENTO DE CAPITAL {pf}"],
        "shift": ["SUBSCRICAO CAPITAL {pf}", "CREDITO INTEGRALIZ QUOTAS {pf}"],
    },
    "FORNECEDORES": {
        "train": ["PIX ENVIADO {pj}", "PIX ENV {dt} {pj}", "TED ENVIADA {bank} {pj}", "PAGTO BOLETO {pj}",
                  "PAG TITULO {num} {pj}", "DOC ENVIADO {pj}", "PIX ENVIADO {pf}", "PAGAMENTO FORNECEDOR {pj}"],
        "shift": ["TRANSF PIX P/ {pj}", "LIQUIDACAO BOLETO CEDENTE {pj}", "PAGAMENTO PIX PARA {pj} CHAVE {id}"],
    },
    "FOLHA": {
        "train": ["PAG SALARIO {pf}", "FOLHA PAGAMENTO {comp}", "PIX ENVIADO {pf}", "CRED SALARIO LOTE {num}",
                  "TED SALARIO {pf}", "PAGTO FERIAS {pf}", "ADIANT SALARIAL {pf}"],
        "shift": ["REMUNERACAO FUNCIONARIO {pf}", "PAGAMENTO PIX PARA {pf}", "LOTE FOLHA {num} REF {comp}"],
    },
    "RETIRADA_SOCIOS": {
        "train": ["PRO LABORE {pf}", "PIX ENVIADO {pf}", "RETIRADA SOCIO {pf}", "TED ENVIADA {bank} {pf} PRO LABORE"],
        "shift": ["PRO-LABORE REF {comp} {pf}", "TRANSF PIX P/ {pf}"],
    },
    "SIMPLES": {
        "train": ["PAGTO DAS SIMPLES NACIONAL {comp}", "DAS SIMPLES NAC {num}", "SIMPLES NACIONAL {comp}",
                  "PAG TRIBUTO DAS {num}"],
        "shift": ["DOCUMENTO ARRECADACAO SIMPLES {comp}", "RECOLHIMENTO DAS {comp}"],
    },
    "DARF": {
        "train": ["PAGTO DARF {darf}", "DARF {darf} {comp}", "PAG TRIBUTOS FEDERAIS DARF", "DARF IRPJ {comp}",
                  "DARF COFINS {comp}"],
        "shift": ["RECEITA FEDERAL COD {darf} {comp}", "IMPOSTO FEDERAL DARF NUMERADO {num}"],
    },
    "INSS": {
        "train": ["PAGTO GPS {num}", "GPS INSS {comp}", "INSS {comp}", "PAG GUIA PREVIDENCIA SOCIAL"],
        "shift": ["CONTRIB PREVIDENCIARIA {comp}", "DCTFWEB PREVIDENCIA {num}"],
    },
    "FGTS": {
        "train": ["FGTS {comp}", "PAGTO FGTS GRF {num}", "GUIA FGTS {comp}", "FGTS DIGITAL {num}"],
        "shift": ["RECOLHIMENTO FUNDO GARANTIA {comp}", "FGTS RESCISORIO {pf}"],
    },
    "ISS_ICMS": {
        "train": ["PAGTO ISS {comp}", "ISS PREFEITURA {num}", "GARE ICMS {num}", "ICMS {uf} {comp}", "DARE ICMS {num}"],
        "shift": ["IMPOSTO MUNICIPAL SERVICOS {comp}", "GNRE ICMS ST {uf} {num}"],
    },
    "TARIFAS": {
        "train": ["TARIFA PACOTE SERVICOS", "TAR MANUT CONTA {comp}", "TARIFA TED {num}", "TAR COBRANCA {num}",
                  "TARIFA PIX {id}", "TAR EMISSAO BOLETO", "CESTA SERVICOS PJ"],
        "shift": ["MENSALIDADE PLANO CONTA EMPRESA", "COBRANCA SERVICO BANCARIO {num}"],
    },
    "JUROS_IOF": {
        "train": ["IOF {num}", "IOF ADICIONAL", "JUROS CHEQUE ESPECIAL", "JUROS LIMITE CONTA {comp}",
                  "ENCARGOS LIMITE CREDITO", "JUROS MORA {num}"],
        "shift": ["IMPOSTO OPERACOES FINANCEIRAS {comp}", "ENCARGO SALDO DEVEDOR {comp}"],
    },
    "PARCELA_EMPRESTIMO": {
        "train": ["PARC EMPREST {parc}", "DEB PARCELA CAPITAL GIRO {parc}", "PREST FINANCIAMENTO {num}",
                  "AMORTIZACAO EMPRESTIMO {parc}", "DEB CONTRATO {num} PARC {parc}"],
        "shift": ["LIQ PRESTACAO OPERACAO CREDITO {parc}", "PAGAMENTO CONTRATO MUTUO {num} {parc}"],
    },
    "ALUGUEL": {
        "train": ["ALUGUEL {comp}", "PIX ENVIADO {imob} ALUGUEL", "PAGTO BOLETO {imob}",
                  "TED ENVIADA {bank} {pf} ALUGUEL"],
        "shift": ["LOCACAO IMOVEL REF {comp}", "TRANSF PIX P/ {imob}"],
    },
    "UTILIDADES": {
        "train": ["DEB AUT {util}", "CONTA ENERGIA {util}", "PAGTO CONTA AGUA {util}", "DEB AUTOMATICO {util} {num}"],
        "shift": ["CONVENIO {util} FATURA {num}", "ARRECADACAO {util}"],
    },
    "TELECOM": {
        "train": ["DEB AUT {tel}", "PAGTO FATURA {tel}", "{tel} INTERNET {comp}"],
        "shift": ["CONVENIO {tel} FATURA {num}", "PLANO DADOS {tel}"],
    },
    "FATURA_CARTAO": {
        "train": ["PAG FATURA CARTAO {num}", "PAGTO CARTAO CREDITO EMPRESARIAL", "DEB FATURA CARTAO CORP {num}"],
        "shift": ["LIQUIDACAO FATURA CARTAO EMPRESA {comp}", "PGTO FATURA CC FINAL {f4}"],
    },
    "APLICACAO": {
        "train": ["APLICACAO CDB {num}", "APLIC AUTOMATICA INVEST", "APLICACAO FUNDO DI {id}", "APLIC LCA {num}"],
        "shift": ["COMPRA COMPROMISSADA {num}", "INVESTIMENTO RENDA FIXA {id}"],
    },
    "DISTRIBUICAO_LUCROS": {
        "train": ["DISTRIBUICAO LUCROS {pf}", "TED ENVIADA {bank} {pf} DIVIDENDOS", "PAGTO LUCROS SOCIO {pf}"],
        "shift": ["ANTECIPACAO DE LUCROS {pf}", "TRANSF PIX P/ {pf} REF LUCROS"],
    },
    "TRANSF_PROPRIA": {
        "train": ["TRANSF MESMA TITULARIDADE", "TED MESMA TITULARIDADE {bank}", "TRANSF ENTRE CONTAS {num}",
                  "D|PIX ENVIADO MESMA TITULARIDADE", "C|PIX RECEBIDO MESMA TITULARIDADE", "TRANSF CC PROPRIA {num}"],
        "shift": ["MOVIMENTACAO ENTRE CONTAS DO TITULAR {num}", "PIX CONTA PROPRIA {bank}"],
    },
}

# Statement abbreviations: each occurrence is replaced with probability P_ABBREV.
ABBREV = {
    "PAGAMENTO": ["PAGTO", "PGTO", "PAG"], "TRANSFERENCIA": ["TRANSF", "TRF"], "RECEBIDO": ["RECEB", "REC"],
    "RECEBIDA": ["RECEB", "REC"], "ENVIADO": ["ENV"], "ENVIADA": ["ENV"], "AUTOMATICO": ["AUT", "AUTOM"],
    "AUTOMATICA": ["AUT", "AUTOM"], "CREDITO": ["CRED", "CR"], "DEBITO": ["DEB"], "LIQUIDACAO": ["LIQ"],
    "ANTECIPACAO": ["ANTECIP", "ANTEC"], "EMPRESTIMO": ["EMPREST", "EMPR"], "FINANCIAMENTO": ["FINANC", "FIN"],
    "PARCELA": ["PARC"], "APLICACAO": ["APLIC"], "RESGATE": ["RESG"], "TARIFA": ["TAR", "TRF"],
    "COMERCIO": ["COM", "COMERC"], "DISTRIBUIDORA": ["DISTRIB", "DIST"], "SERVICOS": ["SERV", "SERVS"],
    "RECEBIMENTO": ["RECEBTO", "RECEB"], "CONTRATO": ["CONTR", "CTR"], "FUNCIONARIO": ["FUNC"],
    "MOVIMENTACAO": ["MOVIM"], "PREVIDENCIARIA": ["PREVID"], "RECOLHIMENTO": ["RECOLH"],
    "TITULARIDADE": ["TITULAR", "TIT"], "CONSTRUCOES": ["CONSTR"], "TRANSPORTES": ["TRANSP"],
}
P_ABBREV, P_DATE_PREFIX, P_ID_SUFFIX, P_TRUNC, P_DOUBLE_SPACE = 0.30, 0.15, 0.25, 0.25, 0.05


def _strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


class _Names:
    """Name pools of one group (train or shift): disjoint halves of every list."""

    def __init__(self, group: str):
        h = 0 if group == "train" else 1
        self.company = COMPANY_WORDS[h::2]
        self.activity = ACTIVITY_WORDS[h::2]
        self.first = FIRST_NAMES[h::2]
        self.surname = SURNAMES[h::2]
        self.acq = ACQUIRERS[h::2]
        self.util = UTILITIES[h::2]
        self.tel = TELECOMS[h::2]
        self.realty = REALTY[h::2]


def _company(rng, nm: _Names) -> str:
    word = rng.choice(nm.company)
    act = rng.choice(nm.activity)
    if rng.random() < 0.3:  # two-word brand
        word = f"{word} {rng.choice(nm.company)}"
    return f"{word} {act} {rng.choice(LEGAL_FORMS)}"


def _person(rng, nm: _Names) -> str:
    parts = [rng.choice(nm.first)]
    if rng.random() < 0.4:
        parts.append(rng.choice(nm.surname))
    parts.append(rng.choice(nm.surname))
    return " ".join(parts)


def _fill(template: str, rng, nm: _Names) -> tuple[str, str]:
    """Fill the slots of one template. Returns (text, counterpart name or "")."""
    counterpart = ""
    out = template
    if "{any}" in out:
        out = out.replace("{any}", "{pj}" if rng.random() < 0.6 else "{pf}")
    if "{pj}" in out:
        counterpart = _company(rng, nm)
        out = out.replace("{pj}", counterpart)
    if "{pf}" in out:
        counterpart = _person(rng, nm)
        out = out.replace("{pf}", counterpart)
    for slot, pool in (("{acq}", nm.acq), ("{util}", nm.util), ("{tel}", nm.tel)):
        if slot in out:
            counterpart = str(rng.choice(pool))
            out = out.replace(slot, counterpart)
    if "{imob}" in out:
        counterpart = f"{rng.choice(nm.realty)} {rng.choice(nm.company)}"
        out = out.replace("{imob}", counterpart)
    def parc():
        n = int(rng.choice([6, 12, 18, 24, 36, 48]))
        return f"{int(rng.integers(1, n + 1)):02d}/{n:02d}"

    makers = {  # every occurrence of a slot gets a fresh random value
        "{bank}": lambda: f"{int(rng.integers(1, 999)):03d}",
        "{dt}": lambda: f"{int(rng.integers(1, 29)):02d}/{int(rng.integers(1, 13)):02d}",
        "{comp}": lambda: f"{int(rng.integers(1, 13)):02d}/{int(rng.integers(2023, 2027))}",
        "{parc}": parc,
        "{num}": lambda: str(int(rng.integers(10 ** 3, 10 ** 9))),
        "{id}": lambda: "".join(rng.choice(list(string.ascii_uppercase + string.digits),
                                           size=int(rng.integers(6, 11)))),
        "{uf}": lambda: str(rng.choice(UFS)),
        "{darf}": lambda: str(rng.choice(DARF_CODES)),
        "{f4}": lambda: f"{int(rng.integers(0, 10000)):04d}",
    }
    for k, make in makers.items():
        while k in out:
            out = out.replace(k, make(), 1)
    return out, counterpart


def _noise(text: str, rng) -> str:
    words = []
    for w in text.split(" "):
        if w in ABBREV and rng.random() < P_ABBREV:
            w = str(rng.choice(ABBREV[w]))
        words.append(w)
    text = " ".join(words)
    if rng.random() < P_DATE_PREFIX:
        text = f"{int(rng.integers(1, 29)):02d}/{int(rng.integers(1, 13)):02d} {text}"
    if rng.random() < P_ID_SUFFIX:
        kind = rng.integers(0, 3)
        if kind == 0:
            text += " ID " + "".join(rng.choice(list(string.ascii_uppercase + string.digits), size=8))
        elif kind == 1:
            text += f" NR {int(rng.integers(10 ** 5, 10 ** 6))}"
        else:
            text += f" AUT {int(rng.integers(10 ** 5, 10 ** 6))}"
    if rng.random() < P_TRUNC:
        text = text[: int(rng.integers(30, 46))].rstrip()
    if rng.random() < P_DOUBLE_SPACE:
        sp = [i for i, c in enumerate(text) if c == " "]
        if sp:
            i = int(rng.choice(sp))
            text = text[:i] + " " + text[i:]
    return _strip_accents(text).upper()


def generate(n: int, group: str, seed: int, label_noise: float = LABEL_NOISE) -> pd.DataFrame:
    """Generate n SYNTHETIC transactions of one group ("train" or "shift")."""
    if group not in ("train", "shift"):
        raise ValueError(group)
    rng = np.random.default_rng(seed)
    nm = _Names(group)
    w = np.array([c.weight for c in CATEGORIES], dtype=float)
    cats = rng.choice(len(CATEGORIES), size=n, p=w / w.sum())
    rows = []
    for ci in cats:
        cat = CATEGORIES[ci]
        tpl = str(rng.choice(TEMPLATES[cat.code][group]))
        direction = cat.direction
        if tpl[:2] in ("C|", "D|"):
            direction, tpl = tpl[0], tpl[2:]
        if direction == "B":
            direction = "C" if rng.random() < 0.5 else "D"
        text, counterpart = _fill(tpl, rng, nm)
        desc = _noise(text, rng)
        amount = round(float(cat.median_amount * np.exp(cat.sigma * rng.standard_normal())), 2)
        observed, noisy = cat.code, 0
        if rng.random() < label_noise:
            others = [c for c in allowed(direction) if c != cat.code]
            observed, noisy = str(rng.choice(others)), 1
        rows.append((desc, max(amount, 0.01), direction, observed, cat.code, tpl, counterpart, noisy))
    df = pd.DataFrame(rows, columns=["description", "amount", "direction", "category", "category_clean",
                                     "template", "counterpart", "noisy"])
    df.insert(0, "group", group)
    return df


def generate_all() -> tuple[pd.DataFrame, pd.DataFrame]:
    return generate(N_TRAIN, "train", SEED_TRAIN), generate(N_SHIFT, "shift", SEED_SHIFT)


assert set(TEMPLATES) == set(CODES), "every category needs templates"
assert all(BY_CODE[c].direction for c in TEMPLATES)
