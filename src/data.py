"""Camada silver: padronização, tipagem e limpeza das tabelas bronze da PEDE.

As funções deste módulo são puras (pandas), para que as regras de limpeza possam
ser testadas fora do Databricks (ver tests/test_data.py). O notebook
03_silver.ipynb lê as tabelas bronze, chama `construir_silver` e grava o resultado.

Entrada esperada: um DataFrame por ano, com as colunas já normalizadas pela
ingestão bronze (minúsculas, sem acento, "_" no lugar de espaços) e todos os
valores como texto ou nulo.
"""

from __future__ import annotations

import re
import unicodedata
from datetime import date, datetime

import pandas as pd

ANOS = [2022, 2023, 2024, 2025]

# Colunas que mudam de nome entre os anos -> nome padronizado na silver.
# A coluna do INDE e da Pedra do ano corrente tem um nome diferente a cada ano.
MAPA_COLUNAS = {
    2022: {"idade_22": "idade", "inde_22": "inde", "pedra_22": "pedra", "defas": "defasagem",
           "matem": "nota_mat", "portug": "nota_por", "ingles": "nota_ing"},
    2023: {"inde_2023": "inde", "pedra_2023": "pedra",
           "mat": "nota_mat", "por": "nota_por", "ing": "nota_ing"},
    2024: {"inde_2024": "inde", "pedra_2024": "pedra",
           "mat": "nota_mat", "por": "nota_por", "ing": "nota_ing"},
    2025: {"inde_2025": "inde", "pedra_2025": "pedra",
           "mat": "nota_mat", "por": "nota_por", "ing": "nota_ing"},
}

INDICADORES = ["inde", "iaa", "ieg", "ips", "ipp", "ida", "ipv", "ian"]
NOTAS = ["nota_mat", "nota_por", "nota_ing"]

# Tolerância para valores levemente acima de 10 (ex.: IPV 10,01 em 2023 e IAA 10,002
# em 2024), tratados como erro de arredondamento e ajustados para 10.
TOLERANCIA_MAXIMO = 0.05
FAIXA_DEFASAGEM = (-5, 5)

# Esquema final da silver: nome -> tipo Spark (usado pelo notebook ao gravar a tabela).
ESQUEMA_SILVER = {
    "ra": "STRING",
    "ano_pede": "INT",
    "escala_fases": "STRING",
    "fase": "INT",
    "fase_ideal": "INT",
    "casa_magica": "BOOLEAN",
    "defasagem": "INT",
    "idade": "INT",
    "genero": "STRING",
    "ano_ingresso": "INT",
    "anos_no_programa": "INT",
    "tipo_instituicao": "STRING",
    "pedra": "STRING",
    "inde": "DOUBLE",
    "iaa": "DOUBLE",
    "ieg": "DOUBLE",
    "ips": "DOUBLE",
    "ipp": "DOUBLE",
    "ida": "DOUBLE",
    "ipv": "DOUBLE",
    "ian": "DOUBLE",
    "nota_mat": "DOUBLE",
    "nota_por": "DOUBLE",
    "nota_ing": "DOUBLE",
    "n_avaliacoes": "INT",
    "flag_inde_incluir": "BOOLEAN",
    "flag_valor_ajustado": "BOOLEAN",
    "flag_defasagem_inconsistente": "BOOLEAN",
}

# Colunas da bronze que NÃO vão para a silver, e o motivo (documentação do pipeline).
COLUNAS_DESCARTADAS = {
    "nome / nome_anonimizado": "identificador pessoal; o RA já identifica o aluno",
    "avaliador1..6": "em 2025 contém nomes reais de avaliadores (dado pessoal)",
    "data_de_nasc / ano_nasc": "dado pessoal; a idade já está disponível",
    "turma / escola": "quasi-identificadores, sem uso analítico previsto",
    "rec_av1..4 / rec_psicologia / indicado / atingiu_pv": "preenchidos apenas em 2022",
    "cg / cf / ct": "rankings derivados do INDE, preenchidos apenas em 2022",
    "destaque_*": "textos derivados dos indicadores, preenchidos apenas em 2022",
    "pedra_20..24 / inde_22..24": "histórico; na silver o histórico vem do próprio ano de cada registro",
    "ativo_inativo": "valor constante ('Cursando')",
}


# --------------------------------------------------------------------------- #
# Conversões de valores individuais
# --------------------------------------------------------------------------- #
def _vazio(valor) -> bool:
    if valor is None:
        return True
    try:
        return bool(pd.isna(valor))
    except (TypeError, ValueError):
        return False


def _sem_acento(texto: str) -> str:
    return unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode()


def para_float(valor) -> float | None:
    """Converte texto em número; devolve None para vazio ou texto não numérico ('INCLUIR')."""
    if _vazio(valor):
        return None
    try:
        return float(str(valor).replace(",", ".").strip())
    except ValueError:
        return None


def para_int(valor) -> int | None:
    numero = para_float(valor)
    return None if numero is None else int(round(numero))


def converter_fase(valor) -> int | None:
    """Extrai o número da fase. 'ALFA' -> 0, 'FASE 3' -> 3, '7E' -> 7, '10A' -> 10, '9' -> 9.

    Em 2024 e 2025 a coluna `fase` traz a fase concatenada com a letra da turma ('7E').
    """
    if _vazio(valor):
        return None
    texto = str(valor).strip().upper()
    if texto.startswith("ALFA"):
        return 0
    encontrado = re.search(r"\d+", texto)
    return int(encontrado.group()) if encontrado else None


def converter_fase_ideal(valor) -> int | None:
    """'Fase 2 (5º e 6º ano)' -> 2, 'ALFA  (2º e 3º ano)' -> 0, 'Fase 11 (Casa Mágica)' -> 11."""
    return converter_fase(valor)


def converter_idade(valor) -> int | None:
    """Converte a idade, corrigindo valores que o Excel gravou como data.

    Em 2023, parte das idades veio como data do sistema do Excel (ex.: '1900-01-11'),
    que corresponde ao número de série 11, ou seja, 11 anos.
    """
    if _vazio(valor):
        return None
    if isinstance(valor, (datetime, date)):
        data = valor if isinstance(valor, date) else valor.date()
    else:
        texto = str(valor).strip()
        numero = para_float(texto)
        if numero is not None:
            return int(numero)
        try:
            data = pd.to_datetime(texto).date()
        except (ValueError, TypeError):
            return None
    if isinstance(data, datetime):
        data = data.date()
    if data.year == 1900:
        return (data - date(1899, 12, 31)).days
    return None


def normalizar_genero(valor) -> str | None:
    """'Menina'/'Feminino' -> 'F'; 'Menino'/'Masculino' -> 'M'."""
    if _vazio(valor):
        return None
    texto = _sem_acento(str(valor)).strip().lower()
    if texto in {"menina", "feminino"}:
        return "F"
    if texto in {"menino", "masculino"}:
        return "M"
    return None


def normalizar_pedra(valor) -> str | None:
    """Unifica grafias ('Ágata'/'Agata', 'Topázio') e descarta 'INCLUIR'."""
    if _vazio(valor):
        return None
    texto = _sem_acento(str(valor)).strip().capitalize()
    return texto if texto in {"Quartzo", "Agata", "Ametista", "Topazio"} else None


def normalizar_instituicao(valor) -> str | None:
    """Agrupa o tipo de instituição de ensino em poucas categorias estáveis entre os anos.

    Premissa: 'Rede Decisão' e 'Escola JP II' (só em 2022) são escolas privadas parceiras.
    """
    if _vazio(valor):
        return None
    texto = _sem_acento(str(valor)).strip().lower()
    if "publica" in texto:
        return "publica"
    if texto.startswith("privada") or texto in {"rede decisao", "escola jp ii"}:
        return "privada"
    if texto.startswith("concluiu"):
        return "concluiu_em"
    if "universit" in texto:
        return "universitario"
    return "outro"


def ajustar_faixa_0_10(valor: float | None) -> tuple[float | None, bool]:
    """Garante a faixa 0-10. Até 10 + tolerância vira 10 (ajustado=True); fora disso vira None."""
    if _vazio(valor):
        return None, False
    if 0 <= valor <= 10:
        return valor, False
    if 10 < valor <= 10 + TOLERANCIA_MAXIMO:
        return 10.0, True
    return None, True


# --------------------------------------------------------------------------- #
# Construção da silver
# --------------------------------------------------------------------------- #
def padronizar_ano(bronze: pd.DataFrame, ano: int) -> pd.DataFrame:
    """Transforma a tabela bronze de um ano no esquema padronizado da silver."""
    df = bronze.rename(columns=MAPA_COLUNAS[ano])
    col = lambda nome: df[nome] if nome in df.columns else pd.Series([None] * len(df), index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ra"] = col("ra").map(lambda v: None if _vazio(v) else str(v).strip())
    out["ano_pede"] = ano
    out["escala_fases"] = "2025" if ano >= 2025 else "2022-2024"
    out["fase"] = col("fase").map(converter_fase)
    out["fase_ideal"] = col("fase_ideal").map(converter_fase_ideal)

    # Casa Mágica: Fase 11 em 2025; em 2024 corresponde à turma 7E (dicionário PEDE 2025).
    fase_texto = col("fase").map(lambda v: "" if _vazio(v) else str(v).strip().upper())
    if ano >= 2025:
        out["casa_magica"] = (out["fase"] == 11) | (out["fase_ideal"] == 11)
    elif ano == 2024:
        out["casa_magica"] = fase_texto == "7E"
    else:
        out["casa_magica"] = False

    out["idade"] = col("idade").map(converter_idade)
    out["genero"] = col("genero").map(normalizar_genero)
    out["ano_ingresso"] = col("ano_ingresso").map(para_int)
    out["anos_no_programa"] = out["ano_ingresso"].map(lambda a: None if a is None or pd.isna(a) else ano - int(a))
    out["tipo_instituicao"] = col("instituicao_de_ensino").map(normalizar_instituicao)
    out["pedra"] = col("pedra").map(normalizar_pedra)
    out["flag_inde_incluir"] = col("inde").map(lambda v: (not _vazio(v)) and str(v).strip().upper() == "INCLUIR")

    ajustado = pd.Series(False, index=df.index)
    for nome in INDICADORES + NOTAS:
        pares = col(nome).map(para_float).map(ajustar_faixa_0_10)
        out[nome] = pares.map(lambda p: p[0])
        ajustado |= pares.map(lambda p: p[1])
    out["flag_valor_ajustado"] = ajustado

    out["n_avaliacoes"] = col("no_av").map(para_int)

    # Defasagem: mantém o valor oficial; marca quando foge da fórmula (fase - fase ideal)
    # ou da faixa plausível. Valores fora da faixa viram nulo.
    defasagem = col("defasagem").map(para_int)
    calculada = out["fase"] - out["fase_ideal"]
    fora_faixa = defasagem.map(lambda d: d is not None and not pd.isna(d)
                               and not (FAIXA_DEFASAGEM[0] <= d <= FAIXA_DEFASAGEM[1]))
    diverge = defasagem.notna() & calculada.notna() & (defasagem != calculada) & ~out["casa_magica"]
    out["defasagem"] = defasagem.where(~fora_faixa, None)
    out["flag_defasagem_inconsistente"] = (fora_faixa | diverge).astype(bool)

    out = out[list(ESQUEMA_SILVER)]
    for nome, tipo in ESQUEMA_SILVER.items():
        if tipo == "INT":
            out[nome] = pd.array([None if _vazio(v) else int(v) for v in out[nome]], dtype="Int64")
        elif tipo == "DOUBLE":
            out[nome] = pd.to_numeric(out[nome], errors="coerce").astype("float64")
        elif tipo == "BOOLEAN":
            out[nome] = out[nome].fillna(False).astype(bool)
    return out.reset_index(drop=True)


def construir_silver(bronze_por_ano: dict[int, pd.DataFrame]) -> pd.DataFrame:
    """Empilha todos os anos padronizados numa única tabela (uma linha por aluno e ano)."""
    partes = [padronizar_ano(df, ano) for ano, df in sorted(bronze_por_ano.items())]
    return pd.concat(partes, ignore_index=True)


# --------------------------------------------------------------------------- #
# Verificações de qualidade da silver (pós-condições)
# --------------------------------------------------------------------------- #
def verificar_silver(silver: pd.DataFrame) -> pd.DataFrame:
    """Executa as regras de qualidade sobre a silver. Uma linha por verificação e ano.

    Colunas: ano_pede, verificacao, qt_avaliados, qt_falhas, bloqueante.
    Verificações bloqueantes devem ter 0 falhas para o pipeline seguir.
    """
    regras = [
        ("ra nulo", True, lambda d: d["ra"].isna()),
        ("(ra, ano) duplicado", True, lambda d: d.duplicated(["ra", "ano_pede"], keep=False)),
        ("indicador/nota fora de 0-10", True,
         lambda d: ((d[INDICADORES + NOTAS] < 0) | (d[INDICADORES + NOTAS] > 10)).any(axis=1)),
        ("defasagem fora da faixa", True,
         lambda d: d["defasagem"].notna() & ~d["defasagem"].between(*FAIXA_DEFASAGEM)),
        ("genero invalido", True, lambda d: d["genero"].notna() & ~d["genero"].isin(["F", "M"])),
        ("fase nula", False, lambda d: d["fase"].isna()),
        ("idade nula ou fora de 4-30", False, lambda d: ~d["idade"].between(4, 30).fillna(False)),
        ("defasagem nula", False, lambda d: d["defasagem"].isna()),
        ("defasagem inconsistente (sinalizada)", False, lambda d: d["flag_defasagem_inconsistente"]),
        ("valor ajustado para 10 ou anulado", False, lambda d: d["flag_valor_ajustado"]),
        ("inde 'INCLUIR' (aluno sem avaliação)", False, lambda d: d["flag_inde_incluir"]),
        ("inde nulo", False, lambda d: d["inde"].isna()),
    ]
    linhas = []
    for ano, grupo in silver.groupby("ano_pede"):
        for nome, bloqueante, regra in regras:
            falhas = regra(grupo)
            linhas.append((int(ano), nome, int(len(grupo)), int(falhas.sum()), bloqueante))
    return pd.DataFrame(linhas, columns=["ano_pede", "verificacao", "qt_avaliados", "qt_falhas", "bloqueante"])


def para_registros(df: pd.DataFrame) -> list[dict]:
    """Converte o DataFrame em dicionários com tipos nativos do Python (None para nulos),
    formato aceito por `spark.createDataFrame` com esquema explícito."""
    registros = []
    for linha in df.to_dict("records"):
        registros.append({k: (None if _vazio(v) else (v.item() if hasattr(v, "item") else v))
                          for k, v in linha.items()})
    return registros
