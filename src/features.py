"""Features do modelo e montagem da tabela de inferência (gold_inferencia_{ano}).

As listas de features espelham o notebook 05 (conjuntos "base" e "base_inde_ian_pedra").
As faixas abaixo descrevem o domínio em que o modelo foi treinado (pares 2022→2023)
e são usadas em dois lugares:
  - validação de entrada do cliente online (src/predict.py);
  - marcação de alunos "fora do domínio" na inferência em lote (notebook 07).
"""
from __future__ import annotations

import pandas as pd

NUMERICAS_BASE = ["fase", "idade", "anos_no_programa", "defasagem",
                  "ida", "ieg", "iaa", "ips", "ipv", "nota_mat", "nota_por"]
CATEGORICAS_BASE = ["tipo_instituicao"]
NUMERICAS_EXTRAS = ["inde", "ian"]
CATEGORICAS_EXTRAS = ["pedra"]

TODAS_NUMERICAS = NUMERICAS_BASE + NUMERICAS_EXTRAS
TODAS_CATEGORICAS = CATEGORICAS_BASE + CATEGORICAS_EXTRAS
TODAS_FEATURES = TODAS_NUMERICAS + TODAS_CATEGORICAS

# Faixas válidas (inclusive). Indicadores e notas: escala 0-10 da PEDE.
# fase: escala 2022-2024 (0 = ALFA ... 7, 8 = universitários). A escala de 2025 vai até 13
# e NÃO é equivalente, por isso fase > 8 fica fora do domínio do modelo.
FAIXAS = {
    "fase": (0, 8),
    "idade": (6, 30),
    "anos_no_programa": (0, 15),
    "defasagem": (-5, 5),
    **{c: (0, 10) for c in ["ida", "ieg", "iaa", "ips", "ipv", "nota_mat", "nota_por", "inde", "ian"]},
}

CATEGORIAS_VALIDAS = {
    "tipo_instituicao": ["publica", "privada", "concluiu_em", "universitario", "outro"],
    "pedra": ["Quartzo", "Agata", "Ametista", "Topazio"],
}

# Colunas de apoio da tabela de inferência: identificação, contexto e análise de viés.
# Nenhuma delas é feature do modelo.
COLUNAS_APOIO = ["ra", "ano_base", "escala_fases", "casa_magica", "genero"]


def motivos_fora_dominio(linha: pd.Series) -> list[str]:
    """Motivos pelos quais um aluno está fora do domínio de treino (lista vazia = dentro)."""
    motivos = []
    if bool(linha.get("casa_magica")):
        motivos.append("Casa Mágica")
    for coluna, (minimo, maximo) in FAIXAS.items():
        valor = linha.get(coluna)
        if valor is not None and not pd.isna(valor) and not minimo <= float(valor) <= maximo:
            motivos.append(f"{coluna} fora de [{minimo}, {maximo}]")
    return motivos


def montar_inferencia(silver: pd.DataFrame, ano: int) -> pd.DataFrame:
    """Alunos de `ano` prontos para pontuação (uma linha por aluno).

    Aplica os mesmos filtros da gold de treino: defasagem preenchida e sem a flag
    de inconsistência. Não há alvo: a previsão é sobre o ano seguinte, ainda não observado.
    """
    filtro = (
        (silver["ano_pede"] == ano)
        & silver["defasagem"].notna()
        & ~silver["flag_defasagem_inconsistente"].astype(bool)
    )
    base = silver.loc[filtro].rename(columns={"ano_pede": "ano_base"})
    out = base[COLUNAS_APOIO + TODAS_FEATURES].copy()
    for coluna in TODAS_NUMERICAS:
        out[coluna] = pd.to_numeric(out[coluna], errors="coerce").astype("float64")

    motivos = out.apply(motivos_fora_dominio, axis=1)
    out["fora_dominio"] = motivos.map(bool)
    out["motivo_fora_dominio"] = motivos.map(lambda m: "; ".join(m) if m else None)
    return out.reset_index(drop=True)
