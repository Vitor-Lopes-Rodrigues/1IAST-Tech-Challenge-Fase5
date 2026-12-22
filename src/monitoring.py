"""Métricas de monitoramento: drift de features (PSI), nulos, distribuição das previsões e alertas.

Funções em pandas/numpy puros, usadas pelo notebook 07 e testadas em tests/test_monitoring.py.
Os limites (LIMITES) são os mesmos documentados em docs/monitoring_plan.md.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-4  # evita log(0) quando uma faixa fica vazia

LIMITES = {
    "psi_moderado": 0.10,          # PSI < 0,10 estável; 0,10-0,25 atenção
    "psi_alto": 0.25,              # PSI >= 0,25 mudança relevante → alerta
    "aumento_nulos": 0.10,         # +10 p.p. de nulos numa feature em relação ao treino
    "fora_dominio": 0.05,          # mais de 5% dos alunos fora do domínio de treino
    "variacao_sinalizados": 0.50,  # taxa de sinalizados varia mais de 50% (relativo) vs referência
    "gap_genero": 0.10,            # diferença de taxa de sinalizados entre gêneros
}


def nivel_psi(psi: float) -> str:
    if pd.isna(psi):
        return "sem_dados"
    if psi >= LIMITES["psi_alto"]:
        return "alto"
    if psi >= LIMITES["psi_moderado"]:
        return "moderado"
    return "estavel"


def _psi_de_proporcoes(p_ref: np.ndarray, p_atual: np.ndarray) -> float:
    p_ref = np.clip(p_ref, EPS, None)
    p_atual = np.clip(p_atual, EPS, None)
    return float(np.sum((p_atual - p_ref) * np.log(p_atual / p_ref)))


def psi_numerico(referencia: pd.Series, atual: pd.Series, n_faixas: int = 10) -> float:
    """PSI com faixas por quantis da referência. Nulos ficam de fora (ver taxa_nulos)."""
    ref = pd.to_numeric(referencia, errors="coerce").dropna().to_numpy(dtype=float)
    atu = pd.to_numeric(atual, errors="coerce").dropna().to_numpy(dtype=float)
    if len(ref) == 0 or len(atu) == 0:
        return float("nan")
    cortes = np.unique(np.quantile(ref, np.linspace(0, 1, n_faixas + 1)[1:-1]))
    # Faixas (-inf, c1], (c1, c2], ..., (ck, +inf): valores fora da faixa do treino caem nas pontas
    idx_ref = np.searchsorted(cortes, ref, side="left")
    idx_atu = np.searchsorted(cortes, atu, side="left")
    n = len(cortes) + 1
    p_ref = np.bincount(idx_ref, minlength=n) / len(ref)
    p_atu = np.bincount(idx_atu, minlength=n) / len(atu)
    return _psi_de_proporcoes(p_ref, p_atu)


def psi_categorico(referencia: pd.Series, atual: pd.Series) -> float:
    """PSI por categoria (nulos viram a categoria '<nulo>'). Categorias novas também contam."""
    ref = referencia.astype(object).where(referencia.notna(), "<nulo>")
    atu = atual.astype(object).where(atual.notna(), "<nulo>")
    if len(ref) == 0 or len(atu) == 0:
        return float("nan")
    categorias = sorted(set(ref) | set(atu), key=str)
    p_ref = ref.value_counts(normalize=True).reindex(categorias, fill_value=0).to_numpy()
    p_atu = atu.value_counts(normalize=True).reindex(categorias, fill_value=0).to_numpy()
    return _psi_de_proporcoes(p_ref, p_atu)


def relatorio_drift(referencia: pd.DataFrame, atual: pd.DataFrame,
                    numericas: list[str], categoricas: list[str]) -> pd.DataFrame:
    """Uma linha por feature: PSI, nível, taxa de nulos e média (ref × atual)."""
    linhas = []
    for coluna in numericas + categoricas:
        numerica = coluna in numericas
        psi = (psi_numerico if numerica else psi_categorico)(referencia[coluna], atual[coluna])
        linhas.append({
            "feature": coluna,
            "tipo": "numerica" if numerica else "categorica",
            "psi": round(psi, 4) if not pd.isna(psi) else None,
            "nivel": nivel_psi(psi),
            "nulos_ref": round(float(referencia[coluna].isna().mean()), 4),
            "nulos_atual": round(float(atual[coluna].isna().mean()), 4),
            "media_ref": round(float(pd.to_numeric(referencia[coluna], errors="coerce").mean()), 4) if numerica else None,
            "media_atual": round(float(pd.to_numeric(atual[coluna], errors="coerce").mean()), 4) if numerica else None,
        })
    return pd.DataFrame(linhas)


def resumo_previsoes(probs: pd.Series, limiar: float, grupos: pd.Series | None = None) -> dict:
    """Estatísticas da distribuição das probabilidades e da taxa de sinalizados."""
    probs = pd.Series(probs, dtype=float).reset_index(drop=True)
    sinal = probs >= limiar
    resumo = {
        "n": int(len(probs)),
        "prob_media": round(float(probs.mean()), 4),
        "prob_p50": round(float(probs.quantile(0.5)), 4),
        "prob_p90": round(float(probs.quantile(0.9)), 4),
        "taxa_sinalizados": round(float(sinal.mean()), 4),
    }
    if grupos is not None:
        g = pd.Series(grupos).reset_index(drop=True)
        resumo["taxa_sinalizados_por_grupo"] = {
            str(k): round(float(v), 4) for k, v in sinal.groupby(g).mean().items()
        }
    return resumo


def gerar_alertas(drift: pd.DataFrame, resumo_atual: dict, resumo_ref: dict,
                  taxa_fora_dominio: float, psi_previsoes: float) -> pd.DataFrame:
    """Aplica os LIMITES e devolve os alertas disparados (feature, regra, valor, limite, mensagem)."""
    alertas = []

    def add(alvo, regra, valor, limite, mensagem):
        alertas.append({"alvo": alvo, "regra": regra, "valor": round(float(valor), 4),
                        "limite": limite, "mensagem": mensagem})

    for _, linha in drift.iterrows():
        if linha["psi"] is not None and not pd.isna(linha["psi"]) and linha["psi"] >= LIMITES["psi_alto"]:
            add(linha["feature"], "psi_alto", linha["psi"], LIMITES["psi_alto"],
                f"Distribuição de '{linha['feature']}' mudou em relação ao treino.")
        aumento = linha["nulos_atual"] - linha["nulos_ref"]
        if aumento >= LIMITES["aumento_nulos"]:
            add(linha["feature"], "aumento_nulos", aumento, LIMITES["aumento_nulos"],
                f"Nulos em '{linha['feature']}' subiram {aumento:.0%} (serão imputados pela mediana).")

    if taxa_fora_dominio > LIMITES["fora_dominio"]:
        add("populacao", "fora_dominio", taxa_fora_dominio, LIMITES["fora_dominio"],
            f"{taxa_fora_dominio:.0%} dos alunos estão fora do domínio de treino.")

    if not pd.isna(psi_previsoes) and psi_previsoes >= LIMITES["psi_alto"]:
        add("previsoes", "psi_alto", psi_previsoes, LIMITES["psi_alto"],
            "A distribuição das probabilidades previstas mudou em relação ao treino.")

    ref, atu = resumo_ref["taxa_sinalizados"], resumo_atual["taxa_sinalizados"]
    if ref > 0:
        variacao = abs(atu - ref) / ref
        if variacao > LIMITES["variacao_sinalizados"]:
            add("previsoes", "variacao_sinalizados", variacao, LIMITES["variacao_sinalizados"],
                f"Taxa de sinalizados foi de {ref:.0%} (referência) para {atu:.0%}.")

    por_grupo = resumo_atual.get("taxa_sinalizados_por_grupo") or {}
    if len(por_grupo) >= 2:
        gap = max(por_grupo.values()) - min(por_grupo.values())
        if gap > LIMITES["gap_genero"]:
            add("genero", "gap_genero", gap, LIMITES["gap_genero"],
                f"Diferença de {gap:.0%} na taxa de sinalizados entre gêneros: revisar viés.")

    return pd.DataFrame(alertas, columns=["alvo", "regra", "valor", "limite", "mensagem"])
