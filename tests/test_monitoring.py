"""Testes de src/features.py (tabela de inferência) e src/monitoring.py (drift e alertas)."""
import numpy as np
import pandas as pd
import pytest

from src.features import TODAS_FEATURES, montar_inferencia, motivos_fora_dominio
from src.monitoring import (
    LIMITES,
    gerar_alertas,
    nivel_psi,
    psi_categorico,
    psi_numerico,
    relatorio_drift,
    resumo_previsoes,
)


# --------------------------------------------------------------------------- #
# features.montar_inferencia
# --------------------------------------------------------------------------- #
def linha_silver(**kw):
    base = {"ra": "RA-1", "ano_pede": 2025, "escala_fases": "2025", "casa_magica": False,
            "genero": "F", "fase": 3, "idade": 12, "anos_no_programa": 1, "defasagem": 0,
            "ida": 6.0, "ieg": 8.0, "iaa": 9.0, "ips": 7.0, "ipv": 7.0, "nota_mat": 6.0,
            "nota_por": 6.0, "inde": 7.0, "ian": 10.0, "tipo_instituicao": "publica",
            "pedra": "Ametista", "flag_defasagem_inconsistente": False}
    return {**base, **kw}


def test_montar_inferencia_filtra_ano_defasagem_e_inconsistencia():
    silver = pd.DataFrame([
        linha_silver(ra="ok"),
        linha_silver(ra="outro_ano", ano_pede=2024),
        linha_silver(ra="sem_defasagem", defasagem=None),
        linha_silver(ra="inconsistente", flag_defasagem_inconsistente=True),
    ])
    out = montar_inferencia(silver, 2025)
    assert out.ra.tolist() == ["ok"]
    assert "ano_pede" not in out and out.ano_base.tolist() == [2025]
    assert set(TODAS_FEATURES) <= set(out.columns)
    assert out.fase.dtype == "float64"


def test_montar_inferencia_marca_fora_do_dominio():
    silver = pd.DataFrame([
        linha_silver(ra="dentro"),
        linha_silver(ra="fase10", fase=10),
        linha_silver(ra="casa", fase=11, casa_magica=True),
    ])
    out = montar_inferencia(silver, 2025).set_index("ra")
    assert not out.loc["dentro", "fora_dominio"] and pd.isna(out.loc["dentro", "motivo_fora_dominio"])
    assert out.loc["fase10", "fora_dominio"] and "fase fora" in out.loc["fase10", "motivo_fora_dominio"]
    assert "Casa Mágica" in out.loc["casa", "motivo_fora_dominio"]


def test_motivos_fora_dominio_ignora_nulos():
    assert motivos_fora_dominio(pd.Series({"fase": None, "ieg": np.nan, "casa_magica": False})) == []


# --------------------------------------------------------------------------- #
# PSI
# --------------------------------------------------------------------------- #
def test_psi_numerico_zero_para_mesma_distribuicao():
    s = pd.Series(np.arange(1000, dtype=float))
    assert psi_numerico(s, s) == pytest.approx(0.0, abs=1e-9)


def test_psi_numerico_detecta_deslocamento():
    rng = np.random.default_rng(0)
    ref = pd.Series(rng.normal(0, 1, 2000))
    parecido = pd.Series(rng.normal(0, 1, 2000))
    deslocado = pd.Series(rng.normal(1.5, 1, 2000))
    assert psi_numerico(ref, parecido) < LIMITES["psi_moderado"]
    assert psi_numerico(ref, deslocado) >= LIMITES["psi_alto"]


def test_psi_numerico_valores_alem_do_treino_contam():
    ref = pd.Series(np.tile(np.arange(0, 9, dtype=float), 50))   # fases 0-8
    atual = pd.Series([9.0, 10.0, 11.0] * 100)                   # fases que não existiam
    assert psi_numerico(ref, atual) >= LIMITES["psi_alto"]


def test_psi_numerico_ignora_nulos_e_vazio_vira_nan():
    ref = pd.Series([1.0, 2.0, 3.0, None])
    assert psi_numerico(ref, pd.Series([1.0, 2.0, 3.0])) == pytest.approx(0.0, abs=1e-9)
    assert np.isnan(psi_numerico(ref, pd.Series([None, None], dtype=float)))


def test_psi_categorico_categoria_nova():
    ref = pd.Series(["publica"] * 80 + ["privada"] * 20)
    assert psi_categorico(ref, ref.copy()) == pytest.approx(0.0, abs=1e-9)
    assert psi_categorico(ref, pd.Series(["universitario"] * 50 + ["publica"] * 50)) >= LIMITES["psi_alto"]


@pytest.mark.parametrize("psi,nivel", [(0.05, "estavel"), (0.1, "moderado"), (0.3, "alto"), (np.nan, "sem_dados")])
def test_nivel_psi(psi, nivel):
    assert nivel_psi(psi) == nivel


# --------------------------------------------------------------------------- #
# Relatório, resumo e alertas
# --------------------------------------------------------------------------- #
def test_relatorio_drift_colunas_e_nulos():
    ref = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "c": ["a", "a", "b", "b"]})
    atu = pd.DataFrame({"x": [1.0, None, None, 4.0], "c": ["a", "a", "b", "b"]})
    rel = relatorio_drift(ref, atu, ["x"], ["c"]).set_index("feature")
    assert rel.loc["x", "nulos_atual"] == 0.5 and rel.loc["x", "nulos_ref"] == 0.0
    assert rel.loc["c", "tipo"] == "categorica" and pd.isna(rel.loc["c", "media_ref"])


def test_resumo_previsoes_por_grupo():
    r = resumo_previsoes(pd.Series([0.1, 0.5, 0.6, 0.2]), 0.5, grupos=pd.Series(["F", "F", "M", "M"]))
    assert r["n"] == 4 and r["taxa_sinalizados"] == 0.5
    assert r["taxa_sinalizados_por_grupo"] == {"F": 0.5, "M": 0.5}


def test_gerar_alertas_cenario_estavel_sem_alertas():
    drift = pd.DataFrame([{"feature": "x", "psi": 0.02, "nulos_ref": 0.0, "nulos_atual": 0.01}])
    resumo = {"taxa_sinalizados": 0.30, "taxa_sinalizados_por_grupo": {"F": 0.30, "M": 0.28}}
    alertas = gerar_alertas(drift, resumo, {"taxa_sinalizados": 0.32}, 0.0, 0.01)
    assert alertas.empty


def test_gerar_alertas_dispara_todas_as_regras():
    drift = pd.DataFrame([{"feature": "fase", "psi": 0.9, "nulos_ref": 0.0, "nulos_atual": 0.2}])
    resumo = {"taxa_sinalizados": 0.80, "taxa_sinalizados_por_grupo": {"F": 0.9, "M": 0.6}}
    alertas = gerar_alertas(drift, resumo, {"taxa_sinalizados": 0.30}, 0.12, 0.5)
    assert set(alertas.regra) == {"psi_alto", "aumento_nulos", "fora_dominio",
                                  "variacao_sinalizados", "gap_genero"}
    assert (alertas.alvo == "previsoes").sum() == 2
