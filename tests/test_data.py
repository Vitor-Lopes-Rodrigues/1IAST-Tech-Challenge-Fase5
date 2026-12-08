"""Testes das regras de limpeza da camada silver (src/data.py).

Usam apenas dados sintéticos, no mesmo formato da bronze (tudo texto), para que
rodem sem acesso à base original.
"""

import pandas as pd
import pytest

from src.data import (
    ajustar_faixa_0_10,
    construir_silver,
    converter_fase,
    converter_fase_ideal,
    converter_idade,
    normalizar_genero,
    normalizar_instituicao,
    normalizar_pedra,
    para_float,
    verificar_silver,
)


@pytest.mark.parametrize("valor, esperado", [
    ("ALFA", 0), ("FASE 3", 3), ("7E", 7), ("10A", 10), ("9", 9), ("2", 2), (None, None), ("XYZ", None),
])
def test_converter_fase(valor, esperado):
    assert converter_fase(valor) == esperado


@pytest.mark.parametrize("valor, esperado", [
    ("Fase 2 (5º e 6º ano)", 2), ("ALFA  (2º e 3º ano)", 0), ("Fase 11 (Casa Mágica)", 11),
    ("Fase 8 (Universitários)", 8),
])
def test_converter_fase_ideal(valor, esperado):
    assert converter_fase_ideal(valor) == esperado


@pytest.mark.parametrize("valor, esperado", [
    ("11", 11), ("11.0", 11), ("1900-01-11 00:00:00", 11), ("1900-01-09", 9), (None, None), ("abc", None),
])
def test_converter_idade_corrige_datas_do_excel(valor, esperado):
    assert converter_idade(valor) == esperado


@pytest.mark.parametrize("valor, esperado", [
    ("Menina", "F"), ("Feminino", "F"), ("Menino", "M"), ("Masculino", "M"), ("outro", None), (None, None),
])
def test_normalizar_genero(valor, esperado):
    assert normalizar_genero(valor) == esperado


@pytest.mark.parametrize("valor, esperado", [
    ("Ágata", "Agata"), ("Agata", "Agata"), ("Topázio", "Topazio"), ("INCLUIR", None), (None, None),
])
def test_normalizar_pedra(valor, esperado):
    assert normalizar_pedra(valor) == esperado


@pytest.mark.parametrize("valor, esperado", [
    ("Escola Pública", "publica"), ("Pública", "publica"), ("Rede Decisão", "privada"),
    ("Privada - Programa de Apadrinhamento", "privada"), ("Concluiu o 3º EM", "concluiu_em"),
    ("Bolsista Universitário *Formado (a)", "universitario"), (None, None),
])
def test_normalizar_instituicao(valor, esperado):
    assert normalizar_instituicao(valor) == esperado


def test_para_float_trata_texto_invalido():
    assert para_float("7.5") == 7.5
    assert para_float("7,5") == 7.5
    assert para_float("INCLUIR") is None
    assert para_float(None) is None


@pytest.mark.parametrize("valor, esperado", [
    (7.0, (7.0, False)), (10.01, (10.0, True)), (10.002, (10.0, True)),
    (12.0, (None, True)), (-1.0, (None, True)), (None, (None, False)), (float("nan"), (None, False)),
])
def test_ajustar_faixa_0_10(valor, esperado):
    assert ajustar_faixa_0_10(valor) == esperado


def _bronze_2024():
    return pd.DataFrame({
        "ra": ["RA-1", "RA-2", "RA-3"],
        "fase": ["7E", "3A", "ALFA"],
        "fase_ideal": ["Fase 7 (3º EM)", "Fase 3 (7º e 8º ano)", "ALFA (1º e 2º ano)"],
        "defasagem": ["0", "3", "0"],          # RA-2: diverge de fase - fase_ideal
        "idade": ["17", "13", "7"],
        "genero": ["Feminino", "Masculino", "Feminino"],
        "ano_ingresso": ["2021", "2023", "2024"],
        "instituicao_de_ensino": ["Pública", "Privada", None],
        "inde_2024": ["7.5", "INCLUIR", None],
        "pedra_2024": ["Ametista", "INCLUIR", None],
        "iaa": ["10.002", "8.0", None],
        "ieg": ["9.0", "7.0", None],
        "nome_anonimizado": ["Aluno-1", "Aluno-2", "Aluno-3"],
        "avaliador1": ["X", "Y", "Z"],
    })


def test_construir_silver_padroniza_e_sinaliza():
    silver = construir_silver({2024: _bronze_2024()})
    r1, r2, r3 = (silver.iloc[i] for i in range(3))

    assert r1["casa_magica"] and r1["fase"] == 7 and r1["anos_no_programa"] == 3
    assert r1["iaa"] == 10.0 and r1["flag_valor_ajustado"]
    assert r2["flag_inde_incluir"] and pd.isna(r2["inde"]) and pd.isna(r2["pedra"])
    assert r2["flag_defasagem_inconsistente"]
    assert r3["fase"] == 0 and not r3["flag_defasagem_inconsistente"]


def test_silver_nao_contem_dados_pessoais():
    silver = construir_silver({2024: _bronze_2024()})
    for coluna in ["nome_anonimizado", "nome", "avaliador1", "data_de_nasc", "turma", "escola"]:
        assert coluna not in silver.columns


def test_defasagem_fora_da_faixa_vira_nula():
    bronze = pd.DataFrame({"ra": ["RA-112"], "fase": ["1A"], "fase_ideal": ["Fase 9 (2º EM)"],
                           "defasagem": ["-8"], "idade": ["8"], "genero": ["Masculino"]})
    silver = construir_silver({2025: bronze})
    assert pd.isna(silver.loc[0, "defasagem"]) and silver.loc[0, "flag_defasagem_inconsistente"]


def test_verificar_silver_detecta_duplicidade():
    bronze = _bronze_2024()
    bronze.loc[2, "ra"] = "RA-1"
    q = verificar_silver(construir_silver({2024: bronze}))
    dup = q[q["verificacao"] == "(ra, ano) duplicado"].iloc[0]
    assert dup["qt_falhas"] == 2 and dup["bloqueante"]
