"""Testes da validação de entrada e do cliente de consumo (src/predict.py).

Não dependem do Databricks: o endpoint é substituído por funções dublês.
"""
import math

import pytest

from src.features import CATEGORICAS_BASE, NUMERICAS_BASE, NUMERICAS_EXTRAS, CATEGORICAS_EXTRAS
from src.predict import (
    AVISO_USO,
    extrair_probabilidade,
    interpretar,
    montar_payload,
    prever_risco,
    validar_aluno,
)

FEATURES = NUMERICAS_BASE + CATEGORICAS_BASE
FEATURES_EXTRAS = NUMERICAS_BASE + NUMERICAS_EXTRAS + CATEGORICAS_BASE + CATEGORICAS_EXTRAS

ALUNO = {"fase": 3, "idade": 13, "anos_no_programa": 2, "defasagem": 0,
         "ida": 5.0, "ieg": 6.0, "iaa": 8.0, "ips": 6.5, "ipv": 7.0,
         "nota_mat": 4.5, "nota_por": 5.5, "tipo_instituicao": "publica"}


def endpoint_fixo(prob):
    """Dublê do endpoint: devolve sempre a mesma probabilidade e guarda o payload recebido."""
    chamadas = []

    def chamar(payload):
        chamadas.append(payload)
        return {"predictions": [[1 - prob, prob]]}

    chamar.chamadas = chamadas
    return chamar


# --------------------------------------------------------------------------- #
# validar_aluno: entradas válidas
# --------------------------------------------------------------------------- #
def test_aluno_valido_vira_floats_na_ordem_da_assinatura():
    r = validar_aluno(dict(reversed(list(ALUNO.items()))), FEATURES)
    assert r.valida and r.erros == []
    assert list(r.entrada) == FEATURES
    assert all(isinstance(r.entrada[c], float) for c in NUMERICAS_BASE)


def test_texto_numerico_com_virgula_e_aceito():
    r = validar_aluno({**ALUNO, "nota_mat": "7,5", "idade": " 13 "}, FEATURES)
    assert r.valida
    assert r.entrada["nota_mat"] == 7.5 and r.entrada["idade"] == 13.0


@pytest.mark.parametrize("valor", ["Pública", "PUBLICA", " publica "])
def test_categoria_normaliza_acento_e_caixa(valor):
    r = validar_aluno({**ALUNO, "tipo_instituicao": valor}, FEATURES)
    assert r.valida and r.entrada["tipo_instituicao"] == "publica"


def test_pedra_com_acento_vira_valor_canonico():
    aluno = {**ALUNO, "inde": 7.2, "ian": 10, "pedra": "Ágata"}
    r = validar_aluno(aluno, FEATURES_EXTRAS)
    assert r.valida and r.entrada["pedra"] == "Agata"


def test_limites_das_faixas_sao_inclusivos():
    r = validar_aluno({**ALUNO, "ieg": 0, "nota_mat": 10, "defasagem": -5, "fase": 8}, FEATURES)
    assert r.valida


def test_campo_extra_e_ignorado_com_aviso():
    r = validar_aluno({**ALUNO, "genero": "F", "ra": "RA-1"}, FEATURES)
    assert r.valida
    assert "genero" not in r.entrada and "ra" not in r.entrada
    assert any("genero" in a and "ra" in a for a in r.avisos)


# --------------------------------------------------------------------------- #
# validar_aluno: entradas inválidas
# --------------------------------------------------------------------------- #
def test_entrada_que_nao_e_dict():
    r = validar_aluno([1, 2, 3], FEATURES)
    assert not r.valida and r.entrada == {}


def test_campo_faltando():
    aluno = {k: v for k, v in ALUNO.items() if k != "ieg"}
    r = validar_aluno(aluno, FEATURES)
    assert not r.valida
    assert any("ausentes" in e and "ieg" in e for e in r.erros)
    assert r.entrada == {}


@pytest.mark.parametrize("vazio", [None, float("nan"), "", "   "])
def test_campo_vazio(vazio):
    r = validar_aluno({**ALUNO, "ips": vazio}, FEATURES)
    assert not r.valida and any("'ips' está vazio" in e for e in r.erros)


@pytest.mark.parametrize("valor", ["doze", [13], {"v": 13}, True])
def test_tipo_nao_numerico(valor):
    r = validar_aluno({**ALUNO, "idade": valor}, FEATURES)
    assert not r.valida and any("'idade' precisa ser numérico" in e for e in r.erros)


@pytest.mark.parametrize("valor", [math.inf, -math.inf, "inf"])
def test_numero_infinito(valor):
    r = validar_aluno({**ALUNO, "ida": valor}, FEATURES)
    assert not r.valida


@pytest.mark.parametrize("coluna,valor", [
    ("ieg", 15), ("ieg", -0.1), ("nota_mat", 10.5), ("defasagem", -6),
    ("fase", 9), ("idade", 3), ("anos_no_programa", -1),
])
def test_valor_fora_da_faixa(coluna, valor):
    r = validar_aluno({**ALUNO, coluna: valor}, FEATURES)
    assert not r.valida and any(f"'{coluna}'" in e and "fora da faixa" in e for e in r.erros)


def test_categoria_desconhecida():
    r = validar_aluno({**ALUNO, "tipo_instituicao": "estadual"}, FEATURES)
    assert not r.valida and any("tipo_instituicao" in e for e in r.erros)


def test_varios_erros_sao_reportados_juntos():
    r = validar_aluno({**ALUNO, "ieg": 15, "idade": "doze", "tipo_instituicao": "x"}, FEATURES)
    assert len(r.erros) == 3


# --------------------------------------------------------------------------- #
# Resposta do endpoint e interpretação
# --------------------------------------------------------------------------- #
def test_montar_payload():
    assert montar_payload([{"a": 1.0}]) == {"dataframe_records": [{"a": 1.0}]}


def test_extrair_probabilidade_formato_lista_e_dict():
    assert extrair_probabilidade({"predictions": [[0.7, 0.3]]}) == pytest.approx(0.3)
    assert extrair_probabilidade({"predictions": [{"0": 0.2, "1": 0.8}]}) == pytest.approx(0.8)


@pytest.mark.parametrize("resposta", [{}, {"predictions": []}, {"predictions": [[0.5]]},
                                      {"predictions": [[0.1, 1.7]]}, "erro"])
def test_extrair_probabilidade_resposta_invalida(resposta):
    with pytest.raises(ValueError):
        extrair_probabilidade(resposta)


def test_interpretar_usa_limiar_inclusivo_e_traz_aviso():
    assert "SINALIZADO" in interpretar(0.30, 0.30)
    texto = interpretar(0.29, 0.30)
    assert "sem sinal de risco" in texto and AVISO_USO in texto


# --------------------------------------------------------------------------- #
# prever_risco (cliente ponta a ponta com endpoint dublê)
# --------------------------------------------------------------------------- #
def test_prever_risco_valido_chama_endpoint_com_payload_validado():
    endpoint = endpoint_fixo(0.42)
    texto = prever_risco({**ALUNO, "nota_mat": "4,5"}, FEATURES, 0.30, endpoint)
    assert "42%" in texto and "SINALIZADO" in texto
    assert endpoint.chamadas == [{"dataframe_records": [validar_aluno(ALUNO, FEATURES).entrada]}]


def test_prever_risco_invalido_nao_chama_endpoint():
    endpoint = endpoint_fixo(0.42)
    texto = prever_risco({"fase": 3, "idade": 13}, FEATURES, 0.30, endpoint)
    assert texto.startswith("Nenhuma previsão foi feita")
    assert endpoint.chamadas == []


def test_prever_risco_falha_do_endpoint_vira_mensagem():
    def fora_do_ar(_):
        raise ConnectionError("endpoint indisponível")

    texto = prever_risco(ALUNO, FEATURES, 0.30, fora_do_ar)
    assert "não conseguiu processar" in texto and "indisponível" in texto


def test_prever_risco_resposta_malformada_vira_mensagem():
    texto = prever_risco(ALUNO, FEATURES, 0.30, lambda _: {"erro": "x"})
    assert "não conseguiu processar" in texto


def test_prever_risco_repassa_avisos():
    texto = prever_risco({**ALUNO, "genero": "F"}, FEATURES, 0.30, endpoint_fixo(0.1))
    assert "Campos ignorados" in texto
