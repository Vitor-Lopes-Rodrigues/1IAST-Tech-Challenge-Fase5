"""Validação de entrada e cliente de consumo do modelo `piorou`.

Tudo aqui é Python puro, sem dependência do Databricks, para poder ser testado
localmente (tests/test_input_validation.py). A chamada ao endpoint é injetada em
`prever_risco` como uma função, então o mesmo código serve para:
  - o endpoint de Model Serving (mlflow.deployments / REST);
  - o modelo carregado localmente (alternativa sem serving);
  - um dublê nos testes.

Contrato de entrada (definido pela assinatura do modelo registrado):
  - todas as features da assinatura precisam estar presentes e preenchidas;
  - numéricas: número finito dentro de FAIXAS (aceita texto numérico, ex. "7,5");
  - categóricas: um dos valores de CATEGORIAS_VALIDAS (acentos e maiúsculas são ignorados).
Campos extras são ignorados, com aviso.
"""
from __future__ import annotations

import math
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

from src.features import CATEGORIAS_VALIDAS, FAIXAS, TODAS_CATEGORICAS

AVISO_USO = "Atenção: este é um sinal de apoio à equipe pedagógica, não uma decisão sobre o aluno."


@dataclass
class ResultadoValidacao:
    entrada: dict[str, Any]
    erros: list[str] = field(default_factory=list)
    avisos: list[str] = field(default_factory=list)

    @property
    def valida(self) -> bool:
        return not self.erros


def _sem_acento(texto: str) -> str:
    return unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode()


def _vazio(valor: Any) -> bool:
    if valor is None:
        return True
    if isinstance(valor, float) and math.isnan(valor):
        return True
    return isinstance(valor, str) and not valor.strip()


def _para_numero(valor: Any) -> float:
    """Converte para float finito. Rejeita bool (em Python, True == 1) e tipos não numéricos."""
    if isinstance(valor, bool):
        raise ValueError("booleano não é número")
    if isinstance(valor, (int, float)):
        numero = float(valor)
    elif isinstance(valor, str):
        numero = float(valor.strip().replace(",", "."))
    else:
        raise ValueError(f"tipo {type(valor).__name__} não é numérico")
    if not math.isfinite(numero):
        raise ValueError("número não finito")
    return numero


def _normalizar_categoria(coluna: str, valor: Any) -> str | None:
    """Valor canônico da categoria, ou None se não for reconhecido."""
    canonicos = {_sem_acento(v).lower(): v for v in CATEGORIAS_VALIDAS[coluna]}
    return canonicos.get(_sem_acento(str(valor)).strip().lower())


def validar_aluno(aluno: Any, features: Iterable[str]) -> ResultadoValidacao:
    """Valida um aluno (dict campo → valor) contra a lista de features do modelo."""
    features = list(features)
    if not isinstance(aluno, dict):
        return ResultadoValidacao({}, ["A entrada precisa ser um dicionário campo → valor."])

    erros: list[str] = []
    avisos: list[str] = []
    entrada: dict[str, Any] = {}

    faltando = [c for c in features if c not in aluno]
    if faltando:
        erros.append(f"Campos obrigatórios ausentes: {', '.join(faltando)}.")
    extras = sorted(set(aluno) - set(features))
    if extras:
        avisos.append(f"Campos ignorados (não são usados pelo modelo): {', '.join(extras)}.")

    for coluna in features:
        if coluna not in aluno:
            continue
        valor = aluno[coluna]
        if _vazio(valor):
            erros.append(f"'{coluna}' está vazio.")
            continue

        if coluna in TODAS_CATEGORICAS:
            canonico = _normalizar_categoria(coluna, valor)
            if canonico is None:
                erros.append(f"'{coluna}' = {valor!r} não é válido. "
                             f"Use um de: {', '.join(CATEGORIAS_VALIDAS[coluna])}.")
            else:
                entrada[coluna] = canonico
            continue

        try:
            numero = _para_numero(valor)
        except (TypeError, ValueError):
            erros.append(f"'{coluna}' precisa ser numérico (recebido: {valor!r}).")
            continue
        if coluna in FAIXAS:
            minimo, maximo = FAIXAS[coluna]
            if not minimo <= numero <= maximo:
                erros.append(f"'{coluna}' = {numero:g} está fora da faixa válida [{minimo}, {maximo}].")
                continue
        entrada[coluna] = numero

    if erros:
        return ResultadoValidacao({}, erros, avisos)
    # Mantém a ordem das features da assinatura
    return ResultadoValidacao({c: entrada[c] for c in features}, erros, avisos)


def montar_payload(registros: list[dict[str, Any]]) -> dict[str, Any]:
    """Corpo da requisição no formato aceito pelo Model Serving."""
    return {"dataframe_records": registros}


def extrair_probabilidade(resposta: Any) -> float:
    """Probabilidade da classe 1 (piorou) na resposta do endpoint.

    Aceita `{"predictions": [[p0, p1]]}` (predict_proba) e `{"predictions": [{"0": p0, "1": p1}]}`.
    """
    try:
        primeira = resposta["predictions"][0]
        if isinstance(primeira, dict):
            prob = primeira.get("1", primeira.get(1))
        else:
            prob = primeira[1]
        prob = float(prob)
    except (KeyError, IndexError, TypeError, ValueError) as erro:
        raise ValueError(f"Resposta do modelo em formato inesperado: {str(resposta)[:200]}") from erro
    if not 0.0 <= prob <= 1.0:
        raise ValueError(f"Probabilidade fora de [0, 1]: {prob}")
    return prob


def interpretar(prob: float, limiar: float) -> str:
    """Texto para a equipe pedagógica a partir da probabilidade e do limiar do modelo."""
    decisao = ("SINALIZADO para acompanhamento pedagógico" if prob >= limiar
               else "sem sinal de risco no momento")
    return (f"Probabilidade estimada de piora na defasagem: {prob:.0%} "
            f"(limiar {limiar:.0%}) → {decisao}.\n{AVISO_USO}")


def prever_risco(aluno: Any, features: Iterable[str], limiar: float,
                 chamar_modelo: Callable[[dict[str, Any]], Any]) -> str:
    """Valida, chama o modelo e devolve um texto interpretável. Nunca lança exceção."""
    validacao = validar_aluno(aluno, features)
    if not validacao.valida:
        return "Nenhuma previsão foi feita. Corrija os dados:\n- " + "\n- ".join(validacao.erros)

    try:
        resposta = chamar_modelo(montar_payload([validacao.entrada]))
        prob = extrair_probabilidade(resposta)
    except Exception as erro:  # falha de rede, endpoint parado, resposta inválida...
        return f"O serviço não conseguiu processar o pedido: {str(erro)[:150]}"

    texto = interpretar(prob, limiar)
    if validacao.avisos:
        texto += "\n" + "\n".join(validacao.avisos)
    return texto
