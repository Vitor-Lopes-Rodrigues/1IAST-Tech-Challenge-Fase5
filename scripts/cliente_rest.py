"""Cliente REST do modelo `piorou`: o que um sistema externo da ONG faria.

Envia os dados de um aluno ao endpoint de Model Serving por HTTPS e mostra a
resposta interpretada. Usa a mesma validação de src/predict.py.

Autenticação (nenhum token no código ou no repositório), em ordem de prioridade:
  1. variáveis de ambiente DATABRICKS_HOST e DATABRICKS_TOKEN;
  2. perfil do Databricks CLI / extensão do VS Code (~/.databrickscfg), padrão DEFAULT,
     ou o perfil indicado em --perfil. Se o login foi feito pela extensão do VS Code e o
     comando `databricks` não está no PATH, aponte DATABRICKS_CLI_PATH para o databricks.exe
     que vem com a extensão (pasta bin/ da extensão).

Exemplos (na raiz do repositório):
    python scripts/cliente_rest.py --aluno exemplos/aluno_ficticio.json --limiar 0.46
    python scripts/cliente_rest.py --aluno exemplos/aluno_ficticio.json --somente-validar

Limiar e features: se o MLflow estiver instalado e autenticado, são lidos da versão
@champion (tag `threshold` e assinatura). Senão, use --limiar; as features padrão são
as do conjunto "base" do notebook 05.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.features import CATEGORICAS_BASE, NUMERICAS_BASE  # noqa: E402
from src.predict import prever_risco, validar_aluno  # noqa: E402

ENDPOINT = "passos-magicos-piorou"
MODELO_UC = "workspace.passos_magicos.modelo_piorou"


def autenticar(perfil: str | None):
    """Host e cabeçalhos de autenticação via databricks-sdk (env vars ou perfil do CLI)."""
    from databricks.sdk.core import Config

    cfg = Config(profile=perfil) if perfil else Config()
    return cfg.host.rstrip("/"), cfg.authenticate()


def contrato_do_registro(perfil: str | None):
    """(features, limiar) da versão @champion, ou None se o MLflow não estiver disponível."""
    try:
        import mlflow
        from mlflow import MlflowClient
    except ImportError:
        return None
    if perfil:
        os.environ.setdefault("DATABRICKS_CONFIG_PROFILE", perfil)
    try:
        mlflow.set_tracking_uri("databricks")
        mlflow.set_registry_uri("databricks-uc")
        versao = MlflowClient().get_model_version_by_alias(MODELO_UC, "champion")
        info = mlflow.models.get_model_info(f"models:/{MODELO_UC}@champion")
        return info.signature.inputs.input_names(), float(versao.tags["threshold"])
    except Exception as erro:  # sem permissão, sem rede, modelo não encontrado...
        print(f"(Não foi possível ler o @champion: {type(erro).__name__}. Usando argumentos.)")
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--aluno", required=True, help="arquivo JSON com os campos do aluno")
    parser.add_argument("--limiar", type=float, help="limiar de sinalização (se não ler do registro)")
    parser.add_argument("--perfil", help="perfil do Databricks CLI (padrão: DEFAULT)")
    parser.add_argument("--somente-validar", action="store_true", help="valida a entrada sem chamar o endpoint")
    args = parser.parse_args()

    with open(args.aluno, encoding="utf-8") as f:
        aluno = json.load(f)

    features = NUMERICAS_BASE + CATEGORICAS_BASE
    limiar = args.limiar
    if not args.somente_validar:
        contrato = contrato_do_registro(args.perfil)
        if contrato:
            features, limiar = contrato
    if not args.somente_validar and limiar is None:
        parser.error("informe --limiar (não foi possível lê-lo do registro)")

    if args.somente_validar:
        r = validar_aluno(aluno, features)
        print("Entrada válida." if r.valida else "Entrada inválida:\n- " + "\n- ".join(r.erros))
        for aviso in r.avisos:
            print("Aviso:", aviso)
        if r.valida:
            print("Payload:", json.dumps({"dataframe_records": [r.entrada]}, ensure_ascii=False))
        return 0 if r.valida else 1

    import requests

    host, cabecalhos = autenticar(args.perfil)
    url = f"{host}/serving-endpoints/{ENDPOINT}/invocations"

    def chamar_endpoint(payload: dict) -> dict:
        resp = requests.post(url, headers=cabecalhos, json=payload, timeout=120)
        if resp.status_code != 200:
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
        return resp.json()

    print(prever_risco(aluno, features, limiar, chamar_endpoint))
    return 0


if __name__ == "__main__":
    sys.exit(main())
