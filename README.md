# Passos Mágicos — MLOps na Databricks

Projeto do Datathon da Fase 5 (Pós Tech — AI Scientist). O objetivo é construir e implantar na Databricks um pipeline de Machine Learning reproduzível, com base nos dados da Associação Passos Mágicos, que apoie a identificação de estudantes que talvez precisem de acompanhamento adicional.

> As previsões são **sinais de apoio à investigação pedagógica**, nunca rótulos definitivos nem substitutos da avaliação humana.

**Ciclo completo:** dados → features → treino → avaliação → registro → deploy → inferência → monitoramento

## Documentação

📄 **[Relatório técnico (PDF)](docs/Datathon_Fase5_Passos_Magicos.pdf)**

O relatório é a documentação principal do projeto, com evidências da execução na Databricks. Ele cobre:

- problema, alvo e momento da previsão;
- arquitetura e decisões técnicas;
- qualidade e preparação dos dados;
- modelagem, comparação com baselines e experimentos no MLflow;
- registro do modelo e quality gate;
- deploy, inferência e consumo;
- análise de erros, viés e explicabilidade;
- monitoramento, governança, riscos e uso responsável;
- orquestração com Jobs e painel de monitoramento.

## Estrutura do repositório

```
├── README.md
├── notebooks/
│   ├── 01_ingestao_bronze.ipynb     # Excel -> tabelas bronze (uma por ano, tudo texto)
│   ├── 02_qualidade_dados.ipynb     # Verificações de qualidade da bronze
│   ├── 03_silver.ipynb              # Padronização, limpeza e validação -> silver_pede
│   ├── 04_gold.ipynb                # Pares de anos consecutivos e alvos -> gold_treino_modelo
│   ├── 05_mlflow.ipynb              # Baselines, candidatos, quality gate e registro no UC
│   ├── 06_deploy_inferencia.ipynb   # Endpoint de Model Serving, testes de entrada e cliente
│   └── 07_monitoramento.ipynb       # Inferência em lote 2025, drift (PSI), alertas e log
├── src/
│   ├── data.py                      # Regras da camada silver (testadas)
│   ├── features.py                  # Features, domínio de treino e gold de inferência
│   ├── train.py
│   ├── predict.py                   # Validação de entrada e cliente de consumo
│   └── monitoring.py                # PSI, nulos, resumo das previsões e regras de alerta
├── tests/
│   ├── test_data.py                 # Testes das regras da silver
│   ├── test_input_validation.py     # Testes da validação de entrada e do cliente
│   └── test_monitoring.py           # Testes da gold de inferência, PSI e alertas
├── docs/
│   ├── Datathon_Fase5_Passos_Magicos.pdf   # Relatório técnico
│   ├── architecture.md
│   ├── model_card.md
│   └── monitoring_plan.md
├── data/raw/                        # Dados locais (ignorados pelo git)
├── pytest.ini
└── requirements.txt
```

> A estrutura segue a sugestão do enunciado, com os notebooks divididos por etapa do pipeline (bronze → qualidade → silver → ...).

### Tabelas (Unity Catalog: `workspace.passos_magicos`)

| Tabela | Camada | Conteúdo |
|---|---|---|
| `bronze_pede_2022` … `bronze_pede_2025` | Bronze | Dados brutos, uma tabela por ano, todas as colunas como texto |
| `qualidade_resultado` | Qualidade | Verificações sobre a bronze (completude, unicidade, validade) |
| `silver_pede` | Silver | Uma linha por aluno e ano, tipos e nomes padronizados, sem dados pessoais |
| `qualidade_silver` | Qualidade | Verificações pós-transformação (bloqueantes e informativas) |
| `gold_treino_modelo` | Gold | Pares de anos consecutivos (2022→2023 treino, 2023→2024 teste) com features e alvos |
| `gold_inferencia_2025` | Gold | Alunos de 2025 prontos para pontuação, com marcação de fora do domínio de treino |
| `monitoramento_predicoes` | Monitoramento | Log das previsões em lote (append, com versão do modelo e horário) |
| `monitoramento_drift` | Monitoramento | PSI, nulos e médias por feature a cada execução |
| `monitoramento_alertas` | Monitoramento | Alertas disparados pelas regras do plano de monitoramento |

Modelo registrado: `workspace.passos_magicos.modelo_piorou` (alias `@champion`), servido no endpoint `passos-magicos-piorou`.

## Como executar

1. Clonar o repositório no Databricks via **Workspace → Git folders**.
2. Criar o schema e o volume, e fazer o upload da base para o volume:
   ```sql
   CREATE SCHEMA IF NOT EXISTS workspace.passos_magicos;
   CREATE VOLUME IF NOT EXISTS workspace.passos_magicos.raw;
   ```
3. Executar os notebooks em ordem numérica:
   - `01` a `04`: dados até a gold;
   - `05`: treino, quality gate e registro;
   - `06`: endpoint e cliente;
   - `07`: monitoramento.

Testes locais:

```bash
pip install -r requirements.txt
pytest
```

### Com Docker

O pipeline roda no Databricks. O Docker padroniza o que roda fora dele, com versões fixas e sem instalar nada além do Docker:

| Comando | O que faz | Precisa de credencial? |
|---|---|---|
| `docker compose run --rm testes` | Roda a suíte de testes | Não |
| `docker compose run --rm cliente` | Valida o aluno de exemplo | Não |
| `docker compose run --rm cliente --aluno exemplos/aluno_invalido.json --somente-validar` | Mostra a recusa de uma entrada inválida | Não |
| `docker compose run --rm cliente --aluno exemplos/aluno_ficticio.json` | Chama o endpoint de Model Serving (REST) e interpreta a resposta | Sim |
| `docker compose run --rm bundle bundle validate` | Valida os Jobs e o painel no workspace | Sim |
| `docker compose run --rm bundle bundle deploy` | Publica os Jobs e o painel | Sim |

Para os comandos que falam com o Databricks, copie `.env.example` para `.env` e preencha `DATABRICKS_HOST` e `DATABRICKS_TOKEN`. O `.env` é ignorado pelo git e nenhuma credencial entra nas imagens.

## Dados e privacidade

A base original contém informações de estudantes e **não é versionada** neste repositório (veja `.gitignore`). Também não devem ser commitados tokens, senhas ou credenciais: use os Databricks Secrets.

## Limitações dos dados

- **RAs de 2025 renumerados:** o RA de 2025 não identifica o mesmo aluno dos anos anteriores (o gênero coincide em ~49% dos RAs repetidos entre 2024 e 2025). Só é possível acompanhar o mesmo aluno entre 2022, 2023 e 2024.
- **Escala de fases reestruturada em 2025:** fase e defasagem de 2025 não são diretamente comparáveis às de 2022–2024 (ver dicionário PEDE 2025).
- **Ponto de Virada (`atingiu_pv`) só preenchido em 2022.**

## Limitações do ambiente

> A preencher: recursos disponíveis no Databricks Free Edition (Unity Catalog, Model Serving, Jobs).

## Equipe

> A preencher.
