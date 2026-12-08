# Passos Mágicos — MLOps na Databricks

Projeto do Datathon da Fase 5 (Pós Tech — AI Scientist). O objetivo é construir e implantar na Databricks um pipeline de Machine Learning reproduzível, com base nos dados da Associação Passos Mágicos, que apoie a identificação de estudantes que talvez precisem de acompanhamento adicional.

> As previsões são **sinais de apoio à investigação pedagógica**, nunca rótulos definitivos nem substitutos da avaliação humana.

**Ciclo completo:** dados → features → treino → avaliação → registro → deploy → inferência → monitoramento

## Estrutura do repositório

```
├── README.md
├── notebooks/
│   ├── 01_ingestao_bronze.ipynb     # Excel -> tabelas bronze (uma por ano, tudo texto)
│   ├── 02_qualidade_dados.ipynb     # Verificações de qualidade da bronze
│   └── 03_silver.ipynb              # Padronização, limpeza e validação -> silver_pede
├── src/
│   ├── data.py                      # Regras da camada silver (testadas)
│   ├── features.py
│   ├── train.py
│   └── predict.py
├── tests/
│   ├── test_data.py                 # Testes das regras da silver
│   └── test_input_validation.py
├── docs/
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

## Como executar

> A preencher conforme o projeto avançar.

1. Clonar o repositório no Databricks via **Workspace → Git folders**.
2. Fazer o upload da base de dados para um Volume do Unity Catalog.
3. Executar os notebooks em ordem numérica (`01` → `02` → `03` → ...).

Testes locais:

```bash
pip install -r requirements.txt
pytest
```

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
