# Predição de Tabagismo a partir de Bio-Sinais Clínicos (Kaggle Playground Series S3E24)

Trabalho acadêmico desenvolvido para a disciplina de **Reconhecimento de Padrões e Inteligência Artificial (Mestrado)**, utilizando o desafio [Kaggle Playground Series - Season 3, Episode 24: Binary Prediction of Smoker Status using Bio-Signals](https://www.kaggle.com/competitions/playground-series-s3e24).

## Visão Geral Metodológica

O estudo aborda a classificação binária do status de tabagismo (`smoking`) a partir de 22 sinais biométricos e exames laboratoriais de rotina, avaliada primariamente pela métrica **AUC-ROC** (complementada por Acurácia, Precisão, Recall e F1-Score).

A abordagem experimental compara:

- **Baseline Linear (`LogisticRegression`)**: pipeline sem vazamento de dados (*data leakage*) com imputação por mediana, transformação `log1p` em variáveis positivamente assimétricas, escalonamento robusto (`RobustScaler`) e regularização L2.
- **Modelo Principal (`LightGBM`)**: algoritmo de *Gradient Boosted Decision Trees* enriquecido com engenharia de features clínica, seleção de features por ganho (*gain*), validação cruzada estratificada de 5 folds (`StratifiedKFold`), ajuste de hiperparâmetros via `RandomizedSearchCV` e interpretabilidade com **SHAP**.

Toda a modelagem utiliza divisão estratificada inicial (80% desenvolvimento / 20% hold-out interno) para avaliação imparcial fora da amostra.

## Estrutura do Projeto

```text
reconhecimento-padroes/
├── data/
│   ├── .gitkeep
│   ├── train.csv                         # Extraído do Kaggle (ignorado pelo git)
│   └── test.csv                          # Extraído do Kaggle (ignorado pelo git)
├── outputs/
│   ├── .gitkeep
│   └── submission_lightgbm.csv           # Gerado ao executar o notebook
├── playground_s3e24_smoker_status.ipynb  # Notebook principal do trabalho
├── requirements.txt                      # Dependências Python reproduzíveis
├── .gitignore
└── README.md
```

## Reprodutibilidade e Execução Local

### Instalação do Ambiente

No diretório raiz do projeto, crie o ambiente virtual com Python 3.13 e instale as dependências:

```powershell
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

### Dataset

Baixe `train.csv` e `test.csv` da competição [Playground Series S3E24](https://www.kaggle.com/competitions/playground-series-s3e24/data) e coloque-os em `data/`.

### Execução do Notebook

Abra `playground_s3e24_smoker_status.ipynb` no VS Code ou Jupyter selecionando o kernel `Python 3.13 (Reconhecimento de Padroes)`, ou execute via linha de comando:

```powershell
.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1200 playground_s3e24_smoker_status.ipynb
```
