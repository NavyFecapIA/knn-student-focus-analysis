# Projeto KNN - Foco nos Estudos

Projeto de Machine Learning em Python usando **K-Nearest Neighbors (KNN)** para classificar estudantes em:

- `0`: facilmente distraido
- `1`: estudante focado

## Dataset

O dataset e gerado de forma sintetica no proprio script, com as features:

- `study_hours_per_day`
- `phone_usage_during_study`
- `sleep_hours`
- `stress_level`
- `motivation_level`
- `concentration_score`

Variavel alvo:

- `focus_category`

O arquivo CSV e salvo como:

- `student_focus_dataset.csv`

## Tecnologias

- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn

## Como executar

1. (Opcional) Criar ambiente virtual:
   - Windows:
     - `python -m venv .venv`
     - `.venv\Scripts\activate`

2. Instalar dependencias:
   - `pip install -r requirements.txt`

3. Rodar o projeto:
   - `python knn_student_focus_project.py`

## Fluxo implementado

- Geracao do dataset sintetico
- Analise exploratoria com pandas
- Train/test split
- Escalonamento com `StandardScaler`
- Treinamento de KNN
- Teste de `K` de 1 a 20
- Avaliacao com:
  - accuracy
  - confusion matrix
  - classification report
- Grafico de `Accuracy vs K`
- Scatter plot de `study_hours_per_day` vs `concentration_score`
- Impressao do melhor valor de `K`
