"""
Projeto completo de Machine Learning com KNN
Tema: Classificação de comportamento de foco em estudantes
"""

# ============================================================
# 1) IMPORTACAO DAS BIBLIOTECAS
# ============================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# ============================================================
# 2) CONFIGURACOES INICIAIS
# ============================================================
# Define uma semente para deixar os resultados reproduziveis.
np.random.seed(42)

# Deixa os graficos com um estilo mais limpo.
sns.set(style="whitegrid")


# ============================================================
# 3) GERACAO DO DATASET SINTETICO
# ============================================================
print("\n=== 3) Gerando dataset sintetico ===")

n_students = 500

# Variaveis base (features):
study_hours_per_day = np.clip(np.random.normal(loc=4.5, scale=1.6, size=n_students), 0.5, 10)
phone_usage_during_study = np.clip(np.random.normal(loc=2.3, scale=1.2, size=n_students), 0, 6)
sleep_hours = np.clip(np.random.normal(loc=7.0, scale=1.1, size=n_students), 4, 10)
stress_level = np.clip(np.random.normal(loc=5.5, scale=2.0, size=n_students), 1, 10)
motivation_level = np.clip(np.random.normal(loc=6.0, scale=2.2, size=n_students), 1, 10)
concentration_score = np.clip(np.random.normal(loc=62, scale=16, size=n_students), 20, 100)

# Regra sintetica para criar o alvo:
# Quanto mais horas de estudo, sono e motivacao, maior chance de foco.
# Quanto mais uso de celular e estresse, menor chance de foco.
focus_signal = (
    0.80 * study_hours_per_day
    - 0.95 * phone_usage_during_study
    + 0.35 * sleep_hours
    - 0.40 * stress_level
    + 0.65 * motivation_level
    + 0.07 * concentration_score
    + np.random.normal(0, 1.5, n_students)  # ruido para simular mundo real
)

# Define um limiar para converter score continuo em categoria binaria.
threshold = np.median(focus_signal)
focus_category = (focus_signal >= threshold).astype(int)

# Cria o DataFrame final.
df = pd.DataFrame(
    {
        "study_hours_per_day": study_hours_per_day.round(2),
        "phone_usage_during_study": phone_usage_during_study.round(2),
        "sleep_hours": sleep_hours.round(2),
        "stress_level": stress_level.round(2),
        "motivation_level": motivation_level.round(2),
        "concentration_score": concentration_score.round(2),
        "focus_category": focus_category,
    }
)

# Salva o dataset em CSV.
csv_name = "student_focus_dataset.csv"
df.to_csv(csv_name, index=False)
print(f"Dataset salvo com sucesso como: {csv_name}")
print(f"Formato do dataset: {df.shape[0]} linhas x {df.shape[1]} colunas")


# ============================================================
# 4) ANALISE EXPLORATORIA DOS DADOS (EDA)
# ============================================================
print("\n=== 4) Analise exploratoria (EDA) ===")

print("\nPrimeiras 5 linhas:")
print(df.head())

print("\nInformacoes gerais:")
print(df.info())

print("\nEstatisticas descritivas:")
print(df.describe())

print("\nDistribuicao da variavel alvo (focus_category):")
print(df["focus_category"].value_counts())
print("\nProporcao da variavel alvo:")
print(df["focus_category"].value_counts(normalize=True).round(3))


# ============================================================
# 5) PREPARACAO DOS DADOS
# ============================================================
print("\n=== 5) Preparacao dos dados ===")

X = df.drop("focus_category", axis=1)
y = df["focus_category"]

# Divide em treino e teste (80% treino / 20% teste).
# stratify=y preserva a proporcao das classes em ambos os conjuntos.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Tamanho X_train: {X_train.shape}")
print(f"Tamanho X_test:  {X_test.shape}")


# ============================================================
# 6) ESCALONAMENTO DAS FEATURES
# ============================================================
print("\n=== 6) Escalonamento com StandardScaler ===")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Escalonamento concluido.")


# ============================================================
# 7) TREINAMENTO KNN E TESTE DE DIFERENTES VALORES DE K
# ============================================================
print("\n=== 7) Testando valores de K (1 a 20) ===")

k_values = range(1, 21)
accuracy_scores = []

for k in k_values:
    knn_model = KNeighborsClassifier(n_neighbors=k)
    knn_model.fit(X_train_scaled, y_train)
    y_pred_k = knn_model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred_k)
    accuracy_scores.append(acc)
    print(f"K = {k:2d} | Accuracy = {acc:.4f}")

# Descobre o melhor K com base na maior acuracia.
best_index = int(np.argmax(accuracy_scores))
best_k = list(k_values)[best_index]
best_accuracy = accuracy_scores[best_index]

print("\nMelhor valor de K encontrado:")
print(f"best_k = {best_k} | best_accuracy = {best_accuracy:.4f}")


# ============================================================
# 8) AVALIACAO FINAL DO MELHOR MODELO
# ============================================================
print("\n=== 8) Avaliacao do melhor modelo ===")

best_knn = KNeighborsClassifier(n_neighbors=best_k)
best_knn.fit(X_train_scaled, y_train)
y_pred = best_knn.predict(X_test_scaled)

final_accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)
report = classification_report(y_test, y_pred)

print(f"\nAccuracy final: {final_accuracy:.4f}")
print("\nMatriz de confusao:")
print(cm)
print("\nRelatorio de classificacao:")
print(report)


# ============================================================
# 9) VISUALIZACOES
# ============================================================
print("\n=== 9) Gerando graficos ===")

# 9.1 Grafico Accuracy vs K
plt.figure(figsize=(9, 5))
plt.plot(k_values, accuracy_scores, marker="o", linewidth=2, color="royalblue")
plt.title("Accuracy vs K value (KNN)")
plt.xlabel("K value")
plt.ylabel("Accuracy")
plt.xticks(list(k_values))
plt.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.show()

# 9.2 Scatter plot: study_hours_per_day vs concentration_score
plt.figure(figsize=(9, 6))
sns.scatterplot(
    data=df,
    x="study_hours_per_day",
    y="concentration_score",
    hue="focus_category",
    palette={0: "tomato", 1: "seagreen"},
    alpha=0.75,
)
plt.title("Study Hours vs Concentration Score")
plt.xlabel("Study Hours Per Day")
plt.ylabel("Concentration Score")
plt.legend(title="Focus Category", labels=["0 = Distracted", "1 = Focused"])
plt.tight_layout()
plt.show()

# 9.3 Heatmap da matriz de confusao para facilitar leitura visual
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)
plt.title("Confusion Matrix (Best K)")
plt.xlabel("Predicted label")
plt.ylabel("True label")
plt.tight_layout()
plt.show()

print("\nProjeto concluido com sucesso.")
