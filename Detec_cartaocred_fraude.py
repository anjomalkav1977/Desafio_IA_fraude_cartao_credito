import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import xgboost as xgb

from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score
)

warnings.filterwarnings("ignore")
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)

# ==============================================================================
# 1. EXPLORAÇÃO DOS DADOS
# ==============================================================================
# Busca o arquivo na mesma pasta do script
url = "/home/[...]/Documentos/AulasDIO/Python/creditcard.csv"
df = pd.read_csv(url)
print(f"Dimensões do dataset: {df.shape[0]} linhas e {df.shape[1]} colunas")
print(f"Total de valores nulos: {df.isnull().sum().sum()}\n")
print("Primeiras 10 linhas:")
print(df.head(10), "\n")

proporcao = df["Class"].value_counts(normalize=True) * 100
contagem = df["Class"].value_counts()
resumo_classes = pd.DataFrame({
    "Contagem": contagem,
    "Porcentagem (%)": proporcao.round(4)
})
print("Distribuição da variável alvo (Class):")
print(resumo_classes, "\n")

# ==============================================================================
# 2. PREPARAÇÃO DOS DADOS
# ==============================================================================
df_prep = df.copy()
df_prep["Log_Amount"] = np.log1p(df_prep["Amount"])
df_prep = df_prep.drop(columns=["Time", "Amount"])

X = df_prep.drop(columns=["Class"])
y = df_prep["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.40, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"Proporção de fraudes no Treino: {y_train.mean()*100:.4f}%")
print(f"Proporção de fraudes no Teste:  {y_test.mean()*100:.4f}%\n")

# ==============================================================================
# 3. TREINAMENTO E COMPARAÇÃO DE MODELOS
# ==============================================================================
ratio_desbalanceamento = (y_train == 0).sum() / (y_train == 1).sum()

modelos = {
    "Regressão Logística (Baseline)": LogisticRegression(
        class_weight="balanced", max_iter=1000, random_state=42
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=100, class_weight="balanced", n_jobs=-1, random_state=42
    ),
    "XGBoost": XGBClassifier(
        n_estimators=100,
        scale_pos_weight=ratio_desbalanceamento,
        eval_metric="logloss",
        n_jobs=-1,
        random_state=42
    )
}

resultados_prob = {}

for nome, modelo in modelos.items():
    print(f"Treinando {nome}...")
    modelo.fit(X_train_scaled, y_train)
    resultados_prob[nome] = modelo.predict_proba(X_test_scaled)[:, 1]

print("\nTreinamento inicial concluído!\n")

# ==============================================================================
# 4. AVALIAÇÃO (RELATÓRIOS, CURVA ROC E PRECISION-RECALL)
# ==============================================================================
for nome, probs in resultados_prob.items():
    preds = (probs >= 0.2).astype(int)
    print("=" * 60)
    print(f"MODELO: {nome} (Limiar = 0.2)")
    print("=" * 60)
    print(classification_report(y_test, preds, target_names=["Normal (0)", "Fraude (1)"]))

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

for nome, probs in resultados_prob.items():
    fpr, tpr, _ = roc_curve(y_test, probs)
    roc_auc = roc_auc_score(y_test, probs)
    axes[0].plot(fpr, tpr, label=f"{nome} (AUC = {roc_auc:.4f})")

    precision, recall, _ = precision_recall_curve(y_test, probs)
    pr_auc = average_precision_score(y_test, probs)
    axes[1].plot(recall, precision, label=f"{nome} (PR-AUC = {pr_auc:.4f})")

axes[0].plot([0, 1], [0, 1], "k--", label="Aleatório")
axes[0].set_title("Curva ROC", fontsize=14)
axes[0].set_xlabel("Taxa de Falsos Positivos (FPR)")
axes[0].set_ylabel("Taxa de Verdadeiros Positivos (Recall)")
axes[0].legend(loc="lower right")

baseline_pr = y_test.mean()
axes[1].axhline(baseline_pr, color="k", linestyle="--", label=f"Baseline ({baseline_pr:.4f})")
axes[1].set_title("Curva Precision-Recall", fontsize=14)
axes[1].set_xlabel("Recall (Fraudes Detectadas)")
axes[1].set_ylabel("Precision (Confiabilidade do Alerta)")
axes[1].legend(loc="upper right")

plt.tight_layout()
plt.show()

# ==============================================================================
# 5. AJUSTE FINO (PIPELINE, GRIDSEARCHCV E LIMIAR = 0.3)
# ==============================================================================
print("Iniciando otimização com Pipeline e GridSearchCV (foco em Recall)...")

pipeline_xgb = Pipeline([
    ("scaler", StandardScaler()),
    ("model", XGBClassifier(
        scale_pos_weight=ratio_desbalanceamento,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    ))
])

param_grid = {
    "model__max_depth": [3, 5, 7],
    "model__learning_rate": [0.05, 0.1],
    "model__n_estimators": [100, 150]
}

grid_search = GridSearchCV(
    estimator=pipeline_xgb,
    param_grid=param_grid,
    scoring="recall",
    cv=3,
    n_jobs=-1,
    verbose=1
)

grid_search.fit(X_train, y_train)

print(f"\nMelhores hiperparâmetros: {grid_search.best_params_}")
print(f"Melhor Recall na validação cruzada: {grid_search.best_score_:.4f}")

melhor_pipeline = grid_search.best_estimator_
probs_otimizadas = melhor_pipeline.predict_proba(X_test)[:, 1]
preds_limiar_03 = (probs_otimizadas >= 0.3).astype(int)

print("\n" + "=" * 60)
print("RELATÓRIO FINAL (XGBoost Otimizado + Limiar de Decisão = 0.3)")
print("=" * 60)
print(classification_report(y_test, preds_limiar_03, target_names=["Normal (0)", "Fraude (1)"]))

cm = confusion_matrix(y_test, preds_limiar_03)
plt.figure(figsize=(6, 4))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=["Normal", "Fraude"], yticklabels=["Normal", "Fraude"]
)
plt.title("Matriz de Confusão (Limiar = 0.3)")
plt.ylabel("Real")
plt.xlabel("Previsto")
plt.tight_layout()
plt.show()

# ==============================================================================
# 6. EXPLICABILIDADE GLOBAL E LOCAL (NATIVO SCIKIT-LEARN + XGBOOST)
# ==============================================================================
print("Calculando importância das variáveis e contribuições locais...")

scaler_final = melhor_pipeline.named_steps["scaler"]
modelo_final = melhor_pipeline.named_steps["model"]

X_test_df_scaled = pd.DataFrame(
    scaler_final.transform(X_test),
    columns=X_test.columns,
    index=X_test.index
)

# 1. Explicabilidade Global: Permutation Importance (focada em Recall)
perm_importance = permutation_importance(
    modelo_final, X_test_df_scaled, y_test,
    scoring="recall", n_repeats=5, random_state=42, n_jobs=-1
)

df_importancia = pd.DataFrame({
    "Variável": X_test.columns,
    "Importância (Queda no Recall)": perm_importance.importances_mean
}).sort_values(by="Importância (Queda no Recall)", ascending=False)

plt.figure(figsize=(10, 6))
sns.barplot(
    data=df_importancia.head(10),
    x="Importância (Queda no Recall)",
    y="Variável",
    palette="viridis"
)
plt.title("Top 10 Variáveis Mais Importantes (Permutation Importance - Recall)")
plt.tight_layout()
plt.show()

# 2. Explicabilidade Local: Contribuições nativas do XGBoost
indices_fraude = y_test[y_test == 1].index
exemplo_fraude = X_test_df_scaled.loc[[indices_fraude[0]]]

dmatrix_fraude = xgb.DMatrix(exemplo_fraude)
contribuicoes = modelo_final.get_booster().predict(dmatrix_fraude, pred_contribs=True)[0]

# Remove o último valor (que é o bias/valor base)
df_local = pd.DataFrame({
    "Variável": X_test.columns,
    "Contribuição (Log-Odds)": contribuicoes[:-1]
})
df_local["Impacto_Absoluto"] = df_local["Contribuição (Log-Odds)"].abs()
df_local = df_local.sort_values(by="Impacto_Absoluto", ascending=False).head(10)

plt.figure(figsize=(10, 6))
cores = ["#d9534f" if v > 0 else "#5bc0de" for v in df_local["Contribuição (Log-Odds)"]]
sns.barplot(data=df_local, x="Contribuição (Log-Odds)", y="Variável", palette=cores)
plt.axvline(0, color="black", linewidth=0.8)
plt.title(f"Explicação Local da Fraude (Índice {indices_fraude[0]}) - Vermelho aumenta risco")
plt.tight_layout()
plt.show()
