# Desafio_IA_fraude_cartao_credito
# 💳 Detecção de Fraudes em Cartões de Crédito com Machine Learning

Projeto de Ciência de Dados e Machine Learning desenvolvido para identificar transações fraudulentas em cartões de crédito utilizando **Python**, **Scikit-Learn** e **XGBoost**, com foco em dados altamente desbalanceados e explicabilidade de modelos.

---

## 🎯 O Problema e o Desafio do Desbalanceamento

O objetivo deste projeto é classificar transações de cartão de crédito como **Normais (`0`)** ou **Fraudulentas (`1`)** a partir da base `creditcard.csv` (284.807 transações, 31 colunas e 0 valores nulos, com variáveis `V1` a `V28` anonimizadas via PCA, além de `Time` e `Amount`).

O ponto central do problema é o **desbalanceamento extremo das classes**:
* **Transações Normais (`0`):** 284.315 registros (**99,8273%**)
* **Transações Fraudulentas (`1`):** 492 registros (**0,1727%**)

### Por que a acurácia engana?
Em um cenário assim, um modelo que simplesmente classifique todas as compras como normais atingirá **99,83% de acurácia**, mas falhará em 100% do objetivo de negócio (deixando todas as fraudes passarem). Por isso, a avaliação abandona a acurácia global e foca na **classe positiva (`1` - Fraude)**:
* **Recall (Sensibilidade):** De todas as fraudes reais, quantas o modelo conseguiu capturar? *(Impacta diretamente na redução de prejuízo financeiro).*
* **Precision (Precisão):** De todos os alertas gerados pelo modelo, quantos eram realmente fraudes? *(Evita bloquear cartões de clientes legítimos por falso alarme).*
* **F1-Score & PR-AUC:** Equilibram Precisão e Recall, sendo a **Curva Precision-Recall (PR-AUC)** a métrica visual mais confiável do que a Curva ROC para comparar modelos em bases desbalanceadas.

---

## 🛠️ Preparação dos Dados

Para evitar vazamento de dados (*data leakage*) e preparar as variáveis para os algoritmos:
1. **Transformação Logarítmica (`Log_Amount`):** Como o valor das transações (`Amount`) possui forte assimetria e *outliers*, aplicou-se `np.log1p(Amount)` para estabilizar a distribuição, descartando as colunas originais `Amount` e `Time`.
2. **Divisão Estratificada (`stratify=y`):** Os dados foram divididos em **60% para treino** e **40% para teste** (113.923 transações no teste, contendo **197 fraudes reais**), mantendo exatamente a mesma proporção de ~0,17% de fraudes em ambos os conjuntos.
3. **Padronização (`StandardScaler`):** Ajustado exclusivamente nos dados de treino (`fit_transform`) e aplicado nos dados de teste (`transform`) para colocar todas as variáveis na mesma escala.

---

## 📊 Comparação entre Modelos (Classe Fraude - Limiar = `0.2`)

Foram treinados e comparados três algoritmos com tratamento nativo para desbalanceamento (`class_weight="balanced"` e `scale_pos_weight`), avaliados inicialmente com limiar `0.2`:

| Modelo | PR-AUC | ROC-AUC | Precision (Fraude) | Recall (Fraude) | F1-Score (Fraude) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Regressão Logística (Baseline)** | `0.7225` | `0.9740` | `0.02` | `0.93` | `0.04` |
| **Random Forest** | `0.8300` | `0.9352` | `0.87` | `0.81` | `0.84` |
| **XGBoost** | **`0.8400`** | `0.9702` | **`0.89`** | `0.80` | **`0.84`** |

![Curvas ROC e Precision-Recall](images/curvas_roc_pr.png)

**Conclusão da comparação:**
* A **Regressão Logística** ilustra perfeitamente a armadilha das métricas: apesar de ter o maior ROC-AUC (`0.9740`) e capturar 93% das fraudes, sua precisão caiu para `0.02` — gerando uma avalanche de falsos positivos.
* O **XGBoost (`PR-AUC = 0.8400`)** e o **Random Forest (`PR-AUC = 0.8300`)** entregaram um equilíbrio sólido (`F1-Score = 0.84`), com o XGBoost atingindo **89% de precisão** nos alertas de fraude.

---

## 🎛️ Ajuste Fino, Matriz de Confusão e Explicabilidade

### 1. Otimização e Limiar de Decisão (`0.3`)
O modelo **XGBoost** foi encapsulado em um `Pipeline` com o `StandardScaler` e otimizado via `GridSearchCV` (36 ajustes em validação cruzada de 3 *folds*, focando na maximização de `recall`), aplicando um limiar de decisão de **`0.3`**.

Na **Matriz de Confusão** sobre as 113.923 transações de teste (197 fraudes reais):
* **178 Verdadeiros Positivos:** O modelo capturou **90,36% de todas as fraudes reais** (`178 / 197`).
* **19 Falsos Negativos:** Apenas 19 transações fraudulentas passaram sem detecção.
* **110.385 Verdadeiros Negativos** e **3.341 Falsos Positivos:** Reflexo intencional de um limiar mais sensível (`0.3`) e da otimização focada em *Recall* para priorizar a segurança financeira e evitar perdas por fraude.

![Matriz de Confusão com Limiar 0.3](images/matriz_confusao.png)

### 2. O que a Explicabilidade (Estilo SHAP / Contribuições Locais) Mostrou
Para abrir a "caixa-preta" do XGBoost sem dependências externas pesadas, foram utilizadas duas abordagens nativas:

* **Visão Global (`Permutation Importance` focada em Recall):** Mostrou que as variáveis **`V4`** (queda de ~`0.078` no recall ao ser embaralhada) e **`V14`** (queda de ~`0.067`) são disparadamente as mais críticas para o modelo não deixar fraudes passarem, seguidas por **`V12`**, **`V17`** e **`V10`**.

![Importância Global das Variáveis](images/importancia_global.png)

* **Visão Local (`pred_contribs=True` do XGBoost — equivalente exato aos valores SHAP):** Na análise individual da transação fraudulenta de **índice `52584`**, o gráfico de contribuições (*log-odds*) revelou os fatores decisivos:
  * **Fatores de Risco (Barras Vermelhas):** **`V14`** foi o principal gatilho da fraude (contribuição superior a `+2.1`), reforçado por **`V17`**, **`V10`**, **`V12`**, **`V21`**, **`V16`**, **`V4`** e **`Log_Amount`**.
  * **Fator Atenuante (Barra Azul):** Apenas **`V18`** puxou levemente a probabilidade para baixo, sem força suficiente para anular os fortes sinais de fraude.

![Explicação Local da Fraude Índice 52584](images/explicacao_local.png)

---

## 🔄 Diferenças em Relação à Abordagem Original (Expert)

Em comparação ao roteiro base do projeto, foram implementadas as seguintes adaptações técnicas:
1. **Substituição da biblioteca `shap` por métodos nativos:** Para evitar conflitos de versão e dependências no ambiente local/VS Code, a explicabilidade global foi feita com `permutation_importance` (do `scikit-learn`, otimizada para `recall`) e a explicabilidade local foi extraída diretamente do motor do XGBoost via `get_booster().predict(..., pred_contribs=True)`, que calcula os valores SHAP exatos para árvores.
2. **Proporção de Treino/Teste (`60/40`):** A base de teste foi ampliada para 40% (`test_size=0.40`) para garantir um volume maior de casos reais de fraude (197 ocorrências) na avaliação das curvas e da matriz de confusão.
3. **Estruturação para Execução Local:** Organização do fluxo em etapas sequenciais com saídas gráficas e relatórios salvos no notebook para comprovação dos resultados.

---

## 📁 Estrutura do Repositório

```text
deteccao-fraude-credito/
├── data/                    # Pasta local para o dataset creditcard.csv (ignorado no Git)
├── images/                  # Gráficos de curvas, matriz de confusão e explicabilidade
├── notebooks/               # Notebook Jupyter (.ipynb) com todas as saídas salvas
├── src/                     # Script Python modularizado para execução no VS Code
├── .gitignore               # Arquivos e pastas ignorados no versionamento
├── requirements.txt         # Dependências do projeto
└── README.md                # Documentação do projeto
```

---

## 🚀 Como Executar o Projeto

1. Clone este repositório:
   ```bash
   git clone https://github.com
   cd deteccao-fraude-credito
   ```
2. Instale as dependências necessárias:
   ```bash
   pip install -r requirements.txt
   ```
3. Baixe o dataset `creditcard.csv` (disponível no Kaggle) e salve-o dentro da pasta `data/`.
4. Execute o notebook em `notebooks/` ou rode o script diretamente pelo terminal:
   ```bash
   python src/pipeline_fraude.py
   ```
