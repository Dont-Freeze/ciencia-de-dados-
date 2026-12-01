# Relatorio de classificacao: MLP

Gerado automaticamente por `mlp/classificacao_mlp.py`. Os dados de entrada sao os
arquivos de `preprocessed/` e `dimensionality_reduction/`, em que normalizacao, PCA e
selecao foram ajustados somente no treino, depois da separacao treino/teste.

## Protocolo

- **Calibracao**: grid search (`GridSearchCV`) com validacao cruzada estratificada de 5 folds (`shuffle=True`, `random_state=42`), somente no treino (10560 instancias). Metrica otimizada: F1 macro.
- 135 combinacoes x 5 folds = 675 treinos por conjunto; a combinacao com maior F1 medio nos folds de validacao e escolhida.
- **Refit**: o MLP e retreinado com a melhor combinacao no treino inteiro.
- **Estimacao**: holdout. O teste (2640 instancias) e usado uma unica vez,
  so depois da calibracao. Metricas: acuracia e precisao, revocacao e F1 com media macro.
- **Barras de erro**: IC de 95% por bootstrap no teste (1000 reamostragens com reposicao, percentis 2,5 e 97,5),
  com indices gerados por `default_rng(42)`: os mesmos para todos os conjuntos
  e para os demais classificadores (comparacao pareada).
- Fixos: `solver=adam`, `max_iter=1000`, `random_state=42`; a camada de saida
  do `MLPClassifier` usa softmax (4 classes) e a perda e a entropia cruzada.

## Calibracao (tabela do slide de Classificadores)

Em negrito o valor escolhido; entre parenteses, os conjuntos que o escolheram.

| Algoritmo | Hiperparametro | Valores testados |
|---|---|---|
| MLP | hidden_layer_sizes | (2,), (5,), (10,), (20,), **(10, 10)** (Todas, PCA, SFS) |
|  | learning_rate_init | 0.1, **0.05** (PCA, SFS), **0.01** (Todas) |
|  | activation | **logistic** (Todas, PCA, SFS), tanh, relu |
|  | alpha | **0.0001** (Todas), **0.001** (SFS), **0.01** (PCA) |

Melhor combinacao por conjunto:

| Conjunto | Caracteristicas | activation | alpha | hidden_layer_sizes | learning_rate_init | F1_medio_CV | F1_desvio_CV | Iteracoes_refit |
|---|---|---|---|---|---|---|---|---|
| Todas | 13 | logistic | 0.0001 | (10, 10) | 0.01 | 0.9089 | 0.0091 | 139 |
| PCA | 10 | logistic | 0.01 | (10, 10) | 0.05 | 0.909 | 0.0065 | 78 |
| SFS | 6 | logistic | 0.001 | (10, 10) | 0.05 | 0.9092 | 0.0055 | 96 |

Tempo da calibracao: Todas=4.9 min, PCA=3.1 min, SFS=3.0 min

![Calibracao](plots/calibracao_f1.png)

## Resultados no teste

Valor pontual e IC de 95% por bootstrap:

| Conjunto | F1-score | Acuracia | Revocacao | Precisao |
|---|---|---|---|---|
| Todas | 0.9087 [0.8982; 0.9194] | 0.9083 [0.8981; 0.9193] | 0.9083 [0.8977; 0.9190] | 0.9110 [0.9012; 0.9214] |
| PCA | 0.9105 [0.8997; 0.9212] | 0.9080 [0.8970; 0.9189] | 0.9080 [0.8969; 0.9190] | 0.9198 [0.9110; 0.9288] |
| SFS | 0.9117 [0.9009; 0.9228] | 0.9114 [0.9008; 0.9224] | 0.9114 [0.9003; 0.9226] | 0.9128 [0.9022; 0.9236] |

![Metricas](plots/metricas_mlp.png)

### Matrizes de confusao

![Todas](plots/matriz_confusao_todas.png)

![PCA](plots/matriz_confusao_pca.png)

![SFS](plots/matriz_confusao_sfs.png)

