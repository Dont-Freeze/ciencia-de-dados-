# Relatorio de classificacao: Naive Bayes

Gerado automaticamente por `naive_bayes/classificacao_nb.py`. Mesmo protocolo e mesmos
dados de entrada do MLP (`mlp/GUIA.md`): normalizacao, PCA e selecao foram ajustados
somente no treino, depois da separacao treino/teste.

## Protocolo

- **Calibracao**: grid search (`GridSearchCV`) com validacao cruzada estratificada de 5 folds (`shuffle=True`, `random_state=42`), somente no treino (10560 instancias). Metrica otimizada: F1 macro.
- 7 combinacoes x 5 folds = 35 treinos por conjunto; a combinacao com maior F1 medio nos folds de validacao e escolhida.
- **Refit**: o Naive Bayes e retreinado com a melhor combinacao no treino inteiro.
- **Estimacao**: holdout. O teste (2640 instancias) e usado uma unica vez,
  so depois da calibracao. Metricas: acuracia e precisao, revocacao e F1 com media macro.
- **Barras de erro**: IC de 95% por bootstrap no teste (1000 reamostragens com reposicao, percentis 2,5 e 97,5),
  com indices gerados por `default_rng(42)`: os mesmos do MLP (comparacao pareada).
- Modelo: `GaussianNB` (cada caracteristica ~ normal dentro de cada classe, e
  independentes entre si dada a classe). As prioris das classes sao estimadas do treino.

## Calibracao (tabela do slide de Classificadores)

Em negrito o valor escolhido; entre parenteses, os conjuntos que o escolheram.

| Algoritmo | Hiperparametro | Valores testados |
|---|---|---|
| Naive Bayes | var_smoothing | **1e-09** (PCA), 1e-07, 1e-05, 0.001, **0.01** (Todas, SFS), 0.1, 1.0 |

Melhor combinacao por conjunto:

| Conjunto | Caracteristicas | var_smoothing | F1_medio_CV | F1_desvio_CV |
|---|---|---|---|---|
| Todas | 13 | 0.01 | 0.8453 | 0.0065 |
| PCA | 10 | 1e-09 | 0.8339 | 0.0048 |
| SFS | 6 | 0.01 | 0.8772 | 0.0071 |

Tempo da calibracao: Todas=0.4 s, PCA=0.3 s, SFS=0.4 s

![Calibracao](plots/calibracao_f1.png)

## Resultados no teste

Valor pontual e IC de 95% por bootstrap:

| Conjunto | F1-score | Acuracia | Revocacao | Precisao |
|---|---|---|---|---|
| Todas | 0.8523 [0.8381; 0.8662] | 0.8527 [0.8382; 0.8667] | 0.8527 [0.8388; 0.8669] | 0.8533 [0.8392; 0.8672] |
| PCA | 0.8409 [0.8270; 0.8544] | 0.8413 [0.8277; 0.8553] | 0.8413 [0.8275; 0.8550] | 0.8421 [0.8283; 0.8559] |
| SFS | 0.8824 [0.8703; 0.8954] | 0.8826 [0.8705; 0.8955] | 0.8826 [0.8706; 0.8953] | 0.8830 [0.8709; 0.8956] |

![Metricas](plots/metricas_nb.png)

![Comparacao MLP x Naive Bayes](plots/metricas_comparacao.png)

### Matrizes de confusao

![Todas](plots/matriz_confusao_todas.png)

![PCA](plots/matriz_confusao_pca.png)

![SFS](plots/matriz_confusao_sfs.png)

