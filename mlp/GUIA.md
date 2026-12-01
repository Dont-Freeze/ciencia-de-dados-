# Guia da pasta `mlp/`

Este guia explica o que cada arquivo da pasta representa, em que ordem as etapas
foram feitas e como repetir exatamente o mesmo protocolo para o Naive Bayes, para
que os dois classificadores possam ser comparados nos mesmos gráficos.

Para rodar, a partir da raiz do repositório e depois de `preprocess.py` e
`dimensionality_reduction.py`:

```bash
python -m mlp.classificacao_mlp
```

A execução completa leva cerca de meia hora (135 combinações x 5 folds x 3 conjuntos).

## O que cada arquivo representa

| Arquivo                                | Conteúdo                                                                                                                                                        |
| -------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `classificacao_mlp.py`                 | Script que calibra, treina e avalia o MLP. As funções de avaliação e de gráficos são genéricas e podem ser importadas pelo Naive Bayes.                         |
| `RELATORIO_MLP.md`                     | Relatório gerado pelo script: protocolo, tabela de calibração com o melhor valor em negrito, métricas no teste com intervalos de confiança e os gráficos.       |
| `calibracao_cv_results.csv`            | Todas as 135 combinações de hiperparâmetros de cada conjunto, com a média e o desvio do F1 macro nos 5 folds e o ranking.                                       |
| `melhores_hiperparametros.csv`         | A combinação escolhida em cada conjunto, seu F1 médio na validação cruzada e o número de épocas do modelo final.                                                |
| `predicoes_teste.csv`                  | Classe real e classe predita pelo MLP para cada instância do teste, por conjunto. Permite comparar com o Naive Bayes instância a instância sem retreinar o MLP. |
| `metricas_teste.csv`                   | Valor no teste e limites do IC de 95% de cada métrica, por conjunto. É a fonte dos gráficos de resultados.                                                      |
| `plots/metricas_mlp.png`               | Gráfico do slide de Resultados: F1, acurácia, revocação e precisão, com barras de erro.                                                                         |
| `plots/matriz_confusao_<conjunto>.png` | Matriz de confusão no teste para cada conjunto (todas, pca, sfs).                                                                                               |
| `plots/calibracao_f1.png`              | Melhor F1 médio da validação cruzada para cada arquitetura e taxa de aprendizado. Apoio para a discussão.                                                       |

Os nomes das classes seguem o label encoding de `preprocess.py`:
0 = Cloudy, 1 = Rainy, 2 = Snowy, 3 = Sunny.

## Passo a passo seguido

1. **Entrada.** Foram usados os arquivos já prontos dos três conjuntos de
   características. Nada foi recalculado: a separação treino/teste, a
   normalização, o PCA e o SFS já tinham sido ajustados somente no treino.

   | Conjunto | Características | Treino                                            | Teste                                            |
   | -------- | --------------- | ------------------------------------------------- | ------------------------------------------------ |
   | Todas    | 13              | `preprocessed/train_preprocessed.csv`             | `preprocessed/test_preprocessed.csv`             |
   | PCA      | 10 componentes  | `dimensionality_reduction/train_pca.csv`          | `dimensionality_reduction/test_pca.csv`          |
   | SFS      | 6               | `dimensionality_reduction/train_selecionadas.csv` | `dimensionality_reduction/test_selecionadas.csv` |

2. **Calibração com grid search e validação cruzada (só treino).** Para cada
   conjunto, `GridSearchCV` testou todas as combinações da grade abaixo. Cada
   combinação foi treinada em 4 folds e avaliada no fold restante, 5 vezes,
   com `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`. A nota de
   cada combinação é a média do F1 macro nos 5 folds de validação, e a de maior
   média foi escolhida.

   | Hiperparâmetro       | Valores                            |
   | -------------------- | ---------------------------------- |
   | `hidden_layer_sizes` | (2,), (5,), (10,), (20,), (10, 10) |
   | `learning_rate_init` | 0.1, 0.05, 0.01                    |
   | `activation`         | logistic, tanh, relu               |
   | `alpha`              | 0.0001, 0.001, 0.01                |

   Ficaram fixos `solver='adam'`, `max_iter=1000` e `random_state=42`.

3. **Retreinamento.** Com `refit=True`, o MLP foi retreinado com a combinação
   escolhida usando o treino inteiro.

4. **Estimação no teste (holdout).** O modelo final fez uma única predição no
   teste (2640 instâncias). Foram calculadas acurácia e precisão, revocação e
   F1 com média macro, que dá o mesmo peso às 4 classes.

5. **Barras de erro por bootstrap.** As 2640 predições do teste foram
   reamostradas com reposição 1000 vezes, e as métricas foram recalculadas em
   cada reamostragem. Os percentis 2,5 e 97,5 formam o intervalo de confiança
   de 95%. Os índices das reamostragens vêm de `default_rng(42)`, então são os
   mesmos para os três conjuntos e serão os mesmos para o Naive Bayes.

6. **Gráficos e relatório.** O script salva os CSVs, os gráficos e o
   `RELATORIO_MLP.md`.

## Por que essa ordem

Normalização, imputação, balanceamento
e redução de dimensionalidade nunca podem ser ajustados antes da separação entre
treino e teste. O repositório separa os dados primeiro em `preprocess.py` e só
depois ajusta tudo no treino, aplicando as regras prontas no teste. Por isso o
classificador apenas lê os arquivos prontos.

As duas etapas que o roteiro pede para não confundir ficam separadas assim:

- **Calibração:** grid search com validação cruzada estratificada de 5 folds,
  somente no treino. Serve apenas para escolher os hiperparâmetros.
- **Estimação:** holdout, com o teste usado uma única vez depois da calibração,
  e intervalo de 95% por bootstrap.

## Como fazer o Naive Bayes seguir o mesmo protocolo

Pontos que precisam ser iguais aos do MLP para a comparação valer:

- Os mesmos três conjuntos, lidos com `load_sets()`.
- A mesma validação cruzada (`StratifiedKFold`, k=5, `random_state=42`) e a
  mesma métrica de calibração (`f1_macro`, já definida em `calibrate`).
- O teste usado uma única vez, depois da calibração.
- Os mesmos índices de bootstrap, gerados por `bootstrap_indices`.
