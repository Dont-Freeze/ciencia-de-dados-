"""Classificacao com Naive Bayes (GaussianNB) e estimacao de desempenho.

Segue exatamente o mesmo protocolo de mlp/classificacao_mlp.py (ver mlp/GUIA.md):
 - mesmos tres conjuntos de caracteristicas (Todas, PCA, SFS), lidos com load_sets();
 - calibracao: GridSearchCV com StratifiedKFold(k=5, shuffle=True, random_state=42),
   somente no treino, otimizando o F1 macro;
 - estimacao: holdout, teste usado uma unica vez depois da calibracao;
 - barras de erro: IC de 95% por bootstrap, com os mesmos indices do MLP.

Todas as funcoes de avaliacao e de graficos sao importadas do script do MLP, entao
os dois classificadores sao comparados com as mesmas regras e nos mesmos graficos.

Rode da raiz do repositorio, depois de preprocess.py e dimensionality_reduction.py:
    python -m naive_bayes.classificacao_nb
"""
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB

from mlp.classificacao_mlp import (CONFIDENCE, METRICS, N_BOOTSTRAP, N_SPLITS, MODEL_COLORS,
                                   bootstrap_indices, calibrate, calibration_table,
                                   cv_results_table, evaluate, format_ci_table, load_sets,
                                   save_confusion_matrix, save_metrics_plot)
from preprocess import RANDOM_STATE, to_markdown

RESULTS_DIR = 'naive_bayes'
PLOTS_DIR = os.path.join(RESULTS_DIR, 'plots')
MLP_METRICS_PATH = os.path.join('mlp', 'metricas_teste.csv')
MODEL_NAME = 'Naive Bayes'

# var_smoothing soma uma fracao da maior variancia das caracteristicas a todas as variancias
# (evita variancia ~0). Como os dados estao padronizados (variancia ~1), a escala vai de
# praticamente nenhum suavizamento (1e-9) ate suavizamento muito forte (1).
PARAM_GRID = {
    'var_smoothing': [1e-9, 1e-7, 1e-5, 1e-3, 1e-2, 1e-1, 1.0],
}


def save_calibration_plot(cv_results: pd.DataFrame, path: str) -> None:
    """F1 macro medio da CV em funcao do var_smoothing (eixo log), uma linha por conjunto."""
    figure, axis = plt.subplots(figsize=(7, 4.5))
    for set_name in dict.fromkeys(cv_results['Conjunto']):
        data = cv_results[cv_results['Conjunto'] == set_name].copy()
        data['var_smoothing'] = data['var_smoothing'].astype(float)
        data = data.sort_values('var_smoothing')
        axis.errorbar(data['var_smoothing'], data['F1_medio_CV'], yerr=data['F1_desvio_CV'],
                      marker='o', capsize=3, label=set_name)
    axis.set_xscale('log')
    axis.set_xlabel('var_smoothing')
    axis.set_ylabel(f'F1 macro medio (CV k={N_SPLITS})')
    axis.set_title('Calibracao do Naive Bayes (barras: desvio entre os folds)')
    axis.grid(alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, bbox_inches='tight')
    plt.close(figure)


def main():
    os.makedirs(PLOTS_DIR, exist_ok=True)
    sets = load_sets()
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    estimator = GaussianNB()
    n_combinations = int(np.prod([len(v) for v in PARAM_GRID.values()]))

    n_train = len(next(iter(sets.values()))[1])
    y_test_reference = next(iter(sets.values()))[3]
    indices = bootstrap_indices(len(y_test_reference))
    predictions = pd.DataFrame({'Classe_real': y_test_reference.values})

    cv_tables, best_rows, results, best_params, timings = [], [], [], {}, {}
    for set_name, (X_train, y_train, X_test, y_test) in sets.items():
        if not np.array_equal(y_test.values, y_test_reference.values):
            raise ValueError(f'O teste de {set_name} nao esta na mesma ordem dos demais conjuntos')
        print(f'\n=== {set_name}: {X_train.shape[1]} caracteristicas ===')
        start = time.perf_counter()

        # 1-2. Calibracao (somente treino) e refit com a melhor combinacao
        search = calibrate(estimator, PARAM_GRID, X_train, y_train, cv)
        timings[set_name] = time.perf_counter() - start
        best_params[set_name] = search.best_params_
        cv_tables.append(cv_results_table(search, set_name))
        best_rows.append({'Conjunto': set_name, 'Caracteristicas': X_train.shape[1],
                          **{k: str(v) for k, v in search.best_params_.items()},
                          'F1_medio_CV': round(search.best_score_, 4),
                          'F1_desvio_CV': round(search.cv_results_['std_test_score'][search.best_index_], 4)})
        print(f'Melhores hiperparametros: {search.best_params_} '
              f'(F1 CV = {search.best_score_:.4f}, {timings[set_name]:.1f}s)')

        # 3. Estimacao: uma unica predicao no teste
        y_pred = search.predict(X_test)
        predictions[f'Predita_{set_name}'] = y_pred

        # 4. Intervalos de confianca por bootstrap (mesmos indices dos demais modelos)
        evaluation = evaluate(MODEL_NAME, set_name, y_test, y_pred, indices)
        results.append(evaluation)
        print(evaluation.round(4).to_string(index=False))

        save_confusion_matrix(y_test, y_pred, f'{MODEL_NAME} - {set_name} (teste)',
                              os.path.join(PLOTS_DIR, f'matriz_confusao_{set_name.lower()}.png'))

    cv_results = pd.concat(cv_tables, ignore_index=True)
    best = pd.DataFrame(best_rows)
    results = pd.concat(results, ignore_index=True)
    cv_results.to_csv(os.path.join(RESULTS_DIR, 'calibracao_cv_results.csv'), index=False)
    best.to_csv(os.path.join(RESULTS_DIR, 'melhores_hiperparametros.csv'), index=False)
    results.round(6).to_csv(os.path.join(RESULTS_DIR, 'metricas_teste.csv'), index=False)
    predictions.to_csv(os.path.join(RESULTS_DIR, 'predicoes_teste.csv'), index_label='Indice_teste')
    save_metrics_plot(results, os.path.join(PLOTS_DIR, 'metricas_nb.png'))
    save_calibration_plot(cv_results, os.path.join(PLOTS_DIR, 'calibracao_f1.png'))

    # Grafico comparativo (slide de Resultados): MLP e Naive Bayes lado a lado
    comparison_note = ''
    if os.path.exists(MLP_METRICS_PATH):
        mlp_results = pd.read_csv(MLP_METRICS_PATH)
        combined = pd.concat([mlp_results, results.round(6)], ignore_index=True)
        combined.to_csv(os.path.join(RESULTS_DIR, 'metricas_comparacao.csv'), index=False)
        save_metrics_plot(combined, os.path.join(PLOTS_DIR, 'metricas_comparacao.png'))
        comparison_note = '![Comparacao MLP x Naive Bayes](plots/metricas_comparacao.png)'

    report = [
        '# Relatorio de classificacao: Naive Bayes', '',
        'Gerado automaticamente por `naive_bayes/classificacao_nb.py`. Mesmo protocolo e mesmos',
        'dados de entrada do MLP (`mlp/GUIA.md`): normalizacao, PCA e selecao foram ajustados',
        'somente no treino, depois da separacao treino/teste.', '',
        '## Protocolo', '',
        f'- **Calibracao**: grid search (`GridSearchCV`) com validacao cruzada estratificada de '
        f'{N_SPLITS} folds (`shuffle=True`, `random_state={RANDOM_STATE}`), somente no treino '
        f'({n_train} instancias). Metrica otimizada: F1 macro.',
        f'- {n_combinations} combinacoes x {N_SPLITS} folds = {n_combinations * N_SPLITS} treinos por '
        'conjunto; a combinacao com maior F1 medio nos folds de validacao e escolhida.',
        '- **Refit**: o Naive Bayes e retreinado com a melhor combinacao no treino inteiro.',
        f'- **Estimacao**: holdout. O teste ({len(y_test_reference)} instancias) e usado uma unica vez,',
        '  so depois da calibracao. Metricas: acuracia e precisao, revocacao e F1 com media macro.',
        f'- **Barras de erro**: IC de {int(CONFIDENCE * 100)}% por bootstrap no teste '
        f'({N_BOOTSTRAP} reamostragens com reposicao, percentis 2,5 e 97,5),',
        f'  com indices gerados por `default_rng({RANDOM_STATE})`: os mesmos do MLP (comparacao pareada).',
        '- Modelo: `GaussianNB` (cada caracteristica ~ normal dentro de cada classe, e',
        '  independentes entre si dada a classe). As prioris das classes sao estimadas do treino.',
        '', '## Calibracao (tabela do slide de Classificadores)', '',
        'Em negrito o valor escolhido; entre parenteses, os conjuntos que o escolheram.', '',
        calibration_table(MODEL_NAME, PARAM_GRID, best_params), '',
        'Melhor combinacao por conjunto:', '',
        to_markdown(best, index=False), '',
        'Tempo da calibracao: ' + ', '.join(f'{s}={t:.1f} s' for s, t in timings.items()), '',
        '![Calibracao](plots/calibracao_f1.png)', '',
        '## Resultados no teste', '',
        f'Valor pontual e IC de {int(CONFIDENCE * 100)}% por bootstrap:', '',
        to_markdown(format_ci_table(results)), '',
        '![Metricas](plots/metricas_nb.png)', '',
        comparison_note, '',
        '### Matrizes de confusao', '',
        *[f'![{s}](plots/matriz_confusao_{s.lower()}.png)\n' for s in sets],
    ]
    report_path = os.path.join(RESULTS_DIR, 'RELATORIO_NB.md')
    with open(report_path, 'w', encoding='utf-8') as report_file:
        report_file.write('\n'.join(report) + '\n')
    print(f'\nRelatorio salvo em {report_path}')


if __name__ == '__main__':
    main()
