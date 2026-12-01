"""Classificacao com MLP e estimacao de desempenho.

Usa os arquivos gerados por preprocess.py e dimensionality_reduction.py, em tres
conjuntos de caracteristicas: todas (13), PCA (10 componentes) e SFS (6).
Nenhum pre-processamento, PCA ou selecao e refeito aqui: tudo isso ja foi
ajustado somente no treino, depois da separacao treino/teste.

Etapas, para cada conjunto:
 1. Calibracao de hiperparametros: GridSearchCV com validacao cruzada
    estratificada de 5 folds, usando SOMENTE o treino e otimizando o F1 macro.
 2. Retreinamento (refit) do MLP com a melhor combinacao no treino inteiro.
 3. Estimacao de desempenho (holdout): uma unica predicao no teste, com
    acuracia, precisao, revocacao e F1 (media macro, 4 classes).
 4. Barras de erro: intervalo de confianca de 95% por bootstrap no teste.
    Os indices das reamostragens vem de uma semente fixa, entao outro
    classificador (ex: Naive Bayes) usa exatamente as mesmas reamostragens.

As funcoes deste arquivo sao genericas (nao dependem do MLP) para que o script
do Naive Bayes possa importa-las e seguir o mesmo protocolo. Ver mlp/GUIA.md.

Rode da raiz do repositorio, depois de preprocess.py e dimensionality_reduction.py:
    python -m mlp.classificacao_mlp
"""
import os
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neural_network import MLPClassifier

from dimensionality_reduction import RESULTS_DIR as DR_DIR
from dimensionality_reduction import load
from preprocess import OUT_DIR, RANDOM_STATE, TARGET, to_markdown

RESULTS_DIR = 'mlp'
PLOTS_DIR = os.path.join(RESULTS_DIR, 'plots')
MODEL_NAME = 'MLP'

CONJUNTOS = {
    'Todas': (os.path.join(OUT_DIR, 'train_preprocessed.csv'),
              os.path.join(OUT_DIR, 'test_preprocessed.csv')),
    'PCA': (os.path.join(DR_DIR, 'train_pca.csv'),
            os.path.join(DR_DIR, 'test_pca.csv')),
    'SFS': (os.path.join(DR_DIR, 'train_selecionadas.csv'),
            os.path.join(DR_DIR, 'test_selecionadas.csv')),
}
# Label encoding do Weather Type feito em preprocess.py (ordem alfabetica)
CLASS_NAMES = ['Cloudy', 'Rainy', 'Snowy', 'Sunny']

PARAM_GRID = {
    'hidden_layer_sizes': [(2,), (5,), (10,), (20,), (10, 10)],
    'learning_rate_init': [0.1, 0.05, 0.01],
    'activation': ['logistic', 'tanh', 'relu'],
    'alpha': [0.0001, 0.001, 0.01],
}
MAX_ITER = 1000
N_SPLITS = 5
SCORING = 'f1_macro'
N_BOOTSTRAP = 1000
CONFIDENCE = 0.95

METRICS = ['F1-score', 'Acuracia', 'Revocacao', 'Precisao']
MODEL_COLORS = ['#66c2a5', '#8da0cb', '#fc8d62', '#e78ac3']


def load_sets() -> dict:
    """Le treino e teste de cada conjunto de caracteristicas."""
    sets = {}
    for name, (train_path, test_path) in CONJUNTOS.items():
        X_train, y_train = load(train_path)
        X_test, y_test = load(test_path)
        sets[name] = (X_train, y_train, X_test, y_test)
    return sets


def calibrate(estimator, grid: dict, X, y, cv) -> GridSearchCV:
    """Grid search com validacao cruzada no treino; refit=True retreina o melhor no treino inteiro."""
    search = GridSearchCV(estimator, grid, scoring=SCORING, cv=cv, n_jobs=-1, refit=True)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=ConvergenceWarning)
        search.fit(X, y)
    return search


def cv_results_table(search: GridSearchCV, set_name: str) -> pd.DataFrame:
    results = pd.DataFrame(search.cv_results_)
    table = pd.DataFrame([{k: str(v) for k, v in params.items()} for params in results['params']])
    table.insert(0, 'Conjunto', set_name)
    table['F1_medio_CV'] = results['mean_test_score'].round(4)
    table['F1_desvio_CV'] = results['std_test_score'].round(4)
    table['Ranking'] = results['rank_test_score']
    return table.sort_values('Ranking')


def compute_metrics(y_true, y_pred) -> dict:
    """Acuracia e precisao/revocacao/F1 com media macro (todas as classes com o mesmo peso)."""
    return {
        'F1-score': f1_score(y_true, y_pred, average='macro'),
        'Acuracia': accuracy_score(y_true, y_pred),
        'Revocacao': recall_score(y_true, y_pred, average='macro', zero_division=0),
        'Precisao': precision_score(y_true, y_pred, average='macro', zero_division=0),
    }


def bootstrap_indices(n_samples: int) -> np.ndarray:
    """Matriz N_BOOTSTRAP x n_samples de indices sorteados com reposicao (semente fixa)."""
    rng = np.random.default_rng(RANDOM_STATE)
    return rng.integers(0, n_samples, size=(N_BOOTSTRAP, n_samples))


def bootstrap_ci(y_true, y_pred, indices: np.ndarray) -> pd.DataFrame:
    """Intervalo de confianca por percentil: recalcula as metricas em cada reamostragem do teste."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    samples = pd.DataFrame([compute_metrics(y_true[idx], y_pred[idx]) for idx in indices])
    alpha = (1 - CONFIDENCE) / 2
    return samples.quantile([alpha, 1 - alpha]).T.set_axis(['IC_inferior', 'IC_superior'], axis=1)


def evaluate(model_name: str, set_name: str, y_true, y_pred, indices: np.ndarray) -> pd.DataFrame:
    point = pd.Series(compute_metrics(y_true, y_pred), name='Valor')
    table = bootstrap_ci(y_true, y_pred, indices).join(point)
    table = table.rename_axis('Metrica').reset_index()
    table.insert(0, 'Conjunto', set_name)
    table.insert(0, 'Modelo', model_name)
    return table[['Modelo', 'Conjunto', 'Metrica', 'Valor', 'IC_inferior', 'IC_superior']]


def format_pct(value: float) -> str:
    return f'{value * 100:.2f}%'.replace('.', ',')


def save_metrics_plot(results: pd.DataFrame, path: str) -> None:
    """Graficos de barras 2x2 (um por metrica) com barras de erro, um grupo por conjunto.

    `results` segue o formato de metricas_teste.csv e pode conter mais de um modelo
    (ex: MLP e Naive Bayes), que aparecem lado a lado em cada conjunto.
    """
    models = list(dict.fromkeys(results['Modelo']))
    sets = list(dict.fromkeys(results['Conjunto']))
    width = 0.8 / len(models)
    positions = np.arange(len(sets))
    lowest = results['IC_inferior'].min()
    y_min = max(0.0, np.floor((lowest - 0.05) * 20) / 20)

    figure, axes = plt.subplots(2, 2, figsize=(12, 9))
    for axis, metric in zip(axes.flat, METRICS):
        for index, model in enumerate(models):
            data = results[(results['Modelo'] == model) & (results['Metrica'] == metric)]
            data = data.set_index('Conjunto').loc[sets]
            errors = [data['Valor'] - data['IC_inferior'], data['IC_superior'] - data['Valor']]
            offset = positions + (index - (len(models) - 1) / 2) * width
            axis.bar(offset, data['Valor'], width, yerr=errors, capsize=5, label=model,
                     color=MODEL_COLORS[index % len(MODEL_COLORS)], edgecolor='white')
            for x, value in zip(offset, data['Valor']):
                axis.text(x, y_min + (value - y_min) / 2, format_pct(value), rotation=90,
                          ha='center', va='center', fontsize=9)
        axis.set_title(metric)
        axis.set_xticks(positions, labels=sets)
        axis.set_ylim(y_min, 1.0)
        axis.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: format_pct(v)))
        axis.grid(axis='y', alpha=0.3)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.925), ncol=len(models))
    figure.suptitle(f'Desempenho no teste (holdout) - barras de erro: IC de {int(CONFIDENCE * 100)}% '
                    f'por bootstrap ({N_BOOTSTRAP} reamostragens)\n'
                    f'(eixo y comeca em {format_pct(y_min)} para destacar as diferencas)')
    figure.tight_layout(rect=(0, 0, 1, 0.90))
    figure.savefig(path, bbox_inches='tight')
    plt.close(figure)


def save_confusion_matrix(y_true, y_pred, title: str, path: str) -> None:
    matrix = confusion_matrix(y_true, y_pred, labels=range(len(CLASS_NAMES)))
    figure, axis = plt.subplots(figsize=(6, 5))
    image = axis.imshow(matrix, cmap='Greens')
    axis.set_xticks(range(len(CLASS_NAMES)), labels=CLASS_NAMES)
    axis.set_yticks(range(len(CLASS_NAMES)), labels=CLASS_NAMES)
    axis.set_xlabel('Classe predita')
    axis.set_ylabel('Classe real')
    threshold = matrix.max() / 2
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(column, row, matrix[row, column], ha='center', va='center',
                      color='white' if matrix[row, column] > threshold else 'black')
    figure.colorbar(image, ax=axis, label='Contagem')
    axis.set_title(title)
    figure.tight_layout()
    figure.savefig(path, bbox_inches='tight')
    plt.close(figure)


def save_calibration_plot(cv_results: pd.DataFrame, path: str) -> None:
    """Melhor F1 medio da CV para cada arquitetura x taxa de aprendizado, por conjunto."""
    sets = list(dict.fromkeys(cv_results['Conjunto']))
    figure, axes = plt.subplots(1, len(sets), figsize=(5 * len(sets), 4.5), layout='constrained')
    for position, (axis, set_name) in enumerate(zip(np.atleast_1d(axes), sets)):
        data = cv_results[cv_results['Conjunto'] == set_name] \
            .astype({'hidden_layer_sizes': str, 'learning_rate_init': str})
        table = data.pivot_table(index='hidden_layer_sizes', columns='learning_rate_init',
                                 values='F1_medio_CV', aggfunc='max')
        table = table.reindex(index=[str(v) for v in PARAM_GRID['hidden_layer_sizes']],
                              columns=[str(v) for v in PARAM_GRID['learning_rate_init']])
        image = axis.imshow(table.values, cmap='Greens', aspect='auto',
                            vmin=cv_results['F1_medio_CV'].quantile(0.25),
                            vmax=cv_results['F1_medio_CV'].max())
        axis.set_xticks(range(table.shape[1]), labels=table.columns)
        axis.set_yticks(range(table.shape[0]), labels=table.index)
        axis.set_xlabel('learning_rate_init')
        if position == 0:
            axis.set_ylabel('hidden_layer_sizes')
        for row in range(table.shape[0]):
            for column in range(table.shape[1]):
                axis.text(column, row, f'{table.iat[row, column]:.3f}', ha='center', va='center',
                          fontsize=8)
        axis.set_title(set_name)
    figure.colorbar(image, ax=axes, label='F1 macro medio (CV k=5)')
    figure.suptitle('Calibracao: melhor F1 medio na validacao cruzada (max. sobre activation e alpha)')
    figure.savefig(path, bbox_inches='tight')
    plt.close(figure)


def calibration_table(model_name: str, grid: dict, best_params: dict) -> str:
    """Tabela do slide: algoritmo | hiperparametro | valores testados (melhor em negrito).

    `best_params` mapeia o conjunto para os melhores hiperparametros; o valor escolhido
    aparece em negrito seguido dos conjuntos que o escolheram.
    """
    rows = []
    for position, (param, values) in enumerate(grid.items()):
        formatted = []
        for value in values:
            chosen_by = [s for s, params in best_params.items() if params[param] == value]
            text = str(value)
            formatted.append(f'**{text}** ({", ".join(chosen_by)})' if chosen_by else text)
        rows.append({'Algoritmo': model_name if position == 0 else '',
                     'Hiperparametro': param, 'Valores testados': ', '.join(formatted)})
    return to_markdown(pd.DataFrame(rows), index=False)


def format_ci_table(results: pd.DataFrame) -> pd.DataFrame:
    table = results.copy()
    table['Valor [IC 95%]'] = table.apply(
        lambda r: f'{r["Valor"]:.4f} [{r["IC_inferior"]:.4f}; {r["IC_superior"]:.4f}]', axis=1)
    return table.pivot(index='Conjunto', columns='Metrica', values='Valor [IC 95%]') \
        .loc[list(dict.fromkeys(results['Conjunto'])), METRICS]


def main():
    os.makedirs(PLOTS_DIR, exist_ok=True)
    sets = load_sets()
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    estimator = MLPClassifier(max_iter=MAX_ITER, random_state=RANDOM_STATE)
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
                          'F1_desvio_CV': round(search.cv_results_['std_test_score'][search.best_index_], 4),
                          'Iteracoes_refit': search.best_estimator_.n_iter_})
        print(f'Melhores hiperparametros: {search.best_params_} '
              f'(F1 CV = {search.best_score_:.4f}, {timings[set_name]:.0f}s)')

        # 3. Estimacao: uma unica predicao no teste
        y_pred = search.predict(X_test)
        predictions[f'Predita_{set_name}'] = y_pred

        # 4. Intervalos de confianca por bootstrap (mesmos indices para todos os conjuntos/modelos)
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
    save_metrics_plot(results, os.path.join(PLOTS_DIR, 'metricas_mlp.png'))
    save_calibration_plot(cv_results, os.path.join(PLOTS_DIR, 'calibracao_f1.png'))

    report = [
        '# Relatorio de classificacao: MLP', '',
        'Gerado automaticamente por `mlp/classificacao_mlp.py`. Os dados de entrada sao os',
        'arquivos de `preprocessed/` e `dimensionality_reduction/`, em que normalizacao, PCA e',
        'selecao foram ajustados somente no treino, depois da separacao treino/teste.', '',
        '## Protocolo', '',
        f'- **Calibracao**: grid search (`GridSearchCV`) com validacao cruzada estratificada de '
        f'{N_SPLITS} folds (`shuffle=True`, `random_state={RANDOM_STATE}`), somente no treino '
        f'({n_train} instancias). Metrica otimizada: F1 macro.',
        f'- {n_combinations} combinacoes x {N_SPLITS} folds = {n_combinations * N_SPLITS} treinos por '
        'conjunto; a combinacao com maior F1 medio nos folds de validacao e escolhida.',
        '- **Refit**: o MLP e retreinado com a melhor combinacao no treino inteiro.',
        f'- **Estimacao**: holdout. O teste ({len(y_test_reference)} instancias) e usado uma unica vez,',
        '  so depois da calibracao. Metricas: acuracia e precisao, revocacao e F1 com media macro.',
        f'- **Barras de erro**: IC de {int(CONFIDENCE * 100)}% por bootstrap no teste '
        f'({N_BOOTSTRAP} reamostragens com reposicao, percentis 2,5 e 97,5),',
        f'  com indices gerados por `default_rng({RANDOM_STATE})`: os mesmos para todos os conjuntos',
        '  e para os demais classificadores (comparacao pareada).',
        f'- Fixos: `solver=adam`, `max_iter={MAX_ITER}`, `random_state={RANDOM_STATE}`; a camada de saida',
        '  do `MLPClassifier` usa softmax (4 classes) e a perda e a entropia cruzada.',
        '', '## Calibracao (tabela do slide de Classificadores)', '',
        'Em negrito o valor escolhido; entre parenteses, os conjuntos que o escolheram.', '',
        calibration_table(MODEL_NAME, PARAM_GRID, best_params), '',
        'Melhor combinacao por conjunto:', '',
        to_markdown(best, index=False), '',
        'Tempo da calibracao: ' + ', '.join(f'{s}={t / 60:.1f} min' for s, t in timings.items()), '',
        '![Calibracao](plots/calibracao_f1.png)', '',
        '## Resultados no teste', '',
        f'Valor pontual e IC de {int(CONFIDENCE * 100)}% por bootstrap:', '',
        to_markdown(format_ci_table(results)), '',
        '![Metricas](plots/metricas_mlp.png)', '',
        '### Matrizes de confusao', '',
        *[f'![{s}](plots/matriz_confusao_{s.lower()}.png)\n' for s in sets],
    ]
    report_path = os.path.join(RESULTS_DIR, 'RELATORIO_MLP.md')
    with open(report_path, 'w', encoding='utf-8') as report_file:
        report_file.write('\n'.join(report) + '\n')
    print(f'\nRelatorio salvo em {report_path}')


if __name__ == '__main__':
    main()
