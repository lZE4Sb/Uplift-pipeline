"""Smoke test: data layer + uplift metrics + base estimators.

Запуск:  C:\\Users\\user\\.conda\\envs\\uplift_env\\python.exe -m test

Проверяет:
  1) config.yaml читается OmegaConf;
  2) слой данных: сплиты, отсутствие утечки treatment/outcome, разреженная стратификация;
  3) реестр uplift-метрик: Qini и направление Optuna;
  4) базовые эстимейторы: build/fit/get_best_iteration для classifier и regressor
     (lgbm/xgb/cat), с early stopping и без;
  5) пространство параметров Optuna и мёрж в конфиг.
"""

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.boosting import (
    build_base_model,
    fit_base_model,
    get_best_iteration,
    merge_trial_params,
    suggest_base_params,
)
from src.data import (
    create_splits,
    make_pipeline,
    make_test_split,
    prepare_data_by_folds,
    prepare_full_data,
    validate_data,
)
from src.learners import build_learner, suggest_learner_params
from src.metrics import (
    compute_metrics,
    get_direction,
    get_metrics,
    get_objective_metric,
)


##### SYNTHETIC DATA #####

def make_synthetic_uplift(n=2000, n_features=8, seed=42, n_treatments=2):
    """Синтетический uplift: бинарный outcome, treatment с n_treatments руками."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, n_features))

    treatment = rng.integers(0, n_treatments, size=n)
    base = 1.0 / (1.0 + np.exp(-(X[:, 0] + X[:, 1])))
    effect = 0.3 * (X[:, 2] > 0)
    p = np.clip(base + effect * (treatment > 0), 0.0, 1.0)
    outcome = rng.binomial(1, p)

    return X, treatment, outcome


def make_synthetic_df(n=2000, seed=42):
    """Синтетика в DataFrame: числовые + категориальный признак + treatment/target."""
    X, treatment, outcome = make_synthetic_uplift(n=n, seed=seed)
    df = pd.DataFrame(X, columns=[f'f{i}' for i in range(X.shape[1])])
    rng = np.random.default_rng(seed)
    df['cat'] = rng.choice(['a', 'b', 'c'], size=n)
    df['treatment'] = treatment
    df['target'] = outcome
    return df


def _copy_cfg(cfg):
    """Глубокая копия конфига (чтобы тесты не меняли общий cfg)."""
    return OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))


##### DATA LAYER TESTS #####

def test_config_loads():
    cfg = OmegaConf.load('config.yaml')
    assert cfg.data.treatment_col == 'treatment'
    assert cfg.data.outcome_col == 'target'
    print('[ok] config.yaml loaded')


def test_kfold_splits(cfg, df):
    """Каждый фолд должен содержать оба treatment и оба outcome."""
    df = create_splits(cfg, df)
    assert set(df['fold'].unique()) == set(range(cfg.data.n_splits))

    for fold in range(cfg.data.n_splits):
        part = df[df['fold'] == fold]
        combos = set(zip(part['treatment'], part['target']))
        assert combos == {(0, 0), (0, 1), (1, 0), (1, 1)}, f'fold {fold}: {combos}'
    print('[ok] kfold splits balanced by (treatment, outcome)')


def test_no_leakage(cfg, df):
    """X не должен содержать treatment/outcome; категориальные закодированы."""
    df = create_splits(cfg, df)
    pipeline = make_pipeline(cfg, df)
    X_tr, w_tr, y_tr, X_va, w_va, y_va = prepare_data_by_folds(cfg, df, pipeline, 0)

    assert 'treatment' not in X_tr.columns and 'target' not in X_tr.columns
    assert 'treatment' not in X_va.columns and 'target' not in X_va.columns
    assert len(X_tr) == len(w_tr) == len(y_tr)
    assert len(X_va) == len(w_va) == len(y_va)
    assert pd.api.types.is_numeric_dtype(X_tr['cat'])
    print(f'[ok] no leakage: X_train shape={X_tr.shape}, X_val shape={X_va.shape}')


def test_sparse_stratification(cfg, df):
    """Слишком редкое сочетание treatment/outcome -> ValueError."""
    sparse = df.copy()
    sparse['treatment'] = 0
    sparse['target'] = 0
    sparse.loc[0, 'treatment'] = 1
    sparse.loc[0, 'target'] = 1

    raised = False
    try:
        create_splits(cfg, sparse)
    except ValueError as e:
        raised = True
        print(f'[ok] sparse stratification raised: {e}')
    assert raised, 'expected ValueError for sparse stratification'


def test_test_split_and_full_data(cfg, df):
    train_df, test_df = make_test_split(cfg, df)
    assert test_df is not None and 0 < len(test_df) < len(df)

    pipeline = make_pipeline(cfg, train_df)
    X_tr, w_tr, y_tr, X_te, w_te, y_te = prepare_full_data(cfg, train_df, pipeline, test_df)
    assert len(X_tr) == len(w_tr) == len(y_tr)
    assert len(X_te) == len(w_te) == len(y_te)
    assert 'treatment' not in X_tr.columns and 'target' not in X_tr.columns
    print(f'[ok] test split: train={X_tr.shape}, test={X_te.shape}')


##### METRICS TESTS #####

def test_metrics(cfg):
    name, spec = get_objective_metric(cfg)
    assert name == 'qini', name
    assert get_direction(cfg) == 'maximize'

    X, treatment, outcome = make_synthetic_uplift()
    uplift = X[:, 2]  # прокси истинного эффекта (эффект задан условием f2 > 0)
    metrics = compute_metrics(outcome, treatment, uplift, get_metrics(cfg))

    for key in ['qini', 'auuc', 'uplift_at_10']:
        assert key in metrics and np.isfinite(metrics[key]), (key, metrics)
    print('[ok] metrics: ' + ', '.join(
        f'{k}={metrics[k]:.4f}' for k in ['qini', 'auuc', 'uplift_at_10'])
        + f', direction={get_direction(cfg)}')


##### BASE ESTIMATOR TESTS #####

def test_base_models(cfg):
    """build/fit/get_best_iteration для classifier и regressor, с ES и без."""
    X, treatment, outcome = make_synthetic_uplift()
    y_cont = 0.5 * X[:, 0] + outcome  # непрерывная цель для regressor-роли

    # отдельные части для train/eval_set
    X_train, X_val = X[400:], X[:400]
    y_bin_train, y_bin_val = outcome[400:], outcome[:400]
    y_cont_train, y_cont_val = y_cont[400:], y_cont[:400]

    for base_model in ['lgbm', 'xgb', 'cat']:
        c = _copy_cfg(cfg)
        c.model.base_model = base_model
        c.base.es_rounds = 5
        # ускоряем тест: маленькое число итераций
        if base_model == 'cat':
            c.base.cat.params.iterations = 30
        else:
            c.base[base_model].params.n_estimators = 30

        for role, y_tr, y_va in [
            ('classifier', y_bin_train, y_bin_val),
            ('regressor', y_cont_train, y_cont_val),
        ]:
            # без early stopping
            model = build_base_model(c, role)
            fit_base_model(c, model, X_train, y_tr)
            assert get_best_iteration(model, base_model) > 0

            # с early stopping (передаём eval_set)
            model_es = build_base_model(c, role, early_stopping=True)
            fit_base_model(c, model_es, X_train, y_tr, eval_set=(X_val, y_va))
            best_it = get_best_iteration(model_es, base_model)
            assert best_it > 0
        print(f'[ok] base models {base_model}: classifier/regressor fit (+early stopping)')


def test_suggest_base_params(cfg):
    """Optuna-пространство именуется base.<model>.params.* и мёржится в конфиг."""
    import optuna

    for base_model in ['lgbm', 'xgb', 'cat']:
        c = _copy_cfg(cfg)
        c.model.base_model = base_model

        study = optuna.create_study(direction='maximize')
        study.optimize(
            lambda trial: (suggest_base_params(trial, c), 0.0)[1],
            n_trials=1,
        )

        best = study.best_params
        prefix = f'base.{base_model}.params.'
        assert all(k.startswith(prefix) for k in best), best.keys()
        assert prefix + 'learning_rate' in best

        # число итераций тоже тюнится (n_estimators для lgbm/xgb, iterations для cat)
        count_key = 'iterations' if base_model == 'cat' else 'n_estimators'
        assert prefix + count_key in best, (base_model, best.keys())

        merged = merge_trial_params(c, best)
        assert (
            merged.base[base_model].params.learning_rate
            == best[prefix + 'learning_rate']
        )
        assert merged.base[base_model].params[count_key] == best[prefix + count_key]
    print('[ok] suggest_base_params namespaced, mergeable, tunes n_estimators/iterations')


def test_plots(cfg):
    """plot_qini_curve_fig строит figure без ошибок."""
    from src.plots import plot_qini_curve_fig
    import matplotlib.pyplot as plt

    X, treatment, outcome = make_synthetic_uplift()
    uplift = X[:, 2]
    fig = plot_qini_curve_fig(outcome, treatment, uplift, name='smoke')
    assert fig is not None
    plt.close(fig)
    print('[ok] plot_qini_curve_fig builds a figure')


##### LEARNER TESTS #####

def test_learners(cfg):
    """Все 4 лирнера: fit/predict -> конечный uplift, Qini считается."""
    X, treatment, outcome = make_synthetic_uplift()

    for learner_name in ['t_learner', 'x_learner', 'class_transformation',
                         'causal_forest', 'r_learner', 'dr_learner']:
        c = _copy_cfg(cfg)
        c.model.learner = learner_name

        # ускоряем тест: маленькие модели
        if c.model.base_model == 'lgbm':
            c.base.lgbm.params.n_estimators = 30
        if learner_name == 'causal_forest':
            c.learner.causal_forest.params.n_estimators = 20

        learner = build_learner(c)
        learner.fit(X[400:], treatment[400:], outcome[400:])
        uplift = learner.predict(X[:400])

        assert uplift.shape == (400,), uplift.shape
        assert np.all(np.isfinite(uplift))

        m = compute_metrics(outcome[:400], treatment[:400], uplift, get_metrics(c))
        assert 'qini' in m and np.isfinite(m['qini']), m
        print(f"[ok] learner {learner_name}: qini={m['qini']:.4f}")


def test_suggest_learner_params(cfg):
    """causal_forest даёт learner.* параметры, остальные лирнеры - пусто."""
    import optuna

    c = _copy_cfg(cfg)
    c.model.learner = 'causal_forest'
    study = optuna.create_study(direction='maximize')
    study.optimize(lambda t: (suggest_learner_params(t, c), 0.0)[1], n_trials=1)
    best = study.best_params
    prefix = 'learner.causal_forest.params.'
    assert all(k.startswith(prefix) for k in best), best.keys()
    # cv (cross-fitting) не тюним — только ёмкостные параметры леса
    assert prefix + 'cv' not in best, best.keys()
    merged = merge_trial_params(c, best)
    assert merged.learner.causal_forest.params.n_estimators == best[prefix + 'n_estimators']

    for learner_name in ['t_learner', 'x_learner', 'class_transformation',
                         'r_learner', 'dr_learner']:
        c2 = _copy_cfg(cfg)
        c2.model.learner = learner_name
        got = {}
        study2 = optuna.create_study(direction='maximize')
        study2.optimize(
            lambda t, c2=c2, got=got: (got.update(suggest_learner_params(t, c2)), 0.0)[1],
            n_trials=1,
        )
        assert got == {}, f'{learner_name}: {got}'
    print('[ok] suggest_learner_params: causal_forest namespaced, others empty')


def test_objective(cfg, df):
    """Один trial Optuna objective возвращает конечный Qini.

    Проверяем и t_learner, и causal_forest: так ограничения на параметры
    learner'а из Optuna-пространства ловятся в smoke-тесте.
    """
    import optuna
    from main import objective

    for learner_name in ['t_learner', 'causal_forest']:
        c = _copy_cfg(cfg)
        c.model.learner = learner_name
        c.data.n_splits = 2
        if c.model.base_model == 'lgbm':
            c.base.lgbm.params.n_estimators = 30
        df_s = create_splits(c, df)
        pipeline = make_pipeline(c, df_s)

        study = optuna.create_study(direction='maximize')
        study.optimize(
            lambda t, c=c, df_s=df_s, pipeline=pipeline: objective(t, c, df_s, pipeline),
            n_trials=1,
        )
        assert np.isfinite(study.best_value), learner_name
        has_base = any(k.startswith('base.') for k in study.best_params)
        if learner_name == 'causal_forest':
            assert not has_base, f'causal_forest must not tune base.*: {study.best_params}'
        else:
            assert has_base, f'{learner_name} must tune base.*: {study.best_params}'
        print(f'[ok] objective {learner_name} (1 trial): qini={study.best_value:.4f}, '
              f'base_tuned={has_base}')


def make_synthetic_continuous_df(n=2000, seed=42):
    """Синтетика с непрерывным outcome (гетерогенный эффект)."""
    X, treatment, outcome = make_synthetic_uplift(n=n, seed=seed)
    effect = 1.0 * (X[:, 2] > 0)                       # эффект только в подгруппе
    y_cont = X[:, 0] + 0.5 * X[:, 1] + effect * treatment + 0.1 * outcome

    df = pd.DataFrame(X, columns=[f'f{i}' for i in range(X.shape[1])])
    rng = np.random.default_rng(seed)
    df['cat'] = rng.choice(['a', 'b', 'c'], size=n)
    df['treatment'] = treatment
    df['target'] = y_cont
    return df


def test_continuous_outcome(cfg):
    """Continuous outcome: сплиты, метрики, T/X/causal_forest; CT -> ошибка."""
    from src.learners import build_learner

    c = _copy_cfg(cfg)
    c.data.outcome_type = 'continuous'
    c.optuna.metric = 'uplift_at_10'
    c.data.n_splits = 2

    # метрики для continuous outcome
    metrics_cont = get_metrics(c)
    assert {'ate', 'uplift_at_10', 'uplift_auc'}.issubset(metrics_cont), metrics_cont
    name, _ = get_objective_metric(c)
    assert name == 'uplift_at_10' and get_direction(c) == 'maximize'

    df = make_synthetic_continuous_df()
    df = create_splits(c, df)                          # биннинг непрерывного таргета
    pipeline = make_pipeline(c, df)
    X_tr, w_tr, y_tr, X_va, w_va, y_va = prepare_data_by_folds(c, df, pipeline, 0)
    assert 'treatment' not in X_tr.columns and 'target' not in X_tr.columns

    for learner_name in ['t_learner', 'x_learner', 'causal_forest']:
        cl = _copy_cfg(c)
        cl.model.learner = learner_name
        cl.base.lgbm.params.n_estimators = 30
        if learner_name == 'causal_forest':
            cl.learner.causal_forest.params.n_estimators = 20
        learner = build_learner(cl)
        learner.fit(X_tr, w_tr, y_tr)
        uplift = learner.predict(X_va)
        assert np.all(np.isfinite(uplift)), learner_name
        m = compute_metrics(y_va, w_va, uplift, get_metrics(cl))
        assert np.isfinite(m['uplift_at_10']), (learner_name, m)

    # ClassTransformation не поддерживает continuous outcome -> ошибка
    c_ct = _copy_cfg(c)
    c_ct.model.learner = 'class_transformation'
    ct_raised = False
    try:
        build_learner(c_ct)
    except ValueError:
        ct_raised = True
    assert ct_raised, 'ClassTransformation must reject continuous outcome'

    print('[ok] continuous outcome: metrics + t/x/causal_forest fit, CT raises')


def test_train_val(cfg):
    """train_val: одна непустая валидация, run_cv даёт прогноз на каждую её строку."""
    from main import run_cv

    c = _copy_cfg(cfg)
    c.data.split_strategy = 'train_val'
    c.data.val_size = 0.2
    c.data.test_size = 0.0
    df = make_synthetic_df(n=2000)
    df = create_splits(c, df)
    assert set(df['fold'].unique()) == {'train', 'val'}

    n_val = int((df['fold'] == 'val').sum())
    assert n_val > 0
    pipeline = make_pipeline(c, df)
    X_tr, w_tr, y_tr, X_va, w_va, y_va = prepare_data_by_folds(c, df, pipeline, 'val')
    assert len(X_tr) + len(X_va) == len(df)
    assert len(X_va) == n_val

    c.model.learner = 't_learner'
    c.base.lgbm.params.n_estimators = 30
    oof_y, oof_w, oof_u = run_cv(c, df, pipeline)
    assert len(oof_y) == len(oof_w) == len(oof_u) == n_val
    print(f'[ok] train_val: train={len(X_tr)}, val={n_val}, oof={len(oof_u)}')


def test_validate_data(cfg):
    """validate_data ловит битые входные данные."""
    df = make_synthetic_df(n=400)
    validate_data(cfg, df)  # корректные данные проходят

    def bad(name, mutate):
        d = df.copy()
        mutate(d)
        try:
            validate_data(cfg, d)
        except ValueError:
            return
        raise AssertionError(f'validate_data should fail: {name}')

    bad('treatment all zeros', lambda d: d.__setitem__('treatment', 0))

    def _t_not_binary(d):
        d['treatment'] = d['treatment'] + 1
    bad('treatment not 0/1', _t_not_binary)

    def _y_nan(d):
        d['target'] = d['target'].astype(float)
        d.loc[d.index[0], 'target'] = np.nan
    bad('outcome NaN', _y_nan)

    def _y_bad_binary(d):
        d['target'] = d['target'].astype(int)
        d.loc[d.index[0], 'target'] = 2
    bad('binary outcome not 0/1', _y_bad_binary)

    def _dup_id(d):
        d.index = [d.index[0]] * len(d)
    bad('duplicate id', _dup_id)
    print('[ok] validate_data catches bad inputs')


def test_continuous_objective(cfg):
    """Полный objective на continuous outcome (без бинарной Qini-кривой)."""
    import optuna
    from main import objective

    c = _copy_cfg(cfg)
    c.data.outcome_type = 'continuous'
    c.optuna.metric = 'uplift_at_10'
    c.model.learner = 't_learner'
    c.data.n_splits = 2
    c.base.lgbm.params.n_estimators = 30
    df = make_synthetic_continuous_df()
    df = create_splits(c, df)
    pipeline = make_pipeline(c, df)

    study = optuna.create_study(direction='maximize')
    study.optimize(
        lambda t, c=c, df=df, pipeline=pipeline: objective(t, c, df, pipeline),
        n_trials=1,
    )
    assert np.isfinite(study.best_value)
    print(f'[ok] continuous objective (1 trial): uplift_at_10={study.best_value:.4f}')


def test_inference(cfg):
    """Сохранённый артефакт воспроизводит прогноз (порядок колонок + неизвестная категория)."""
    import os
    import tempfile
    import mlflow
    from main import save_learner
    from src.predict import load_artifact, predict

    c = _copy_cfg(cfg)
    c.model.learner = 't_learner'
    c.base.lgbm.params.n_estimators = 30
    c.data.n_splits = 2
    df = create_splits(c, make_synthetic_df(n=2000))

    pipeline = make_pipeline(c, df)
    X_tr, w_tr, y_tr, _, _, _ = prepare_data_by_folds(c, df, pipeline, 0)
    learner = build_learner(c)
    learner.fit(X_tr, w_tr, y_tr)

    feature_cols = [col for col in df.columns if col not in ('treatment', 'target', 'fold')]
    raw_val = df.loc[df['fold'] == 0, feature_cols].copy()

    with tempfile.TemporaryDirectory() as tmp:
        c.paths.output_dir = tmp
        with mlflow.start_run():
            save_learner(c, learner, pipeline, feature_cols)
        artifact = load_artifact(os.path.join(tmp, 'models', 't_learner.pkl'))

    # модифицируем вход: неизвестная категория + переставленные колонки
    raw_mod = raw_val.copy()
    raw_mod['cat'] = raw_mod['cat'].astype(object)
    raw_mod.iloc[0, raw_mod.columns.get_loc('cat')] = 'UNSEEN_CATEGORY'

    expected = learner.predict(pipeline.transform(raw_mod))
    got = predict(artifact, raw_mod[list(reversed(raw_mod.columns))])
    assert np.allclose(got, expected), 'artifact predictions differ'
    print('[ok] inference: saved artifact reproduces predictions')


def main():
    cfg = OmegaConf.load('config.yaml')
    df = make_synthetic_df()

    test_config_loads()
    test_kfold_splits(cfg, df)
    test_no_leakage(cfg, df)
    test_sparse_stratification(cfg, df)
    test_test_split_and_full_data(cfg, df)
    test_metrics(cfg)
    test_plots(cfg)
    test_base_models(cfg)
    test_suggest_base_params(cfg)
    test_learners(cfg)
    test_suggest_learner_params(cfg)
    test_objective(cfg, df)
    test_continuous_outcome(cfg)
    test_train_val(cfg)
    test_validate_data(cfg)
    test_continuous_objective(cfg)
    test_inference(cfg)

    print('\nStage 4 smoke test passed.')


if __name__ == '__main__':
    main()
