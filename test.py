"""Data-layer smoke test for the uplift pipeline.

Запуск:  C:\\Users\\user\\.conda\\envs\\uplift_env\\python.exe -m test

Проверяет:
  - config.yaml читается через OmegaConf;
  - синтетика -> split/fold -> в каждом фолде есть все сочетания treatment/outcome;
  - X не содержит treatment/outcome (нет утечки);
  - разреженная стратификация падает с понятной ошибкой;
  - prepare_full_data возвращает корректные формы.
"""

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data import (
    create_splits,
    make_pipeline,
    make_test_split,
    prepare_data_by_folds,
    prepare_full_data,
)


def make_synthetic_uplift(n=2000, n_features=8, seed=42, n_treatments=2):
    """Синтетический uplift-датасет: бинарный outcome, treatment с n_treatments руками."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, n_features))

    # Небольшой положительный эффект только для части наблюдений
    treatment = rng.integers(0, n_treatments, size=n)
    base = 1.0 / (1.0 + np.exp(-(X[:, 0] + X[:, 1])))
    effect = 0.3 * (X[:, 2] > 0)
    p = np.clip(base + effect * (treatment > 0), 0.0, 1.0)
    outcome = rng.binomial(1, p)

    return X, treatment, outcome


def make_synthetic_df(n=2000, seed=42):
    """Синтетика в виде DataFrame: числовые + категориальный признак + treatment/target."""
    X, treatment, outcome = make_synthetic_uplift(n=n, seed=seed)
    df = pd.DataFrame(X, columns=[f'f{i}' for i in range(X.shape[1])])
    # Добавляем категориальный признак, чтобы проверить OrdinalEncoder в make_pipeline
    rng = np.random.default_rng(seed)
    df['cat'] = rng.choice(['a', 'b', 'c'], size=n)
    df['treatment'] = treatment
    df['target'] = outcome
    return df


def test_config_loads():
    """config.yaml должен читаться OmegaConf без ошибок."""
    cfg = OmegaConf.load('config.yaml')
    assert cfg.data.treatment_col == 'treatment'
    assert cfg.data.outcome_col == 'target'
    print('[ok] config.yaml loaded')


def test_kfold_splits(cfg, df):
    """Каждый фолд должен содержать оба treatment и оба outcome."""
    df = create_splits(cfg, df)
    assert set(df['fold'].unique()) == set(range(cfg.data.n_splits)), df['fold'].unique()

    for fold in range(cfg.data.n_splits):
        part = df[df['fold'] == fold]
        combos = set(zip(part['treatment'], part['target']))
        assert combos == {(0, 0), (0, 1), (1, 0), (1, 1)}, (
            f'fold {fold} has combos {combos}'
        )
    print('[ok] kfold splits balanced by (treatment, outcome)')


def test_no_leakage(cfg, df):
    """X не должен содержать treatment/outcome; pipeline фитится на train."""
    df = create_splits(cfg, df)
    pipeline = make_pipeline(cfg, df)
    X_tr, w_tr, y_tr, X_va, w_va, y_va = prepare_data_by_folds(cfg, df, pipeline, 0)

    assert 'treatment' not in X_tr.columns
    assert 'target' not in X_tr.columns
    assert 'treatment' not in X_va.columns
    assert 'target' not in X_va.columns
    assert len(X_tr) == len(w_tr) == len(y_tr)
    assert len(X_va) == len(w_va) == len(y_va)
    # категориальный признак должен быть закодирован в числа
    assert pd.api.types.is_numeric_dtype(X_tr['cat'])
    print(f'[ok] no leakage: X_train shape={X_tr.shape}, X_val shape={X_va.shape}')


def test_sparse_stratification(cfg, df):
    """Слишком редкое сочетание treatment/outcome -> ValueError."""
    sparse = df.copy()
    # Оставляем ровно одно наблюдение с (treatment=1, target=1), остальные обнуляем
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
    """make_test_split и prepare_full_data дают корректные формы."""
    train_df, test_df = make_test_split(cfg, df)
    assert test_df is not None and 0 < len(test_df) < len(df)

    pipeline = make_pipeline(cfg, train_df)
    X_tr, w_tr, y_tr, X_te, w_te, y_te = prepare_full_data(cfg, train_df, pipeline, test_df)
    assert len(X_tr) == len(w_tr) == len(y_tr)
    assert len(X_te) == len(w_te) == len(y_te)
    assert 'treatment' not in X_tr.columns and 'target' not in X_tr.columns
    print(f'[ok] test split: train={X_tr.shape}, test={X_te.shape}')


def main():
    cfg = OmegaConf.load('config.yaml')
    df = make_synthetic_df()

    test_config_loads()
    test_kfold_splits(cfg, df)
    test_no_leakage(cfg, df)
    test_sparse_stratification(cfg, df)
    test_test_split_and_full_data(cfg, df)

    print('\nData-layer smoke test passed.')


if __name__ == '__main__':
    main()
