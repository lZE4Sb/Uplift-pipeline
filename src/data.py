"""Data loading, preprocessing, and split utilities for the uplift pipeline.

Uplift-задача отличается от обычной классификации/регрессии тем, что в данных
есть ДВЕ целевые колонки:
    - treatment_col - воздействие (в v1 бинарное: 0/1);
    - outcome_col   - отклик (в v1 бинарный: 0/1).
Обе колонки никогда не должны попадать в матрицу признаков X (иначе утечка),
поэтому все функции подготовки данных явно их исключают.
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import (
    KFold,
    ShuffleSplit,
    StratifiedKFold,
    StratifiedShuffleSplit,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler


##### TEMPORARY FUNCTION #####

def _feature_columns(cfg, df) -> list:
    """Список колонок-признаков: всё, кроме treatment/outcome/fold."""
    excluded = {cfg.data.treatment_col, cfg.data.outcome_col, 'fold'}
    return [c for c in df.columns if c not in excluded]


def _stratify_label(cfg, df, min_count: int):
    """Построить объединённую стратификационную метку из ``stratify_cols``.

    Стратифицируем по КОМБИНАЦИИ колонок (например, treatment + outcome), чтобы
    в каждом фолде было представлено каждое сочетание «рука + отклик».

    Args:
        cfg: OmegaConf config.
        df: DataFrame.
        min_count: минимальное допустимое число наблюдений на одно сочетание.
            Если какое-то сочетание встречается реже - бросаем понятную ошибку
            (стратификация невозможна / фолды получатся пустыми).

    Returns:
        pd.Series с метками сочетаний или ``None``, если стратификация выключена.
    """
    if not cfg.data.stratify:
        return None

    cols = list(cfg.data.stratify_cols)
    if not cols:
        raise ValueError('stratify=true, но data.stratify_cols пуст')

    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f'Колонки для стратификации не найдены в данных: {missing}')

    # Непрерывные числовые колонки (много уникальных значений) бинним в квантили,
    # иначе сочетание почти уникально и стратификация невозможна.
    parts = pd.DataFrame(index=df.index)
    for c in cols:
        s = df[c]
        if pd.api.types.is_numeric_dtype(s) and s.nunique() > 20:
            s = pd.qcut(s, q=cfg.data.n_splits, labels=False, duplicates='drop')
        parts[c] = s.astype(str)

    # Склеиваем значения колонок в строковую метку: (treatment, outcome) -> "0|1"
    label = parts.agg('|'.join, axis=1)

    # Проверка разреженности: сочетание должно встречаться достаточно часто.
    min_observed = int(label.value_counts().min())
    if min_observed < min_count:
        raise ValueError(
            f'Слишком разреженная стратификация по {cols}: '
            f'минимальное сочетание встречается {min_observed} раз, '
            f'а нужно минимум {min_count}. '
            f'Отключите data.stratify или уберите колонки из data.stratify_cols.'
        )

    return label


##### DATA LOADING #####

def load_data(cfg):
    """Загрузить датасет из CSV.

    Args:
        cfg: OmegaConf config с ``paths.train_csv``, ``data.id_col`` и
            ``general.debug``.

    Returns:
        DataFrame (обрезанный до 10% при ``debug=true``).
    """
    # id_col опционален: если задан - делаем колонку индексом (как в старом пайплайне)
    if cfg.data.id_col:
        df = pd.read_csv(cfg.paths.train_csv, index_col=cfg.data.id_col)
    else:
        df = pd.read_csv(cfg.paths.train_csv)

    if cfg.general.debug:
        df = df.head(round(len(df) / 10))

    return df


def validate_data(cfg, df):
    """Базовая валидация входных данных перед обучением.

    Проверяет: наличие колонок treatment/outcome (и их различие), уникальность
    индекса/id, бинарность и обе группы treatment, отсутствие пропусков/
    неконечных значений в outcome, бинарность outcome при ``outcome_type='binary'``.

    Raises:
        ValueError с понятным сообщением при нарушении.
    """
    treatment_col = cfg.data.treatment_col
    outcome_col = cfg.data.outcome_col

    if treatment_col == outcome_col:
        raise ValueError(
            f'treatment_col и outcome_col должны быть разными ({treatment_col!r})')

    for col in (treatment_col, outcome_col):
        if col not in df.columns:
            raise ValueError(f'Колонка {col!r} не найдена в данных')

    if not df.index.is_unique:
        raise ValueError('Индекс/id содержит дубликаты')

    w = df[treatment_col]
    if w.isna().any():
        raise ValueError(f'В {treatment_col!r} есть пропуски')
    w_vals = set(pd.unique(w))
    if not w_vals.issubset({0, 1}):
        raise ValueError(
            f'{treatment_col!r} должен быть бинарным (0/1), получено {sorted(w_vals)}')
    if w_vals != {0, 1}:
        raise ValueError(
            f'Нужны обе группы treatment (0 и 1), есть только {sorted(w_vals)}')

    y = df[outcome_col]
    if y.isna().any():
        raise ValueError(f'В {outcome_col!r} есть пропуски')
    if not np.isfinite(y.to_numpy(dtype=float)).all():
        raise ValueError(f'В {outcome_col!r} есть неконечные значения')

    outcome_type = cfg.data.get('outcome_type', 'binary')
    if outcome_type == 'binary':
        y_vals = set(pd.unique(y))
        if not y_vals.issubset({0, 1}):
            raise ValueError(
                f'Для binary outcome {outcome_col!r} должен быть 0/1, '
                f'получено {sorted(y_vals)}')


##### TEST SPLIT #####

def make_test_split(cfg, df):
    """Отложить тестовую часть датасета (если ``data.test_size > 0``).

    Стратификация (если включена) идёт по комбинации ``stratify_cols``,
    чтобы в train и test были представлены все сочетания treatment/outcome.

    Returns:
        Tuple ``(df_train, test)``; ``test`` равен ``None`` при ``test_size == 0``.
    """
    if cfg.data.test_size > 0:
        stratify_label = _stratify_label(cfg, df, min_count=2)
        df, test = train_test_split(
            df,
            test_size=cfg.data.test_size,
            random_state=cfg.general.seed,
            stratify=stratify_label,
        )
    else:
        test = None
    return df, test


##### PREPROCESSING #####

def make_pipeline(cfg, df):
    """Препроцессинг признаков; режим выбирается через ``data.pipeline``.

    Ветки:
      - ``boosting``: минимальная предобработка - числовые как есть (бустинги
        переваривают NaN нативно), категориальные -> OrdinalEncoder;
      - ``linear``: числовые -> SimpleImputer(median) -> StandardScaler
        (масштаб нужен sklearn-nuisance моделям causal_forest и линейным),
        категориальные -> OrdinalEncoder.

    В обоих случаях пайплайн НЕ использует outcome для кодирования (никакого
    TargetEncoder), чтобы не было утечки целевой переменной.

    Args:
        cfg: OmegaConf config с ``data.treatment_col``, ``data.outcome_col``,
            ``data.pipeline`` (boosting | linear).
        df: DataFrame, по колонкам которого определяем признаки.

    Returns:
        sklearn ``Pipeline``.
    """
    feature_cols = _feature_columns(cfg, df)
    # Категориальные: object, строковый (StringDtype в pandas 3.x) или category.
    cat_cols = [
        c for c in feature_cols
        if (
            pd.api.types.is_object_dtype(df[c])
            or pd.api.types.is_string_dtype(df[c])
            or isinstance(df[c].dtype, pd.CategoricalDtype)
        )
    ]
    num_cols = [c for c in feature_cols if c not in cat_cols]

    pipeline_mode = cfg.data.pipeline
    if pipeline_mode == 'boosting':
        # минимально: числовые без изменений (NaN бустинги обрабатывают сами)
        num_transformer = 'passthrough'
    elif pipeline_mode == 'linear':
        # импутация + масштабирование (для sklearn-nuisance / линейных моделей)
        num_transformer = Pipeline(steps=[
            ('impute', SimpleImputer(strategy='median')),
            ('scale', StandardScaler()),
        ])
    else:
        raise ValueError(
            f"Unknown data.pipeline '{pipeline_mode}'. "
            "Available: 'boosting', 'linear'")

    transformers = [('num', num_transformer, num_cols)]
    if cat_cols:
        # handle_unknown=-1: неизвестная категория в val/test не роняет transform.
        # encoded_missing_value=-2: пропуски получают отдельный код.
        ordinal_encoder = OrdinalEncoder(
            handle_unknown='use_encoded_value',
            unknown_value=-1,
            encoded_missing_value=-2,
        )
        transformers.append(('cat', ordinal_encoder, cat_cols))

    # remainder='drop' - гарантия, что в X не просочатся лишние колонки
    # (в том числе treatment/outcome, если случайно окажутся во входе).
    preprocessor = ColumnTransformer(
        transformers=transformers,
        verbose_feature_names_out=False,
        remainder='drop',
    ).set_output(transform='pandas')

    return Pipeline(steps=[('preprocessor', preprocessor)])


##### SPLITTING #####

def create_splits(cfg, df, col_name: str = 'fold') -> pd.DataFrame:
    """Добавить колонку с номером фолда (kfold) или меткой train/val.

    Args:
        cfg: OmegaConf config с ``data.*`` настройками сплита.
        df: DataFrame.
        col_name: имя колонки, куда записать разбиение.

    Returns:
        Копия DataFrame с новой колонкой ``col_name``.
    """
    df = df.copy()

    split_strategy = cfg.data.split_strategy
    n_splits = cfg.data.n_splits
    val_size = cfg.data.val_size
    random_state = cfg.general.seed

    if split_strategy == 'train_val':
        # Один train/val сплит: стратификации нужно минимум 2 наблюдения на класс
        stratify_label = _stratify_label(cfg, df, min_count=2)
        df[col_name] = 'train'
        if cfg.data.stratify:
            splitter = StratifiedShuffleSplit(
                n_splits=1, test_size=val_size, random_state=random_state)
            _, val_idx = next(splitter.split(df, stratify_label))
        else:
            splitter = ShuffleSplit(
                n_splits=1, test_size=val_size, random_state=random_state)
            _, val_idx = next(splitter.split(df))
        df.iloc[val_idx, df.columns.get_loc(col_name)] = 'val'

    elif split_strategy == 'kfold':
        # KFold: при стратификации каждое сочетание должно встречаться >= n_splits раз
        stratify_label = _stratify_label(cfg, df, min_count=n_splits)
        df[col_name] = -1
        if cfg.data.stratify:
            skf = StratifiedKFold(
                n_splits=n_splits, shuffle=True, random_state=random_state)
            split_generator = skf.split(df, stratify_label)
        else:
            kf = KFold(
                n_splits=n_splits, shuffle=True, random_state=random_state)
            split_generator = kf.split(df)
        for fold, (_, val_idx) in enumerate(split_generator):
            df.iloc[val_idx, df.columns.get_loc(col_name)] = fold

    else:
        raise ValueError(
            f"Unknown split_strategy '{split_strategy}'. "
            "Available: 'kfold', 'train_val'")

    # Проверка, что все ожидаемые части разбиения непусты
    expected = {'train', 'val'} if split_strategy == 'train_val' else set(range(n_splits))
    actual = set(df[col_name].unique())
    if actual != expected:
        raise ValueError(
            f'Разбиение {split_strategy} неполное: ожидались '
            f'{sorted(map(str, expected))}, получены {sorted(map(str, actual))}')

    return df


##### FOLD DATA PREPARATION #####

def prepare_data_by_folds(cfg, df, pipeline, fold=0):
    """Подготовить train/val для одного фолда.

    Treatment и outcome явно исключаются из X (чтобы не было утечки), но
    возвращаются отдельными массивами для обучения аплифт-модели.

    Пайплайн препроцессинга фитится ТОЛЬКО на train-части фолда и затем
    применяется к val - так val не влияет на параметры препроцессинга.

    Returns:
        Tuple ``(X_train, w_train, y_train, X_val, w_val, y_val)``.
    """
    treatment_col = cfg.data.treatment_col
    outcome_col = cfg.data.outcome_col
    feature_cols = _feature_columns(cfg, df)

    train_mask = df['fold'] != fold
    val_mask = df['fold'] == fold

    X_train = df.loc[train_mask, feature_cols]
    w_train = df.loc[train_mask, treatment_col]
    y_train = df.loc[train_mask, outcome_col]

    X_val = df.loc[val_mask, feature_cols]
    w_val = df.loc[val_mask, treatment_col]
    y_val = df.loc[val_mask, outcome_col]

    # fit_transform только на train, transform на val (без утечки из val)
    X_train = pipeline.fit_transform(X_train)
    X_val = pipeline.transform(X_val)

    return X_train, w_train, y_train, X_val, w_val, y_val


def prepare_full_data(cfg, df, pipeline, test=None):
    """Подготовить полный train (и опционально test) для финальной модели.

    Returns:
        ``(X_train, w_train, y_train)`` или
        ``(X_train, w_train, y_train, X_test, w_test, y_test)`` при ``test``.
    """
    treatment_col = cfg.data.treatment_col
    outcome_col = cfg.data.outcome_col
    feature_cols = _feature_columns(cfg, df)

    X_train = pipeline.fit_transform(df[feature_cols])
    w_train = df[treatment_col]
    y_train = df[outcome_col]

    if test is None:
        return X_train, w_train, y_train

    X_test = pipeline.transform(test[feature_cols])
    w_test = test[treatment_col]
    y_test = test[outcome_col]

    return X_train, w_train, y_train, X_test, w_test, y_test
