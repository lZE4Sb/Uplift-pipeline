"""Base estimators (XGBoost/LightGBM/CatBoost) for uplift meta-learners.

Этот модуль - НЕ самостоятельная uplift-модель, а набор базовых бустингов,
которые лирнеры (T/X/ClassTransformation, этап 4) используют внутри себя:
    - роль 'classifier' - модель отклика/propensity (бинарный Y, predict_proba);
    - роль 'regressor'  - модель эффекта (например, cate-модели X-learner).

Параметры лежат в конфиге в секции ``base.<model>.params``, а пространство
поиска Optuna - в :func:`suggest_base_params` (имена параметров с префиксом
``base.<model>.params.``, чтобы не конфликтовать с параметрами learner'ов).
"""

import copy

import catboost as cat
import lightgbm as lgbm
import xgboost as xgb
from omegaconf import OmegaConf

##### MODEL REGISTRY #####

# (base_model, role) -> sklearn-совместимый класс эстимейтора
BASE_MODEL_CLASSES = {
    ('lgbm', 'classifier'): lgbm.LGBMClassifier,
    ('lgbm', 'regressor'): lgbm.LGBMRegressor,

    ('xgb', 'classifier'): xgb.XGBClassifier,
    ('xgb', 'regressor'): xgb.XGBRegressor,

    ('cat', 'classifier'): cat.CatBoostClassifier,
    ('cat', 'regressor'): cat.CatBoostRegressor,
}

# eval_metric по умолчанию для пары (модель, роль). Можно переопределить,
# добавив eval_metric в base.<model>.params в конфиге.
DEFAULT_EVAL_METRIC = {
    ('lgbm', 'classifier'): 'binary_logloss',
    ('lgbm', 'regressor'): 'rmse',
    ('xgb', 'classifier'): 'logloss',
    ('xgb', 'regressor'): 'rmse',
    ('cat', 'classifier'): 'Logloss',
    ('cat', 'regressor'): 'RMSE',
}


##### MODEL BUILDING #####

def build_base_model(cfg, role, early_stopping=False):
    """Создать (но не обучить) базовый эстимейтор по конфигу.

    Тип бустинга берём из ``cfg.model.base_model``.

    Args:
        cfg: OmegaConf config с секцией ``base`` и ``model.base_model``.
        role: 'classifier' | 'regressor'.
        early_stopping: для XGBoost early_stopping_rounds задаётся в
            конструкторе (особенность API XGBoost), поэтому пробрасываем флаг.

    Returns:
        Необученный sklearn-совместимый эстимейтор.
    """
    base_model = cfg.model.base_model
    ModelClass = BASE_MODEL_CLASSES[(base_model, role)]
    params = copy.deepcopy(dict(cfg.base[base_model].params))

    # eval_metric нужен, в частности, для early stopping; подставляем по роли,
    # если пользователь не задал свой.
    # У LightGBM sklearn-обёртки конструкторный параметр называется 'metric',
    # у XGBoost/CatBoost - 'eval_metric'.
    metric = DEFAULT_EVAL_METRIC[(base_model, role)]
    if base_model == 'lgbm':
        params.setdefault('metric', metric)
    else:
        params.setdefault('eval_metric', metric)

    # XGBoost (2.0+) требует early_stopping_rounds в конструкторе
    if base_model == 'xgb' and early_stopping:
        params.setdefault('early_stopping_rounds', cfg.base.es_rounds)

    return ModelClass(**params)


##### MODEL FITTING #####

def fit_base_model(cfg, model, X, y, eval_set=None):
    """Обучить базовую модель; при переданном eval_set включает early stopping.

    Тип бустинга берём из ``cfg.model.base_model`` (должен совпадать с типом
    ``model``).

    Args:
        cfg: OmegaConf config.
        model: эстимейтор, созданный :func:`build_base_model`.
        X, y: обучающие признаки и цель.
        eval_set: необязательная пара ``(X_val, y_val)`` для early stopping.

    Returns:
        Обученная модель.
    """
    base_model = cfg.model.base_model
    fit_params = {}

    if eval_set is not None:
        X_val, y_val = eval_set
        if base_model == 'lgbm':
            # LightGBM 4.7: eval_set устарел, используем eval_X/eval_y (кортежи)
            fit_params['eval_X'] = (X, X_val)
            fit_params['eval_y'] = (y, y_val)
            fit_params['callbacks'] = [
                lgbm.early_stopping(cfg.base.es_rounds),
                lgbm.log_evaluation(0),
            ]
        elif base_model == 'xgb':
            fit_params['eval_set'] = [(X, y), (X_val, y_val)]
            fit_params['verbose'] = False
        elif base_model == 'cat':
            fit_params['eval_set'] = (X_val, y_val)
            fit_params['early_stopping_rounds'] = cfg.base.es_rounds
            fit_params['verbose'] = 0
    else:
        # без early stopping - просто без лишних логов
        if base_model == 'lgbm':
            fit_params['callbacks'] = [lgbm.log_evaluation(0)]
        elif base_model == 'xgb':
            fit_params['verbose'] = False
        elif base_model == 'cat':
            fit_params['verbose'] = 0

    model.fit(X, y, **fit_params)
    return model


def get_best_iteration(model, base_model):
    """Вернуть число итераций после early stopping (для сохранения в конфиг).

    Если early stopping не использовался - возвращаем заданное число итераций.
    """
    if base_model == 'xgb':
        best = getattr(model, 'best_iteration', None)
        if best is not None:
            return int(best) + 1
        return model.get_params().get('n_estimators')
    elif base_model == 'lgbm':
        best = getattr(model, 'best_iteration_', None)
        if best:
            return int(best)
        return model.get_params().get('n_estimators')
    elif base_model == 'cat':
        best = model.get_best_iteration()
        if best is not None and best >= 0:
            return int(best) + 1
        return model.tree_count_
    raise ValueError(f'Unknown base_model: {base_model}')


##### OPTUNA PARAMETER SPACE #####

def suggest_base_params(trial, cfg):
    """Пространство поиска Optuna для гиперпараметров базовой модели.

    Имена параметров имеют вид ``base.<model>.params.<param>``: это позволяет
    одним словарём влить их в конфиг через :func:`merge_trial_params` и не
    конфликтовать с параметрами learner'ов (``learner.*``).
    """
    base_model = cfg.model.base_model
    p = f'base.{base_model}.params.'

    if base_model == 'xgb':
        return {
            # число итераций тюним прямо по OOF-метрике (вместо early stopping)
            p + 'n_estimators': trial.suggest_int(p + 'n_estimators', 50, 1000),
            p + 'learning_rate': trial.suggest_float(p + 'learning_rate', 0.01, 0.3, log=True),
            p + 'max_depth': trial.suggest_int(p + 'max_depth', 3, 10),
            p + 'subsample': trial.suggest_float(p + 'subsample', 0.6, 1.0),
            p + 'colsample_bytree': trial.suggest_float(p + 'colsample_bytree', 0.6, 1.0),
            p + 'min_child_weight': trial.suggest_int(p + 'min_child_weight', 1, 10),
            p + 'reg_alpha': trial.suggest_float(p + 'reg_alpha', 1e-8, 10.0, log=True),
            p + 'reg_lambda': trial.suggest_float(p + 'reg_lambda', 1e-8, 10.0, log=True),
        }
    elif base_model == 'lgbm':
        return {
            p + 'n_estimators': trial.suggest_int(p + 'n_estimators', 50, 1000),
            p + 'learning_rate': trial.suggest_float(p + 'learning_rate', 0.01, 0.3, log=True),
            p + 'num_leaves': trial.suggest_int(p + 'num_leaves', 15, 63),
            p + 'max_depth': trial.suggest_int(p + 'max_depth', 3, 10),
            p + 'subsample': trial.suggest_float(p + 'subsample', 0.6, 1.0),
            p + 'colsample_bytree': trial.suggest_float(p + 'colsample_bytree', 0.6, 1.0),
            p + 'reg_alpha': trial.suggest_float(p + 'reg_alpha', 1e-8, 10.0, log=True),
            p + 'reg_lambda': trial.suggest_float(p + 'reg_lambda', 1e-8, 10.0, log=True),
        }
    elif base_model == 'cat':
        return {
            p + 'iterations': trial.suggest_int(p + 'iterations', 50, 1000),
            p + 'learning_rate': trial.suggest_float(p + 'learning_rate', 0.01, 0.3, log=True),
            p + 'depth': trial.suggest_int(p + 'depth', 4, 10),
            p + 'l2_leaf_reg': trial.suggest_float(p + 'l2_leaf_reg', 1.0, 10.0),
            p + 'bagging_temperature': trial.suggest_float(p + 'bagging_temperature', 0.0, 1.0),
            p + 'random_strength': trial.suggest_float(p + 'random_strength', 1e-8, 10.0, log=True),
        }
    raise ValueError(f'Unknown base_model: {base_model}')


def merge_trial_params(cfg, trial_params):
    """Влить плоский словарь параметров вида ``'a.b.c': value`` в OmegaConf cfg.

    Нужен для мёржа результатов Optuna (``suggest_base_params`` / learner-параметры)
    обратно в конфиг.
    """
    nested = {}
    for key, value in trial_params.items():
        parts = key.split('.')
        d = nested
        for part in parts[:-1]:
            d = d.setdefault(part, {})
        d[parts[-1]] = value
    return OmegaConf.merge(cfg, OmegaConf.create(nested))
