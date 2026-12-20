"""Uplift learners with a unified interface.

Все лирнеры реализуют один контракт:
    learner = build_learner(cfg)
    learner.fit(X, w, y, propensity=None, eval_set=None)
    uplift = learner.predict(X)        # 1D массив uplift-скоров

Где:
    X - признаки (n, d), w - treatment (n,), y - outcome (n,).

T-learner, X-learner и Class Transformation написаны вручную поверх базовых
моделей из ``src/boosting.py``. CausalForestLearner оборачивает
``econml.dml.CausalForestDML``.

Контракт расширяемый: ``propensity`` и ``eval_set`` необязательны и пока
игнорируются, но заложены под будущие R/DR-learner и NN-подходы.
"""

import numpy as np
from omegaconf import OmegaConf

from src.boosting import build_base_model, fit_base_model


##### HELPERS #####

def _as_array(X):
    """Привести X (DataFrame/ndarray) к numpy float-массиву."""
    if hasattr(X, 'to_numpy'):
        return X.to_numpy(dtype=float)
    return np.asarray(X, dtype=float)


def _positive_proba(model, X):
    """Вероятность класса 1 для бинарного классификатора."""
    return model.predict_proba(X)[:, 1]


##### LEARNERS #####

class TLearner:
    """T-learner: два классификатора (treatment / control), uplift = P1 - P0."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.model_treat = None
        self.model_ctrl = None

    def fit(self, X, w, y, propensity=None, eval_set=None):
        X = _as_array(X)
        w = np.asarray(w).ravel()
        y = np.asarray(y).ravel()

        treat_mask = w == 1
        ctrl_mask = w == 0

        self.model_treat = build_base_model(self.cfg, 'classifier')
        fit_base_model(self.cfg, self.model_treat, X[treat_mask], y[treat_mask])

        self.model_ctrl = build_base_model(self.cfg, 'classifier')
        fit_base_model(self.cfg, self.model_ctrl, X[ctrl_mask], y[ctrl_mask])
        return self

    def predict(self, X):
        X = _as_array(X)
        return _positive_proba(self.model_treat, X) - _positive_proba(self.model_ctrl, X)


class ClassTransformation:
    """Class Transformation: revert-label Z = (y == w), uplift = 2*P(Z=1) - 1."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.model = None

    def fit(self, X, w, y, propensity=None, eval_set=None):
        X = _as_array(X)
        w = np.asarray(w).ravel()
        y = np.asarray(y).ravel()

        # revert label: совпали ли отклик и воздействие
        z = (y == w).astype(int)

        self.model = build_base_model(self.cfg, 'classifier')
        fit_base_model(self.cfg, self.model, X, z)
        return self

    def predict(self, X):
        X = _as_array(X)
        return 2.0 * _positive_proba(self.model, X) - 1.0


class XLearner:
    """Классический X-learner (без cross-fitting).

    Стадия 1: mu1 (treatment), mu0 (control) - классификаторы отклика.
    Псевдо-эффекты: D1 = y1 - mu0(X1), D0 = mu1(X0) - y0.
    Стадия 2: tau1, tau0 - регрессоры на псевдо-эффектах.
    Предсказание: uplift = 0.5 * (tau1(X) + tau0(X)).
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self.mu_treat = None
        self.mu_ctrl = None
        self.tau_treat = None
        self.tau_ctrl = None

    def fit(self, X, w, y, propensity=None, eval_set=None):
        X = _as_array(X)
        w = np.asarray(w).ravel()
        y = np.asarray(y).ravel()

        treat_mask = w == 1
        ctrl_mask = w == 0
        X_t, y_t = X[treat_mask], y[treat_mask]
        X_c, y_c = X[ctrl_mask], y[ctrl_mask]

        # Стадия 1: модели отклика по рукам
        self.mu_treat = build_base_model(self.cfg, 'classifier')
        fit_base_model(self.cfg, self.mu_treat, X_t, y_t)
        self.mu_ctrl = build_base_model(self.cfg, 'classifier')
        fit_base_model(self.cfg, self.mu_ctrl, X_c, y_c)

        # Псевдо-эффекты (непрерывные)
        d_t = y_t - _positive_proba(self.mu_ctrl, X_t)
        d_c = _positive_proba(self.mu_treat, X_c) - y_c

        # Стадия 2: модели эффекта (регрессоры)
        self.tau_treat = build_base_model(self.cfg, 'regressor')
        fit_base_model(self.cfg, self.tau_treat, X_t, d_t)
        self.tau_ctrl = build_base_model(self.cfg, 'regressor')
        fit_base_model(self.cfg, self.tau_ctrl, X_c, d_c)
        return self

    def predict(self, X):
        X = _as_array(X)
        tau_treat = self.tau_treat.predict(X)
        tau_ctrl = self.tau_ctrl.predict(X)
        return 0.5 * (tau_treat + tau_ctrl)


class CausalForestLearner:
    """Обёртка над econml ``CausalForestDML`` (внутренний cross-fitting и honest forest)."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.model = None

    def fit(self, X, w, y, propensity=None, eval_set=None):
        # ленивый импорт: econml тянет numba и компилируется при первом вызове
        from econml.dml import CausalForestDML

        X = _as_array(X)
        w = np.asarray(w).ravel()
        y = np.asarray(y).ravel()

        params = OmegaConf.to_container(
            self.cfg.learner.causal_forest.params, resolve=True)

        self.model = CausalForestDML(discrete_treatment=True, **params)
        self.model.fit(y, w, X=X)
        return self

    def predict(self, X):
        return np.asarray(self.model.effect(_as_array(X))).ravel()


##### FACTORY & OPTUNA SPACE #####

LEARNER_CLASSES = {
    't_learner': TLearner,
    'x_learner': XLearner,
    'class_transformation': ClassTransformation,
    'causal_forest': CausalForestLearner,
}

# Лирнеры, которые реально используют наши базовые бустинги (base.* params).
# У causal_forest свои nuisance-модели econml, поэтому base.* ему не нужны.
LEARNERS_USING_BASE = {'t_learner', 'x_learner', 'class_transformation'}


def uses_base_estimator(cfg):
    """True, если лирнер использует базовый эстимейтор (и его параметры актуальны)."""
    return cfg.model.learner in LEARNERS_USING_BASE


def build_learner(cfg):
    """Создать лирнер по ``cfg.model.learner``."""
    name = cfg.model.learner
    if name not in LEARNER_CLASSES:
        raise ValueError(
            f"Unknown learner '{name}'. Available: {list(LEARNER_CLASSES)}")
    return LEARNER_CLASSES[name](cfg)


def suggest_learner_params(trial, cfg):
    """Optuna-пространство собственных параметров лирнера (префикс ``learner.*``).

    У T/X/CT собственных гиперпараметров нет (всё сводится к base estimator).
    У CausalForestDML есть своё пространство.
    """
    learner = cfg.model.learner
    if learner != 'causal_forest':
        return {}

    p = 'learner.causal_forest.params.'
    return {
        # n_estimators обязан быть кратен subforest_size (по умолчанию 4),
        # иначе econml падает с ValueError.
        p + 'n_estimators': trial.suggest_int(p + 'n_estimators', 52, 300, step=4),
        p + 'max_depth': trial.suggest_int(p + 'max_depth', 3, 20),
        p + 'min_samples_leaf': trial.suggest_int(p + 'min_samples_leaf', 5, 50),
        # при inference=True (дефолт econml) max_samples обязан быть в (0, 0.5]
        p + 'max_samples': trial.suggest_float(p + 'max_samples', 0.3, 0.5),
        p + 'cv': trial.suggest_categorical(p + 'cv', [2, 3, 5]),
    }
