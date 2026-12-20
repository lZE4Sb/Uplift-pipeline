"""Uplift learners with a unified interface.

Все лирнеры реализуют один контракт:
    learner = build_learner(cfg)
    learner.fit(X, w, y, propensity=None, eval_set=None)
    uplift = learner.predict(X)        # 1D массив uplift-скоров

Где:
    X - признаки (n, d), w - treatment (n,), y - outcome (n,).

T-learner, X-learner и Class Transformation написаны вручную поверх базовых
моделей из ``src/boosting.py``. CausalForestLearner, RLearner, DRLearner —
обёртки над econml (``CausalForestDML``, ``NonParamDML``, ``DRLearner``).

Контракт расширяемый: ``propensity`` и ``eval_set`` необязательны и пока
игнорируются, но заложены под будущие NN-подходы.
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


def _outcome_type(cfg):
    """Тип outcome из конфига ('binary' | 'continuous')."""
    return cfg.data.get('outcome_type', 'binary')


def _response_role(cfg):
    """Роль модели отклика: classifier для бинарного Y, regressor для непрерывного."""
    return 'classifier' if _outcome_type(cfg) == 'binary' else 'regressor'


def _predict_response(model, X, role):
    """Предсказание модели отклика: вероятность (classifier) или значение (regressor)."""
    if role == 'classifier':
        return model.predict_proba(X)[:, 1]
    return np.asarray(model.predict(X)).ravel()


##### LEARNERS #####

class TLearner:
    """T-learner: две модели отклика (treatment / control), uplift = f1(X) - f0(X).

    Для бинарного outcome модели - классификаторы (P(Y=1)), для непрерывного -
    регрессоры (E[Y]).
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self.role = _response_role(cfg)
        self.model_treat = None
        self.model_ctrl = None

    def fit(self, X, w, y, propensity=None, eval_set=None):
        X = _as_array(X)
        w = np.asarray(w).ravel()
        y = np.asarray(y).ravel()

        treat_mask = w == 1
        ctrl_mask = w == 0

        self.model_treat = build_base_model(self.cfg, self.role)
        fit_base_model(self.cfg, self.model_treat, X[treat_mask], y[treat_mask])

        self.model_ctrl = build_base_model(self.cfg, self.role)
        fit_base_model(self.cfg, self.model_ctrl, X[ctrl_mask], y[ctrl_mask])
        return self

    def predict(self, X):
        X = _as_array(X)
        return (
            _predict_response(self.model_treat, X, self.role)
            - _predict_response(self.model_ctrl, X, self.role)
        )


class ClassTransformation:
    """Class Transformation: revert-label Z = (y == w), uplift = 2*P(Z=1) - 1."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.model = None
        # revert-label работает только для бинарного outcome
        if _outcome_type(cfg) != 'binary':
            raise ValueError(
                "ClassTransformation supports only binary outcome "
                f"(got outcome_type='{_outcome_type(cfg)}').")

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
    """Классический X-learner (без cross-fitting), с propensity-взвешиванием.

    Стадия 1: mu1 (treatment), mu0 (control) - классификаторы отклика.
    Псевдо-эффекты: D1 = y1 - mu0(X1), D0 = mu1(X0) - y0.
    Стадия 2: tau1, tau0 - регрессоры на псевдо-эффектах.
    Propensity: g(X) = P(w=1|X).
    Предсказание: uplift = g(X)*tau0(X) + (1 - g(X))*tau1(X)
    (формула как в econml.metalearners.XLearner).
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self.role = _response_role(cfg)
        self.mu_treat = None
        self.mu_ctrl = None
        self.tau_treat = None
        self.tau_ctrl = None
        self.propensity_model = None

    def fit(self, X, w, y, propensity=None, eval_set=None):
        X = _as_array(X)
        w = np.asarray(w).ravel()
        y = np.asarray(y).ravel()

        treat_mask = w == 1
        ctrl_mask = w == 0
        X_t, y_t = X[treat_mask], y[treat_mask]
        X_c, y_c = X[ctrl_mask], y[ctrl_mask]

        # Стадия 1: модели отклика по рукам (classifier для binary, regressor для continuous)
        self.mu_treat = build_base_model(self.cfg, self.role)
        fit_base_model(self.cfg, self.mu_treat, X_t, y_t)
        self.mu_ctrl = build_base_model(self.cfg, self.role)
        fit_base_model(self.cfg, self.mu_ctrl, X_c, y_c)

        # Псевдо-эффекты (непрерывные)
        d_t = y_t - _predict_response(self.mu_ctrl, X_t, self.role)
        d_c = _predict_response(self.mu_treat, X_c, self.role) - y_c

        # Стадия 2: модели эффекта (регрессоры)
        self.tau_treat = build_base_model(self.cfg, 'regressor')
        fit_base_model(self.cfg, self.tau_treat, X_t, d_t)
        self.tau_ctrl = build_base_model(self.cfg, 'regressor')
        fit_base_model(self.cfg, self.tau_ctrl, X_c, d_c)

        # Propensity-модель g(X) = P(treatment=1|X) для финального взвешивания
        self.propensity_model = build_base_model(self.cfg, 'classifier')
        fit_base_model(self.cfg, self.propensity_model, X, w)
        return self

    def predict(self, X):
        X = _as_array(X)
        tau_treat = self.tau_treat.predict(X)
        tau_ctrl = self.tau_ctrl.predict(X)
        g = _positive_proba(self.propensity_model, X)
        return g * tau_ctrl + (1.0 - g) * tau_treat


class CausalForestLearner:
    """Обёртка над econml ``CausalForestDML`` (внутренний cross-fitting и honest forest)."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.model = None

    def fit(self, X, w, y, propensity=None, eval_set=None):
        # ленивый импорт: econml тянет numba и компилируется при первом вызове
        from econml.dml import CausalForestDML
        from sklearn.linear_model import LogisticRegression, Ridge

        X = _as_array(X)
        w = np.asarray(w).ravel()
        y = np.asarray(y).ravel()

        params = OmegaConf.to_container(
            self.cfg.learner.causal_forest.params, resolve=True)
        params.setdefault('random_state', int(self.cfg.general.seed))

        # явные nuisance-модели: Ridge для отклика (закрытая форма, без итераций),
        # LogisticRegression с большим max_iter для propensity (иначе lbfgs на
        # полных данных не сходится за 100 итераций -> ConvergenceWarning).
        self.model = CausalForestDML(
            model_y=Ridge(alpha=1.0),
            model_t=LogisticRegression(max_iter=1000),
            discrete_treatment=True,
            **params,
        )
        self.model.fit(y, w, X=X)
        return self

    def predict(self, X):
        return np.asarray(self.model.effect(_as_array(X))).ravel()


class RLearner:
    """R-learner ≈ econml ``NonParamDML`` (ортогональная оценка с cross-fitting).

    Базовые бустинги используются как nuisance- и финальная модели:
    model_y (regressor), model_t (classifier, propensity), model_final (regressor).
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self.model = None

    def fit(self, X, w, y, propensity=None, eval_set=None):
        from econml.dml import NonParamDML

        X = _as_array(X)
        w = np.asarray(w).ravel()
        y = np.asarray(y).ravel()

        params = OmegaConf.to_container(
            self.cfg.learner.r_learner.params, resolve=True)
        params.setdefault('random_state', int(self.cfg.general.seed))

        self.model = NonParamDML(
            model_y=build_base_model(self.cfg, 'regressor'),
            model_t=build_base_model(self.cfg, 'classifier'),
            model_final=build_base_model(self.cfg, 'regressor'),
            discrete_treatment=True,
            allow_missing=True,   # бустинги NaN переваривают (econml по умолчанию запрещает NaN)
            **params,
        )
        self.model.fit(y, w, X=X)
        return self

    def predict(self, X):
        return np.asarray(self.model.effect(_as_array(X))).ravel()


class DRLearner:
    """DR-learner = econml ``DRLearner`` (doubly robust, cross-fitting).

    nuisance: model_propensity (classifier), model_regression (regressor);
    финальная CATE-модель: model_final (regressor).
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self.model = None

    def fit(self, X, w, y, propensity=None, eval_set=None):
        from econml.dr import DRLearner as EconmlDRLearner

        X = _as_array(X)
        w = np.asarray(w).ravel()
        y = np.asarray(y).ravel()

        params = OmegaConf.to_container(
            self.cfg.learner.dr_learner.params, resolve=True)
        params.setdefault('random_state', int(self.cfg.general.seed))

        self.model = EconmlDRLearner(
            model_propensity=build_base_model(self.cfg, 'classifier'),
            model_regression=build_base_model(self.cfg, 'regressor'),
            model_final=build_base_model(self.cfg, 'regressor'),
            allow_missing=True,   # бустинги NaN переваривают (econml по умолчанию запрещает NaN)
            **params,
        )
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
    'r_learner': RLearner,
    'dr_learner': DRLearner,
}

# Лирнеры, которые реально используют наши базовые бустинги (base.* params).
# У causal_forest свои nuisance-модели econml, поэтому base.* ему не нужны;
# а R/DR-learner используют наши бустинги как nuisance/final.
LEARNERS_USING_BASE = {
    't_learner', 'x_learner', 'class_transformation', 'r_learner', 'dr_learner',
}

# Препроцессинг по умолчанию для каждого лирнера:
# causal_forest использует sklearn-nuisance модели -> нужен масштаб (linear),
# остальные (t/x/ct/r/dr) работают на бустингах -> минимальный boosting.
LEARNER_PIPELINE = {
    't_learner': 'boosting',
    'x_learner': 'boosting',
    'class_transformation': 'boosting',
    'r_learner': 'boosting',
    'dr_learner': 'boosting',
    'causal_forest': 'linear',
}


def uses_base_estimator(cfg):
    """True, если лирнер использует базовый эстимейтор (и его параметры актуальны)."""
    return cfg.model.learner in LEARNERS_USING_BASE


def pipeline_for_learner(learner):
    """Препроцессинг по умолчанию для лирнера ('linear' | 'boosting')."""
    return LEARNER_PIPELINE.get(learner, 'boosting')


def build_learner(cfg):
    """Создать лирнер по ``cfg.model.learner``."""
    name = cfg.model.learner
    if name not in LEARNER_CLASSES:
        raise ValueError(
            f"Unknown learner '{name}'. Available: {list(LEARNER_CLASSES)}")
    return LEARNER_CLASSES[name](cfg)


def suggest_learner_params(trial, cfg):
    """Optuna-пространство собственных параметров лирнера (префикс ``learner.*``).

    У T/X/CT и R/DR собственных тюнимых гиперпараметров нет (всё сводится к
    base estimator; ``cv`` — методологический параметр cross-fitting, его не
    тюним, а фиксируем в конфиге). Своё пространство есть только у CausalForestDML.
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
    }
