"""Uplift metric registry and helpers (binary and continuous outcome).

Метрики uplift отличаются от обычных классификационных: для расчёта нужны сразу
три объекта - outcome (отклик), treatment (воздействие) и uplift (предсказанный
эффект). Сигнатура функций-метрик:

    fn(outcome, treatment, uplift, **kwargs)

Реестр разведён по типу outcome (``data.outcome_type``):
  - ``binary``     - qini, auuc, uplift_at_10 (sklift);
  - ``continuous`` - ate, uplift_at_10, uplift_auc (разность средних outcome
    treatment-control, в т.ч. в топ-k по uplift-скору).
"""

import numpy as np
from sklift.metrics import qini_auc_score, uplift_auc_score, uplift_at_k


##### BINARY OUTCOME METRICS (sklift) #####

def _qini(outcome, treatment, uplift):
    """Qini coefficient (Area Under Qini Curve): больше = лучше.

    Обёртка нужна, потому что порядок аргументов у sklift-метрики иной:
    здесь единый порядок ``(outcome, treatment, uplift)``, а
    ``qini_auc_score`` ждёт ``(y_true, uplift, treatment)``. Поэтому
    treatment и uplift здесь переставлены местами. Плюс приводим к float.
    """
    return float(qini_auc_score(y_true=outcome, uplift=uplift, treatment=treatment))


def _auuc(outcome, treatment, uplift):
    """AUUC (Area Under Uplift Curve): больше = лучше.

    Как и у _qini, обёртка переставляет (outcome, treatment, uplift) в
    sklift-порядок (y_true, uplift, treatment).
    """
    return float(uplift_auc_score(y_true=outcome, uplift=uplift, treatment=treatment))


def _uplift_at_10_binary(outcome, treatment, uplift):
    """Uplift в топ-10% по скору (strategy='overall'): больше = лучше."""
    return float(uplift_at_k(
        y_true=outcome, uplift=uplift, treatment=treatment,
        strategy='overall', k=0.1))


##### CONTINUOUS OUTCOME METRICS #####

def _uplift_in_top_k(outcome, treatment, uplift, k):
    """Разность средних outcome (treatment - control) в топ-k по uplift-скору."""
    y = np.asarray(outcome, dtype=float).ravel()
    t = np.asarray(treatment, dtype=float).ravel()
    u = np.asarray(uplift, dtype=float).ravel()

    m = max(1, int(round(len(y) * k)))
    idx = np.argsort(-u)[:m]
    y_top, t_top = y[idx], t[idx]

    treated = y_top[t_top == 1]
    control = y_top[t_top == 0]
    if treated.size == 0 or control.size == 0:
        return float('nan')
    return float(treated.mean() - control.mean())


def _ate_cont(outcome, treatment, uplift):
    """Средний эффект воздействия (ATE) по всему набору: не зависит от score."""
    y = np.asarray(outcome, dtype=float).ravel()
    t = np.asarray(treatment, dtype=float).ravel()
    treated = y[t == 1]
    control = y[t == 0]
    if treated.size == 0 or control.size == 0:
        return float('nan')
    return float(treated.mean() - control.mean())


def _uplift_at_10_cont(outcome, treatment, uplift):
    """Uplift в топ-10% по uplift-скору (разность средних)."""
    return _uplift_in_top_k(outcome, treatment, uplift, 0.1)


def _uplift_auc_cont(outcome, treatment, uplift, n_points=10):
    """AUC-подобная метрика: средний uplift по префиксам 10%..100% по скору."""
    vals = [
        _uplift_in_top_k(outcome, treatment, uplift, p)
        for p in np.linspace(0.1, 1.0, n_points)
    ]
    vals = [v for v in vals if np.isfinite(v)]
    return float(np.mean(vals)) if vals else float('nan')


##### REGISTRY #####

# Реестр uplift-метрик по типу outcome.
# Чтобы добавить метрику: 'name': {'fn': fn, 'maximize': bool, 'kwargs': {...}}
METRICS_BY_OUTCOME = {
    'binary': {
        'qini': {'fn': _qini, 'maximize': True},
        'auuc': {'fn': _auuc, 'maximize': True},
        'uplift_at_10': {'fn': _uplift_at_10_binary, 'maximize': True},
    },
    'continuous': {
        'ate': {'fn': _ate_cont, 'maximize': True},
        'uplift_at_10': {'fn': _uplift_at_10_cont, 'maximize': True},
        'uplift_auc': {'fn': _uplift_auc_cont, 'maximize': True},
    },
}


##### REGISTRY HELPERS #####

def get_metrics(cfg):
    """Метрики, доступные для текущего типа outcome (``data.outcome_type``)."""
    outcome_type = cfg.data.get('outcome_type', 'binary')
    if outcome_type not in METRICS_BY_OUTCOME:
        raise ValueError(
            f"Unknown data.outcome_type '{outcome_type}'. "
            f"Available: {list(METRICS_BY_OUTCOME)}")
    return METRICS_BY_OUTCOME[outcome_type]


def get_objective_metric(cfg):
    """Вернуть ``(имя, спецификацию)`` метрики, которую оптимизирует Optuna."""
    available = get_metrics(cfg)
    name = cfg.optuna.metric
    if name not in available:
        outcome_type = cfg.data.get('outcome_type', 'binary')
        raise ValueError(
            f"Metric '{name}' is not available for outcome_type="
            f"'{outcome_type}'. Available: {list(available)}")
    return name, available[name]


def get_direction(cfg):
    """Направление Optuna ('maximize'/'minimize') из флага maximize метрики."""
    _, spec = get_objective_metric(cfg)
    return 'maximize' if spec['maximize'] else 'minimize'


def compute_metrics(outcome, treatment, uplift, metrics):
    """Посчитать набор uplift-метрик.

    Args:
        outcome: истинный отклик, форма (n,).
        treatment: воздействие, форма (n,).
        uplift: предсказанный uplift-скор, форма (n,).
        metrics: словарь метрик (get_metrics или его подмножество).

    Returns:
        dict {имя: float}. При ошибке метрики записываем nan (не роняем цикл).
    """
    outcome = np.asarray(outcome).ravel()
    treatment = np.asarray(treatment).ravel()
    uplift = np.asarray(uplift).ravel()

    results = {}
    for name, spec in metrics.items():
        kwargs = dict(spec.get('kwargs', {}))
        try:
            results[name] = float(spec['fn'](outcome, treatment, uplift, **kwargs))
        except Exception as e:
            # сбой одной метрики не должен ронять весь CV-цикл
            print(f'[metric {name}] skipped: {e}')
            results[name] = float('nan')
    return results
