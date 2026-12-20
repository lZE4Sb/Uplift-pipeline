"""Uplift metric registry and helpers (binary outcome/treatment, v1).

Метрики uplift отличаются от обычных классификационных: для расчёта нужны сразу
три объекта - outcome (отклик), treatment (воздействие) и uplift (предсказанный
эффект). Поэтому сигнатура функций-метрик здесь:

    fn(outcome, treatment, uplift, **kwargs)

Реестр устроен как словарь (как в старом пайплайне):
    'name': {'fn': callable, 'maximize': bool, 'kwargs': {...}}
Это позволяет добавлять новые метрики одной строкой, а направление Optuna
брать из флага ``maximize``.
"""

import numpy as np
from sklift.metrics import qini_auc_score, uplift_auc_score, uplift_at_k


##### METRIC FUNCTIONS #####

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


def _uplift_at_10(outcome, treatment, uplift):
    """Uplift в топ-10% по скору (strategy='overall'): больше = лучше."""
    return float(uplift_at_k(
        y_true=outcome, uplift=uplift, treatment=treatment,
        strategy='overall', k=0.1))


# Реестр uplift-метрик (бинарный outcome/treatment).
# Чтобы добавить метрику: 'name': {'fn': fn, 'maximize': bool, 'kwargs': {...}}
UPLIFT_METRICS = {
    'qini': {'fn': _qini, 'maximize': True},
    'auuc': {'fn': _auuc, 'maximize': True},
    'uplift_at_10': {'fn': _uplift_at_10, 'maximize': True},
}


##### REGISTRY HELPERS #####

def get_metrics(cfg):
    """Все метрики, доступные для текущей задачи (в v1 - бинарный uplift)."""
    return UPLIFT_METRICS


def get_objective_metric(cfg):
    """Вернуть ``(имя, спецификацию)`` метрики, которую оптимизирует Optuna."""
    available = get_metrics(cfg)
    name = cfg.optuna.metric
    if name not in available:
        raise ValueError(
            f"Metric '{name}' is not available. Available: {list(available)}")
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
