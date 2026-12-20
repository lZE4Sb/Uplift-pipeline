"""Plotting helpers for the uplift pipeline."""

# неинтерактивный backend: строим графики для MLflow без дисплея
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mlflow
from sklift.viz import plot_qini_curve


def plot_qini_curve_fig(outcome, treatment, uplift, name='uplift'):
    """Построить Qini-кривую и вернуть matplotlib Figure.

    Qini-кривая показывает накопленный uplift при отборе топ-k% клиентов
    по предсказанию модели; больше площадь под кривой = лучше ранжирование.
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    plot_qini_curve(
        y_true=outcome, uplift=uplift, treatment=treatment,
        perfect=True, random=True, name=name, ax=ax,
    )
    ax.set_title(f'Qini curve ({name})')
    fig.tight_layout()
    return fig


def log_qini_curve(outcome, treatment, uplift, artifact_path, name='uplift'):
    """Построить Qini-кривую, залогировать в MLflow и закрыть figure."""
    fig = plot_qini_curve_fig(outcome, treatment, uplift, name=name)
    mlflow.log_figure(fig, artifact_path)
    plt.close(fig)
