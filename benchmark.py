"""Benchmark: прогон Optuna+train по всем совместимым лирнерам на config.yaml.

Для каждого лирнера:
  - копирует config.yaml, ставит model.learner,
  - авто-выбирает data.pipeline (causal_forest -> linear, остальные -> boosting),
  - запускает main.run_pipeline(cfg) (Optuna + финальное обучение + MLflow),
  - собирает сводку и пишет outputs/benchmark_summary.csv + печатает таблицу.

Перед запуском проверяет совместимость optuna.metric с data.outcome_type.
Для непрерывного outcome class_transformation пропускается (binary-only).
"""

import os
import time

import pandas as pd
from omegaconf import OmegaConf

from main import load_dataset, run_pipeline
from src.learners import LEARNER_CLASSES, pipeline_for_learner
from src.metrics import get_objective_metric


def run_benchmark(base_cfg):
    """Прогнать все совместимые лирнеры; вернуть (DataFrame со сводкой, путь к CSV)."""
    outcome_type = base_cfg.data.get('outcome_type', 'binary')
    # проверяем совместимость метрики с типом outcome до долгого поиска
    get_objective_metric(base_cfg)

    # данные грузим один раз (feature engineering / CSV), переиспользуем между лирнерами
    base_df = load_dataset(base_cfg)

    rows = []
    for learner in LEARNER_CLASSES:
        if outcome_type != 'binary' and learner == 'class_transformation':
            print(f'[skip] {learner}: supports only binary outcome')
            continue

        cfg = OmegaConf.create(OmegaConf.to_container(base_cfg, resolve=True))
        cfg.model.learner = learner
        cfg.data.pipeline = pipeline_for_learner(learner)

        t0 = time.time()
        summary = run_pipeline(cfg, df=base_df)
        dt = time.time() - t0

        row = {
            'learner': learner,
            'pipeline': cfg.data.pipeline,
            'objective_metric': cfg.optuna.metric,
            'best_validation_score': summary.get('best_oof_value'),
        }
        for k, v in (summary.get('test_metrics') or {}).items():
            row[f'test_{k}'] = v
        row['seconds'] = round(dt, 1)
        row['best_params'] = str(summary.get('best_params'))
        rows.append(row)

        print(
            f"[done] {learner}: {cfg.optuna.metric}="
            f"{summary.get('best_oof_value')}, time={dt:.1f}s"
        )

    result = pd.DataFrame(rows)
    out_dir = base_cfg.paths.output_dir
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, 'benchmark_summary.csv')
    result.to_csv(out_path, index=False)
    return result, out_path


def main():
    """Прогнать бенчмарк по config.yaml: сводка в консоль + outputs/benchmark_summary.csv."""
    base_cfg = OmegaConf.load('config.yaml')
    result, out_path = run_benchmark(base_cfg)
    print('\nBenchmark summary:')
    print(result.drop(columns=['best_params']).to_string(index=False))
    print(f'\nSaved: {out_path}')


if __name__ == '__main__':
    main()
