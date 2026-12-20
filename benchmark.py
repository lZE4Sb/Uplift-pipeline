"""Benchmark: прогон Optuna+train по всем лирнерам на датасете из config.yaml.

Для каждого лирнера:
  - копирует config.yaml, ставит model.learner,
  - авто-выбирает data.pipeline (causal_forest -> linear, остальные -> boosting),
  - запускает main.run_pipeline(cfg) (Optuna + финальное обучение + MLflow),
  - собирает сводку и пишет outputs/benchmark_summary.csv + печатает таблицу.
"""

import os
import time

import pandas as pd
from omegaconf import OmegaConf

from main import run_pipeline
from src.learners import LEARNER_CLASSES, pipeline_for_learner


def run_benchmark(base_cfg):
    """Прогнать все лирнеры; вернуть (DataFrame со сводкой, путь к CSV)."""
    rows = []
    for learner in LEARNER_CLASSES:
        cfg = OmegaConf.create(OmegaConf.to_container(base_cfg, resolve=True))
        cfg.model.learner = learner
        cfg.data.pipeline = pipeline_for_learner(learner)

        t0 = time.time()
        summary = run_pipeline(cfg)
        dt = time.time() - t0

        tm = summary.get('test_metrics') or {}
        rows.append({
            'learner': learner,
            'pipeline': cfg.data.pipeline,
            'oof_qini': summary.get('best_oof_value'),
            'test_qini': tm.get('qini'),
            'test_auuc': tm.get('auuc'),
            'test_uplift_at_10': tm.get('uplift_at_10'),
            'seconds': round(dt, 1),
            'best_params': str(summary.get('best_params')),
        })
        print(
            f"[done] {learner}: oof_qini={summary.get('best_oof_value')}, "
            f"time={dt:.1f}s"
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
