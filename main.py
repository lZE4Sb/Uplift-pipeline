"""Entry point: Optuna hyperparameter search and/or final uplift model training.

Схема запуска (по конфигу):
    result.mode.study = true  -> Optuna: K-fold CV, objective = OOF Qini
    result.mode.train = true  -> обучение финальной модели (с best-параметрами,
                                 если study был, иначе с параметрами из конфига)
                                 + оценка на отложенном тесте + сохранение.
"""

import os
from datetime import datetime

import joblib
import mlflow
import numpy as np
import optuna
import yaml
from omegaconf import OmegaConf

from src.boosting import merge_trial_params, suggest_base_params
from src.data import (
    create_splits,
    load_data,
    make_pipeline,
    make_test_split,
    prepare_data_by_folds,
    prepare_full_data,
    validate_data,
)
from src.env import seed_everything
from src.learners import build_learner, suggest_learner_params, uses_base_estimator
from src.plots import log_qini_curve
from src.metrics import (
    compute_metrics,
    get_direction,
    get_metrics,
    get_objective_metric,
)


##### CV CYCLE #####

def run_cv(cfg, df, pipeline):
    """K-fold CV: собрать out-of-fold (outcome, treatment, uplift).

    На каждом фолде обучаем свежий лирнер на train-части и предсказываем
    uplift на val-части. Затем по склеенным OOF-предсказаниям считаем метрику.
    """
    oof_outcome, oof_treatment, oof_uplift = [], [], []

    # kfold -> индексы 0..n_splits-1; train_val -> одна метка 'val'
    folds = (range(cfg.data.n_splits)
             if cfg.data.split_strategy == 'kfold' else ['val'])
    for fold in folds:
        X_tr, w_tr, y_tr, X_va, w_va, y_va = prepare_data_by_folds(
            cfg, df, pipeline, fold)

        learner = build_learner(cfg)
        learner.fit(X_tr, w_tr, y_tr)
        uplift = learner.predict(X_va)

        oof_outcome.append(np.asarray(y_va).ravel())
        oof_treatment.append(np.asarray(w_va).ravel())
        oof_uplift.append(np.asarray(uplift).ravel())

    return (
        np.concatenate(oof_outcome),
        np.concatenate(oof_treatment),
        np.concatenate(oof_uplift),
    )


##### OPTUNA OBJECTIVE #####

def objective(trial, base_cfg, df, pipeline):
    """Optuna objective: подобрать base + learner параметры, вернуть OOF метрику."""
    trial_params = {}
    # base.* тюним только для лирнеров, которые реально используют бустинги;
    # у causal_forest свои nuisance-модели econml, base.* ему не нужны.
    if uses_base_estimator(base_cfg):
        trial_params.update(suggest_base_params(trial, base_cfg))
    trial_params.update(suggest_learner_params(trial, base_cfg))
    cfg = merge_trial_params(base_cfg, trial_params)

    with mlflow.start_run(run_name=f'trial_{trial.number}'):
        mlflow.log_params(trial.params)

        # сохраняем конфиг трейла
        cfg_dict = OmegaConf.to_container(cfg, resolve=True)
        yaml_str = yaml.dump(cfg_dict, sort_keys=False, default_flow_style=False)
        mlflow.log_text(yaml_str, f'trial_{trial.number}_config.yaml')

        oof_outcome, oof_treatment, oof_uplift = run_cv(cfg, df, pipeline)
        metrics = compute_metrics(
            oof_outcome, oof_treatment, oof_uplift, get_metrics(cfg))
        obj_name, _ = get_objective_metric(cfg)
        score = metrics[obj_name]

        mlflow.log_metrics({f'oof_{k}': v for k, v in metrics.items()})

        # Qini-кривая валидна только для бинарного outcome
        if cfg.data.get('outcome_type', 'binary') == 'binary':
            log_qini_curve(oof_outcome, oof_treatment, oof_uplift,
                           artifact_path='plots/oof_qini_curve.png',
                           name=f'trial_{trial.number}')

    return score


##### SAVING #####

def save_learner(cfg, learner, pipeline, feature_order):
    """Сохранить артефакт инференса (joblib) и залогировать в MLflow.

    Артефакт — dict ``{'learner', 'pipeline', 'feature_order', 'cfg'}`` (модель,
    обученный препроцессор, порядок фич-колонок, конфиг). См. ``src/predict.py``.
    """
    model_dir = os.path.join(cfg.paths.output_dir, 'models')
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, f'{cfg.model.learner}.pkl')
    artifact = {
        'learner': learner,
        'pipeline': pipeline,
        'feature_order': list(feature_order),
        'cfg': OmegaConf.to_container(cfg, resolve=True),
    }
    joblib.dump(artifact, model_path)
    mlflow.log_artifact(model_path)
    print(f'Artifact saved: {model_path}')


##### PIPELINE RUN #####

def load_dataset(cfg):
    """Загрузить данные: через feature_engineering (сырые -> признаки) или из CSV.

    ``data.use_feature_engineering``:
      - true  -> ``src.feature_engineering.build_features()`` (сырые X5);
      - false -> читать CSV ``paths.train_csv``.
    """
    if cfg.data.get('use_feature_engineering', False):
        from src.feature_engineering import build_features
        df = build_features()
        if cfg.general.debug:
            df = df.head(round(len(df) / 10))
        return df
    return load_data(cfg)


def run_pipeline(cfg, df=None):
    """Полный прогон для одного конфига: данные -> study -> финальное обучение.

    Args:
        cfg: OmegaConf config.
        df: опционально готовый DataFrame (тогда не грузим заново; используется
            benchmark'ом, чтобы не пересобирать признаки на каждого лирнера).

    Returns:
        dict со сводкой: ``learner``, ``pipeline``, ``best_oof_value``,
        ``best_params``, ``test_metrics``.
    """
    seed_everything(cfg.general.seed)

    # --- DATA PREPARATION ---
    if df is None:
        df = load_dataset(cfg)
    validate_data(cfg, df)
    # сырые имена фич-колонок в нужном порядке (для артефакта инференса)
    feature_order = [
        c for c in df.columns
        if c not in (cfg.data.treatment_col, cfg.data.outcome_col, 'fold')
    ]
    df, test = make_test_split(cfg, df)
    pipeline = make_pipeline(cfg, df)

    best_cfg = cfg
    best_oof_value = None
    best_params = {}

    # --- OPTUNA STUDY ---
    study_run = cfg.result.mode.study and cfg.optuna.enabled
    if study_run:
        df = create_splits(cfg, df)   # фолды нужны только для CV/Optuna
        experiment_name = (
            f"optuna_study_{cfg.model.learner}_"
            f"{datetime.now().strftime('%d%m%Y_%H%M')}"
        )
        mlflow.set_experiment(experiment_name)

        study = optuna.create_study(
            study_name=experiment_name,
            direction=get_direction(cfg),
            sampler=optuna.samplers.TPESampler(seed=cfg.general.seed),
        )
        study.optimize(
            lambda trial: objective(trial, cfg, df, pipeline),
            n_trials=cfg.optuna.n_trials,
            timeout=cfg.optuna.timeout,
            show_progress_bar=True,
        )

        with mlflow.start_run(run_name='study_summary'):
            mlflow.log_params(study.best_params)
            mlflow.log_metric('best_value', study.best_value)
            mlflow.log_metric('best_trial', study.best_trial.number)

            if cfg.optuna.save_study:
                study_dir = os.path.join(cfg.paths.output_dir, 'studies')
                os.makedirs(study_dir, exist_ok=True)
                joblib.dump(
                    study, os.path.join(study_dir, f'{experiment_name}.pkl'))

        # финальный конфиг = базовый + лучшие параметры Optuna
        best_cfg = merge_trial_params(cfg, study.best_params)
        best_oof_value = float(study.best_value)
        best_params = dict(study.best_params)
        print(f'Best value: {study.best_value:.5f}')
        print(f'Best params: {study.best_params}')
    elif cfg.result.mode.study and not cfg.optuna.enabled:
        print('Optuna study disabled in config')

    test_metrics = {}

    # --- FINAL TRAINING ---
    if cfg.result.mode.train:
        # если study не запускался - заводим отдельный MLflow-эксперимент под train
        if not study_run:
            experiment_name = (
                f"train_{cfg.model.learner}_"
                f"{datetime.now().strftime('%d%m%Y_%H%M')}"
            )
            mlflow.set_experiment(experiment_name)

        # полные train-данные (и test, если отложен)
        if test is not None:
            X_train, w_train, y_train, X_test, w_test, y_test = prepare_full_data(
                cfg, df, pipeline, test)
        else:
            X_train, w_train, y_train = prepare_full_data(cfg, df, pipeline)
            X_test = w_test = y_test = None

        learner = build_learner(best_cfg)
        learner.fit(X_train, w_train, y_train)

        with mlflow.start_run(run_name='final_model'):
            if X_test is not None:
                uplift_test = learner.predict(X_test)
                test_metrics = compute_metrics(
                    y_test, w_test, uplift_test, get_metrics(best_cfg))
                mlflow.log_metrics(
                    {f'test_{k}': v for k, v in test_metrics.items()})
                print(f'Test metrics: {test_metrics}')

                # Qini-кривая валидна только для бинарного outcome
                if cfg.data.get('outcome_type', 'binary') == 'binary':
                    log_qini_curve(y_test, w_test, uplift_test,
                                   artifact_path='plots/test_qini_curve.png',
                                   name=cfg.model.learner)

            save_learner(best_cfg, learner, pipeline, feature_order)

    return {
        'learner': cfg.model.learner,
        'pipeline': cfg.data.pipeline,
        'best_oof_value': best_oof_value,
        'best_params': best_params,
        'test_metrics': test_metrics,
    }


##### MAIN #####

def main():
    """Запустить пайплайн по config.yaml (study и/или train) и вернуть сводку."""
    cfg = OmegaConf.load('config.yaml')
    summary = run_pipeline(cfg)
    return summary


if __name__ == '__main__':
    main()
