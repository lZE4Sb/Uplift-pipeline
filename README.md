### Uplift Pipeline

Пайплайн для оптимизации гиперпараметров (Optuna) и обучения аплифт-моделей
(оценка причинного эффекта воздействия treatment на отклик outcome).
Логирование экспериментов — MLflow.

Задача: **бинарный или непрерывный outcome** (`data.outcome_type`: binary | continuous),
**бинарный treatment** (0/1).

### Модели (лирнеры)

| learner | описание | реализация |
|---|---|---|
| `t_learner` | два классификатора (treatment/control), `uplift = P1 − P0` | вручную на базовых бустингах |
| `x_learner` | классификаторы отклика → псевдо-эффекты → 2 регрессора + propensity-взвешивание | вручную на базовых бустингах |
| `class_transformation` | revert-label `Z=(y==w)`, `uplift = 2·P(Z=1) − 1` | вручную на базовых бустингах |
| `causal_forest` | Causal Forest (DML) с confidence intervals | обёртка над `econml.CausalForestDML` |
| `r_learner` | R-learner (ортогональная оценка, cross-fitting) | обёртка над `econml.NonParamDML` |
| `dr_learner` | DR-learner (doubly robust, cross-fitting) | обёртка над `econml.DRLearner` |

Параметр `cv` (фолды cross-fitting у econml-лирнеров) фиксируется в конфиге и в
Optuna не тюнится — это методологическая настройка, а не ёмкость модели.

Базовые эстимейторы (`base_model`): `lgbm` / `xgb` / `cat` — бустинги из `src/boosting.py`.

### Метрики и графики

Реестр в `src/metrics.py` (`METRICS_BY_OUTCOME`), разведён по `data.outcome_type`:
- `binary`: `qini`, `auuc`, `uplift_at_10` (sklift, maximize);
- `continuous`: `ate`, `uplift_at_10`, `uplift_auc` (разность средних treatment-control, maximize).

Оптимизируемая метрика задаётся в `optuna.metric` (для binary по умолчанию `qini`,
для continuous — например `uplift_at_10`); все метрики логируются в MLflow (OOF и test).
Qini-кривая (для binary) строится в `src/plots.py` и логируется в MLflow.

### Как это работает

1. Загрузка данных (`src/data.py`): `load_data → make_test_split → make_pipeline → create_splits`.
   - Стратификация по комбинации колонок `data.stratify_cols`; при разреженности — ошибка.
   - Treatment/outcome никогда не попадают в X; препроцессинг фитится только на train.
2. Optuna (`result.mode.study`): для каждого trial — K-fold CV, обучение лирнера,
   OOF uplift → Qini (objective). Тюнятся `base.*` (только для T/X/CT) и `learner.*`
   (для causal_forest) параметры.
3. Финальное обучение (`result.mode.train`): на полных данных с лучшими параметрами
   (или из конфига, если study выключен), оценка на отложенном тесте, сохранение лирнера
   (`joblib`) и логирование в MLflow.

### Окружение и запуск

Окружение — conda `uplift_env` (Python 3.11), см. `requirements.txt`:

```
C:\Users\user\.conda\envs\uplift_env\python.exe -m pip install -r requirements.txt
```

Запуск пайплайна:

```
C:\Users\user\.conda\envs\uplift_env\python.exe -m main
```

Smoke-тест (данные + метрики + базовые модели + лирнеры + objective):

```
C:\Users\user\.conda\envs\uplift_env\python.exe -m test
```

Для быстрого старта в VS Code с этим окружением — `start.bat`.

### Конфиг (`config.yaml`)

- `general`: seed, debug (10% данных).
- `paths`: `train_csv`, `output_dir`.
- `data`: `id_col`, `treatment_col`, `outcome_col`, `outcome_type` (binary | continuous),
  `test_size`, `split_strategy` (kfold | train_val), `n_splits`, `val_size`, `stratify`,
  `stratify_cols`, `pipeline` (boosting — минимальная предобработка | linear — impute+scale).
- `model`: `learner` (см. таблицу), `base_model` (lgbm | xgb | cat).
- `base`: параметры базовых бустингов (params, es_rounds).
- `learner`: собственные параметры лирнеров (только `causal_forest`).
- `optuna`: `enabled`, `n_trials`, `metric`, `timeout`, `save_study`.
- `result.mode`: `study`, `train`.

### Данные

Нужен CSV (`paths.train_csv`) с колонками `treatment_col`, `outcome_col` и признаками.
Датасет X5 (Retail Hero) положен локально в `data/x5/` (сырые `.csv.gz`) и
`data/x5_train.csv` (объединённые train+clients для обзора); `data/` в `.gitignore`.

Признаки для X5 собираются скриптом `prepare_x5.py` → `data/train.csv`:
покупки трактуются как история, якорь `2019-03-19`, окна 30/60/90 дней и всё время
(кол-во покупок, сумма, средний чек), плюс recency и демография/карта.

### Ограничения v1 / что дальше

- Число итераций базовых моделей (`n_estimators`/`iterations`) подбирается Optuna
  напрямую по OOF Qini; встроенный early stopping не используется.
- `class_transformation` поддерживает только бинарный outcome.
- Мульти-рука, NN — на будущее.
