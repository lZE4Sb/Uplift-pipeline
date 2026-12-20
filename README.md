### Uplift Pipeline

Пайплайн для оптимизации гиперпараметров (Optuna) и обучения аплифт-моделей
(оценка причинного эффекта воздействия `treatment` на отклик `outcome`).
Логирование экспериментов — MLflow.

Поддерживаемые задачи:
- **outcome**: бинарный (`0/1`) или непрерывный — задаётся `data.outcome_type`;
- **treatment**: бинарный (`0/1`) *(мульти-рука — возможное расширение, см. Roadmap)*.

---

### Модели (лирнеры)

| learner | описание | реализация | base.* | pipeline |
|---|---|---|---|---|
| `t_learner` | две модели отклика (treatment/control), `uplift = f1 − f0` | вручную на бустингах | да | boosting |
| `x_learner` | модели отклика → псевдо-эффекты → 2 регрессора + propensity-взвешивание | вручную на бустингах | да | boosting |
| `class_transformation` | revert-label `Z=(y==w)`, `uplift = 2·P(Z=1) − 1` (только binary) | вручную на бустингах | да | boosting |
| `causal_forest` | Causal Forest (DML) с confidence intervals | обёртка `econml.CausalForestDML` | нет | linear |
| `r_learner` | R-learner (ортогональная оценка, cross-fitting) | обёртка `econml.NonParamDML` | да | boosting |
| `dr_learner` | DR-learner (doubly robust, cross-fitting) | обёртка `econml.DRLearner` | да | boosting |

- `base_model` (`lgbm` | `xgb` | `cat`) — какой бустинг используется как базовый
  эстимейтор (`src/boosting.py`). Для `causal_forest` он не используется (там
  свои nuisance-модели), поэтому `base.*` для него в Optuna не тюнится.
- Колонка **pipeline** — какой `data.pipeline` нужен лирнеру:
  - `boosting` — минимальная предобработка (для бустинговых лирнеров);
  - `linear` — impute+scale (нужен `causal_forest`: его nuisance-модели —
    sklearn-линейные, которым нужны масштабированные признаки без NaN).
- `cv` (фолды cross-fitting у econml-лирнеров) фиксируется в конфиге и в Optuna
  не тюнится — это методологическая настройка, а не ёмкость модели.
- У `t_learner`/`x_learner` роль модели отклика зависит от `outcome_type`:
  классификатор для binary, регрессор для continuous.

---

### Метрики

Реестр в `src/metrics.py` (`METRICS_BY_OUTCOME`), разведён по `data.outcome_type`
(все метрики `maximize`):

| outcome_type | метрика | смысл |
|---|---|---|
| `binary` | `qini` | Qini coefficient (sklift) |
| `binary` | `auuc` | AUUC (sklift) |
| `binary` | `uplift_at_10` | uplift в топ-10% (sklift, strategy='overall') |
| `continuous` | `ate` | средний эффект (разность средних treatment-control) |
| `continuous` | `uplift_at_10` | разность средних в топ-10% по uplift-скору |
| `continuous` | `uplift_auc` | средний uplift по префиксам 10%..100% по скору |

- Оптимизируемая метрика — `optuna.metric` (должна входить в набор для текущего
  `outcome_type`; для binary — `qini | auuc | uplift_at_10`, для continuous —
  `uplift_at_10 | uplift_auc`). `ate` — справочная (не зависит от uplift-скора,
  как цель Optuna не используется).
- Все метрики логируются в MLflow (OOF и test).
- Qini-кривая (для binary) строится в `src/plots.py` и логируется в MLflow
  (`plots/oof_qini_curve.png`, `plots/test_qini_curve.png`).

---

### Контракт данных

Нужен CSV (`paths.train_csv`) со столбцами:
- `treatment_col` — воздействие (`0/1`);
- `outcome_col` — отклик (binary или continuous);
- `id_col` (опционально) — id-колонка; при чтении становится **индексом**
  (в признаки не попадает);
- остальные колонки — признаки.

Важно:
- `treatment`/`outcome` (и `fold`) никогда не попадают в X;
- `data.stratify_cols` — **фактические имена колонок** (напр. `[treatment, target]`),
  а не роли; непрерывные колонки автоматически биннятся в квантили для стратификации;
- препроцессинг фитится только на train-части фолда (без утечки).

X5 (Retail Hero):
- сырые данные лежат локально в `data/x5/` (`uplift_train.csv.gz`, `clients.csv.gz`,
  `purchases.csv.gz`); `data/` в `.gitignore`;
- `src/feature_engineering.py` (датасет-специфичный) собирает признаки из сырых
  таблиц X5: покупки трактуются как история (только до якоря), якорь `2019-03-19`,
  окна 30/60/90 дней и всё время (кол-во чеков, сумма, средний чек, число товарных
  позиций; сумма/средний чек считаются по уникальным чекам), плюс recency и
  демография/карта;
- `treatment` = `treatment_flg`, `target` — конкурсный.

**Новый датасет:** перепиши `src/feature_engineering.py` (`build_features()` должна
вернуть pandas DataFrame с индексом-id, колонками treatment/outcome и признаками)
и оставь `data.use_feature_engineering: true`. Либо поставь `false` и просто положи
готовый CSV в `paths.train_csv`.

---

### Как это работает

1. **Данные**: `load_dataset → make_test_split → make_pipeline → create_splits`.
   - `load_dataset` (`main.py`): при `data.use_feature_engineering: true` зовёт
     `src.feature_engineering.build_features()` (сырые → признаки), иначе читает
     CSV `paths.train_csv`; затем `validate_data` (treatment/outcome/id/типы).
   - `make_pipeline` — две ветки по `data.pipeline`:
     - `boosting`: числовые как есть (NaN native для бустингов), категориальные → `OrdinalEncoder`;
     - `linear`: числовые → `SimpleImputer(median)` → `StandardScaler`, категориальные → `OrdinalEncoder`.
2. **Optuna** (`result.mode.study`): для каждого trial — K-fold CV, обучение лирнера,
   OOF uplift → метрика (`optuna.metric`). Тюнятся `base.*` (для лирнеров на бустингах,
   включая `n_estimators`/`iterations`) и `learner.*` (`causal_forest`).
3. **Финальное обучение** (`result.mode.train`): на полных данных с лучшими параметрами
   (или из конфига, если study выключен), оценка на отложенном тесте, сохранение
   лирнера (`joblib`) и логирование в MLflow.

---

### Окружение и запуск

Окружение — conda `uplift_env` (Python 3.11), см. `requirements.txt`:

```
C:\Users\user\.conda\envs\uplift_env\python.exe -m pip install -r requirements.txt
```

Запуск пайплайна (study и/или train по `config.yaml`):

```
C:\Users\user\.conda\envs\uplift_env\python.exe -m main
```

Бенчмарк всех лирнеров (сводка в консоль + `outputs/benchmark_summary.csv`,
`data.pipeline` выбирается автоматически по лирнеру):

```
C:\Users\user\.conda\envs\uplift_env\python.exe benchmark.py
```

Smoke-тест (данные + метрики + базовые модели + лирнеры + objective + continuous):

```
C:\Users\user\.conda\envs\uplift_env\python.exe -m test
```

Для быстрого старта в VS Code с этим окружением — `start.bat`.

---

### Инференс

При финальном обучении сохраняется артефакт `outputs/models/{learner}.pkl` (и
логируется в MLflow): `{'learner', 'pipeline', 'feature_order', 'cfg'}` — модель,
обученный препроцессор, порядок колонок-признаков и конфиг.

```python
from src.predict import load_artifact, predict

artifact = load_artifact('outputs/models/t_learner.pkl')
scores = predict(artifact, new_features_df)   # DataFrame с колонками-признаками
```

CLI:

```
python -m src.predict --artifact outputs/models/t_learner.pkl --input new.csv --output pred.csv
```

На вход подаётся таблица признаков (те же колонки, что при обучении; порядок не
важен — берётся из `feature_order`). Преобразования (ordinal/scale/impute) применяет
сохранённый `pipeline`. Для нового сырого датасета признаки сначала готовит
`src/feature_engineering.py` (отдельный датасет-специфичный шаг).

---

### Конфиг (`config.yaml`)

- `general`: `seed`, `debug` (true → берётся 10% данных).
- `paths`: `train_csv`, `output_dir`.
- `data`:
  - `id_col` (или `null`), `treatment_col`, `outcome_col`;
  - `outcome_type`: `binary` | `continuous`;
  - `use_feature_engineering`: `true` → `src/feature_engineering.build_features()` (сырые → признаки); `false` → читать `paths.train_csv`;
  - `test_size` (0 = без теста), `split_strategy` (`kfold` | `train_val`), `n_splits`, `val_size`;
  - `stratify`, `stratify_cols`;
  - `pipeline`: `boosting` | `linear` — **вручную** под лирнер (см. таблицу выше).
- `model`: `learner` (см. таблицу), `base_model` (`lgbm` | `xgb` | `cat`).
- `base`: `es_rounds` + `params` базовых бустингов (lgbm/xgb/cat).
- `learner`: собственные параметры лирнеров (`causal_forest.params`; `r_learner`/`dr_learner`.params.cv).
- `optuna`: `enabled`, `n_trials`, `metric`, `timeout`, `save_study`.
- `result.mode`: `study`, `train`.

---

### Как расширять

**Добавить лирнер:**
1. класс с контрактом `__init__(cfg)`, `fit(X, w, y, propensity=None, eval_set=None)`,
   `predict(X) -> np.ndarray` (1D uplift-скор);
2. зарегистрировать в `LEARNER_CLASSES` (`src/learners.py`);
3. если использует наши бустинги — добавить в `LEARNERS_USING_BASE`;
4. указать пайплайн по умолчанию в `LEARNER_PIPELINE` (`causal_forest` → `linear`, иначе `boosting`);
5. при наличии своих гиперпараметров — вернуть их в `suggest_learner_params` (префикс `learner.<name>.params.*`).

**Добавить метрику:**
- функция `fn(outcome, treatment, uplift, **kwargs) -> float` и запись в
  `METRICS_BY_OUTCOME[outcome_type] = {'fn': fn, 'maximize': True}`.

---

### Troubleshooting (частые проблемы)

- **`ValueError: Input contains NaN`** (econml-лирнеры: `causal_forest` и т.п.) —
  их sklearn-nuisance модели не терпят NaN. Используй `pipeline: linear`
  (impute+scale) или заполни NaN в данных.
- **`ConvergenceWarning: lbfgs failed to converge`** (causal_forest) — logistic
  propensity на немассштабированных признаках. Используй `pipeline: linear`
  (в обёртке уже явные `Ridge`/`LogisticRegression(max_iter=1000)`).
- **`CausalForestDML` ограничения:** `n_estimators` кратен `subforest_size` (4),
  `max_samples ∈ (0, 0.5]` при `inference=True` (дефолт) — учтено в Optuna-пространстве.
- **Низкий Qini на X5 (~0.01)** — это норма для этого датасета (слабый, слабо
  гетерогенный uplift: ATE ≈ 3.3 п.п.); рычаг — более богатые признаки, а не код.
- **DR-learner низкий на X5** — не баг: на синтетике с известным эффектом
  он восстанавливает ATE на уровне остальных лирнеров.

---

### Ограничения / Roadmap

- Число итераций базовых моделей (`n_estimators`/`iterations`) подбирается Optuna
  напрямую по OOF-метрике; встроенный early stopping не используется.
- `class_transformation` поддерживает только бинарный outcome.
- **Возможные расширения (на будущее):**
  - мульти-рука treatment (одна категориальная колонка, K рук);
  - нейросетевые лирнеры (DragonNet/TARNet и т.п.);
  - внешняя propensity-колонка — признана нецелесообразной (колонка не даёт
    `P(w=1|X)` для новых X на инференсе; всё равно нужна модель), отложена.
