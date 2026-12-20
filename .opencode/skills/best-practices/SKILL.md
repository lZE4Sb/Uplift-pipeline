---
name: best-practices
description: Накопленные уроки и лучшие практики этого проекта. Читать перед нетривиальной правкой; дополнять после повторяющихся паттернов/багов.
---

# Best Practices

Уроки, накопленные по этому проекту. Добавляй только то, что реально
повторяется и сэкономит время в будущем.

## Правила ведения
- Одна запись = один короткий абзац (что делать / чего избегать + почему).
- Если файл превышает ~80 строк — удали самую старую/наименее полезную запись.
- Не дублируй то, что уже есть в AGENTS.md, requirements.txt или config.yaml.

## Lessons

<!-- записи добавлять ниже -->

- econml 0.17.1 (uplift_env): `econml.datasets.make_uplift_classification` отсутствует (модуль `econml.data.dgps` содержит только `ihdp_surface_A/B`), поэтому для синтетики пиши свой генератор или бери готовые датасеты sklift. `CausalForestDML` ждёт регрессор в `model_y` даже при бинарном Y (классификатор в `model_y` падает с "Cannot use a classifier as a first stage model when the target is continuous"); работает дефолт `CausalForestDML(discrete_treatment=True)`.
- scikit-uplift 0.7.1: `fetch_x5()` возвращает Bunch, где `data["data"]` — вложенный Bunch с `clients`/`train`/`purchases` (purchases ~611МБ, 45.8М строк), а `target` и `treatment` — отдельные pandas.Series на 200039 строк, выровненные по `data["data"]["train"]["client_id"]`.
- pandas 3.1: строковые колонки по умолчанию имеют `StringDtype`, а не `object`, поэтому определять категориальные признаки через `is_object_dtype` недостаточно — добавляй `pd.api.types.is_string_dtype` (иначе такие колонки не попадут в OrdinalEncoder и останутся строками в X).
- LightGBM 4.7 (sklearn-обёртка): метрика в конструкторе называется `metric` (не `eval_metric` — иначе "Unknown parameter"), а `fit(..., eval_set=...)` объявлен устаревшим: для early stopping передавай `eval_X=(X_train, X_val)`, `eval_y=(y_train, y_val)`. sklift `qini_auc_score(y_true, uplift, treatment)` — порядок аргументов «uplift раньше treatment», в реестре метрик обёртка переставляет их в единое `(outcome, treatment, uplift)`. Чтобы приглушить нативный лог LightGBM («No further splits…»), добавь `verbosity: -1` в params.
- econml `CausalForestDML`: `n_estimators` обязан быть кратен `subforest_size` (по умолчанию 4), а `max_samples` при `inference=True` (дефолт) обязан быть в `(0, 0.5]`; иначе `ValueError`. В Optuna-пространстве задавай `step=4` для `n_estimators` и диапазон `0.3..0.5` для `max_samples`, а в smoke-тест включай objective с causal_forest (иначе расхождения пространства и ограничений econml ловятся только вручную).
- econml-лирнеры (`causal_forest` и др. с sklearn-nuisance моделями) падают на `ValueError('Input contains NaN.')`, хотя lgbm/xgb/cat NaN переваривают. Поэтому в `make_pipeline` числовые NaN импутируются (`SimpleImputer(strategy='median')`), а в фичах сентинел для «отсутствует/не выкупался» задаётся явно (напр. `days_issue_to_redeem` → -1).
- X5: строка `purchases` — это товарная позиция, а `purchase_sum` — сумма всего чека. Денежные признаки (сумма, средний чек) надо агрегировать по уникальным чекам `(client_id, transaction_id)` (сначала схлопнуть позиции), иначе сумма завышается в ~10× (число позиций — отдельный признак `n_items`).
- `train_val`: `create_splits` пишет строковые метки `'train'/'val'`, поэтому в `run_cv` для `train_val` нужно итерировать `['val']`, а не `range(n_splits)` (иначе маска `fold != 0` включает все строки и val пуст).
