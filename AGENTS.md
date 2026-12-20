# Инструкции для агента

## Окружение Python

Проект работает в conda-окружении `uplift_env`. Так как `conda` не находится
в PATH агента, всегда используй абсолютный путь к интерпретатору:

    C:\Users\user\.conda\envs\uplift_env\python.exe

- Запуск кода:     `C:\Users\user\.conda\envs\uplift_env\python.exe -m main`
- Зависимости:     `C:\Users\user\.conda\envs\uplift_env\python.exe -m pip install -r requirements.txt`
- Любой Python-скрипт/тест/блокнот запускай только этим интерпретатором,
  а не системным `python`.

## Проект

Uplift-пайплайн (оценка причинного эффекта treatment на outcome): подбор
гиперпараметров (Optuna) + обучение, логирование в MLflow.
- outcome: бинарный или непрерывный (`data.outcome_type`); treatment: бинарный (0/1).
- 6 лирнеров: `t_learner`, `x_learner`, `class_transformation`, `causal_forest`,
  `r_learner`, `dr_learner`; базовые эстимейторы — `lgbm`/`xgb`/`cat` (`src/boosting.py`).
- Метрики: binary — qini/auuc/uplift_at_10; continuous — ate/uplift_at_10/uplift_auc.
- Запуск: `python -m main` (study/train по `config.yaml`), `python benchmark.py`
  (сводка по всем лирнерам), `python -m test` (smoke).
- Данные: при `data.use_feature_engineering: true` сырые данные собираются через
  `src/feature_engineering.build_features()` (X5; для нового датасета переписать
  этот файл), иначе читается CSV `paths.train_csv`.
- Подробности и troubleshooting — в `README.md`; накопленные уроки — в
  `.opencode/skills/best-practices/SKILL.md`.

## engram

This project has an engram knowledge graph at .engram/.

Rules:
- For codebase or architecture questions, when `.engram/graph.json` exists, first run `engram query "<question>"` (or `engram path "<A>" "<B>"` / `engram explain "<concept>"`); these return a scoped subgraph, usually much smaller than `GRAPH_REPORT.md` or raw grep output
- If .engram/wiki/index.md exists, navigate it instead of reading raw files
- If .engram/graph.json is missing but graphify-out/graph.json exists, run `engram migrate-state --dry-run` first; if tracked legacy artifacts are reported, ask before using the recommended `git mv -f graphify-out .engram` and commit message
- If .engram/needs_update exists or .engram/branch.json has stale=true, warn before relying on semantic results and run the engram skill with --update when appropriate
- If the user asks to build, update, query, path, or explain the graph, use the installed `engram` skill instead of ad-hoc file traversal
- Before proposing or committing .engram artifacts, run `engram portable-check .engram`; commit-safe graph artifacts must use repo-relative paths, and never commit .engram/branch.json, .engram/worktree.json, .engram/needs_update, or .engram/cache/. If a repo already tracks any of them, first add them to .gitignore, then propose `git rm --cached .engram/branch.json .engram/worktree.json .engram/needs_update` and `git rm -r --cached .engram/cache`; never mutate git state without asking
- Before deep graph traversal, prefer `engram summary --graph .engram/graph.json` for compact first-hop orientation
- For review impact on changed files, use `engram review-delta --graph .engram/graph.json` instead of generic traversal
- Read `.engram/GRAPH_REPORT.md` only for broad architecture review or when `query` / `path` / `explain` do not surface enough context
- After modifying code files in this session, run `npx engram hook-rebuild` to keep the graph current

## Лучшие практики

После исправления нетривиального бага или обнаружения повторяющегося паттерна
дописывай один короткий абзац в `.opencode/skills/best-practices/SKILL.md`
(секция `Lessons`): что делать / чего избегать и почему. Не превышай ~80 строк —
при превышении удаляй наименее полезную запись. Перед серьёзной правкой
просматривай этот скилл.
