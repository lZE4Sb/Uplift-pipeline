"""Inference: применить сохранённый артефакт (learner + pipeline + feature_order).

Артефакт сохраняется ``main.save_learner`` как dict:
    {'learner', 'pipeline', 'feature_order', 'cfg'}.

На вход подаётся таблица признаков (те же колонки, что при обучении; порядок
не важен — берётся из feature_order). Преобразования (ordinal/scale/impute)
выполняет обученный pipeline, затем learner.predict.
"""

import argparse

import joblib
import pandas as pd


def load_artifact(path):
    """Загрузить артефакт инференса из joblib-файла."""
    return joblib.load(path)


def predict(artifact, X_raw):
    """Предсказать uplift-скор на новых признаках.

    Args:
        artifact: dict из :func:`load_artifact`.
        X_raw: pandas DataFrame с колонками из ``artifact['feature_order']``
            (лишние колонки игнорируются, порядок не важен).

    Returns:
        1D numpy-массив uplift-скоров.
    """
    X = X_raw[artifact['feature_order']]
    X = artifact['pipeline'].transform(X)
    return artifact['learner'].predict(X)


def main():
    """CLI: python -m src.predict --artifact <pkl> --input <csv> --output <csv>."""
    parser = argparse.ArgumentParser(description='Uplift inference')
    parser.add_argument('--artifact', required=True)
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()

    artifact = load_artifact(args.artifact)
    id_col = artifact['cfg']['data'].get('id_col')
    df = pd.read_csv(args.input, index_col=id_col)

    scores = predict(artifact, df)

    out = pd.DataFrame({'uplift': scores})
    if df.index.name:
        out.index = df.index
    out.to_csv(args.output)
    print(f'Saved predictions: {args.output} ({len(out)} rows)')


if __name__ == '__main__':
    main()
