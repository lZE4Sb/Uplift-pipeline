"""Smoke test: verify the uplift virtual environment and core libraries work.

Run with:  C:\\Users\\user\\.conda\\envs\\uplift_env\\python.exe -m test
"""

import numpy as np


def make_synthetic_uplift(n=2000, n_features=10, seed=42):
    """Simple synthetic uplift dataset: binary treatment + binary outcome."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, n_features))
    propensity = 1.0 / (1.0 + np.exp(-X[:, 0]))
    treatment = rng.binomial(1, propensity)
    base = 1.0 / (1.0 + np.exp(-(X[:, 0] + X[:, 1])))
    effect = 0.3 * (X[:, 2] > 0)  # uplift only in a subset
    p = np.clip(base + effect * treatment, 0.0, 1.0)
    outcome = rng.binomial(1, p)
    return X, treatment, outcome


def main():
    # 1. Imports and versions
    import econml
    import sklift
    import xgboost
    import lightgbm
    import catboost
    import optuna
    import mlflow
    import omegaconf
    import numba
    import numpy
    import pandas
    import scipy
    import sklearn

    print("Versions:")
    for name, mod in [
        ("econml", econml),
        ("scikit-uplift", sklift),
        ("xgboost", xgboost),
        ("lightgbm", lightgbm),
        ("catboost", catboost),
        ("optuna", optuna),
        ("mlflow", mlflow),
        ("omegaconf", omegaconf),
        ("numba", numba),
        ("numpy", numpy),
        ("pandas", pandas),
        ("scipy", scipy),
        ("scikit-learn", sklearn),
    ]:
        print(f"  {name}: {getattr(mod, '__version__', 'n/a')}")

    # 2. Retail Hero (X5) dataset via scikit-uplift
    from sklift.datasets import fetch_x5

    data = fetch_x5()
    feat = data["data"]
    print(
        f"\nfetch_x5: clients={feat['clients'].shape}, train={feat['train'].shape}, "
        f"purchases={feat['purchases'].shape}, "
        f"treatment={len(data['treatment'])}, target={len(data['target'])}"
    )

    # 3. CausalForestDML on synthetic data (small n_estimators to limit numba JIT time)
    from econml.dml import CausalForestDML

    X, treatment, outcome = make_synthetic_uplift()
    est = CausalForestDML(
        discrete_treatment=True,
        n_estimators=20,
        random_state=42,
    )
    est.fit(outcome, treatment, X=X)
    uplift = est.effect(X)
    print(f"CausalForestDML.effect: shape={uplift.shape}, mean={uplift.mean():.4f}")

    # 4. Qini metric via scikit-uplift
    from sklift.metrics import qini_auc_score

    qini = qini_auc_score(y_true=outcome, uplift=uplift, treatment=treatment)
    print(f"qini_auc_score: {qini:.4f}")

    print("\nSmoke test passed.")


if __name__ == "__main__":
    main()
