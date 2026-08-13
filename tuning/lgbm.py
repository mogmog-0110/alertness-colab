"""LightGBM のグリッドサーチ・Optuna探索空間。"""

N_SPLITS = 5

GRID = {
    "n_estimators": [100, 300, 500],
    "learning_rate": [0.03, 0.1],
    "num_leaves": [15, 31, 63],
    "lambda_l1": [0.0, 0.1],
    "lambda_l2": [0.0, 0.1],
}


def suggest(trial) -> dict:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 100, 500, step=50),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 15, 127),
        "max_depth": trial.suggest_int("max_depth", 3, 12),
        "min_child_samples": trial.suggest_int("min_child_samples", 10, 100),
        "lambda_l1": trial.suggest_float("lambda_l1", 1e-8, 10.0, log=True),
        "lambda_l2": trial.suggest_float("lambda_l2", 1e-8, 10.0, log=True),
    }
