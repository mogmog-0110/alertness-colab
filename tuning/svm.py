"""RBF SVM のグリッドサーチ・Optuna探索空間。"""

N_SPLITS = 5

GRID = {
    "svc__C": [0.5, 1.0, 2.0, 4.0, 8.0, 16.0],
    "svc__gamma": ["scale", 0.01, 0.05, 0.1, 0.5],
}


def suggest(trial) -> dict:
    gamma_mode = trial.suggest_categorical("gamma_mode", ["scale", "numeric"])
    gamma = (
        "scale"
        if gamma_mode == "scale"
        else trial.suggest_float("gamma", 0.01, 0.5, log=True)
    )
    return {
        "svc__C": trial.suggest_float("C", 0.5, 16.0, log=True),
        "svc__gamma": gamma,
    }
