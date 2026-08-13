"""外側テストを隔離した、被験者単位のハイパーパラメータ探索。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

import algorithms
import tuning as tuning_configs

from .config import TrainConfig
from .data import labeled_rows, load_frames
from .pipeline import _prepare_axis, _rows_for_axis

SCORING = "f1_macro"
STRATEGIES = tuple(tuning_configs.STRATEGY_MEMBERS)


def _group_cv(y: pd.Series, groups: pd.Series | None, n_splits: int, seed: int):
    """安全な内側CVを作る。通常CVへの暗黙のフォールバックは行わない。"""
    if groups is None:
        raise ValueError("チューニングには被験者列（TrainConfig.group）が必要です。")
    if n_splits < 2:
        raise ValueError("N_SPLITS は2以上にしてください。")

    subject_count = groups.nunique()
    if subject_count < n_splits:
        raise ValueError(
            f"被験者単位{n_splits}分割CVには被験者が{n_splits}人以上必要ですが、"
            f"訓練側には{subject_count}人しかいません。"
        )

    class_subjects = (
        pd.DataFrame({"label": y.to_numpy(), "group": groups.to_numpy()})
        .groupby("label")["group"]
        .nunique()
    )
    insufficient = {
        str(label): int(count) for label, count in class_subjects.items() if count < n_splits
    }
    if insufficient:
        details = ", ".join(f"{label}={count}人" for label, count in insufficient.items())
        raise ValueError(
            f"各クラスを含む被験者が{n_splits}人以上必要です。不足: {details}"
        )

    from sklearn.model_selection import StratifiedGroupKFold

    return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)


def _grid_search(algorithm: str, config, x, y, groups, cv) -> tuple[dict, float, int]:
    from sklearn.model_selection import GridSearchCV, ParameterGrid

    search = GridSearchCV(
        algorithms.get(algorithm),
        config.GRID,
        cv=cv,
        scoring=SCORING,
        n_jobs=-1,
        refit=False,
        error_score="raise",
    )
    search.fit(x, y, groups=groups)
    return dict(search.best_params_), float(search.best_score_), len(ParameterGrid(config.GRID))


def _optuna_search(
    algorithm: str, config, x, y, groups, cv, n_trials: int, seed: int
) -> tuple[dict, float, int, int]:
    import optuna
    from sklearn.model_selection import cross_val_score

    if n_trials < 1:
        raise ValueError("n_trials は1以上にしてください。")

    def objective(trial) -> float:
        params = config.suggest(trial)
        if not isinstance(params, Mapping):
            raise TypeError("suggest(trial) はモデルパラメータの辞書を返してください。")
        params = dict(params)
        trial.set_user_attr("model_params", params)
        model = algorithms.get(algorithm, **params)
        scores = cross_val_score(
            model,
            x,
            y,
            groups=groups,
            cv=cv,
            scoring=SCORING,
            n_jobs=-1,
            error_score="raise",
        )
        return float(np.mean(scores))

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed)
    )
    initial_trials = getattr(config, "OPTUNA_ENQUEUED_TRIALS", ())
    if isinstance(initial_trials, (str, bytes)) or not isinstance(initial_trials, Sequence):
        raise TypeError("OPTUNA_ENQUEUED_TRIALS はパラメータ辞書のリストにしてください。")
    if len(initial_trials) > n_trials:
        raise ValueError(
            f"OPTUNA_ENQUEUED_TRIALS が{len(initial_trials)}件ありますが、n_trials={n_trials}です。"
            " 全候補を評価できるよう n_trials を初期候補数以上にしてください。"
        )
    for index, params in enumerate(initial_trials):
        if not isinstance(params, Mapping):
            raise TypeError(
                f"OPTUNA_ENQUEUED_TRIALS[{index}] はパラメータ辞書にしてください。"
            )
        study.enqueue_trial(dict(params))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return (
        dict(study.best_trial.user_attrs["model_params"]),
        float(study.best_value),
        len(study.trials),
        len(initial_trials),
    )


def run_tuning(
    cfg: TrainConfig, algorithm: str, strategy: str = "grid", *, n_trials: int = 50
) -> dict:
    """各ラベル軸を外側splitし、訓練側だけで最良パラメータを探索する。"""
    if strategy not in STRATEGIES:
        choices = "/".join(STRATEGIES)
        raise ValueError(
            f"未想定のチューニング戦略 '{strategy}' です。対応済みの戦略は {choices} です。"
        )
    if strategy == "optuna" and n_trials < 1:
        raise ValueError("n_trials は1以上にしてください。")

    config = tuning_configs.get(algorithm)
    tuning_configs.require_strategy(algorithm, config, strategy)
    n_splits = int(getattr(config, "N_SPLITS", 5))
    frames = load_frames(cfg.data_dir)
    targets: dict[str, dict] = {}

    for target in cfg.targets:
        if target not in frames.columns:
            continue
        df_axis = _rows_for_axis(frames, cfg, target)
        if labeled_rows(df_axis, target).empty:
            continue

        x, y, groups, _, train_idx, _ = _prepare_axis(df_axis, cfg, target)
        if groups is None:
            raise ValueError(
                f"'{target}' のチューニングには被験者列 '{cfg.group}' が必要です。"
            )
        x_train = x.iloc[train_idx].to_numpy(dtype=float)
        y_train = y.iloc[train_idx].reset_index(drop=True)
        groups_train = groups.iloc[train_idx].reset_index(drop=True)
        cv = _group_cv(y_train, groups_train, n_splits, cfg.seed)

        if strategy == "grid":
            params, score, trial_count = _grid_search(
                algorithm, config, x_train, y_train, groups_train, cv
            )
        else:
            params, score, trial_count, enqueued_count = _optuna_search(
                algorithm,
                config,
                x_train,
                y_train,
                groups_train,
                cv,
                n_trials,
                cfg.seed,
            )
        targets[target] = {
            "best_params": params,
            "best_score": score,
            "trial_count": trial_count,
        }
        if strategy == "optuna":
            targets[target]["enqueued_trial_count"] = enqueued_count

    if not targets:
        raise ValueError("チューニングできる軸がありません（ラベル付きデータがありません）。")
    return {
        "algorithm": algorithm,
        "strategy": strategy,
        "scoring": SCORING,
        "n_splits": n_splits,
        "targets": targets,
    }
