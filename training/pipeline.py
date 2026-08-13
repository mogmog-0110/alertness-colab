"""学習の一連の流れ。読み込み→（軸ごとに）分割→学習→採点→保存を1本にまとめる。

正準ラベルは4軸なので、軸ごとに1モデルを学習する。ラベルが無い軸は飛ばすので、
眠気だけ付いたデータでも眠気モデルだけ学習できる。アルゴリズムは呼び出し側から
build_model として渡す。通常時は引数なし、チューニング結果の適用時は最良パラメータを
キーワード引数で渡す。軸ごとに呼び直して別インスタンスを得るので、1軸目の学習状態を
2軸目に持ち越さない。

用途(context)を指定すると、用途依存の軸（注意逸脱）はその用途のフレームだけで
学習する。眠気のように用途で意味が変わらない軸は context_free_axes に入れておき、
常に全データで学習する。
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import numpy as np
import pandas as pd

from .artifact import save_bundle
from .config import TrainConfig
from .data import (
    add_temporal_features,
    build_xy,
    filter_context,
    labeled_rows,
    load_frames,
    rest_center,
)
from .labels import COLLAPSE_SCHEMES, collapse_series, scheme_order
from .metrics import scorecard
from .splits import split_indices


def _rows_for_axis(df: pd.DataFrame, cfg: TrainConfig, target: str) -> pd.DataFrame:
    # 用途未指定、または用途非依存の軸は全プール。それ以外は用途で絞る。
    if not cfg.context or target in cfg.context_free_axes:
        return df
    return filter_context(df, cfg.context)


def _prepare_axis(
    df: pd.DataFrame, cfg: TrainConfig, target: str
) -> tuple[pd.DataFrame, pd.Series, pd.Series | None, list[str], np.ndarray, np.ndarray]:
    """1軸を前処理し、外側の学習・テストindexまで作る。学習と探索で共有する。"""
    if cfg.rest_basis:
        # 束ねる前の元ラベル(none)で安静基準を取ってから中心化する。
        df = rest_center(df, cfg.features, cfg.group, target, cfg.rest_basis)
    # 時系列特徴は中心化の後に足す（安静基準は元の特徴で取る）。build_xy に通すので
    # 生体信号由来の NaN は 0 で埋まる。空なら features のまま。
    df, features = add_temporal_features(df, cfg.features, cfg.temporal_window)
    x, y, groups, cols = build_xy(
        df, features, target, cfg.group, cfg.optional_features
    )
    y = collapse_series(y, cfg.label_collapse)  # 段階を束ねる（空なら素通し）
    train_idx, test_idx = split_indices(x, y, groups, cfg.test_size, cfg.seed)
    return x, y, groups, cols, train_idx, test_idx


def _train_one(
    df: pd.DataFrame,
    cfg: TrainConfig,
    target: str,
    build_model: Callable[..., object],
    model_params: Mapping[str, object] | None = None,
) -> tuple[object, dict, dict]:
    x, y, _, cols, train_idx, test_idx = _prepare_axis(df, cfg, target)
    negative = COLLAPSE_SCHEMES.get(cfg.label_collapse, {}).get("none", "none")

    # 学習も推論も numpy 配列で渡す。DataFrame で学習すると列名がモデルに焼き付き、
    # 列名を持たないアプリ側の推論で警告が出る。並び順の取り決めは model.pkl の
    # features（build_xy の戻り値）1つに絞る。
    matrix = x.to_numpy(dtype=float)

    model = build_model(**model_params) if model_params is not None else build_model()
    model.fit(matrix[train_idx], y.iloc[train_idx])

    y_true = list(y.iloc[test_idx])
    y_pred = list(model.predict(matrix[test_idx]))
    labels = sorted(set(y_true) | set(y_pred))
    order = scheme_order(cfg.label_collapse)
    score = scorecard(y_true, y_pred, labels, negative_label=negative, stages=order)
    return (
        model,
        score,
        {"train": len(train_idx), "test": len(test_idx), "features": cols},
    )


def _params_for_target(
    tuning_result: Mapping[str, object], target: str, algorithm: str
) -> Mapping[str, object]:
    tuned_algorithm = tuning_result.get("algorithm")
    if tuned_algorithm != algorithm:
        raise ValueError(
            f"チューニング結果は '{tuned_algorithm}' 用ですが、学習対象は '{algorithm}' です。"
        )
    targets = tuning_result.get("targets")
    if not isinstance(targets, Mapping) or target not in targets:
        raise ValueError(f"チューニング結果にターゲット '{target}' がありません。")
    target_result = targets[target]
    if not isinstance(target_result, Mapping):
        raise ValueError(f"'{target}' のチューニング結果が不正です。")
    params = target_result.get("best_params")
    if not isinstance(params, Mapping):
        raise ValueError(f"'{target}' の best_params が不正です。")
    return params


def run_training(
    cfg: TrainConfig,
    build_model: Callable[..., object],
    tuning_result: Mapping[str, object] | None = None,
    *,
    algorithm: str | None = None,
) -> dict:
    if tuning_result is not None and not algorithm:
        raise ValueError("tuning_result を使う場合は algorithm も指定してください。")
    df = load_frames(cfg.data_dir)

    models: dict[str, object] = {}
    scores: dict[str, dict] = {}
    counts: dict[str, dict] = {}
    features: list[str] = []
    for target in cfg.targets:
        if target not in df.columns:
            continue
        df_axis = _rows_for_axis(df, cfg, target)
        if labeled_rows(df_axis, target).empty:
            # 列はあるが中身が全部未アノテ、という形で来ることが多い。軸を1つしか持たない
            # データセット（UBFC-Phys はストレスだけ）では他の3軸がこれになる。
            continue
        params = (
            _params_for_target(tuning_result, target, algorithm)
            if tuning_result is not None and algorithm is not None
            else None
        )
        model, score, info = _train_one(df_axis, cfg, target, build_model, params)
        models[target] = model
        scores[target] = score
        counts[target] = {"train": info["train"], "test": info["test"]}
        features = info["features"]

    if not models:
        raise ValueError("学習できる軸がありません（ターゲット列が無い / 用途に該当データ無し）。")

    classes = {axis: list(getattr(m, "classes_", [])) for axis, m in models.items()}
    save_bundle(
        cfg.out_path,
        models,
        features,
        classes,
        bool(cfg.rest_basis),
        cfg.label_collapse,
        tuning=tuning_result,
    )

    return {
        "scores": scores,
        "features": features,
        "counts": counts,
        "context": cfg.context,
        "rest_centered": bool(cfg.rest_basis),
        "label_collapse": cfg.label_collapse,
        "tuning": dict(tuning_result) if tuning_result is not None else None,
        "artifact": cfg.out_path,
    }
