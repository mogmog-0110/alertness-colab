"""被験者独立の交差検証。手法どうしを同じ条件で比べるための評価基盤。

被験者を1人ずつ抜いて（Leave-One-Subject-Out）、残りで学習し抜いた1人で評価する。
これを全員ぶん繰り返し、予測をまとめて採点する。同じ人のフレームが学習と評価に混ざらない
ので、フレーム単位のランダム分割で出るような過大評価にならない。

2つの粒度で採点する:
  - フレーム単位: 全フレームを1件として数える。隣り合うフレームはほぼ同じなので数は
    多いが相関が強く、精度は楽観的に出る。細かい挙動を見るのに使う。
  - クリップ単位: 1本の録画（session_id）の予測を多数決で1つに落として数える。運用では
    1フレームではなく続いた状態で警告するので、こちらが配信に近い正直な数字。件数は
    少ないので、単独では荒いことに注意。

学習が安静中心化されていれば、各フォールドで学習側・評価側をそれぞれの被験者の安静行で
中心化する（推論時のキャリブと同じ）。評価側を自分の安静で中心化するのはリークではない。
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd

from .config import CLIP_COLUMN, TrainConfig
from .data import (
    add_temporal_features,
    build_xy,
    labeled_rows,
    load_frames,
    rest_center,
    to_windows,
)
from .labels import COLLAPSE_SCHEMES, collapse_series, scheme_order
from .metrics import scorecard


def _matrix(x: pd.DataFrame, df: pd.DataFrame, window: int) -> np.ndarray:
    matrix = x.to_numpy(dtype=float)
    if window <= 1:
        return matrix
    clips = df.loc[x.index, CLIP_COLUMN] if CLIP_COLUMN in df.columns else None
    return to_windows(matrix, clips, window)


def _majority(values: Sequence[str]) -> str:
    return pd.Series(values).mode().iloc[0]


def _by_clip(
    df: pd.DataFrame, index: pd.Index, truth: Sequence[str], pred: Sequence[str]
) -> tuple[list[str], list[str]]:
    """テスト行をクリップ(session_id)ごとにまとめ、多数決で1件に落とす。"""
    if CLIP_COLUMN not in df.columns:
        return list(truth), list(pred)
    clips = df.loc[index, CLIP_COLUMN].to_numpy()
    truth_arr, pred_arr = np.asarray(truth), np.asarray(pred)
    clip_true, clip_pred = [], []
    for clip in pd.unique(clips):
        mask = clips == clip
        clip_true.append(_majority(truth_arr[mask]))
        clip_pred.append(_majority(pred_arr[mask]))
    return clip_true, clip_pred


def leave_one_subject_out(
    cfg: TrainConfig, build_model: Callable[[], object], target: str = "label_stress"
) -> dict:
    """被験者を1人ずつ抜いて学習・評価する。抜いた全員の予測をまとめて採点した結果を返す。

    build_model は引数なしで新しいモデルを返す関数（algorithms.get(name) など）。
    軸は1つ（既定はストレス）に絞る。手法比較のときは同じ target で呼び比べる。
    """
    frames = labeled_rows(load_frames(cfg.data_dir), target)
    if cfg.group not in frames.columns:
        raise KeyError(f"被験者を見分ける列 '{cfg.group}' がありません。")
    subjects = sorted(frames[cfg.group].astype(str).unique())
    if len(subjects) < 2:
        raise ValueError(f"被験者が {len(subjects)} 人では被験者独立の評価ができません。")

    per_subject: dict[str, float] = {}
    frame_true: list[str] = []
    frame_pred: list[str] = []
    clip_true: list[str] = []
    clip_pred: list[str] = []
    missing_class: list[tuple[str, list[str]]] = []

    for held_out in subjects:
        train_df = frames[frames[cfg.group].astype(str) != held_out]
        test_df = frames[frames[cfg.group].astype(str) == held_out]
        if cfg.rest_basis:
            train_df = rest_center(train_df, cfg.features, cfg.group, target, cfg.rest_basis)
            test_df = rest_center(test_df, cfg.features, cfg.group, target, cfg.rest_basis)

        # 時系列特徴は各フォールドで別々に足す（クリップ境界内なので被験者を跨がない）。
        train_df, feats = add_temporal_features(train_df, cfg.features, cfg.temporal_window)
        test_df, _ = add_temporal_features(test_df, cfg.features, cfg.temporal_window)
        opt = cfg.optional_features
        x_tr, y_tr, _, _ = build_xy(train_df, feats, target, cfg.group, opt)
        x_te, y_te, _, _ = build_xy(test_df, feats, target, cfg.group, opt)
        y_tr = collapse_series(y_tr, cfg.label_collapse)  # 束ねる（空なら素通し）
        y_te = collapse_series(y_te, cfg.label_collapse)

        absent = sorted(set(y_te) - set(y_tr))
        if absent:
            # 学習側にその段階が1件も無い＝当てようがない。黙って0点にせず記録する。
            missing_class.append((held_out, absent))

        model = build_model()
        window = max(1, int(getattr(model, "window", 1)))
        model.fit(_matrix(x_tr, train_df, window), y_tr)
        pred = [str(p) for p in model.predict(_matrix(x_te, test_df, window))]
        truth = [str(t) for t in y_te]

        per_subject[held_out] = float(np.mean([t == p for t, p in zip(truth, pred, strict=True)]))
        frame_true.extend(truth)
        frame_pred.extend(pred)
        c_true, c_pred = _by_clip(test_df, x_te.index, truth, pred)
        clip_true.extend(c_true)
        clip_pred.extend(c_pred)

    negative = COLLAPSE_SCHEMES.get(cfg.label_collapse, {}).get("none", "none")
    order = scheme_order(cfg.label_collapse)
    frame_labels = sorted(set(frame_true) | set(frame_pred))
    clip_labels = sorted(set(clip_true) | set(clip_pred))
    return {
        "target": target,
        "subjects": subjects,
        "collapse": cfg.label_collapse or "4段階",
        "per_subject": per_subject,
        "frame": scorecard(frame_true, frame_pred, frame_labels, negative, order),
        "clip": scorecard(clip_true, clip_pred, clip_labels, negative, order),
        "missing_class_folds": missing_class,
        "rest_centered": bool(cfg.rest_basis),
    }


def format_crossval(result: dict) -> str:
    """交差検証の結果を1つの表にまとめる。フレーム単位とクリップ単位を並べて出す。"""
    from .metrics import format_scorecard

    lines = [
        f"target: {result['target']}   被験者: {len(result['subjects'])}人"
        f"   段階: {result.get('collapse', '4段階')}"
        f"   安静中心化: {'あり' if result['rest_centered'] else 'なし'}",
        "被験者別のフレーム正解率:",
    ]
    for subject, acc in result["per_subject"].items():
        lines.append(f"  {subject:10} {acc:.3f}")
    for name, key in (("フレーム単位", "frame"), ("クリップ単位（多数決）", "clip")):
        lines.append(f"--- {name} ---")
        lines.append(format_scorecard(result[key]))
    if result["missing_class_folds"]:
        lines.append("⚠ 学習側にその段階が無かったフォールド（当てようがない）:")
        for subject, absent in result["missing_class_folds"]:
            lines.append(f"  {subject} を抜いたとき: {absent} が学習側に無い")
    return "\n".join(lines)
