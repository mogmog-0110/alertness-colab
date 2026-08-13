"""学習済みモデルの保存/読み込み。軸ごとのモデル・特徴量列・クラスを一緒に固める。

軸ごとにモデルを持つ。アプリ側は推論時に features の順で特徴量を並べる必要が
あるので、モデル単体ではなく (models, features, classes) を1つのファイルに
まとめる。features には <列名>_present（値があったかのフラグ）も含まれる。列順は
学習と推論で食い違うと静かに壊れるので、取り決めを成果物側に一本化する。

モデルは scikit-learn 由来（SVM 等）なので、両側に scikit-learn があればそのまま
pickle で復元できる。チューニングを使った場合は戦略・最良値・内側CVスコアも記録する。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import joblib


def save_bundle(
    path: str,
    models: Mapping[str, object],
    features: Sequence[str],
    classes: Mapping[str, Sequence[str]],
    rest_centered: bool = False,
    label_collapse: str = "",
    tuning: Mapping[str, object] | None = None,
) -> None:
    bundle = {
        "models": dict(models),
        "features": list(features),
        "classes": {axis: list(values) for axis, values in classes.items()},
        # 学習で安静中心化したか。推論側は同じ中心化を通す必要があるので印を残す。
        "rest_centered": bool(rest_centered),
        # 段階を束ねて学習したか（空なら4段階）。束ねた model.pkl の予測ラベル
        # (calm/elevated 等) はアプリ側が Level へ写せる（ml_based の _LEVEL_BY_NAME）。
        "label_collapse": str(label_collapse),
    }
    if tuning is not None:
        bundle["tuning"] = dict(tuning)
    joblib.dump(bundle, path)


def load_bundle(path: str) -> dict:
    return joblib.load(path)
