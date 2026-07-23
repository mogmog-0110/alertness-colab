"""学習済みモデルの保存/読み込み。軸ごとのモデル・特徴量列・クラス・窓長を一緒に固める。

軸ごとにモデルを持つ。アプリ側は推論時に features の順で特徴量を並べる必要が
あるので、モデル単体ではなく (models, features, classes, window) を1つのファイルに
まとめる。features には <列名>_present（値があったかのフラグ）も含まれる。

window は入力の形。1 ならフレーム単位（SVM/RandomForest 等）、2以上なら直近 window
フレームの行列（LSTM 等）。列順と同じく、学習と推論で食い違うと静かに壊れるので、
取り決めを成果物側に一本化する。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import joblib


def save_bundle(
    path: str,
    models: Mapping[str, object],
    features: Sequence[str],
    classes: Mapping[str, Sequence[str]],
    window: int = 1,
) -> None:
    joblib.dump(
        {
            "models": dict(models),
            "features": list(features),
            "classes": {axis: list(values) for axis, values in classes.items()},
            "window": int(window),
        },
        path,
    )


def load_bundle(path: str) -> dict:
    return joblib.load(path)
