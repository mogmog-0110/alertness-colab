"""学習済みモデルの保存/読み込み。軸ごとのモデル・特徴量列・クラス・窓長を一緒に固める。

軸ごとにモデルを持つ。アプリ側は推論時に features の順で特徴量を並べる必要が
あるので、モデル単体ではなく (models, features, classes, window) を1つのファイルに
まとめる。features には <列名>_present（値があったかのフラグ）も含まれる。

window は入力の形。1 ならフレーム単位（SVM/RandomForest 等）、2以上なら直近 window
フレームの行列（LSTM 等）。列順と同じく、学習と推論で食い違うと静かに壊れるので、
取り決めを成果物側に一本化する。

## 自作クラスは漬け込まない

pickle はオブジェクトを「クラスのモジュールパス」で記録する。algorithms/ の自作推定器を
そのまま入れると、アプリ側で読むときに algorithms/ を import できず復元できない。
scikit-learn 由来のモデルは両側に scikit-learn があるので通るが、自作クラスは通らない。

そこで to_artifact() を持つモデルは、保存時にその戻り値（素のデータ）へ差し替える。
どう素にするかはアルゴリズム側の責任で、ここは「持っていれば呼ぶ」だけにしておく。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import joblib


def _serialisable(model: object) -> object:
    """自作クラスを素のデータへ。to_artifact() を持たないモデルはそのまま。"""
    to_artifact = getattr(model, "to_artifact", None)
    return to_artifact() if callable(to_artifact) else model


def save_bundle(
    path: str,
    models: Mapping[str, object],
    features: Sequence[str],
    classes: Mapping[str, Sequence[str]],
    window: int = 1,
    rest_centered: bool = False,
    label_collapse: str = "",
) -> None:
    joblib.dump(
        {
            "models": {axis: _serialisable(model) for axis, model in models.items()},
            "features": list(features),
            "classes": {axis: list(values) for axis, values in classes.items()},
            "window": int(window),
            # 学習で安静中心化したか。推論側は同じ中心化を通す必要があるので印を残す。
            "rest_centered": bool(rest_centered),
            # 段階を束ねて学習したか（空なら4段階）。束ねた model.pkl は予測ラベルが
            # calm/elevated 等になるので、アプリで動かすには段階→Level の対応付けが要る。
            "label_collapse": str(label_collapse),
        },
        path,
    )


def load_bundle(path: str) -> dict:
    return joblib.load(path)
