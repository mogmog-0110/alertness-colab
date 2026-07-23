"""学習/テストの分割。被験者が分かるなら被験者独立split にする。

同じ人がtrainとtestに混ざると精度が甘く出るので、group（subject）があれば
人ごとに分ける。無ければ通常のランダム分割にフォールバックし、警告を出す。

1本の録画に1つのラベルが付くデータ（公開データセットの取り込みはたいていこの形）で
フレーム単位のランダム分割をすると、隣り合うフレームが学習と評価の両方に入る。モデルは
状態を当てなくても「このフレームはどのクリップのものか」を当てれば正解できるため、
精度は実力より大幅に高く出る。
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd


def split_indices(
    x: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series | None,
    test_size: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if groups is not None and groups.nunique() > 1:
        from sklearn.model_selection import GroupShuffleSplit

        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        train_idx, test_idx = next(splitter.split(x, y, groups))
        return train_idx, test_idx

    if groups is not None:
        warnings.warn(
            f"被験者が {groups.nunique()} 人しかいないので被験者独立splitができず、"
            "フレーム単位のランダム分割にしました。同じクリップの隣り合うフレームが学習と"
            "評価の両方に入るため、出てくる精度は実力より大幅に高く出ます。"
            "手法どうしの比較にも使えません。被験者を増やしてください。",
            stacklevel=2,
        )

    from sklearn.model_selection import train_test_split

    stratify = y if y.value_counts().min() >= 2 else None
    train_idx, test_idx = train_test_split(
        np.arange(len(x)), test_size=test_size, random_state=seed, stratify=stratify
    )
    return train_idx, test_idx
