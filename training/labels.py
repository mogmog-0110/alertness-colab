"""段階ラベルの束ね方（粒度の付け替え）。

4段階(none/low/medium/high)は信号に対して細かすぎることがある。被験者独立で評価すると、
モデルは high を medium に潰し、隣接1段以内には8割方収まるのに厳密一致では当てられない。
用途によっては段階を束ねた方が実用的で精度も上がる（運転支援は「上がっているか否か」が
要点）。CSV は4段階のまま残し、学習・評価のときだけここで束ねる。rest_center が安静基準に
元の none 行を使うので、束ねは rest_center の後・学習の直前に掛ける。

束ね方は名前で選ぶ。空文字なら束ねない（4段階そのまま）。
"""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

# 束ね方の定義。左が元の段階、右が束ねた後のラベル。順序は下の SCHEME_ORDER が持つ。
COLLAPSE_SCHEMES: dict[str, Mapping[str, str]] = {
    # 4段階そのまま（束ねない）。
    "": {"none": "none", "low": "low", "medium": "medium", "high": "high"},
    # 2値: 落ち着き(none,low) と 上昇(medium,high)。運転支援の警告の有無に対応する。
    "binary": {"none": "calm", "low": "calm", "medium": "elevated", "high": "elevated"},
    # 3段階: none / 中(low,medium) / high。両端を残して中間を1つに束ねる。
    "coarse3": {"none": "none", "low": "mid", "medium": "mid", "high": "high"},
}

# 束ねた後のラベルの順序（低い→高い）。順序尺度の指標を出すときに使う。
SCHEME_ORDER: dict[str, tuple[str, ...]] = {
    "": ("none", "low", "medium", "high"),
    "binary": ("calm", "elevated"),
    "coarse3": ("none", "mid", "high"),
}


def collapse_series(labels: pd.Series, scheme: str) -> pd.Series:
    """段階ラベルの列を、指定の束ね方で付け替える。空文字ならそのまま返す。"""
    if not scheme:
        return labels
    mapping = COLLAPSE_SCHEMES.get(scheme)
    if mapping is None:
        raise ValueError(f"未知の束ね方 '{scheme}'。使えるのは {sorted(COLLAPSE_SCHEMES)}。")
    # 段階に無い値（未アノテの空文字など）はそのまま通す。
    return labels.map(lambda v: mapping.get(str(v), v))


def scheme_order(scheme: str) -> tuple[str, ...]:
    """束ねた後のラベルの順序。順序尺度メトリクスに渡す。"""
    return SCHEME_ORDER.get(scheme, SCHEME_ORDER[""])
