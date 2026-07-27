"""特徴量の前処理（安静中心化・ラベル抽出）。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.data import add_temporal_features, build_xy, labeled_rows, rest_center  # noqa: E402


def _frame() -> pd.DataFrame:
    # 被験者ごとに絶対値が違う。安静(none)は a=70/b=100。
    return pd.DataFrame(
        {
            "subject": ["a"] * 4 + ["b"] * 4,
            "label_stress": ["none", "none", "high", "high"] * 2,
            "hr_bpm": [70, 72, 85, 83, 100, 102, 118, 116],
        }
    )


def test_rest_center_removes_between_subject_offset():
    out = rest_center(_frame(), ["hr_bpm"], "subject", "label_stress", "none")
    a = out[out.subject == "a"]
    b = out[out.subject == "b"]

    # 各被験者の安静が 0 付近へ揃う（絶対値 70 と 100 の差が消える）。
    assert abs(a.iloc[0].hr_bpm) <= 1
    assert abs(b.iloc[0].hr_bpm) <= 1
    # 上昇量（安静からの差）は残る。
    assert a.iloc[2].hr_bpm > 10
    assert b.iloc[2].hr_bpm > 10


def test_rest_center_skips_subject_without_basis_rows():
    df = _frame()
    df.loc[df.subject == "b", "label_stress"] = "high"  # b は安静行を持たない
    out = rest_center(df, ["hr_bpm"], "subject", "label_stress", "none")

    # a は中心化され、b は基準が無いので素通し（絶対値のまま）。
    assert abs(out[out.subject == "a"].iloc[0].hr_bpm) <= 1
    assert out[out.subject == "b"].iloc[0].hr_bpm == 100


def test_labeled_rows_drops_blank_and_missing():
    df = pd.DataFrame({"label_stress": ["none", "", None, "high"], "x": [1, 2, 3, 4]})
    kept = labeled_rows(df, "label_stress")

    assert list(kept["x"]) == [1, 4]  # 空文字と欠損を落とす


def test_labeled_rows_empty_when_column_absent():
    df = pd.DataFrame({"x": [1, 2]})
    assert labeled_rows(df, "label_drowsiness").empty


def _clip(session: str, ear: list[float], hr: list) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "session_id": [session] * len(ear),
            "subject": ["s1"] * len(ear),
            "label_stress_eda": ["none"] * len(ear),
            "ear_norm": ear,
            "hr_bpm": hr,  # 生体信号: 大半が欠損する想定
        }
    )


def test_temporal_features_add_rolling_columns():
    df = _clip("a", [1.0, 0.8, 0.6, 0.4], [70, 71, 72, 73])
    out, feats = add_temporal_features(df, ["ear_norm", "hr_bpm"], window=2)

    # 各特徴に mean/std 列が足される。
    assert "ear_norm__mean2" in feats
    assert "ear_norm__std2" in feats
    assert "hr_bpm__mean2" in feats
    # 移動平均: 2行目は (1.0+0.8)/2 = 0.9。
    assert out["ear_norm__mean2"].iloc[1] == 0.9


def test_temporal_window_one_is_noop():
    df = _clip("a", [1.0, 0.8], [70, 71])
    out, feats = add_temporal_features(df, ["ear_norm"], window=1)
    assert feats == ["ear_norm"]
    assert "ear_norm__mean1" not in out.columns


def test_temporal_features_do_not_cross_clip_boundary():
    # 2クリップ。bの先頭の移動平均は、aの値を含んではいけない。
    df = pd.concat(
        [_clip("a", [1.0, 1.0, 1.0], [70, 70, 70]), _clip("b", [0.2, 0.2, 0.2], [80, 80, 80])],
        ignore_index=True,
    )
    out, _ = add_temporal_features(df, ["ear_norm"], window=3)
    # bの先頭(index 3)は自分1点だけの平均 = 0.2（aの1.0を含まない）。
    assert out["ear_norm__mean3"].iloc[3] == 0.2


def test_temporal_features_over_biosignal_nan_do_not_break_build_xy():
    # 生体信号(hr_bpm)が大半欠損でも、時系列特徴を build_xy に通せば NaN は残らない。
    # 「生体信号を混ぜると時系列特徴で SVM が落ちる」不具合の回帰テスト。
    df = _clip("a", [1.0, 0.9, 0.8, 0.7], [70, np.nan, np.nan, 72])
    out, feats = add_temporal_features(df, ["ear_norm", "hr_bpm"], window=3)
    x, _, _, _ = build_xy(out, feats, "label_stress_eda", "subject", ["hr_bpm"])

    assert not x.isna().any().any()  # NaN が1つも残らない
