"""特徴量の前処理（安静中心化・ラベル抽出）。"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.data import labeled_rows, rest_center  # noqa: E402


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
