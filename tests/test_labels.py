"""段階ラベルの束ね方（粒度の付け替え）。"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.labels import collapse_series, scheme_order  # noqa: E402


def test_binary_merges_into_calm_and_elevated():
    s = pd.Series(["none", "low", "medium", "high"])
    assert collapse_series(s, "binary").tolist() == ["calm", "calm", "elevated", "elevated"]


def test_coarse3_keeps_ends_and_merges_middle():
    s = pd.Series(["none", "low", "medium", "high"])
    assert collapse_series(s, "coarse3").tolist() == ["none", "mid", "mid", "high"]


def test_empty_scheme_is_passthrough():
    s = pd.Series(["none", "high"])
    assert collapse_series(s, "").tolist() == ["none", "high"]


def test_unlabeled_values_pass_through():
    # 未アノテ（空文字）は束ねの対象外で、そのまま残る。
    s = pd.Series(["none", "", "high"])
    assert collapse_series(s, "binary").tolist() == ["calm", "", "elevated"]


def test_unknown_scheme_is_rejected():
    with pytest.raises(ValueError, match="束ね方"):
        collapse_series(pd.Series(["none"]), "nope")


def test_scheme_order_matches_labels():
    assert scheme_order("binary") == ("calm", "elevated")
    assert scheme_order("coarse3") == ("none", "mid", "high")
    assert scheme_order("") == ("none", "low", "medium", "high")
