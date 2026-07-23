"""採点指標。本体 evaluation/metrics.py と同じ定義なので、順序尺度の指標も同じに保つ。"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training import metrics  # noqa: E402


def test_ordinal_mae_counts_stage_distance():
    # high を medium と間違えれば1段、none と間違えれば3段。平均で 2 段ずれる。
    assert metrics.ordinal_mae(["high", "high"], ["medium", "none"]) == 2.0


def test_adjacent_accuracy_allows_one_stage_off():
    # medium→low(1段) は許容、medium→none(2段) は不可 → 1/2。
    assert metrics.adjacent_accuracy(["medium", "medium"], ["low", "none"]) == 0.5


def test_ordinal_metrics_none_for_non_stage_labels():
    assert metrics.ordinal_mae(["awake"], ["drowsiness"]) is None
    assert metrics.adjacent_accuracy(["awake"], ["drowsiness"]) is None


def test_scorecard_includes_ordinal_for_stage_labels():
    stages = ["none", "low", "medium", "high"]
    s = metrics.scorecard(["none", "high"], ["low", "medium"], stages, negative_label="none")
    assert s["ordinal_mae"] == 1.0
    assert s["adjacent_accuracy"] == 1.0
    assert "ordinal-MAE" in metrics.format_scorecard(s)
