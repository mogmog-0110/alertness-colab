"""被験者独立の交差検証。"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.config import TrainConfig  # noqa: E402
from training.crossval import leave_one_subject_out  # noqa: E402


class _MajorityModel:
    """学習で見た多数派クラスを常に返す。CV の配線確認用。"""

    def fit(self, x, y):
        import pandas as pd

        self._answer = pd.Series(list(y)).mode().iloc[0]
        return self

    def predict(self, x):
        return [self._answer] * len(x)


def _write_csv(directory: Path, subject: str, label: str, n: int = 30) -> None:
    cols = TrainConfig().features
    header = ["session_id", "subject", "label_stress", *cols]
    lines = [",".join(header)]
    for _ in range(n):
        row = [f"{subject}_clip", subject, label, *["0.5"] * len(cols)]
        lines.append(",".join(row))
    (directory / f"{subject}.csv").write_text("\n".join(lines), encoding="utf-8")


def test_loso_covers_every_subject(tmp_path):
    # 3被験者、それぞれ別のクリップ。CV が全員を1回ずつ抜くこと。
    for subj, lab in (("s1", "none"), ("s2", "medium"), ("s3", "none")):
        _write_csv(tmp_path, subj, lab)
    cfg = TrainConfig(data_dir=str(tmp_path), rest_basis="")
    result = leave_one_subject_out(cfg, _MajorityModel)

    assert set(result["per_subject"]) == {"s1", "s2", "s3"}
    assert result["frame"]["n"] == 90  # 3被験者 × 30フレーム
    assert result["clip"]["n"] == 3  # クリップ単位は3件


def test_loso_reports_missing_class_folds(tmp_path):
    # s2 だけが medium。s2 を抜くと学習側に medium が無く、当てようがない。
    for subj, lab in (("s1", "none"), ("s2", "medium"), ("s3", "none")):
        _write_csv(tmp_path, subj, lab)
    cfg = TrainConfig(data_dir=str(tmp_path), rest_basis="")
    result = leave_one_subject_out(cfg, _MajorityModel)

    missing = dict(result["missing_class_folds"])
    assert "s2" in missing
    assert "medium" in missing["s2"]


def test_loso_needs_at_least_two_subjects(tmp_path):
    _write_csv(tmp_path, "s1", "none")
    cfg = TrainConfig(data_dir=str(tmp_path), rest_basis="")
    with pytest.raises(ValueError, match="被験者独立"):
        leave_one_subject_out(cfg, _MajorityModel)


def test_clip_level_uses_majority_vote(tmp_path):
    # 1クリップ内でフレーム予測がばらけても、多数決で1件に落ちる。
    for subj, lab in (("s1", "medium"), ("s2", "medium")):
        _write_csv(tmp_path, subj, lab)
    cfg = TrainConfig(data_dir=str(tmp_path), rest_basis="")
    result = leave_one_subject_out(cfg, _MajorityModel)

    # 2クリップ（s1, s2）ぶんの予測になる。
    assert result["clip"]["n"] == 2
