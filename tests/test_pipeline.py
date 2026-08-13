"""通常学習とチューニング結果の接続。"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.artifact import load_bundle  # noqa: E402
from training.config import TrainConfig  # noqa: E402
from training.pipeline import run_training  # noqa: E402


class _MajorityModel:
    def fit(self, x, y):
        self.classes_ = sorted(set(y))
        self.answer = pd.Series(list(y)).mode().iloc[0]
        return self

    def predict(self, x):
        return [self.answer] * len(x)


def _config(tmp_path: Path) -> TrainConfig:
    rows = []
    for subject in range(4):
        for sample in range(4):
            rows.append(
                {
                    "subject": f"s{subject}",
                    "feature": float(sample),
                    "label_stress": "none" if sample % 2 == 0 else "high",
                }
            )
    pd.DataFrame(rows).to_csv(tmp_path / "frames.csv", index=False)
    return TrainConfig(
        data_dir=str(tmp_path),
        out_path=str(tmp_path / "model.pkl"),
        targets=("label_stress",),
        features=("feature",),
        optional_features=(),
        rest_basis="",
    )


def test_run_training_applies_tuned_params_and_saves_metadata(tmp_path):
    cfg = _config(tmp_path)
    received = []
    tuning_result = {
        "algorithm": "example",
        "strategy": "grid",
        "targets": {
            "label_stress": {
                "best_params": {"strength": 3},
                "best_score": 0.75,
                "trial_count": 1,
            }
        },
    }

    def build(**params):
        received.append(params)
        return _MajorityModel()

    result = run_training(
        cfg, build, tuning_result=tuning_result, algorithm="example"
    )
    bundle = load_bundle(cfg.out_path)

    assert received == [{"strength": 3}]
    assert result["tuning"] == tuning_result
    assert bundle["tuning"] == tuning_result


def test_run_training_without_tuning_keeps_no_argument_builder(tmp_path):
    cfg = _config(tmp_path)
    calls = []

    def build():
        calls.append(True)
        return _MajorityModel()

    result = run_training(cfg, build)
    bundle = load_bundle(cfg.out_path)

    assert calls == [True]
    assert result["tuning"] is None
    assert "tuning" not in bundle


def test_run_training_rejects_algorithm_mismatch(tmp_path):
    cfg = _config(tmp_path)
    tuning_result = {
        "algorithm": "svm",
        "targets": {"label_stress": {"best_params": {}}},
    }
    with pytest.raises(ValueError, match="svm.*lgbm"):
        run_training(
            cfg,
            lambda **params: _MajorityModel(),
            tuning_result=tuning_result,
            algorithm="lgbm",
        )


def test_run_training_requires_result_for_each_trained_axis(tmp_path):
    cfg = _config(tmp_path)
    tuning_result = {"algorithm": "svm", "targets": {}}
    with pytest.raises(ValueError, match="label_stress"):
        run_training(
            cfg,
            lambda **params: _MajorityModel(),
            tuning_result=tuning_result,
            algorithm="svm",
        )


def test_run_training_does_not_hide_invalid_model_params(tmp_path):
    cfg = _config(tmp_path)
    tuning_result = {
        "algorithm": "example",
        "targets": {"label_stress": {"best_params": {"unknown": 1}}},
    }

    def build(**params):
        raise TypeError(f"invalid params: {sorted(params)}")

    with pytest.raises(TypeError, match="unknown"):
        run_training(
            cfg,
            build,
            tuning_result=tuning_result,
            algorithm="example",
        )
