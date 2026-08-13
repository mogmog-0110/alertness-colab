"""ハイパーパラメータ探索の設定選択・CV・探索戦略。"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import tuning as tuning_configs  # noqa: E402
from training.config import TrainConfig  # noqa: E402
from training.tuning import _group_cv, run_tuning  # noqa: E402


def _write_tuning_csv(directory: Path, subjects: int = 8) -> TrainConfig:
    rows = []
    for number in range(subjects):
        subject = f"s{number}"
        for sample in range(4):
            rows.append(
                {
                    "subject": subject,
                    "feature": float(number + sample),
                    "label_stress": "none" if sample % 2 == 0 else "high",
                }
            )
    pd.DataFrame(rows).to_csv(directory / "frames.csv", index=False)
    return TrainConfig(
        data_dir=str(directory),
        targets=("label_stress",),
        features=("feature",),
        optional_features=(),
        rest_basis="",
        test_size=0.25,
    )


def test_tuning_config_is_selected_by_algorithm_name():
    assert tuning_configs.get("svm").GRID["svc__C"]


def test_tuning_config_accepts_grid_only(monkeypatch):
    config = SimpleNamespace(GRID={"strength": [1, 2]})
    monkeypatch.setattr(tuning_configs, "import_module", lambda name: config)

    assert tuning_configs.get("grid_only") is config


def test_tuning_config_accepts_optuna_only(monkeypatch):
    config = SimpleNamespace(suggest=lambda trial: {"strength": 1})
    monkeypatch.setattr(tuning_configs, "import_module", lambda name: config)

    assert tuning_configs.get("optuna_only") is config


def test_tuning_config_rejects_file_without_any_strategy(monkeypatch):
    monkeypatch.setattr(tuning_configs, "import_module", lambda name: SimpleNamespace())
    with pytest.raises(AttributeError, match="少なくとも一方"):
        tuning_configs.get("empty")


def test_missing_tuning_config_names_expected_file():
    with pytest.raises(ValueError, match=r"tuning/dummy\.py"):
        tuning_configs.get("dummy")


def test_unknown_strategy_is_rejected_before_loading_data(tmp_path):
    with pytest.raises(ValueError, match="未想定のチューニング戦略"):
        run_tuning(TrainConfig(data_dir=str(tmp_path)), "svm", "random")


def test_grid_strategy_prompts_for_missing_grid(tmp_path, monkeypatch):
    config = tuning_configs.get("svm")
    monkeypatch.delattr(config, "GRID")

    with pytest.raises(NotImplementedError, match=r"未実装.*tuning/svm\.py に GRID"):
        run_tuning(TrainConfig(data_dir=str(tmp_path)), "svm", "grid")


def test_optuna_strategy_prompts_for_missing_suggest(tmp_path, monkeypatch):
    config = tuning_configs.get("svm")
    monkeypatch.delattr(config, "suggest")

    with pytest.raises(
        NotImplementedError, match=r"未実装.*tuning/svm\.py に suggest\(trial\)"
    ):
        run_tuning(TrainConfig(data_dir=str(tmp_path)), "svm", "optuna")


def test_group_cv_never_mixes_subjects():
    y = pd.Series(["none", "high"] * 4)
    groups = pd.Series(["s1", "s1", "s2", "s2", "s3", "s3", "s4", "s4"])
    cv = _group_cv(y, groups, n_splits=2, seed=0)

    for train_idx, valid_idx in cv.split([[0]] * len(y), y, groups):
        assert set(groups.iloc[train_idx]).isdisjoint(set(groups.iloc[valid_idx]))


def test_group_cv_rejects_classes_with_too_few_subjects():
    y = pd.Series(["none", "none", "none", "high"])
    groups = pd.Series(["s1", "s2", "s3", "s1"])
    with pytest.raises(ValueError, match="high=1人"):
        _group_cv(y, groups, n_splits=2, seed=0)


def test_grid_search_returns_axis_result(tmp_path, monkeypatch):
    cfg = _write_tuning_csv(tmp_path)
    config = tuning_configs.get("svm")
    monkeypatch.setattr(config, "N_SPLITS", 2)
    monkeypatch.setattr(config, "GRID", {"svc__C": [1.0], "svc__gamma": ["scale"]})

    result = run_tuning(cfg, "svm", "grid")

    axis = result["targets"]["label_stress"]
    assert result["strategy"] == "grid"
    assert axis["best_params"] == {"svc__C": 1.0, "svc__gamma": "scale"}
    assert axis["trial_count"] == 1
    assert 0.0 <= axis["best_score"] <= 1.0


def test_optuna_search_returns_model_params(tmp_path, monkeypatch):
    pytest.importorskip("optuna")
    cfg = _write_tuning_csv(tmp_path)
    config = tuning_configs.get("svm")
    monkeypatch.setattr(config, "N_SPLITS", 2)

    result = run_tuning(cfg, "svm", "optuna", n_trials=2)

    axis = result["targets"]["label_stress"]
    assert result["strategy"] == "optuna"
    assert set(axis["best_params"]) == {"svc__C", "svc__gamma"}
    assert axis["trial_count"] == 2
    assert axis["enqueued_trial_count"] == 2


def test_optuna_enqueued_trials_are_optional(tmp_path, monkeypatch):
    pytest.importorskip("optuna")
    cfg = _write_tuning_csv(tmp_path)
    config = tuning_configs.get("svm")
    monkeypatch.setattr(config, "N_SPLITS", 2)
    monkeypatch.delattr(config, "OPTUNA_ENQUEUED_TRIALS")

    result = run_tuning(cfg, "svm", "optuna", n_trials=1)

    axis = result["targets"]["label_stress"]
    assert axis["trial_count"] == 1
    assert axis["enqueued_trial_count"] == 0


def test_optuna_requires_enough_trials_for_all_enqueued_candidates(tmp_path, monkeypatch):
    pytest.importorskip("optuna")
    cfg = _write_tuning_csv(tmp_path)
    config = tuning_configs.get("svm")
    monkeypatch.setattr(config, "N_SPLITS", 2)

    with pytest.raises(ValueError, match="全候補を評価.*n_trials"):
        run_tuning(cfg, "svm", "optuna", n_trials=1)


def test_optuna_rejects_non_mapping_enqueued_candidate(tmp_path, monkeypatch):
    pytest.importorskip("optuna")
    cfg = _write_tuning_csv(tmp_path)
    config = tuning_configs.get("svm")
    monkeypatch.setattr(config, "N_SPLITS", 2)
    monkeypatch.setattr(config, "OPTUNA_ENQUEUED_TRIALS", [{"C": 4.0}, "bad"])

    with pytest.raises(TypeError, match=r"OPTUNA_ENQUEUED_TRIALS\[1\].*辞書"):
        run_tuning(cfg, "svm", "optuna", n_trials=2)


def test_tuning_uses_only_outer_training_rows(tmp_path, monkeypatch):
    cfg = _write_tuning_csv(tmp_path)
    config = tuning_configs.get("svm")
    monkeypatch.setattr(config, "N_SPLITS", 2)
    observed = {}

    def fake_grid(algorithm, config, x, y, groups, cv):
        observed["rows"] = len(x)
        observed["subjects"] = set(groups)
        return {"svc__C": 1.0}, 0.5, 1

    monkeypatch.setattr("training.tuning._grid_search", fake_grid)
    run_tuning(cfg, "svm", "grid")

    assert observed["rows"] < 8 * 4
    assert len(observed["subjects"]) < 8
