"""モデル名から同名のハイパーパラメータ探索設定を読み込む。"""

from importlib import import_module

STRATEGY_MEMBERS = {
    "grid": "GRID",
    "optuna": "suggest",
}


def _implemented_strategies(module) -> tuple[str, ...]:
    implemented = []
    if hasattr(module, "GRID"):
        implemented.append("grid")
    if callable(getattr(module, "suggest", None)):
        implemented.append("optuna")
    return tuple(implemented)


def get(name: str):
    module_name = f"{__name__}.{name}"
    try:
        module = import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name != module_name:
            raise
        raise ValueError(
            f"アルゴリズム '{name}' のチューニング設定がありません。"
            f" tuning/{name}.py を tuning/_template.py から作成してください。"
        ) from exc
    if not _implemented_strategies(module):
        raise AttributeError(
            f"tuning/{name}.py には GRID（グリッドサーチ）または "
            "suggest(trial)（Optuna）の少なくとも一方が必要です。"
        )
    return module


def require_strategy(name: str, module, strategy: str) -> None:
    """既知の探索戦略がモデル設定に実装されていることを確認する。"""
    member = STRATEGY_MEMBERS[strategy]
    implemented = (
        hasattr(module, member) if strategy == "grid" else callable(getattr(module, member, None))
    )
    if implemented:
        return
    implementation = "GRID" if strategy == "grid" else "suggest(trial)"
    raise NotImplementedError(
        f"アルゴリズム '{name}' では探索戦略 '{strategy}' が未実装です。"
        f" この戦略で実行するには tuning/{name}.py に {implementation} を実装してください。"
    )
