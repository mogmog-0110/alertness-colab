"""チューニング設定のテンプレート。

このファイルをモデルと同じ名前へコピーする（algorithms/rf.py なら tuning/rf.py）。
使う戦略だけを実装すればよい。グリッドサーチなら GRID、Optunaなら suggest() を
コメント解除して探索空間を定義する。両戦略に対応する場合は両方を実装する。
N_SPLITS は被験者単位の内側CV分割数で、各クラスがこの人数以上の被験者を必要とする。
"""

N_SPLITS = 5

# グリッドサーチを使う場合:
# GRID = {
#     "n_estimators": [100, 200, 300],
# }

# Optunaを使う場合:
# 任意: 良さそうな候補を複数登録できる。キーは下の trial.suggest_*() の名前に合わせる。
# n_trials はこの候補数以上にする（候補も総試行数に含まれる）。
# OPTUNA_ENQUEUED_TRIALS = [
#     {"n_estimators": 200},
#     {"n_estimators": 300},
# ]
#
# def suggest(trial) -> dict:
#     return {
#         "n_estimators": trial.suggest_int("n_estimators", 100, 300, step=50),
#     }
