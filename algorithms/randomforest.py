"""Random Forest によるアルゴリズム実装。

## スケーリングをしない理由
決定木の分割は各特徴を単独のしきい値で切るだけなので、単調変換に不変。SVM と違い
スケーリングは要らない（入れても害はないが、意味が無い）。欠損フラグ列（0/1）も
そのまま扱える。

## max_features="sqrt"
各分割で候補にする特徴を絞り、木どうしの相関を下げる。特徴量が25列（22列 + 欠損
フラグ3列）程度で、うち11列が表情の blendshape と互いに相関が強いので、絞る効果が出る。

## class_weight="balanced"
平常時（none）が多数派になるのはほぼ確実なので、不均衡対策として指定する。

## predict_proba を持つ利点
アプリ側の ml_based.py は predict_proba があれば段階の期待値で 0..1 の重症度をならす
（無ければ段階そのものを使う離散値になる）。RandomForest は既定で確率を持つので、
警告の強さが段階の刻みで飛ばずに滑らかに出る。SVM は probability=True にしない限り
持たないので、この点だけ挙動が違う。

build() は軸ごとに呼ばれるので、毎回新しいインスタンスを返す。
"""

from sklearn.ensemble import RandomForestClassifier

N_ESTIMATORS = 100
RANDOM_STATE = 42


def build():
    return RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        max_features="sqrt",
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
