"""SVM（RBFカーネル）によるアルゴリズム実装。

## 前処理: RobustScaler
特徴量はスケールも分布の裾の重さもバラバラ（training/config.py の DEFAULT_FEATURES が
22列。角度[度]の pitch_rel/yaw_rel、比率の ear_norm、0..1 の blendshape、bpm の hr_bpm が
同居する。加えて mar_rel/jawOpen はあくび等で稀に大きく跳ねる）。SVMは距離ベースなので
スケーリングは必須だが、あくびや横向きなどの極端値はノイズではなくラベルの根拠そのもの
であることが多いため、平均・分散で正規化する StandardScaler より、中央値・IQRを使う
RobustScaler の方が少数の極端値にスケールを引っ張られにくく、値自体も削らずに残せる。

なお欠損フラグ列（<列名>_present、rPPG の3列ぶん）は 0/1 しか取らない。多数派が片側に
寄ると IQR が 0 になるが、その場合 sklearn はスケールを 1 に落とすので素通しになる。
0/1 のフラグとしてはそれで正しい。

## カーネル: RBF
EAR がある閾値を下回ると急に「眠気: high」になる、といった非線形の境界を想定し RBF を
採用。特徴量は25次元（22列 + 欠損フラグ3列）程度、データもさほど大きくない想定なので
計算コストは問題にならない。

## class_weight="balanced"
平常時（none）が多数派になるのはほぼ確実なので、不均衡対策として指定する。

## ハイパーパラメータ
通常学習では下の暫定値を使う。チューニング時は tuning/svm.py の探索空間から選ばれた
Pipeline パラメータ（svc__C など）が build() に渡され、この既定値を上書きする。

build() は軸ごとに呼ばれるので、毎回新しいインスタンスを返す。
"""

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVC

# オフラインでチューニングした結果をここに反映する。
# 実データが揃うまでの暫定値（オーダーだけ合わせた値。要チューニング）。
C = 4.0
GAMMA = "scale"


def build(**params):
    model = Pipeline(
        [
            ("scaler", RobustScaler()),
            (
                "svc",
                SVC(
                    kernel="rbf",
                    C=C,
                    gamma=GAMMA,
                    class_weight="balanced",
                    decision_function_shape="ovr",
                    probability=False,  # 確率が要る運用になったら True に切り替える
                    random_state=0,
                ),
            ),
        ]
    )
    if params:
        model.set_params(**params)
    return model
