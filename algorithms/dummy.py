"""配線確認用。学習せず多数派クラスを返すだけ。実データ・実アルゴリズムが無くても通せる。"""

from sklearn.dummy import DummyClassifier


def build(**params):
    model = DummyClassifier(strategy="most_frequent")
    if params:
        """
        ハイパーパラメータチューニングに対応するため、
        paramsが空でない場合はset_paramsを呼ぶ
        """
        model.set_params(**params)
    return model
