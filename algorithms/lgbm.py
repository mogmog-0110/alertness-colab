from lightgbm import LGBMClassifier

def build(**params):
    model = LGBMClassifier(
        n_estimators=300, # 決定木の数
        learning_rate=0.1, # 学習率
        lambda_l1=0.0, # L1正則化係数
        lambda_l2=0.0, # L2正則化係数
        objective="multiclass", # 2値なら"binary"、4値なら"multiclass"
        num_class=4, # 2値なら2、4値なら4
        random_state=42,
        class_weight="balanced", # クラスの自動不均衡補正
        n_jobs=-1 # すべてのCPUコア（論理コア）を利用
    )
    if params:
        model.set_params(**params)
    return model
