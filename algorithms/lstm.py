"""LSTM によるアルゴリズム実装。時系列窓を入力に取る。

## 他の2つと違う点: 入力が3次元

SVM や Random Forest は1フレーム1行で判定するが、LSTM は時系列窓 (window, 特徴量) を
取る。窓の長さは build() が返すインスタンスの window 属性で宣言し、学習側
(training/pipeline.py) がそれを見て各行を「その行で終わる window 行」へ広げてから渡す。
その値は model.pkl にも同梱され、アプリ側 (classifier/ml_based.py) が同じ形で推論する。

1ファイル=1アルゴリズムなので、入力の契約もこのファイルが持つ。ノートブック側に
窓長の設定を増やさずに済む（ALGO を切り替えるだけで入力の形も一緒に切り替わる）。

## WINDOW を 90 にした理由

眠気の手がかりは本質的に時系列量で、PERCLOS は既定で30秒窓、瞬きの延長は1秒級を見る
（本体の config/default.yaml）。一方で窓を長くするほど (N, window, 特徴量) のメモリが
線形に増え、1サンプルあたりの計算も増える。30fps で3秒ぶんにあたる90を初期値にした。
瞬き・あくびのような数秒の事象は捉えられ、PERCLOS のような30秒級はまだ捉えられない
長さなので、実データで詰める前提の暫定値。

## 前処理: ロバストスケーリングを内側に持つ

特徴量は bpm(数十) と blendshape(0..1) が同居するのでスケールが桁で違う。勾配で学習する
以上スケーリングは必須。svm.py と同じ理由で中央値・IQR を使い、あくび等の極端値に
スケールを引かれないようにする。sklearn の Pipeline は3次元入力を通せないので、
このクラスの内側に持たせる（学習時に決めた統計量がそのまま model.pkl に載る）。

## クラス不均衡

平常時(none)が多数派になるので、svm.py / randomforest.py の class_weight="balanced" と
揃えて、損失にクラス頻度の逆数の重みを掛ける。

## model.pkl への載せ方: クラスを漬け込まない

pickle はオブジェクトを「クラスのモジュールパス」で記録するので、このクラスをそのまま
model.pkl に入れると、アプリ側で読むときに algorithms/ を import できず復元できない
（ModuleNotFoundError: No module named 'algorithms'）。SVM や Random Forest は
scikit-learn のクラスなので両側にあるが、自作クラスはそうはいかない。

そこで to_artifact() で素のデータに落とす。中身はネットワークを TorchScript にした
バイト列と、スケーラの統計量とクラス名だけ。training/artifact.py が保存時にこれを呼ぶ。
重みだけ渡してアプリ側で組み直す手もあるが、それだと同じアーキテクチャの定義が両
リポジトリに重複し、片方だけ変えたときに静かにズレる。TorchScript なら構造ごと入るので、
ここを変えてもアプリ側は何もしなくてよい。
"""

from __future__ import annotations

import io

import numpy as np
import torch
from torch import nn

WINDOW = 90  # 入力窓の長さ[フレーム]。30fps で約3秒。
HIDDEN_SIZE = 32
NUM_LAYERS = 2
EPOCHS = 10
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
SEED = 0
# IQR が 0 の列（欠損フラグのように片側へ寄った 0/1 列）でスケールを 1 に落とす下限。
_MIN_SCALE = 1e-6


class _LSTMNet(nn.Module):
    """窓を受け取り、最後の時刻の隠れ状態からクラスを出す。"""

    def __init__(self, input_size: int, num_classes: int) -> None:
        super().__init__()
        self.lstm = nn.LSTM(input_size, HIDDEN_SIZE, NUM_LAYERS, batch_first=True)
        self.fc = nn.Linear(HIDDEN_SIZE, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, _ = self.lstm(x)
        return self.fc(output[:, -1, :])


class LSTMClassifier:
    """scikit-learn 互換の最小インターフェース (.fit / .predict / .predict_proba)。

    training/pipeline.py が呼ぶのはこの3つと classes_ だけなので、BaseEstimator は継がない。
    """

    def __init__(self, window: int = WINDOW) -> None:
        self.window = int(window)
        self.classes_: list[str] = []
        self._net: _LSTMNet | None = None
        self._center = np.zeros(0, dtype=np.float32)
        self._scale = np.ones(0, dtype=np.float32)

    def fit(self, x, y):
        features = self._check(x)
        labels = np.asarray(y, dtype=str).ravel()
        if labels.size != features.shape[0]:
            raise ValueError(f"X と y の件数が違います: {features.shape[0]} と {labels.size}")

        self.classes_ = sorted(set(labels.tolist()))
        encoded = np.array([self.classes_.index(v) for v in labels], dtype=np.int64)
        self._fit_scaler(features)

        torch.manual_seed(SEED)
        self._net = _LSTMNet(features.shape[2], len(self.classes_))
        self._train(self._scaled(features), encoded)
        return self

    def to_artifact(self) -> dict:
        """model.pkl に載せる素のデータ。このクラス自体は漬け込まない。

        アプリ側 (alertness-recognition の classifier/sequence_model.py) が同じ鍵を読む。
        kind は「素のデータで書かれた時系列モデル」であることの印。
        """
        if self._net is None:
            raise RuntimeError("fit していないモデルは書き出せません。")
        buffer = io.BytesIO()
        torch.jit.save(torch.jit.script(self._net.eval()), buffer)
        return {
            "kind": "lstm",
            "window": self.window,
            "classes": list(self.classes_),
            "center": self._center,
            "scale": self._scale,
            "torchscript": buffer.getvalue(),
        }

    def predict(self, x):
        probabilities = self.predict_proba(x)
        return np.array([self.classes_[i] for i in probabilities.argmax(axis=1)])

    def predict_proba(self, x) -> np.ndarray:
        if self._net is None:
            raise RuntimeError("fit していないモデルで predict は呼べません。")
        features = self._scaled(self._check(x))
        self._net.eval()
        with torch.no_grad():
            logits = self._net(torch.from_numpy(features))
            return torch.softmax(logits, dim=1).numpy()

    def _check(self, x) -> np.ndarray:
        features = np.asarray(x, dtype=np.float32)
        if features.ndim != 3:
            raise ValueError(
                f"LSTM は (件数, 窓, 特徴量) の3次元入力を取ります。渡されたのは {features.shape}。"
                " window 属性を学習側が見ているか確認。"
            )
        return features

    def _fit_scaler(self, features: np.ndarray) -> None:
        # 窓と件数をまとめて特徴量ごとの統計量を出す。窓の位置で分布は変わらない前提。
        flat = features.reshape(-1, features.shape[2])
        self._center = np.median(flat, axis=0).astype(np.float32)
        spread = np.subtract(*np.percentile(flat, [75, 25], axis=0)).astype(np.float32)
        self._scale = np.where(spread < _MIN_SCALE, 1.0, spread).astype(np.float32)

    def _scaled(self, features: np.ndarray) -> np.ndarray:
        return ((features - self._center) / self._scale).astype(np.float32)

    def _weights(self, encoded: np.ndarray) -> torch.Tensor:
        # クラス頻度の逆数。多数派(none)に引っ張られて全部 none と答えるのを防ぐ。
        counts = np.bincount(encoded, minlength=len(self.classes_)).astype(np.float32)
        inverse = np.where(counts > 0, encoded.size / np.maximum(counts, 1), 0.0)
        return torch.from_numpy((inverse / inverse.sum() * len(self.classes_)).astype(np.float32))

    def _train(self, features: np.ndarray, encoded: np.ndarray) -> None:
        assert self._net is not None
        dataset = torch.utils.data.TensorDataset(
            torch.from_numpy(features), torch.from_numpy(encoded)
        )
        loader = torch.utils.data.DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
        criterion = nn.CrossEntropyLoss(weight=self._weights(encoded))
        optimizer = torch.optim.Adam(self._net.parameters(), lr=LEARNING_RATE)

        self._net.train()
        for _ in range(EPOCHS):
            for batch_x, batch_y in loader:
                optimizer.zero_grad()
                loss = criterion(self._net(batch_x), batch_y)
                loss.backward()
                optimizer.step()


def build():
    return LSTMClassifier()
