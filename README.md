# alertness-colab

特徴量CSVから、眠気とよそ見（注意の逸れ）の判定モデル `model.pkl` を作る学習用リポジトリ。
本体（alertness-recognition）とは別物で、`pandas` / `scikit-learn` だけで動く（mediapipe不要）。
Colab で `train.ipynb` を開き、セルを上から実行するのが基本の使い方。

## セットアップ

Colab で `train.ipynb` を開いて、上のセルから順に実行するだけ。最初のセルがリポジトリの取得
（`git clone`）と依存インストールをやる。Colab は .ipynb だけ読み込むので、コード本体を clone
しないと `import` が通らない点に注意（そのセルが面倒を見る）。

ローカルの Jupyter で動かすなら、クローンしたフォルダの中で依存を入れておく。

```bash
pip install -r requirements.txt
```

## 全体の流れ

```
動画 ──[本体repoのingest]──▶ 特徴量CSV ──[このrepo]──▶ model.pkl ──▶ 本体アプリに置く
```

このリポジトリが担うのは真ん中（CSV → model.pkl）だけ。動画は扱わない。

## 使い方

`train.ipynb` を Colab（またはローカルの Jupyter）で開き、セルを上から順に実行する。
コマンドラインは使わない。主に差し替えるのはノート内の `ALGO` と `DATA_DIR`。
必要なら `TUNING` でハイパーパラメータ探索も有効にできる。

### 0. 動画 → CSV（前段。本体repo側）

学習の材料は「特徴量CSV」。これは本体 alertness-recognition が作る。2通り：

- 自前収録：アプリの `collect.bat` で、ラベル付きCSVが `runs/` に溜まる
- 公開データ：`python -m alertness.ingest --manifests <json/フォルダ>` で、動画→CSV

どちらも同じ列のCSVになる。ここ（colab）は、その出来上がったCSVを受け取るだけ。

### 1. CSV を置く

- 置き場所：`sample_data/`（既定）。別フォルダなら、ノートの `DATA_DIR` をそのパスに変える。
- 実データが無くても、`sample_data/` が空ならノートが仮データを自動生成して通し確認できる。
- CSVは「1行 = 1フレーム」。学習が読むのは次の列だけ（他の列は無視される）：

  | 列 | 意味 |
  |---|---|
  | `ear_norm` `mar_rel` `pitch_rel` `yaw_rel` `gaze_off` | 特徴量（幾何。キャリブで個人差を吸収した相対値） |
  | `jawOpen` `eyeBlinkLeft` `eyeBlinkRight` | 特徴量（あくび・瞬き） |
  | `browDown*`(AU4) `eyeSquint*`(AU7) `mouthPress*`(AU24) `mouthFrown*`(AU15) `cheekSquint*`(AU6) `browInnerUp` | 特徴量（表情。ストレスの手がかり） |
  | `hr_bpm` `rppg_quality` `hrv_rmssd` | 特徴量（rPPG。**大半のフレームで空になる**） |

  rPPG の列は信号品質のしきい値を通ったフレームでしか埋まらない（実測で2割ほど）。
  学習では欠損を 0 で埋めるだけにせず `<列名>_present` を自動で足し、「値があったか」も
  特徴として渡す。アプリ側の推論も同じ規約で埋めるので、列の並びは `model.pkl` の
  `features` が唯一の取り決めになる。
  | `label_drowsiness` | 眠気の正解。`none` / `low` / `medium` / `high` |
  | `label_distraction` | よそ見の正解。`none` / `low` / `medium` / `high` |
  | `label_concentration` | 集中の正解。`none` / `low` / `medium` / `high`（任意） |
  | `label_stress` | ストレスの正解。`none` / `low` / `medium` / `high`（任意・生体信号由来） |
  | `subject` | 被験者ID。同じ人が train と test に混ざらないよう分けるのに使う |
  | `context` | 用途タグ（study / driving 等）。用途別にモデルを分けるとき使う（任意） |

  例（一部の列）：

  ```
  subject,ear,mar,pitch_rel,yaw_rel,gaze_off,jawOpen,label_drowsiness,label_distraction
  s01,0.31,0.05,1.2,0.4,0.05,0.11,none,none
  s01,0.18,0.32,14.0,0.3,0.06,0.44,high,none
  ```

### 2. アルゴリズムを選ぶ

ノートの `ALGO` セルを書き換えるだけ。値は `algorithms/` にあるファイル名。

```python
ALGO = 'dummy'   # → algorithms/dummy.py が使われる
```

同梱は配線確認用の `dummy` だけ。実アルゴリズムは各自が足す（下記）。

### 3. アルゴリズムを足す

`algorithms/` に「1ファイル = 1アルゴリズム」で置く。ファイル名がそのまま `ALGO` の値になる。

1. `algorithms/_template.py` をコピーして `algorithms/名前.py` を作る
2. その `build()` に、scikit-learn 互換モデル（`.fit` / `.predict`）を返す処理を書く
3. ノートの `ALGO = '名前'` にして実行

```python
# algorithms/rf.py の例
from sklearn.ensemble import RandomForestClassifier

def build(**params):
    model = RandomForestClassifier(n_estimators=200, random_state=0)
    model.set_params(**params)
    return model
```

`build()` は軸（眠気・よそ見）ごとに呼ばれるので、毎回新しいインスタンスを返すこと。
1ファイルずつ独立して足せるので、同じファイルを取り合わずに分担できる。

### ハイパーパラメータをチューニングする（任意）

ノートの `TUNING` に戦略名を指定すると、通常学習の前にターゲット軸ごとの探索を行う。

```python
TUNING = 'grid'    # ''（探索なし）/ 'grid' / 'optuna'
N_TRIALS = 50      # Optuna の試行数。grid では使わない
```

探索では、通常学習が評価に使う外側テストデータを隔離したまま、外側訓練データだけを
`StratifiedGroupKFold` で被験者単位に分割する。同一被験者のフレームが内側の学習・検証へ
混在しない。評価指標は macro-F1。必要な被験者数や各クラスを持つ被験者数が不足すると、
通常のフレーム単位CVへ切り替えず明示エラーになる。

モデルごとの探索空間は `tuning/モデル名.py` から自動選択される。新しいモデルを対応させる
場合は `tuning/_template.py` を同名ファイルへコピーし、使う戦略に応じてグリッド候補
`GRID` またはOptuna用の `suggest(trial)` を定義する。両方を使うモデルだけ両方を定義すれば
よい。モデル側の `build(**params)` でも `set_params(**params)` を適用できるようにする。
設定ファイルに選択戦略の定義がなければ、その戦略の実装方法を示すエラーになる。`grid` と
`optuna` 以外を指定した場合は、未想定の戦略としてエラーになる。

Optunaでは、既に良さそうだと分かっている候補を設定ファイルの
`OPTUNA_ENQUEUED_TRIALS` に複数登録できる。各候補は `study.enqueue_trial()` により通常の
提案より先に評価される。辞書のキーは `suggest(trial)` 内の `trial.suggest_*()` の名前に
合わせる（返却するモデルパラメータ名とは異なる場合がある）。候補は `N_TRIALS` の総試行数
に含まれるため、`N_TRIALS` は候補数以上にする。定義を省略するか空リストなら初期候補なし。

Pythonから個別に呼ぶ場合、探索結果をそのまま通常学習へ渡せる。

```python
from training.tuning import run_tuning

tuned = run_tuning(cfg, ALGO, strategy='optuna', n_trials=50)
result = run_training(
    cfg,
    lambda **params: algorithms.get(ALGO, **params),
    tuning_result=tuned,
    algorithm=ALGO,
)
```

軸ごとの最良パラメータ、内側CVスコア、戦略は `model.pkl` にも記録される。

### 用途(context)で分ける（任意）

注意逸脱（distraction）の意味は用途で変わる（運転の脇見と自習の脇見は別物）。
ノートの `CONTEXT` に用途名を入れると、注意逸脱はその用途のフレームだけで学習し、
`model_study.pkl` のように用途別のモデルを書き出す。

- `CONTEXT = ''`：全用途をプールして1モデル（既定）
- `CONTEXT = 'study'`：注意逸脱は study のフレームだけで学習

眠気（drowsiness）は用途で意味が変わらないので、`CONTEXT` を指定しても常に全データで
学習する（`training/config.py` の `CONTEXT_FREE_AXES`）。用途を分けるほど1モデルあたりの
データは減るため、データが少ないうちは `CONTEXT=''` で始めるのがよい。

用途別モデルはアプリ側の config で `policy.model_path: models/model_study.pkl` のように
用途に合ったファイルを指すだけで使える。

### 4. 学習してモデルを作る

ノートを上から実行すると、CSV にラベルのある軸それぞれで1モデルを学習し、
軸ごとの採点表（accuracy・混同行列など）を表示して `model.pkl` を書き出す。
軸ごとのモデルと、使った特徴量の列順を1ファイルに同梱する。

`TrainConfig` の主なつまみ（実データで詰めた既定）:

- **`rest_basis='none'`（安静中心化）** — 各特徴量を被験者の安静(none)行からの差にして
  個人差を吸収する。安静時の心拍や表情には大きな個人差があり、絶対値のまま学習すると
  被験者をまたいだ途端に精度が崩れる。推論側のキャリブと対になる（`training/data.py`）。
- **`label_collapse`（段階の束ね方）** — 4段階は信号に対して細かすぎることがある。
  `'binary'`（落ち着き / 上昇）に束ねると、運転支援の「上がっているか否か」に直結し精度も
  上がる。`''`=4段階、`'coarse3'`=none/中/high（`training/labels.py`）。
- **ストレスは EDA ラベルを使う** — target を `label_stress_eda`、`label_collapse='binary'`。
  本体の `relabel_ubfc_eda.py` が EDA から付ける、時間変化を持つラベル。実験プロトコルから
  写した `label_stress` より被験者独立で macro-F1 が明確に高い（本体 docs/annotation-guide 参照）。

### 手法を同じ条件で比べる（被験者独立の交差検証）

`training/crossval.py` の `leave_one_subject_out` が、被験者を1人ずつ抜いて残りで学習し
抜いた人で評価する。同じ人のフレームが学習と評価に混ざらないので、フレーム単位の
ランダム分割で出るような過大評価にならない。SVM・RandomForest・LSTM を同じ関数に通して
比べられる（ノートの比較セル参照）。フレーム単位とクリップ単位（多数決）の両方を出す。

### 5. モデルをアプリ側に置く

- できた `model.pkl` を本体 alertness-recognition の `models/` に置き、config の
  `policy.type: ml` / `model_path` で指す。本体の `MLClassifier` が読んで判定する。
- 成果物には特徴量の列順・窓長(LSTM用)・安静中心化の有無を同梱し、本体はそれに従う。
- ※段階を束ねた model.pkl（予測が calm/elevated 等になる）をアプリで動かすには、
  束ねた段階→Level の対応付けが別途要る。`label_collapse` は model.pkl に記録済み。

## 構成

```
train.ipynb           学習ノート（これを実行する）
make_dummy_data.py    仮データ（合成特徴量CSV）の生成
requirements.txt      pandas / scikit-learn / joblib / numpy
algorithms/           1ファイル=1アルゴリズム（差し替え口）
  __init__.py         名前 → build() を呼ぶローダ
  _template.py        新規アルゴリズムのひな形（コピー元）
  dummy.py            配線確認用（多数派クラスを返すだけ）
tuning/               モデル別の探索空間（algorithms/ と同名で対応）
  _template.py        新規チューニング設定のひな形
  svm.py / lgbm.py    同梱モデルのグリッド・Optuna設定
training/
  config.py           特徴量列・ターゲット列など
  data.py             CSV読み込み → X / y / groups
  splits.py           被験者独立split
  metrics.py          採点（本体 evaluation/metrics と同じ定義）
  artifact.py         model.pkl の保存/読み込み（特徴量列も同梱）
  pipeline.py         読み込み→学習→採点→保存の一連
  tuning.py           外側テストを隔離した被験者単位の探索
```

データ・モデルは `.gitignore` 済み（顔由来の特徴量CSVは個人データ、`*.pkl` は生成物）。
