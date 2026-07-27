"""学習の設定。特徴量列・ターゲット列などをここで一元管理する。"""

from __future__ import annotations

from dataclasses import dataclass, field

# 欠けている列に付ける「値があったか」フラグの接尾辞。アプリ側の推論も同じ規約に従う。
PRESENT_SUFFIX = "_present"

# クリップ（1本の録画/取り込み）を見分ける列。時系列窓がクリップ境界を跨がないために使う。
# アプリの csv_sink が1ファイル1セッションで書き出す列名と揃える。
CLIP_COLUMN = "session_id"

# アプリ推論時に出せる列だけを既定にする。学習と推論で列がズレると壊れるため。
# 幾何はキャリブで個人差を吸収した相対値を使う。生の値（gaze_x, head_x, pitch など）は
# CSV に入っているが、人と設置環境ごとに原点が違うので既定には入れない（生の pitch/yaw は
# ±180 を跨いで折り返す問題もある）。使うなら基準を決めて相対化した列を足す。
# normalize_version は取り違え防止の目印で特徴ではない。
DEFAULT_FEATURES = (
    # 幾何（目・口・頭部・視線）。gaze_off は水平、gaze_off_y は垂直のズレ。
    # 手元やスマホを見下ろす動きは頭を動かさずに起きるので、pitch_rel では取れない。
    "ear_norm",
    "mar_rel",
    "pitch_rel",
    "yaw_rel",
    "gaze_off",
    "gaze_off_y",
    # 表情・視線の blendshape。MediaPipe が 0..1 に正規化した値で、人によらず尺度が
    # そろっているのでそのまま使える。一部は FACS の AU に対応する:
    # browDown=AU4, browInnerUp=AU1, browOuterUp=AU2, eyeSquint=AU7, cheekSquint=AU6,
    # mouthPress=AU24, mouthFrown=AU15, mouthStretch=AU20, noseSneer=AU9。
    # eyeLook* は視線の向きで、幾何の gaze_off とは別経路の手がかりになる。
    # _neutral（無表情の度合い）は他の値から決まる冗長な列なので入れない。
    "browDownLeft",
    "browDownRight",
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "cheekPuff",
    "cheekSquintLeft",
    "cheekSquintRight",
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "eyeLookDownLeft",
    "eyeLookDownRight",
    "eyeLookInLeft",
    "eyeLookInRight",
    "eyeLookOutLeft",
    "eyeLookOutRight",
    "eyeLookUpLeft",
    "eyeLookUpRight",
    "eyeSquintLeft",
    "eyeSquintRight",
    "eyeWideLeft",
    "eyeWideRight",
    "jawForward",
    "jawLeft",
    "jawOpen",
    "jawRight",
    "mouthClose",
    "mouthDimpleLeft",
    "mouthDimpleRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthFunnel",
    "mouthLeft",
    "mouthLowerDownLeft",
    "mouthLowerDownRight",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthPucker",
    "mouthRight",
    "mouthRollLower",
    "mouthRollUpper",
    "mouthShrugLower",
    "mouthShrugUpper",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthUpperUpLeft",
    "mouthUpperUpRight",
    "noseSneerLeft",
    "noseSneerRight",
    # rPPG（カメラからの心拍）。hr_bpm は品質しきい値を通ればフレームによらず出るので、
    # 欠損の有無がラベルと相関しない。hrv_rmssd は入れない: 良質で安定した窓でしか出ず、
    # その「良質さ」は静止していること＝低ストレスと強く相関する。欠損フラグ hrv_rmssd_present
    # がラベルをほぼ言い当ててしまい、モデルが心拍や表情ではなく「HRVが測れたか」という
    # ショートカットを学習する。hr_bpm が上昇という本物の手がかりを担うので、HRV は外す。
    # rppg_quality は品質そのもので、静止/体動の情報として意味があるので残す。
    # HRV の推定が体動下でも安定するよう改善したら、ここと OPTIONAL_FEATURES に戻す。
    "hr_bpm",
    "rppg_quality",
)

# 欠けるのが普通の列。rPPG は信号品質のしきい値を通らないと値が出ず、実測では
# 全フレームの2割ほどしか埋まらない。0 で埋めるだけだと「心拍0bpm」という実在しない
# 値を学習してしまうので、<列名>_present を足して「欠けていた」ことも特徴として渡す。
OPTIONAL_FEATURES = ("hr_bpm", "rppg_quality")

# 正準ラベルは4軸。軸ごとに1モデルを学習する。CSVに無い軸は自動で飛ばすので、
# 一部の軸しか持たないデータでも該当軸だけ学習できる。
DEFAULT_TARGETS = (
    "label_drowsiness",
    "label_distraction",
    "label_concentration",
    "label_stress",
)

# 用途(context)に依存しない軸。眠気・ストレスは運転でも自習でも意味が変わらないので、
# context を指定しても常に全データで学習する。用途で意味が変わるのは注意逸脱と集中。
CONTEXT_FREE_AXES = ("label_drowsiness", "label_stress")


@dataclass(frozen=True)
class TrainConfig:
    data_dir: str = "sample_data"
    out_path: str = "model.pkl"
    targets: tuple[str, ...] = field(default_factory=lambda: DEFAULT_TARGETS)
    group: str = "subject"  # 被験者独立split に使う列
    features: tuple[str, ...] = field(default_factory=lambda: DEFAULT_FEATURES)
    # 欠損があってよい列。欠けていたかどうかを別の特徴として足す。
    optional_features: tuple[str, ...] = field(default_factory=lambda: OPTIONAL_FEATURES)
    # 空なら全用途をプール。"study" 等にすると用途依存の軸だけその用途で学習する。
    context: str = ""
    context_free_axes: tuple[str, ...] = field(default_factory=lambda: CONTEXT_FREE_AXES)
    test_size: float = 0.3
    seed: int = 0
    # 各特徴量を被験者の安静時からの差にして個人差を吸収する。安静の基準に使うラベル段階。
    # 空なら中心化しない（生の絶対値で学習）。推論側の安静キャリブと対になる規約。
    rest_basis: str = "none"
    # 段階ラベルの束ね方（training/labels.py の名前）。空なら4段階そのまま。
    # "binary"=落ち着き/上昇、"coarse3"=none/中/high。用途に合わせて粒度を変える。
    label_collapse: str = ""
    # 時系列特徴の窓幅[フレーム]。0/1 なら足さない。2以上で各特徴にクリップ内の移動統計
    # （既定は平均と標準偏差）を足し、SVM/RF でも時間情報を使えるようにする。
    temporal_window: int = 0
