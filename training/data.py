"""特徴量CSVの読み込みと、学習用の X / y / groups への変換。

前提は「アプリの特徴量CSVの列」だけ。どのデータセット由来かは問わない。
ラベル無しの行（label が空）は学習・評価から外す。

rPPG のように欠けるのが普通の列は、欠損を 0 で埋めるだけにせず、値があったかを
別の列で渡す。学習で使う列の並びはこの関数の戻り値が正で、そのまま model.pkl に
記録されてアプリの推論に使われる。
"""

from __future__ import annotations

import glob
import os
from collections.abc import Sequence

import numpy as np
import pandas as pd

from .config import CLIP_COLUMN, PRESENT_SUFFIX


def load_frames(data_dir: str) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(data_dir, "**", "*.csv"), recursive=True))
    if not files:
        raise FileNotFoundError(f"{data_dir} に CSV が見つかりません。")
    return pd.concat((pd.read_csv(f) for f in files), ignore_index=True)


def filter_context(df: pd.DataFrame, context: str) -> pd.DataFrame:
    """用途(context)でフレームを絞る。context 列が無ければ該当なし（空）を返す。"""
    if "context" not in df.columns:
        return df.iloc[0:0]
    return df[df["context"].astype(str).str.strip() == context]


def labeled_rows(df: pd.DataFrame, label: str) -> pd.DataFrame:
    """その軸のラベルが付いている行だけを返す。列が無ければ空。

    未アノテは「空文字」と「欠損」の両方で来る。ライブ収録は空文字を書き、取り込みは
    その軸を持たない区間で列ごと空になるので、CSV に読み戻すと欠損になる。片方だけ
    落とすと、軸を1つしか持たないデータセット（UBFC-Phys のストレスだけ、など）で
    他の軸に未アノテ行が残る。それを astype(str) すると欠損のまま、あるいは "nan" と
    いう文字列になり、前者は学習器が NaN で落ち、後者は "nan" という段階を覚えてしまう。
    """
    if label not in df.columns:
        return df.iloc[0:0]
    values = df[label]
    return df[values.notna() & (values.astype(str).str.strip() != "")]


def add_temporal_features(
    df: pd.DataFrame,
    features: Sequence[str],
    window: int,
    clip_col: str = CLIP_COLUMN,
    stats: Sequence[str] = ("mean", "std"),
) -> tuple[pd.DataFrame, list[str]]:
    """各特徴に、クリップ内の時間窓の統計量を列として足す。拡張後の特徴量列名も返す。

    眠気・ストレスの手がかりは本質的に時系列量（PERCLOS＝閉眼の割合、瞬きの頻度、心拍の
    上昇傾向）なので、1フレームだけ見るより窓の統計を渡すと、フラットなモデル（SVM/RF）でも
    時間情報を使える。LSTM のように窓を丸ごと渡さず、統計に畳んで1行に足すので推論も軽い。

    生体信号の列（hr_bpm 等）は大半のフレームで欠損する。窓内に値があればそれで統計を取り
    （min_periods）、全欠損の窓だけ NaN を残す。この NaN は後段の build_xy が 0 で埋めるので、
    時系列特徴を build_xy に通す限り学習器へ NaN は渡らない。生体信号を混ぜたとき時系列特徴で
    NaN が出て SVM が落ちるのは、この経路を通さず生の NaN を渡していたのが原因。

    窓はクリップ（session_id）の境界を跨がない。跨ぐと別の録画の値が混ざる。
    """
    if window <= 1:
        return df, list(features)
    present = [c for c in features if c in df.columns]
    keys = df[clip_col] if clip_col in df.columns else pd.Series(0, index=df.index)
    numeric = df[present].apply(pd.to_numeric, errors="coerce")
    grouped = numeric.groupby(keys, sort=False)

    added = [df]
    new_features = list(features)
    for stat in stats:
        if stat == "mean":
            rolled = grouped.transform(lambda s: s.rolling(window, min_periods=1).mean())
        elif stat == "std":
            rolled = grouped.transform(lambda s: s.rolling(window, min_periods=2).std())
        elif stat == "delta":
            rolled = grouped.transform(lambda s, w=window: s - s.shift(w - 1))
        else:
            raise ValueError(f"未知の時系列統計 '{stat}'。mean/std/delta のいずれか。")
        rolled = rolled.rename(columns={c: f"{c}__{stat}{window}" for c in present})
        added.append(rolled)
        new_features.extend(rolled.columns)
    return pd.concat(added, axis=1), new_features


def build_xy(
    df: pd.DataFrame,
    features: Sequence[str],
    label: str,
    group: str,
    optional: Sequence[str] = (),
) -> tuple[pd.DataFrame, pd.Series, pd.Series | None, list[str]]:
    if label not in df.columns:
        raise KeyError(f"ラベル列 '{label}' がCSVにありません。")

    labeled = labeled_rows(df, label).copy()
    if labeled.empty:
        raise ValueError(f"'{label}' のラベルが付いた行が1件もありません。")

    missing = [c for c in features if c not in labeled.columns]
    if missing:
        raise KeyError(f"特徴量列がCSVにありません: {missing}")
    x = labeled[list(features)].apply(pd.to_numeric, errors="coerce")
    # 欠けるのが普通の列は「欠けていた」こと自体を特徴にする。0 で埋めるだけだと
    # 心拍0bpm のような実在しない値を学習してしまう。
    for name in optional:
        if name in x.columns:
            x[name + PRESENT_SUFFIX] = x[name].notna().astype(float)
    x = x.fillna(0.0)

    y = labeled[label].astype(str)
    groups = labeled[group].astype(str) if group in labeled.columns else None
    return x, y, groups, list(x.columns)


def rest_center(
    df: pd.DataFrame, cols: Sequence[str], group: str, label: str, basis: str
) -> pd.DataFrame:
    """各特徴量を、その被験者の安静時の値からの差にする（個人差の吸収）。

    ストレスや眠気の絶対値には大きな個人差がある（安静時心拍が 58bpm の人と 103bpm の人、
    もともと眉間にしわがある人とない人）。同じしきい値を全員に当てると、被験者をまたいだ
    途端に精度が崩れる。そこで各被験者について label==basis（=安静。ストレスなら none）の
    行の中央値を引き、「その人の平常からどれだけ離れたか」に揃える。

    これは推論側の安静キャリブレーションと同じ意味（起動時の安静姿勢を基準に相対化する）。
    テスト被験者も自分の安静行で中心化するが、リークではない: 実運用でも各人がキャリブする。
    basis の行を持たない被験者・列はそのまま（引くものが無いので中心化しない）。
    """
    if group not in df.columns or label not in df.columns:
        return df
    present = [c for c in cols if c in df.columns]
    out = df.copy()
    numeric = out[present].apply(pd.to_numeric, errors="coerce")
    for _, rows in out.groupby(group):
        rest = rows[rows[label].astype(str).str.strip() == basis]
        if rest.empty:
            continue
        baseline = numeric.loc[rest.index].median()
        out.loc[rows.index, present] = numeric.loc[rows.index] - baseline
    return out


def _run_starts(clips: Sequence | None, count: int) -> np.ndarray:
    """各行について、同じクリップの連続区間の先頭行の位置を返す。

    値そのものではなく「連続した並び」で区切る。同じ session_id が離れた場所に現れた
    場合でも、間を跨いだ窓を作らない方に倒すため（跨ぐと存在しない時間の繋がりを学習する）。
    """
    if clips is None or count == 0:
        return np.zeros(count, dtype=int)
    values = pd.Series(clips).astype(str).to_numpy()
    changed = np.concatenate(([True], values[1:] != values[:-1]))
    boundaries = np.flatnonzero(changed)
    lengths = np.diff(np.concatenate((boundaries, [count])))
    return np.repeat(boundaries, lengths)


def to_windows(matrix: np.ndarray, clips: Sequence | None, window: int) -> np.ndarray:
    """各行を「その行で終わる window 行」に広げる。(N, F) → (N, window, F)。

    1行が1サンプルという対応は変わらないので、ラベル・被験者・分割はそのまま使える。
    クリップの先頭では手前の行が無いので、先頭行を複製して詰める。アプリ側
    (MLClassifier._sequence) が履歴不足のときにする埋め方と同じにしてある。

    メモリは window 倍に増えるので float32 で持つ。学習の入力としては十分な精度で、
    倍精度のままだと数十万行 × 数十窓で GB 級になる。
    """
    if window <= 1:
        return matrix
    rows = matrix.shape[0]
    offsets = np.arange(window - 1, -1, -1)
    index = np.arange(rows)[:, None] - offsets[None, :]
    return matrix[np.maximum(index, _run_starts(clips, rows)[:, None])].astype(np.float32)
