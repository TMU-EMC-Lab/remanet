#!/usr/bin/env python3
"""SSNN（gR-SS-NN 型の比較相手）の初期値にする線形モデルを，学習データだけで当てはめる.

文献の強い手法（gR-SS-NN，NL-LFR）は，最良線形近似（BLA）から始めて非線形の部分を学習する。学習データを減らした
データセット（周期の途中で切れる）でも同じ手順で作れるよう，周波数領域ではなく時間領域で当てはめる。
  1. ARX（次数 n）を最小二乗で解く
  2. 出力誤差（シミュレーション誤差）で伝達関数の係数と記録ごとの初期状態を詰める（scipy の least_squares）
  3. 状態空間に直し，学習データでの状態の共分散が単位行列になるように座標を変える（NN の入力のスケールをそろえる）
正規化（train.py の Normalizer と同じ）した単位で書き出す：data/<データ>/linear_init_n<n>.json

  .venv/bin/python scripts/fit_linear_init.py --data boucwen_v1_1p [--n-x 3]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import lfilter, lfiltic, tf2ss

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from oscsysid.data import load_dataset  # noqa: E402
from oscsysid.train import Normalizer  # noqa: E402

SKIP = 1000  # 共分散を取るときに除く立ち上がりの点数


def records(u, y):
    """NaN で埋めた後ろを除いた (u, y) の組の一覧（1 入力 1 出力）."""
    out = []
    for ur, yr in zip(u[..., 0], y[..., 0]):
        m = np.isfinite(ur) & np.isfinite(yr)
        out.append((ur[m], yr[m]))
    return out


def arx(recs, n):
    rows, rhs = [], []
    for u, y in recs:
        for k in range(n, len(y)):
            rows.append(np.r_[-y[k - n:k][::-1], u[k - n:k + 1][::-1]])
            rhs.append(y[k])
    th = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)[0]
    return np.r_[1.0, th[:n]], th[n:]                            # a（a0 = 1），b（b0..bn）


def stabilize(a):
    r = np.roots(a)
    r = np.where(np.abs(r) >= 0.999, 0.995 / np.abs(r) * r, r)   # 単位円の外の極は内側に映す
    return np.real(np.poly(r))


def oe(recs, a, b, n):
    """出力誤差で (a1..an, b0..bn, 各記録の初期状態) を当てはめる."""
    R = len(recs)

    def unpack(th):
        return np.r_[1.0, th[:n]], th[n:2 * n + 1], th[2 * n + 1:].reshape(R, n)

    def res(th):
        a_, b_, zi = unpack(th)
        return np.concatenate([lfilter(b_, a_, u, zi=z)[0] - y for (u, y), z in zip(recs, zi)])

    zi0 = np.zeros((R, n))
    for i, (u, y) in enumerate(recs):                            # 最初の n 点に合うように初期状態を置く
        zi0[i] = lfiltic(b, a, y[:n][::-1], u[:n][::-1]) if len(y) > n else 0.0
    sol = least_squares(res, np.r_[a[1:], b, zi0.ravel()], method="lm", max_nfev=4000)
    a_, b_, _ = unpack(sol.x)
    return a_, b_


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--n-x", type=int, default=3)
    a = ap.parse_args()
    cfg, ds = load_dataset(ROOT / "data", a.data)
    norm = Normalizer(ds["train"]["u"], ds["train"]["y"])
    recs = records(norm.u(ds["train"]["u"]), norm.y(ds["train"]["y"]))
    n = a.n_x
    a0, b0 = arx(recs, n)
    a0 = stabilize(a0)
    a1, b1 = oe(recs, a0, b0, n)
    if np.abs(np.roots(a1)).max() >= 1.0:
        print("出力誤差の結果が不安定なので ARX を使う"); a1, b1 = a0, b0
    A, B, C, D = tf2ss(b1, a1)                                   # x_{k+1} = A x + B u，y = C x + D u
    # 学習データで状態を回し，共分散 P = L Lᵀ で x' = L⁻¹ x に変える
    xs = []
    for u, _ in recs:
        x = np.zeros(n); X = np.empty((len(u), n))
        for k in range(len(u)):
            X[k] = x; x = A @ x + B[:, 0] * u[k]
        xs.append(X[SKIP:] if len(u) > 2 * SKIP else X)
    P = np.cov(np.concatenate(xs).T) + 1e-9 * np.eye(n)
    L = np.linalg.cholesky(P); Li = np.linalg.inv(L)
    A, B, C = Li @ A @ L, Li @ B, C @ L

    def sim_rmse(u, y):
        y_sim = lfilter(b1, a1, u)
        return float(np.sqrt(np.mean((y_sim[SKIP:] - y[SKIP:])**2)) * norm.ys[0]) if len(u) > 2 * SKIP else None

    out = {"data": a.data, "n_x": n, "a": a1.tolist(), "b": b1.tolist(), "poles_abs": np.abs(np.roots(a1)).tolist(),
           "A": A.tolist(), "B": B.tolist(), "C": C.tolist(), "D": D.tolist(),
           "train_sim_rmse": [sim_rmse(u, y) for u, y in recs],
           "val_sim_rmse": [sim_rmse(u, y) for u, y in records(norm.u(ds["val"]["u"]), norm.y(ds["val"]["y"]))],
           "note": "正規化した単位（train.py の Normalizer）。sim_rmse は元の単位で，初期状態 0・先頭 1000 点を除く"}
    (ROOT / "data" / a.data / f"linear_init_n{n}.json").write_text(json.dumps(out, indent=1))
    print(a.data, "極の絶対値", np.round(out["poles_abs"], 4), "学習", out["train_sim_rmse"], "検証", out["val_sim_rmse"])


if __name__ == "__main__":
    main()
