#!/usr/bin/env python3
"""E67：Bouc–Wen 系の試験で，予測の誤差のうち入力の「新しい分」で説明できる割合を，既存の予測から集計する
と同じ考え方。読むだけ。学習も評価もしない）.
  出力 runs_e67/_final/bw_lag_diag.json（md は手で書く）

対象：L-BFGS の後の報告の run（runs_e67/_final/e67_final_tables.json の表 a・b の「後」の行，seed 0〜9）
  ベンチマーク（boucwen_v1_1p）：マルチサイン（test_interp），スイープ正弦波（test_sinesweep）
  記憶の系（boucwen_mem_v1）：内挿（test_interp）
  モデル：SUBNET（y_k は u_{k−1} まで），受動 REN（ren_passive_vel，y_k = q_k + b で u_{k−1} まで），RemaNet と状態空間ネットワーク（u_k を使う）
窓：どのモデルも 50 点目から終わりまで（torch のモデルの予測は [50, L)，SUBNET の 1 周期の予測は [0, L) なので [50, L) に切る）.
入力の新しい分 ι_k：学習の入力（全記録）で当てた p 次の自己回帰（u_{k−1..k−p} と定数から u_k を予測）の試験の入力での残差（p = 4 が主，16 も）.
指標（seed ごと → seed の中央値）
  rmse：窓の RMSE
  r2_innov，beta_innov：誤差 e_k を ι_k と定数に 1 次で回帰した決定係数と傾き（u_{k−1} までのモデルは ι_k を出力に反映できない）
  r2_innov_next：e_k を ι_{k+1} に回帰した決定係数（データの間引きが零位相の FIR なので，未来の入力との相関の目安）
  r2_du：e_k を Δu_k = u_k − u_{k−1} に回帰した決定係数
  gain_pct：ι_k の項を除いたときの RMSE の減り 100 (1 − √(1 − r2_innov))
"""
import json
import statistics as st
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R67 = ROOT / "runs_e67"
K0 = 50
SEEDS = range(10)
TESTS = [("boucwen_v1_1p", "a", "multisine", "test_interp"), ("boucwen_v1_1p", "a", "sinesweep", "test_sinesweep"),
         ("boucwen_mem_v1", "b", "interp", "test_interp")]
PICK = {"RemaNet": "RemaNet", "SUBNET": "SUBNET", "状態空間ネットワーク": "SSNN", "受動 REN": "受動 REN"}


def ar_fit(U, p):
    X, Y = [], []
    for u in U:
        X.append(np.c_[np.stack([u[p - i - 1:len(u) - i - 1] for i in range(p)], 1), np.ones(len(u) - p)]); Y.append(u[p:])
    c, *_ = np.linalg.lstsq(np.concatenate(X), np.concatenate(Y), rcond=None)
    return c


def innov(u, c, p):
    X = np.c_[np.stack([u[p - i - 1:len(u) - i - 1] for i in range(p)], 1), np.ones(len(u) - p)]
    return np.r_[np.zeros(p), u[p:] - X @ c]


def r2(e, *xs):
    A = np.c_[tuple(xs) + (np.ones_like(e),)]
    coef, *_ = np.linalg.lstsq(A, e, rcond=None)
    r = e - A @ coef
    return float(1 - (r @ r) / ((e - e.mean()) @ (e - e.mean()))), coef


def pred(run, test, L):
    """窓 [K0, L) の予測。torch のモデルは <test>_yhat.npy（[K0, L)），SUBNET は yhat_<名前>.npy か yhat_<test>.npy."""
    names = [f"{test}_yhat.npy", f"yhat_{test}.npy"] + (["yhat_multisine.npy"] if test == "test_interp" else []) + \
            (["yhat_sinesweep.npy"] if test == "test_sinesweep" else [])
    for n in names:
        p = run / n
        if p.exists():
            y = np.load(p).reshape(-1)
            if len(y) == L:
                return y[K0:]
            if len(y) == L - K0:
                return y
            raise ValueError(f"{p}：長さ {len(y)}（L = {L}）")
    return None


def main():
    F = json.loads((R67 / "_final" / "e67_final_tables.json").read_text())
    res = {"window_start": K0, "tests": {}}
    for ds, tab, tname, test in TESTS:
        d = np.load(ROOT / "data" / ds / "data.npz")
        u, y = d[f"{test}_u"][0, :, 0].astype(float), d[f"{test}_y"][0, :, 0].astype(float)
        L = len(u)
        Utr = [r[:, 0].astype(float) for r in d["train_u"]]
        out = {"L": L, "u_std": float(u[K0:].std()), "models": {}}
        I = {}
        for p in (4, 16):
            c = ar_fit(Utr, p)
            I[p] = innov(u, c, p)
            out[f"innov_std_p{p}"] = float(I[p][K0:].std())
        du = np.r_[0.0, np.diff(u)]
        for row in F[tab]:
            lab = next((v for k, v in PICK.items() if row["model"].startswith(k)), None)
            if lab is None or row.get("stage") != "後":
                continue
            rows = []
            for s in SEEDS:
                yh = pred(ROOT / row["dir"] / f"s{s}", test, L)
                if yh is None or not np.all(np.isfinite(yh)):
                    continue
                e = yh - y[K0:]
                m = {"seed": s, "rmse": float(np.sqrt(np.mean(e**2)))}
                for p in (4, 16):
                    i0, i1 = I[p][K0:], np.r_[I[p][K0 + 1:], 0.0]
                    a, coef = r2(e, i0)
                    m[f"r2_innov_p{p}"] = a; m[f"beta_innov_p{p}"] = float(coef[0])
                    m[f"r2_innov_next_p{p}"] = r2(e, i1)[0]
                    m[f"gain_pct_p{p}"] = float(100 * (1 - np.sqrt(max(0.0, 1 - a))))
                m["r2_du"] = r2(e, du[K0:])[0]
                rows.append(m)
            if not rows:
                continue
            med = {k: st.median(r[k] for r in rows) for k in rows[0] if k != "seed"}
            out["models"][lab] = {"dir": row["dir"], "n": len(rows), "median": med, "rows": rows}
            print(f"{ds:15s} {tname:10s} {lab:8s} n={len(rows):2d} rmse {med['rmse']:.3e} r2_innov p4 {med['r2_innov_p4']:.4f} "
                  f"p16 {med['r2_innov_p16']:.4f} next p4 {med['r2_innov_next_p4']:.4f} r2_du {med['r2_du']:.4f} gain p4 {med['gain_pct_p4']:.2f}%",
                  flush=True)
        res["tests"][f"{ds}|{tname}"] = out
    (R67 / "_final" / "bw_lag_diag.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
