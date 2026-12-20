#!/usr/bin/env python3
"""E67：MR ダンパの試験の区間で，予測の誤差が速度の変化 ΔV_k = V_k − V_{k−1} とどれだけ関係するかを，既存の予測（yhat.npy）から集計する
.
  出力 runs_e67/_final/mr_lag_diag.json（md は手で書く）
指標（試験 [2000, 3499)，seed ごと → seed の中央値）
  rmse：試験の RMSE [N]
  r2_dV：誤差 e_k を ΔV_k に 1 次で回帰したときの決定係数（e = β ΔV + c）。1 標本前までの入力しか見ないモデルは，u_k の新しい分 ΔV_k を
         知らないので，粘性の項の分だけ e と ΔV の相関が出ると見込む
  beta：その傾き [N/(cm/s)]
  share_top10：|ΔV| の上位 10% の標本が誤差の 2 乗和に占める割合
  r2_innov，beta_innov：誤差を速度の新しい分（学習の区間で当てた 4 次の自己回帰の残差。過去 4 標本から予測できない V_k の分）に回帰した
    決定係数と傾き [N/(cm/s)]。u_{k−1} までしか見ないモデルは，この分を出力に反映できない
"""
import glob
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R67 = ROOT / "runs_e67"
d = np.load(ROOT / "data" / "mrdamper" / "data.npz"); V, F = d["V"].astype(float), d["F"].astype(float)
T0 = 2000
dV = np.r_[0.0, np.diff(V)]
# 速度の「新しい分」：学習の区間 [0, 2000) で当てた 4 次の自己回帰（V_{k−1..k−4} から V_k を予測）の試験の区間での残差
P_AR = 4
_X = np.c_[[V[:T0][P_AR - i - 1:T0 - i - 1] for i in range(P_AR)]].T
_c, *_ = np.linalg.lstsq(np.c_[_X, np.ones(len(_X))], V[P_AR:T0], rcond=None)
_Xt = np.c_[[V[T0 - i - 1:len(V) - i - 1] for i in range(P_AR)]].T
INNOV = np.r_[np.zeros(T0), V[T0:] - np.c_[_Xt, np.ones(len(_Xt))] @ _c]


def metrics(yh):
    yh = np.asarray(yh, float).reshape(-1)
    if len(yh) != len(V) or not np.all(np.isfinite(yh)):
        return None
    e = (yh - F)[T0:]; x = dV[T0:]
    A = np.c_[x, np.ones_like(x)]
    coef, *_ = np.linalg.lstsq(A, e, rcond=None)
    r = e - A @ coef
    r2 = 1 - (r @ r) / ((e - e.mean()) @ (e - e.mean()))
    top = np.abs(x) >= np.quantile(np.abs(x), 0.9)
    xi = INNOV[T0:]; Ai = np.c_[xi, np.ones_like(xi)]
    ci, *_ = np.linalg.lstsq(Ai, e, rcond=None); ri = e - Ai @ ci
    r2i = 1 - (ri @ ri) / ((e - e.mean()) @ (e - e.mean()))
    return {"rmse": float(np.sqrt(np.mean(e**2))), "r2_dV": float(r2), "beta": float(coef[0]),
            "r2_innov": float(r2i), "beta_innov": float(ci[0]),
            "share_top10": float((e[top]**2).sum() / (e**2).sum()),
            "corr_absE_absdV": float(np.corrcoef(np.abs(e), np.abs(x))[0, 1])}


def model_dirs():
    out = {}
    for f in sorted((R67 / "_mr_closed").glob("*_val/res_*_s0.json")) + sorted((R67 / "_mr_closed").glob("subnet_lbfgs/res_*_s0.json")):
        j = json.loads(f.read_text())
        run = Path(j["run"]); run = run if run.is_absolute() else ROOT / run
        out[f.parent.name] = (j["cls"], run.parent)
    return out


def main():
    res = {"ref": {"dV_std": float(dV[T0:].std()), "V_std": float(V[T0:].std()), "F_std": float(F[T0:].std()),
                   "innov_std": float(INNOV[T0:].std()), "ar_order": P_AR}, "models": {}}
    for key, (cls, cdir) in model_dirs().items():
        rows = []
        for s in sorted(cdir.glob("s*")):
            p = s / "yhat.npy"
            if p.exists():
                m = metrics(np.load(p))
                if m:
                    rows.append({"seed": s.name, **m})
        if not rows:
            continue
        med = {k: st.median(r[k] for r in rows) for k in rows[0] if k != "seed"}
        res["models"][key] = {"cls": cls, "cond": cdir.name, "n": len(rows), "median": med, "rows": rows}
        print(f"{key:15s} {cls:12s} n={len(rows):2d} rmse {med['rmse']:.3f} r2_dV {med['r2_dV']:.3f} beta {med['beta']:.3f} "
              f"top10 {med['share_top10']:.3f} r2_innov {med['r2_innov']:.4f} beta_innov {med['beta_innov']:.2f}")
    (R67 / "_final" / "mr_lag_diag.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
