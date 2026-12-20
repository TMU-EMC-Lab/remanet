#!/usr/bin/env python3
"""E67：フィードバックのない等価回路の型（oscsysid/kirch.py の KirchPassivePort）の保証の確かめ（12-07，評価だけ）.

乱数のパラメータで 1 標本の不等式 ΔH − s(y − y0)Δq ≤ 0 の破れを数える。条件は scripts/e67_pi_nonneg_check.py の random と同じ
（入力・重みの引き直し方・しきい値はその台本の関数と定数をそのまま使う）：
  パラメータ：既定の値に N(0, (0.5·scale)²) を足す。scale = 1, 3, 10。型ごと・scale ごとに n（既定 200）モデル
  入力：周期 256 点のランダムな位相の multisine（正規化，RMS 3 と 10 の 2 行），静止（全状態 0）から 10 周期
  型：粘性なし・あり（viscous）× play の数 n_play 6・48（探索の格子の両端），緩和の枝は 2 本
  量：v_k = H(x_{k+1}) − H(x_k) − s(y_k − y0)Δq_k（H = model.energy，Δq_k = q_{k+1} − q_k）
  破れ：v_k > 1e-9 × max(|H_k|, |H_{k+1}|, |供給_k|, 1e-300)（RemaNet と PI 型の振動子の試験と同じ相対のしきい値）
    参考に，PI 型のポートの試験と同じ尺度 max(|ΔH|, |供給|) での相対の値の最大と数（*_strict）も残す。こちらは H が大きく
    1 標本の変化が小さい標本で，H の引き算の丸め（ε·H）がそのまま相対の値になる
  ほかに H < 0 の標本の数（蓄積関数の非負）
  python scripts/e67_kirch_check.py [random] [--n 200] [-P 16] [--out runs_e67/_kirch/random_check.json]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT))
from e67_pi_nonneg_check import SCALES, TOL_REL, multisine, randomize  # noqa: E402

N_PLAYS = (6, 48)
P_LEN, N_PER, RMS = 256, 10, (3.0, 10.0)


def inputs():
    """(L, 2)：RMS 3 と 10 の multisine（e67_pi_nonneg_check.py の random と同じ列）."""
    return torch.as_tensor(np.stack([multisine(P_LEN, 1 / P_LEN, 0.4, r, N_PER, 7) for r in RMS], 1))


def margins(model, U):
    """1 標本ごとの (v, 尺度, 厳しい尺度, 供給, H, 有限か) の列。U：(L, B)（正規化した速度）。状態は 0 から."""
    x = torch.zeros(U.shape[1], model.n_x, dtype=torch.float64)
    F0 = model.y0.detach()
    rows = []
    with torch.no_grad():
        H0 = model.energy(x)
        for k in range(U.shape[0]):
            u = U[k][:, None]
            y = model.output(x, u)
            x1 = model.step(x, u)
            H1 = model.energy(x1)
            sup = model.sign * (y - F0) * (x1[:, :1] - x[:, :1])
            v = H1 - H0 - sup
            sc = torch.maximum(torch.maximum(H0.abs(), H1.abs()), sup.abs()).clamp_min(1e-300)
            sc2 = torch.maximum((H1 - H0).abs(), sup.abs()).clamp_min(1e-300)
            ok = torch.isfinite(x1).all(1, keepdim=True) & torch.isfinite(y) & torch.isfinite(H1)
            rows.append((v, sc, sc2, sup, H1, ok))
            x = torch.where(ok, x1, x); H0 = torch.where(ok, H1, H0)
    return [torch.cat(t, 1) for t in zip(*rows)]                  # それぞれ (B, L)


def one(job):
    viscous, n_play, scale, idx = job
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    import oscsysid.models  # noqa: F401（models が kirch を登録する。先に読まないと循環の import になる）
    from oscsysid.kirch import KirchPassivePort
    torch.manual_seed(idx)
    model = KirchPassivePort(1, 1, n_play=n_play, n_rel=2, viscous=viscous).double()
    randomize(model, scale, 3_000_003 * SCALES.index(scale) + 7919 * n_play + 2 * idx + int(viscous))
    v, sc, sc2, sup, H, ok = margins(model, inputs())
    ninf = torch.full_like(v, -math.inf)
    r, r2 = torch.where(ok, v / sc, ninf), torch.where(ok, v / sc2, ninf)
    return {"viscous": viscous, "n_play": n_play, "scale": scale, "idx": idx, "viol_rel_max": float(r.max()),
            "n_viol": int((r > TOL_REL).sum()), "viol_rel_max_strict": float(r2.max()), "n_viol_strict": int((r2 > TOL_REL).sum()),
            "n_neg_H": int((ok & (H < 0)).sum()), "n_rows": int(ok.sum()), "finite": bool(ok.all())}


def cmd_random(a):
    jobs = [(vis, npl, sc, i) for vis in (False, True) for npl in N_PLAYS for sc in SCALES for i in range(a.n)]
    t0 = time.time()
    if a.P > 1:
        with Pool(a.P) as pool:
            res = pool.map(one, jobs, chunksize=4)
    else:
        res = [one(j) for j in jobs]
    S = {}
    for r in res:
        key = f"kirch_passive{'_viscous' if r['viscous'] else ''}|n_play {r['n_play']}|scale {r['scale']}"
        d = S.setdefault(key, {"n_models": 0, "n_models_viol": 0, "n_viol": 0, "n_rows": 0, "viol_rel_max": -math.inf, "n_nonfinite": 0,
                               "n_models_viol_strict": 0, "n_viol_strict": 0, "viol_rel_max_strict": -math.inf, "n_neg_H": 0})
        d["n_models"] += 1; d["n_models_viol"] += int(r["n_viol"] > 0); d["n_viol"] += r["n_viol"]; d["n_rows"] += r["n_rows"]
        d["viol_rel_max"] = max(d["viol_rel_max"], r["viol_rel_max"]); d["n_nonfinite"] += int(not r["finite"])
        d["n_models_viol_strict"] += int(r["n_viol_strict"] > 0); d["n_viol_strict"] += r["n_viol_strict"]
        d["viol_rel_max_strict"] = max(d["viol_rel_max_strict"], r["viol_rel_max_strict"]); d["n_neg_H"] += r["n_neg_H"]
    out = Path(a.out)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"tol_rel": TOL_REL, "scales": SCALES, "n_per": a.n, "n_plays": N_PLAYS, "rms": RMS, "time_s": time.time() - t0,
                               "rule": "v = ΔH − s(y − y0)Δq > tol_rel × max(|H_k|, |H_{k+1}|, |供給|)。*_strict は尺度が max(|ΔH|, |供給|)",
                               "summary": S}, indent=1, ensure_ascii=False))
    for k, d in S.items():
        print(k, d, flush=True)
    bad = sum(d["n_viol"] + d["n_neg_H"] + d["n_nonfinite"] for d in S.values())
    print("破れ・負の H・非有限の合計：", bad, flush=True)
    return bad


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="random", choices=["random"])
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("-P", type=int, default=16)
    ap.add_argument("--out", default="runs_e67/_kirch/random_check.json")
    a = ap.parse_args()
    sys.exit(1 if cmd_random(a) else 0)
