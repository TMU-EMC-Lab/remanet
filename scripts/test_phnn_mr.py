#!/usr/bin/env python3
"""MR ダンパ向けの pH NN（oscsysid/phnn_mr.py）の性質を，ランダムなパラメータで数値で確かめる（11-05）.

  OSC_THREADS=1 .venv/bin/python scripts/test_phnn_mr.py [--seeds 4] [--timing]

1. phnn_dg_port：x_0 = 0 と x_0 ≠ 0，dt ∈ {0.3, 1.0}，dg_iters ∈ {1, 2, 5}，substeps ∈ {1, 2}，大きな入力でも
     Σ_{k<N} s(y_k − F₀)u_k − (energy(x_N) − energy(x_0)) ≥ −1e-9·Σ|s(y − F₀)u|（離散時間の受動性。置き換えの数も出す）
2. phnn_port（RK4）：同じ量の最小の余裕（連続時間の保証だけなので負になりうる。大きさを見る）
3. 使い回し（output → step）が，使い回しなしの計算と一致するか。step(return_supply=True) の供給が ΔH 以上か
4. パラメータの数（n_x = 3・4）
5. --timing：mrdamper.py と同じ形の学習（float64，16 区間 × 200 点）の 1 反復の時間（CPU）
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from oscsysid.models import MODELS, n_params  # noqa: E402

FAIL = []


def check(name, ok, msg=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  {msg}" if msg else ""), flush=True)
    if not ok:
        FAIL.append(name)


def supply_margin(m, u, x0):
    """(Σ s(y − F₀)u − Δenergy, Σ|s(y − F₀)u|) を x0 から u（B, L, 1）で."""
    x = x0; S = 0.0; A = 0.0
    E0 = m.energy(x)
    for k in range(u.shape[1]):
        y = m.output(x, u[:, k]); x = m.step(x, u[:, k])
        w = m.sign * (y - (m.y0 if m.y0 is not None else 0.0)) * u[:, k]
        S = S + w; A = A + w.abs()
    return (S - (m.energy(x) - E0)), A


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--L", type=int, default=600)
    ap.add_argument("--timing", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OSC_THREADS", "1")))
    torch.set_default_dtype(torch.float64)
    B = 8
    with torch.no_grad():
        for seed in range(a.seeds):
            torch.manual_seed(seed)
            u = torch.randn(B, a.L, 1)
            u[B // 2:] *= 5.0                                     # 大きな入力
            for dt in (0.3, 1.0):
                for it in (1, 2, 5):
                    for S in (1, 2):
                        m = MODELS["phnn_dg_port"](1, 1, n_x=3, dt=dt, dg_iters=it, substeps=S, sign=-1.0, track_reject=True)
                        with torch.no_grad():                     # パラメータを散らして H の非線形を強める
                            for p in m.parameters():
                                p.add_(0.5 * torch.randn_like(p))
                        for x0 in (torch.zeros(B, 3), 0.7 * torch.randn(B, 3)):
                            mg, A = supply_margin(m, u, x0)
                            rel = float((mg / A.clamp_min(1e-300)).min())
                            check(f"dg passivity s{seed} dt{dt} it{it} S{S} x0{'0' if x0.abs().sum() == 0 else 'r'}",
                                  rel >= -1e-9, f"min margin/Σ|w| {rel:.2e}, reject {m.n_reject}/{m.n_checked}")
            m = MODELS["phnn_port"](1, 1, n_x=3, dt=0.3, sign=-1.0)
            mg, A = supply_margin(m, u, torch.zeros(B, 3))
            print(f"info rk4 s{seed}: min margin/Σ|w| {float((mg / A.clamp_min(1e-300)).min()):.2e}（連続時間の保証だけ）")
        # 3. 使い回し
        torch.manual_seed(0)
        m = MODELS["phnn_dg_port"](1, 1, n_x=3, dt=0.3, sign=-1.0)
        x = torch.randn(B, 3); u = torch.randn(B, 1)
        y1 = m.output(x, u); x1 = m.step(x, u)                   # 使い回し
        m._port_cache = None
        x2 = m.step(x, u.clone()); m._port_cache = None; y2 = m.output(x, u.clone())
        check("cache output->step", float((y1 - y2).abs().max() + (x1 - x2).abs().max()) == 0.0)
        m._port_cache = None
        x3, sup = m.step(x, u, return_supply=True)
        dH = m.hamiltonian(x3) - m.hamiltonian(x)
        check("supply >= dH", bool((sup - dH >= -1e-12).all()), f"min {float((sup - dH).min()):.2e}")
    # 4. パラメータの数
    for n_x in (3, 4):
        print(f"info params n_x={n_x}: phnn_port {n_params(MODELS['phnn_port'](1, 1, n_x=n_x))}, "
              f"phnn_dg_port {n_params(MODELS['phnn_dg_port'](1, 1, n_x=n_x))}, phnn(general) {n_params(MODELS['phnn'](1, 1, n_x=n_x))}")
    # 5. 学習の 1 反復の時間
    if a.timing:
        for name in ("phnn_port", "phnn_dg_port"):
            m = MODELS[name](1, 1, n_x=3, dt=0.3, sign=-1.0)
            opt = torch.optim.Adam(m.parameters(), lr=3e-3)
            ub = torch.randn(16, 200, 1); yb = torch.randn(16, 200, 1); x0 = torch.zeros(16, 3)
            ts = []
            for i in range(4):
                t0 = time.time()
                x = x0; ys = []
                for k in range(200):
                    ys.append(m.output(x, ub[:, k])); x = m.step(x, ub[:, k])
                loss = ((torch.stack(ys, 1) - yb)**2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
                ts.append(time.time() - t0)
            with torch.no_grad():
                t0 = time.time(); x = torch.zeros(1, 3)
                for k in range(2000):
                    m.output(x, ub[:1, k % 200]); x = m.step(x, ub[:1, k % 200])
                te = time.time() - t0
            print(f"info timing {name}: Adam 1 反復 {min(ts[1:]):.2f} s（16 × 200），評価 2000 点 {te:.2f} s")
    print("FAILED:" if FAIL else "ALL OK", FAIL)


if __name__ == "__main__":
    main()
