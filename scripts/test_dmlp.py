#!/usr/bin/env python3
"""DMLP（oscsysid/dmlp.py，Luong & Moon 2026 の再実装）の性質を，ランダムなパラメータで数値で確かめる（11-05）.

  OSC_THREADS=1 .venv/bin/python scripts/test_dmlp.py [--seeds 4] [--timing]

1. LMI（論文の式 (22)）の最小固有値 > 0
2. 増分受動性：2 本の軌道（別の初期状態・別の入力）で，すべての N について
     Σ_{k<N} Δy_kᵀΔu_k − (V(Δx_N) − V(Δx_0)) ≥ −1e-9·Σ|ΔyΔu|（V = ΔxᵀPΔx。Δy は端子の出力 s(y − F₀) の差）
3. 0 の軌道との比較（受動性）：x_0 = 0 と x_0 ≠ 0 から Σ s(y − F₀)u − (energy(x_N) − energy(x_0)) ≥ −1e-9·Σ|·|
4. 縮小：入力が同じで初期状態が違う 2 本で V(Δx) が減る
5. パラメータの数（n_x = 4・8），--timing で学習の 1 反復（16 × 200）の時間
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


@torch.no_grad()
def run(m, u, x0):
    """(y_pass = s(y − F₀), 状態の列) を x0 から u（B, L, 1）で."""
    x = x0; ys, xs = [], [x]
    for k in range(u.shape[1]):
        y = m.output(x, u[:, k]); x = m.step(x, u[:, k])
        ys.append(m.sign * (y - (m.y0 if m.y0 is not None else 0.0))); xs.append(x)
    return torch.stack(ys, 1), torch.stack(xs, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--L", type=int, default=600)
    ap.add_argument("--timing", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OSC_THREADS", "1")))
    torch.set_default_dtype(torch.float64)
    B = 8
    for seed in range(a.seeds):
        torch.manual_seed(seed)
        for n_x, ident in ((4, True), (8, True), (4, False)):
            m = MODELS["dmlp"](1, 1, n_x=n_x, width=32, layers=2, sign=-1.0, identity=ident)
            with torch.no_grad():
                for p in m.parameters():
                    p.add_(0.7 * torch.randn_like(p))
                m.d_raw.fill_(float(torch.randn(1)) - 1.0)
            tag = f"s{seed} n{n_x}{'' if ident else ' noid'}"
            check(f"lmi {tag}", m.lmi_min_eig() > 0, f"min eig {m.lmi_min_eig():.3e}")
            u1 = torch.randn(B, a.L, 1); u2 = torch.randn(B, a.L, 1); u1[B // 2:] *= 5.0
            x1 = 0.7 * torch.randn(B, n_x); x2 = 0.7 * torch.randn(B, n_x)
            y1, X1 = run(m, u1, x1); y2, X2 = run(m, u2, x2)
            P = m.explicit()["P"]
            V = lambda X: ((X @ P) * X).sum(-1)
            w = ((y1 - y2) * (u1 - u2)).sum(-1)                   # (B, L)
            S = torch.cumsum(w, 1); A = torch.cumsum(w.abs(), 1)
            dV = V(X1 - X2)[:, 1:] - V(X1 - X2)[:, :1]
            rel = float(((S - dV) / A.clamp_min(1e-300)).min())
            check(f"incremental passivity {tag}", rel >= -1e-9, f"min margin/Σ|Δw| {rel:.2e}")
            for x0 in (torch.zeros(B, n_x), x1):
                y, X = run(m, u1, x0)
                w = (y * u1).sum(-1); S = torch.cumsum(w, 1); A = torch.cumsum(w.abs(), 1)
                dV = m.energy(X[:, 1:].reshape(-1, n_x)).view(B, -1) - m.energy(x0)
                rel = float(((S - dV) / A.clamp_min(1e-300)).min())
                check(f"passivity from {'0' if x0 is not x1 else 'x0'} {tag}", rel >= -1e-9, f"min margin/Σ|w| {rel:.2e}")
            y3, X3 = run(m, u1, x2)                                # 同じ入力・別の初期状態
            Vd = V(X1 - X3)
            big = Vd[:, :-1] > 1e-12 * Vd[:, :1]                  # 丸めの底（V が 0 に落ちた後）は比べない
            ratio = torch.where(big, Vd[:, 1:] / Vd[:, :-1].clamp_min(1e-300), torch.zeros_like(Vd[:, 1:]))
            check(f"contraction {tag}", bool((ratio <= 1 + 1e-12).all()),
                  f"V(Δx) の最大の比 {float(ratio.max()):.4f}，最後/最初 {float((Vd[:, -1] / Vd[:, 0]).max()):.2e}")
    for n_x in (4, 8):
        print(f"info params n_x={n_x}: {n_params(MODELS['dmlp'](1, 1, n_x=n_x))}")
    if a.timing:
        m = MODELS["dmlp"](1, 1, n_x=4, sign=-1.0)
        opt = torch.optim.Adam(m.parameters(), lr=3e-3)
        ub = torch.randn(16, 200, 1); yb = torch.randn(16, 200, 1); x0 = torch.zeros(16, 4)
        ts = []
        for i in range(4):
            t0 = time.time()
            x = x0; ys = []
            for k in range(200):
                ys.append(m.output(x, ub[:, k])); x = m.step(x, ub[:, k])
            loss = ((torch.stack(ys, 1) - yb)**2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            ts.append(time.time() - t0)
        print(f"info timing dmlp: Adam 1 反復 {min(ts[1:]):.2f} s（16 × 200）")
    print("FAILED:" if FAIL else "ALL OK", FAIL)


if __name__ == "__main__":
    main()
