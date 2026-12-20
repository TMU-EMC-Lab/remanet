#!/usr/bin/env python3
"""離散勾配版の一般の pH NN（phnn_dg）のエネルギーの収支を，乱数のパラメータ・乱数の入力で数値的に確かめる.

  .venv/bin/python scripts/test_phnn_dg.py

確かめる不等式（1 刻みごと。ȳ_k は離散の collocated 出力，ū_k は刻みの中の入力 (u_k + u_{k+1})/2）：
  H(x_{k+1}) − H(x_k) ≤ h·ȳ_kᵀū_k + tol·max(|H_k|, |H_{k+1}|, 1)
  phnn_dg：ȳ_k と供給 h·ȳ_kᵀū_k は step(..., return_supply=True) が返す値（energy_fix で置き換えた行はその定義）
  PHNN（RK4）：同じ式の ȳ_k = G(x̄)ᵀ∇̄H(x_k, x_{k+1})（x̄ は両端の中点。RK4 の刻みに最も有利な離散の出力）と，
    標本の時刻の出力の台形 ½(y_k + y_{k+1})，y = G(x)ᵀ∇H(x) の 2 通りで測る
パラメータ：PyTorch の既定の初期値（seed ごとに乱数。学習の始まりと同じ分布）の重みを mult 倍（c は除く）。
  4 つの場合：穏やか（mult 1，dt 0.3。不動点反復の縮小の率 ≈ 0.15），散逸が小さい（同じで R を 1/400 倍。ほぼ保存系なので
  反復の打ち切りの誤差が散逸の余裕で隠れない），硬い（mult 1，dt 1.0。縮小が遅い），反復が発散する（mult 1.5，dt 1.0）
dg_iters = 1, 3, 5 と energy_fix の有無で，破れの最大（絶対値と，刻みごとに max(|H_k|, |H_{k+1}|, 1) で割った相対値）と，
相対の破れが tol を超えた刻みの割合，energy_fix で置き換えた割合，十分に反復した解（40 回）との差の最大を表にする。
float64（tol = 1e-12）と float32（tol = 1e-5。丸めの大きさ）。
最後に position 出力（collocated の積分）で ΔH ≤ ½(u_k + u_{k+1})·(y_{k+1} − y_k)（eval_hyst の供給の形）を確かめる。
energy_fix=True で破れが tol を超えたら終了コード 1。
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from oscsysid.models import MODELS, PHNN  # noqa: E402  （models を先に読む：phnn_dg は models の末尾で登録される）

PHNNDG = MODELS["phnn_dg"]
CASES = (("穏やか", 1.0, 0.3, 1.0), ("散逸が小さい", 1.0, 0.3, 0.05), ("硬い", 1.0, 1.0, 1.0), ("反復が発散", 1.5, 1.0, 1.0))


def make(seed, mult, a_mult=1.0, **kw):
    torch.manual_seed(seed)
    m = PHNNDG(1, 1, **kw)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if name != "c":
                p.mul_(mult)
            if name.startswith("A.4."):                          # R = AAᵀ の大きさ（散逸）を a_mult² 倍
                p.mul_(a_mult)
    return m


@torch.no_grad()
def rollout_dg(model, x0, U):
    """U：(B, N + 1, n_u)。返り値：各刻みの ΔH，供給，max(|H_k|, |H_{k+1}|, 1)，x の列."""
    x, dH, sup, mag, xs = x0, [], [], [], [x0]
    for k in range(U.shape[1] - 1):
        E0 = model.energy(x)
        x, s = model.step(x, U[:, k], U[:, k + 1], return_supply=True)
        E1 = model.energy(x)
        dH.append(E1 - E0); sup.append(s); mag.append(torch.clamp(torch.maximum(E0.abs(), E1.abs()), min=1.0)); xs.append(x)
    return torch.cat(dH, 1), torch.cat(sup, 1), torch.cat(mag, 1), torch.stack(xs, 1)


@torch.no_grad()
def rollout_rk4(rk, ref_dg, x0, U):
    """RK4 で回し，ΔH と 2 通りの供給（離散勾配の出力，標本の時刻の出力の台形），max(|H_k|, |H_{k+1}|, 1) を返す."""
    h, n = rk.dt, rk.n_x
    x, dH, s_dg, s_tr, mag = x0, [], [], [], []
    for k in range(U.shape[1] - 1):
        ub = 0.5 * (U[:, k] + U[:, k + 1])
        x1 = rk.step(x, U[:, k], U[:, k + 1])
        dg, H1, xm = ref_dg.disc_grad(x, x1)
        yb = (rk.G(xm).view(-1, n, rk.n_u).transpose(1, 2) @ dg.unsqueeze(-1)).squeeze(-1)
        y0, y1 = rk.output(x, U[:, k]), rk.output(x1, U[:, k + 1])
        H0 = rk.hamiltonian(x)
        dH.append(H1 - H0); s_dg.append(h * (yb * ub).sum(1, keepdim=True))
        mag.append(torch.clamp(torch.maximum(H0.abs(), H1.abs()), min=1.0))
        s_tr.append(h * (0.5 * (y0 + y1) * ub).sum(1, keepdim=True))
        x = x1
    return torch.cat(dH, 1), torch.cat(s_dg, 1), torch.cat(s_tr, 1), torch.cat(mag, 1)


def summarize(v, mag, tol_rel):
    """v：破れ ΔH − 供給，mag：max(|H_k|, |H_{k+1}|, 1)。返り値：(相対の破れの最大，表示の文字列)."""
    fin = torch.isfinite(v) & torch.isfinite(mag)
    vmax = float(v[fin].max()) if fin.any() else float("nan")
    rel = v / mag
    rmax = float(rel[fin].max()) if fin.any() else float("nan")
    over = float(((rel > tol_rel) | ~fin).double().mean()) * 100
    s = f"破れの最大 {vmax: .2e}（相対 {rmax: .1e}），tol 超え {over:5.2f}%"
    return rmax, s + ("" if fin.all() else f"（有限でない {int((~fin).sum())} 刻みを含む）")


def main():
    torch.set_num_threads(1)
    B, N, n_x = 128, 150, 4
    worst_fix, ok_all = 0.0, True
    print(f"x0 ~ N(0, 1)，u ~ N(0, 1)（線形補間），{B} 本 × {N} 刻み，n_x = {n_x}，seed 0・1")
    for dtype, tol_rel in ((torch.float64, 1e-12), (torch.float32, 1e-5)):
        torch.set_default_dtype(dtype)
        for case, mult, dt, am in CASES:
            for seed in (0, 1):
                kw = dict(n_x=n_x, dt=dt, output="collocated", input_interp="linear")
                g = torch.Generator().manual_seed(100 + seed)
                x0 = torch.randn(B, n_x, generator=g, dtype=dtype)
                U = torch.randn(B, N + 1, 1, generator=g, dtype=dtype)
                conv = make(seed, mult, am, dg_iters=40, **kw)
                X_ref = rollout_dg(conv, x0, U)[3]
                tag = f"{str(dtype)[6:]:7s} {case}（mult {mult}，R × {am**2:g}，dt {dt}）seed {seed}"
                for K in (1, 3, 5):
                    for fix in (False, True):
                        m = make(seed, mult, am, dg_iters=K, energy_fix=fix, track_reject=True, **kw)
                        dH, sup, mag, X = rollout_dg(m, x0, U)
                        rmax, s = summarize(dH - sup, mag, tol_rel)
                        d = (X - X_ref).abs()
                        dev = float(d[torch.isfinite(d)].max()) if torch.isfinite(d).any() else float("nan")
                        rej = m.n_reject / max(m.n_checked, 1)
                        print(f"{tag} phnn_dg K={K} fix={int(fix)}：{s}"
                              + (f"，置き換え {rej * 100:5.1f}%" if fix else "") + f"，40 回の解との差の最大 {dev:.1e}")
                        if fix:
                            worst_fix = max(worst_fix, rmax)
                            if not (rmax <= tol_rel):
                                ok_all = False
                rk = PHNN(1, 1, **kw)
                rk.load_state_dict(make(seed, mult, am, **kw).state_dict())
                dH, s_dg, s_tr, mag = rollout_rk4(rk, conv, x0, U)
                for name, sp in (("ȳ = 離散勾配", s_dg), ("台形 ½(y_k + y_{k+1})", s_tr)):
                    print(f"{tag} PHNN（RK4）供給 {name}：{summarize(dH - sp, mag, tol_rel)[1]}")
    # 変位の出力（collocated の積分）：ΔH ≤ ½(u_k + u_{k+1})·(y_{k+1} − y_k) が，eval_hyst の供給の形のままで成り立つか
    torch.set_default_dtype(torch.float64)
    worst, rejs = -float("inf"), []
    for case, mult, dt, am in CASES:
        m = make(0, mult, am, n_x=n_x, dt=dt, output="position", input_interp="linear", dg_iters=3, energy_fix=True,
                 track_reject=True)
        g = torch.Generator().manual_seed(7)
        x = torch.randn(B, m.n_x, generator=g); U = torch.randn(B, N + 1, 1, generator=g)
        with torch.no_grad():
            for k in range(N):
                E0, y0 = m.energy(x), m.output(x, U[:, k])
                x = m.step(x, U[:, k], U[:, k + 1])
                W = 0.5 * (U[:, k] + U[:, k + 1]) * (m.output(x, U[:, k + 1]) - y0)
                E1 = m.energy(x)
                worst = max(worst, float(((E1 - E0 - W) / torch.clamp(torch.maximum(E0.abs(), E1.abs()), min=1.0)).max()))
        rejs.append(f"{case} {m.n_reject / m.n_checked * 100:.1f}%")
    print(f"position 出力（K=3，fix，float64，4 つの場合）：max[ΔH − ½(u_k + u_{{k+1}})·Δy]（相対）= {worst:.2e}，"
          f"置き換え（動かさない刻み）{'，'.join(rejs)}")
    ok_all = ok_all and worst <= 1e-12
    print("energy_fix の相対の破れの最大（全条件）:", f"{worst_fix:.1e}", "→", "OK" if ok_all else "NG")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
