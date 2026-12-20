#!/usr/bin/env python3
"""追加検証：周期入力の 1 周期の仕事を負にする入力を，最適化で探す（推論だけ）.

既存の周期入力の試験（scripts/stress_cycle_work.py，正弦波と multisine の 112 通り）では，順序なしの版も一度も負にならなかった。
そこで入力を変数にして，定常の 1 周期の仕事（正規化）を最小にする入力を探す。受動的な系なら，どの蓄積関数でも定常の 1 周期で
W ≥ 0 なので，W < 0 が見つかればそのモデルはエネルギーを生む（受動的でない）。提案は定理から負にならないはずなので，最適化しても
負にならないことの確認になる。

MR ダンパ（速度 → 力，200 Hz）
  入力：正規化した速度 u（= (V − ū)/σ_V。hystport の供給 s(y_k − F₀)u_k はこの u について）を，基本周期 T の正弦波 K 個の和
    u_k = c·σ(ρ)·Σ_i α_i sin(2π i k/P + φ_i) / max_k|Σ_i …|（P = T/Δt 点，i = 1..K，i/T ≤ 40 Hz）とする。1 周期で零平均。
    最大の速度 |V| = |ū + σ_V u| が実測の最大 15.5 cm/s を超えないように c = (15.5 − |ū|)/σ_V とし，σ(ρ) ∈ (0, 1) で振幅を変える。
    T ∈ {0.5, 1, 2, 4} s（基本周波数 2〜0.25 Hz）
  仕事：W = Σ_k s(y_k − ȳ)u_k（最後の 1 周期，ȳ は周期の平均。Σu = 0 なので §III-E の供給 Σ s(y_k − F₀)u_k と同じ値），
    正規化した W_n = W / Σ_k|s(y_k − ȳ)u_k|（既存の試験と同じ分母）。物理の仕事 [N·cm] は σ_F σ_V Δt を掛けたもの
  探し方：(1) 乱数の探索：multisine（上限 2〜40 Hz）・2 音（基本波＋高い高調波 1 本）・正弦波を T ごとに 96 個ずつ，30 本に同じ入力。
    静止状態（状態 0，SUBNET はエンコーダに物理の 0 の履歴）から，最初の 1 周期は振幅を余弦で上げ，16 s 以上かつ 4 周期以上回す。
    (2) 勾配法：seed ごと・T ごとに乱数の探索の上位 2 個から，α・φ・ρ を Adam で W_n が小さくなる向きに動かす（前の反復の
    周期定常の状態から 1 周期回し，続く 2 周期を通して逆伝播。最後の周期の W_n を損失に）。
    (3) 確かめ：最良の入力を静止状態から既存の試験と同じ手順（stress_cycle_work.run_periodic と同じ止め方：16 s 以上・6 周期以上，
    最後の 2 周期の出力の差 < 1e-7 で止める）で回し直し，定常（出力の差 < 0.05 かつ W_n の 2 周期の差 < 1e-3）の行だけを数える
  対象：順序なし（hystport_n_hyst-4_hyst-free），提案（hystport_n_hyst-4），SUBNET 3000 反復（subnet_deepsi_it3000），各 seed 0〜29
  記録：seed ごとの最小の W_n と W [N·cm]，その入力（T・α・φ・ρ），hystport は確かめの周期で内部変数 j が L > U（a_L,j > a_U,j）の
    状態にいた割合と，内部変数ごとの仕事 W_j = (r/g)Σ_k f̄_j·w_jΔq_k を「L > U の刻み」と「それ以外」に分けたもの，粘性の仕事

  OMP_NUM_THREADS=1 .venv/bin/python scripts/search_negative_work.py mr --kind free --out runs/_passivity_checks_20261022/negwork
  OMP_NUM_THREADS=1 .venv_deepsi/bin/python scripts/search_negative_work.py mr --kind subnet --out ...
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))

MR_CONDS = {"free": "hystport_n_hyst-4_hyst-free", "passive": "hystport_n_hyst-4", "subnet": "subnet_deepsi_it3000",
            # 速度の中心を物理の 0 にして学習し直した版（mrdamper.py --vel-center zero，10-24）。正規化した速度 u の 0 = 物理の 0
            "free_vzero": "hystport_n_hyst-4_hyst-free_vzero", "passive_vzero": "hystport_n_hyst-4_vzero"}
VMAX = 15.5            # cm/s：実測の記録の |V| の最大（15.497）
F_MAX = 40.0           # Hz：入力の成分の上限（既存の試験と同じ）
T_LIST = [0.5, 1.0, 2.0, 4.0]
MIN_SEC, MIN_PER = 16.0, 4           # 乱数の探索：16 s 以上かつ 4 周期以上
VER_MIN_SEC, VER_MIN_PER, VER_MAX_SEC, VER_MAX_PER = 16.0, 6, 64.0, 16   # 確かめ（既存の試験：6〜16 窓 × 4 s）
TOL_STOP, TOL_OK, TOL_DW = 1e-7, 5e-2, 1e-3


# ---------------------------------------------------------------------------------------------------------------- モデル
class HPWrap(nn.Module):
    """hystport：1 標本の (y_k, x_{k+1})."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x, u):
        return self.m._parts(x, u)


class SNWrap(nn.Module):
    """deepSI の SUBNET：1 標本の (y_k = h(x_k), x_{k+1} = f(x_k, u_k))."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x, u):
        return self.net.h(x).reshape(-1, 1), self.net.f(x, u[:, 0])


class Ens:
    """同じ形のモデル（seed 違い）を vmap でまとめて 1 標本進める。x：(S, B, n_x)，u：(S, B, 1)（seed ごと）か (B, 1)（共通）."""

    def __init__(self, wraps):
        from torch.func import functional_call, stack_module_state, vmap
        self.p, self.b = stack_module_state(wraps)
        base = copy.deepcopy(wraps[0]).to("meta")
        f = lambda p, b, x, u: functional_call(base, (p, b), (x, u))
        self.f_sep = vmap(f, in_dims=(0, 0, 0, 0))
        self.f_shared = vmap(f, in_dims=(0, 0, 0, None))
        self.n = len(wraps)

    def __call__(self, x, u):
        return (self.f_sep if u.dim() == 3 else self.f_shared)(self.p, self.b, x, u)


def mr_models(kind, roots, seeds, st):
    """(seed のリスト, run のリスト, 包み（HPWrap/SNWrap）のリスト, 元のモデルのリスト, 初期状態 (S, n_x))."""
    from stress_cycle_work import load_mr_torch, load_subnet
    cond = MR_CONDS[kind]
    got = []
    for s in seeds:
        for r in roots:
            d = Path(r) / "mrdamper" / cond / f"s{s}"
            if (d / "result.json").exists() and ((d / "best.pt").exists() or (d / "best_state.pt").exists()):
                got.append((s, d)); break
        else:
            print("見つからない：", cond, s, flush=True)
    wraps, models, x0s = [], [], []
    for s, d in got:
        if kind == "subnet":
            _, a, net = load_subnet(d)
            net = net.double().eval()
            for p in net.parameters():
                p.requires_grad_(False)
            u0, y0 = -st["um"] / st["us"], -st["ym"] / st["ys"]           # 物理の 0（静止）の履歴（既存の試験と同じ）
            with torch.no_grad():
                x0s.append(net.encoder(torch.full((1, net.nb), u0, dtype=torch.float64), torch.full((1, net.na), y0, dtype=torch.float64))[0])
            wraps.append(SNWrap(net)); models.append(net)
        else:
            _, m = load_mr_torch(d, st)
            for p in m.parameters():
                p.requires_grad_(False)
            x0s.append(torch.zeros(m.n_x, dtype=torch.float64))
            wraps.append(HPWrap(m)); models.append(m)
    return [s for s, _ in got], [str(d) for _, d in got], wraps, models, torch.stack(x0s)


def models_center(models, st):
    """モデルの正規化した速度の 0 に当たる物理の速度 [cm/s]（hystport は load_mr_torch が付ける vel_um，SUBNET は ū）。全 seed で同じこと."""
    c = {float(getattr(m, "vel_um", st["um"])) for m in models}
    assert len(c) == 1, c
    return c.pop()


# ---------------------------------------------------------------------------------------------------------------- 入力
SMIN = 0.0             # 振幅の下限（最大の振幅に対する比）。--min-scale で決める（0 なら下限なし）


def amp_scale(rho):
    """振幅の比 SMIN + (1 − SMIN)σ(ρ) ∈ (SMIN, 1)."""
    return SMIN + (1 - SMIN) * torch.sigmoid(rho)


def rho_of(sc):
    """amp_scale の逆（sc ∈ (SMIN, 1)）."""
    t = min(max((sc - SMIN) / (1 - SMIN), 1e-6), 1 - 1e-6)
    return math.log(t / (1 - t))


def synth(alpha, phi, rho, P, umax):
    """alpha, phi：(..., K)，rho：(...)。1 周期 P 点の入力 (..., P)（零平均，最大 |u| = umax·σ(ρ)）."""
    K = alpha.shape[-1]
    k = torch.arange(P, dtype=torch.float64)
    i = torch.arange(1, K + 1, dtype=torch.float64)
    ang = 2 * math.pi * i[:, None] * k[None, :] / P                       # (K, P)
    shape = (alpha[..., :, None] * torch.sin(ang + phi[..., :, None])).sum(-2)
    return umax * amp_scale(rho)[..., None] * shape / shape.abs().amax(-1, keepdim=True).clamp_min(1e-12)


def random_candidates(n_per_family, T, fs, rng):
    """乱数の探索の候補（α, φ, ρ, 説明）。K = 40 Hz までの高調波の数."""
    P = int(round(T * fs)); K = min(int(F_MAX * T + 1e-9), P // 2 - 1)
    A, PH, R, meta = [], [], [], []
    for fam in ("multisine", "twotone", "sine"):
        for _ in range(n_per_family):
            a = np.zeros(K); ph = rng.uniform(0, 2 * np.pi, K)
            sc = rng.uniform(max(0.05, SMIN + 0.01), 1.0)
            if fam == "multisine":
                f_hi = rng.choice([2.0, 5.0, 10.0, 20.0, 40.0]); kh = max(1, min(K, int(f_hi * T)))
                a[:kh] = np.exp(rng.normal(0, 1, kh)) * (np.arange(1, kh + 1) ** rng.uniform(-1.5, 0.5))
                desc = {"family": fam, "f_hi": float(f_hi)}
            elif fam == "twotone":
                i2 = int(rng.integers(2, K + 1)); ratio = float(np.exp(rng.uniform(np.log(0.02), 0.0)))
                a[0] = 1.0; a[i2 - 1] = ratio
                desc = {"family": fam, "i2": i2, "f2": i2 / T, "ratio": ratio}
            else:
                i1 = int(rng.integers(1, K + 1)); a[i1 - 1] = 1.0
                desc = {"family": fam, "i": i1, "f": i1 / T}
            A.append(a); PH.append(ph); R.append(rho_of(sc)); meta.append({**desc, "scale": sc})
    t = lambda v: torch.as_tensor(np.array(v), dtype=torch.float64)
    return t(A), t(PH), t(R), meta, P, K


# ---------------------------------------------------------------------------------------------------------------- 回し方
def run_periods(ens, x, uper, n_per, ramp=False, keep=2):
    """uper：1 周期の入力 (B, P)（共通）か (S, B, P)（seed ごと）。n_per 周期回し，最後の keep 周期の y（(S, B, keep·P)）と
    最後の状態を返す。ramp なら最初の 1 周期は振幅を余弦で上げる."""
    P = uper.shape[-1]
    env = 0.5 * (1 - torch.cos(math.pi * torch.arange(P, dtype=torch.float64) / P))
    ys = []
    for n in range(n_per):
        uu = uper * env if (ramp and n == 0) else uper
        for k in range(P):
            y, x = ens(x, uu[..., k:k + 1])
            if n >= n_per - keep:
                ys.append(y[..., 0])
    return (torch.stack(ys, -1) if ys else None), x


def cycle_work(y, u, sign):
    """y：(..., P)（最後の 1 周期），u：(..., P)。(W, Σ|w|)."""
    w = sign * (y - y.mean(-1, keepdim=True)) * u
    return w.sum(-1), w.abs().sum(-1)


def rel_diff(y2, P):
    a, b = y2[..., :P], y2[..., P:]
    return (b - a).abs().amax(-1) / (b - b.mean(-1, keepdim=True)).abs().amax(-1).clamp_min(1e-300)


# ---------------------------------------------------------------------------------------------------------------- 確かめ（既存の試験と同じ止め方）
@torch.no_grad()
def verify(ens, x0, uper, P, fs, sign):
    """静止状態から（最初の周期は余弦で上げる），min 周期以上回し，最後の 2 周期の出力の差がすべての行で TOL_STOP 未満なら止める。
    uper：(S, B, P)。返り値：W, A, W_prev, A_prev, rel_diff, 有限か, 周期の数, 最後の 2 周期の y・最後の 2 周期の始まりの状態."""
    k_min = max(VER_MIN_PER, int(math.ceil(VER_MIN_SEC * fs / P)))
    k_max = max(VER_MAX_PER, int(math.ceil(VER_MAX_SEC * fs / P)))
    env = 0.5 * (1 - torch.cos(math.pi * torch.arange(P, dtype=torch.float64) / P))
    x = x0; ys = []; xs_start = []
    n = 0
    while n < k_max:
        uu = uper * env if n == 0 else uper
        xs_start.append(x)
        yy = []
        for k in range(P):
            y, x = ens(x, uu[..., k:k + 1])
            yy.append(y[..., 0])
        ys.append(torch.stack(yy, -1)); ys = ys[-2:]; xs_start = xs_start[-2:]
        n += 1
        if n >= k_min:
            rd = rel_diff(torch.cat(ys, -1), P)
            bad = ~torch.isfinite(rd) | (ys[-1].abs().amax(-1) > 1e8)
            if bool(((rd < TOL_STOP) | bad).all()):
                break
    y2 = torch.cat(ys, -1)
    W, A = cycle_work(y2[..., P:], uper, sign)
    Wp, Ap = cycle_work(y2[..., :P], uper, sign)
    rd = rel_diff(y2, P)
    fin = torch.isfinite(y2).all(-1) & (y2.abs().amax(-1) < 1e6)
    return W, A, Wp, Ap, rd, fin, n, y2, xs_start[-1]


@torch.no_grad()
def decompose_hystport(m, x_start, uper):
    """確かめの最後の周期を 1 本のモデルでたどり，粘性の仕事と内部変数ごとの仕事（L > U の刻みとそれ以外）を出す（正規化した単位で，
    W = Σ s(y_k − F₀)u_k に合わせて (r/g) 倍）。x_start：(B, n_x)，uper：(B, P)."""
    B, P = uper.shape
    g = torch.exp(m.log_g); r = torch.exp(m.log_r)
    w = torch.exp(m.log_w) if m.log_w is not None else torch.ones(m.m, dtype=torch.float64)
    x = x_start
    Wc = torch.zeros(B, dtype=torch.float64); Wj_in = torch.zeros(B, m.m, dtype=torch.float64); Wj_out = torch.zeros_like(Wj_in)
    nLgtU = torch.zeros(B, m.m, dtype=torch.float64); Wsum = torch.zeros(B, dtype=torch.float64)
    for k in range(P):
        u = uper[:, k:k + 1]
        q, z = x[:, :1], x[:, 1:]
        dq = g * u
        z1, slope, dD = m.hyst_path(z, dq * w)
        fj = m.storage_dd(z, z1) * slope + dD                         # (B, m)：割線の力
        feat = torch.cat([u.abs(), z.abs() if m.sym else z], 1)
        c = torch.nn.functional.softplus(m.c_raw + (m.c_net(feat) if m.c_net is not None else 0.0))
        aL, aU = m._a(z)
        lgu = (aL > aU).double()
        pj = (r / g) * fj * (w * dq)                                    # 内部変数 j の仕事（この刻み）
        Wc += ((r / g) * c * dq**2)[:, 0]
        Wj_in += pj * lgu; Wj_out += pj * (1 - lgu); nLgtU += lgu
        y, x = m._parts(x, u)
        Wsum += (m.sign * (y - m.y0) * u)[:, 0]
    return {"W_viscous": Wc, "W_var_LgtU": Wj_in, "W_var_other": Wj_out, "frac_LgtU": nLgtU / P, "W_check": Wsum}


# ---------------------------------------------------------------------------------------------------------------- MR
def part_mr(a):
    from stress_cycle_work import mr_data
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    st = mr_data()
    fs = 1.0 / st["dt"]; sign = st["sign"]
    umax = (VMAX - abs(st["um"])) / st["us"]
    seeds, runs, wraps, models, x0 = mr_models(a.kind, a.roots, range(a.n_seeds), st)
    S = len(seeds)
    ens = Ens(wraps)
    um_m = models_center(models, st)                                      # 物理の速度 V = um_m + σ_V·u
    rng = np.random.default_rng(a.rng_seed)
    res = {"kind": a.kind, "cond": MR_CONDS[a.kind], "seeds": seeds, "runs": runs, "stats": st, "vel_um": um_m, "vmax_cm_s": VMAX, "umax_norm": umax,
           "f_max_hz": F_MAX, "T_list": a.T, "n_per_family": a.n_per_family, "grad_iters": a.iters, "top": a.top, "min_scale": SMIN, "by_T": {}}
    t_all = time.time()
    for T in a.T:
        t0 = time.time()
        A_, PH_, R_, meta, P, K = random_candidates(a.n_per_family, T, fs, rng)
        n_per = max(MIN_PER, int(math.ceil(MIN_SEC / T)))
        B = A_.shape[0]
        with torch.no_grad():
            uper = synth(A_, PH_, R_, P, umax)                            # (B, P)，30 本に共通
            xx = x0[:, None, :].expand(S, B, x0.shape[-1]).clone()
            y2, _ = run_periods(ens, xx, uper, n_per, ramp=True)
            W, Aabs = cycle_work(y2[..., P:], uper, sign)
            Wn = W / Aabs.clamp_min(1e-300)
            rd = rel_diff(y2, P)
            ok = torch.isfinite(Wn) & (rd < TOL_OK)
            Wn_ok = torch.where(ok, Wn, torch.full_like(Wn, float("inf")))
        rs = {"P": P, "K": K, "n_periods_random": n_per, "random": {
            "min_Wn_per_seed": [float(v) for v in Wn_ok.min(1).values], "n_neg_steady": int((ok & (Wn < 0)).sum()),
            "n_steady": int(ok.sum()), "n_total": int(ok.numel()), "time_s": time.time() - t0}}
        print(f"[{a.kind}] T = {T} s（P = {P}，K = {K}）乱数 {B} 個 × {S} 本：W_n の最小 {float(Wn_ok.min()):.4g}，負 {rs['random']['n_neg_steady']}"
              f"/{rs['random']['n_steady']}（定常），{time.time() - t0:.0f} s", flush=True)
        # (2) 勾配法：seed ごとに上位 top 個から
        top = torch.argsort(Wn_ok, dim=1)[:, :a.top]                      # (S, top)
        al = A_[top].clone().requires_grad_(True); ph = PH_[top].clone().requires_grad_(True); rh = R_[top].clone().requires_grad_(True)
        opt = torch.optim.Adam([al, ph, rh], lr=a.lr)
        with torch.no_grad():                                             # 周期定常の近くまで（静止状態から）
            xs = x0[:, None, :].expand(S, a.top, x0.shape[-1]).clone()
            _, xs = run_periods(ens, xs, synth(al, ph, rh, P, umax), n_per, ramp=True, keep=0)
        best_Wn = torch.full((S, a.top), float("inf"), dtype=torch.float64)
        best = [al.detach().clone(), ph.detach().clone(), rh.detach().clone()]
        hist = []
        t1 = time.time()
        for it in range(a.iters):
            with torch.no_grad():
                _, xs = run_periods(ens, xs, synth(al, ph, rh, P, umax), 1, keep=0)
            u_g = synth(al, ph, rh, P, umax)
            y2, x_end = run_periods(ens, xs.detach(), u_g, 2, keep=2)
            Wg, Ag = cycle_work(y2[..., P:], u_g, sign)
            Wn_g = Wg / Ag.clamp_min(1e-300)
            rd_g = rel_diff(y2.detach(), P)
            fin = torch.isfinite(Wn_g)
            loss = torch.where(fin, Wn_g, torch.zeros_like(Wn_g)).sum()
            opt.zero_grad(); loss.backward()
            for p_ in (al, ph, rh):
                if p_.grad is not None:
                    p_.grad.nan_to_num_(0.0)
            with torch.no_grad():
                cand = Wn_g.detach().clone(); cand[~fin | (rd_g > TOL_OK)] = float("inf")
                imp = cand < best_Wn
                best_Wn = torch.where(imp, cand, best_Wn)
                for bb, p_ in zip(best, (al, ph, rh)):
                    bb[imp] = p_.detach()[imp]
            opt.step()
            xs = x_end.detach()
            if it % 10 == 0 or it == a.iters - 1:
                hist.append({"it": it, "min_Wn": float(best_Wn.min()), "median_best_per_seed": float(best_Wn.min(1).values.median())})
                print(f"[{a.kind}] T = {T} s 勾配 {it}：最良の W_n の最小 {float(best_Wn.min()):.4g}，seed ごとの最良の中央値 "
                      f"{float(best_Wn.min(1).values.median()):.4g}，{time.time() - t1:.0f} s", flush=True)
        # (3) 確かめ：勾配法の最良（行ごと）と乱数の探索の最良を，既存の試験と同じ止め方で回し直す
        with torch.no_grad():
            cand_u = torch.cat([synth(*best, P, umax), uper[top]], 1)       # (S, 2·top, P)
            src = ["grad"] * a.top + ["random"] * a.top
            xx = x0[:, None, :].expand(S, cand_u.shape[1], x0.shape[-1]).clone()
            W, Aabs, Wp, Ap, rd, fin, n_ver, y2, x_last = verify(ens, xx, cand_u, P, fs, sign)
            Wn = W / Aabs.clamp_min(1e-300); Wpn = Wp / Ap.clamp_min(1e-300)
            okv = fin & torch.isfinite(Wn) & (rd < TOL_OK) & ((Wn - Wpn).abs() < TOL_DW)
        per_seed = {}
        for i, s in enumerate(seeds):
            rows = []
            for j in range(cand_u.shape[1]):
                src_j = src[j]; jj = j % a.top
                par = (best if src_j == "grad" else [A_[top[i, jj]][None], PH_[top[i, jj]][None], R_[top[i, jj]][None]])
                pa = [p_[i, jj] if src_j == "grad" else p_[0] for p_ in par]
                rows.append({"source": src_j, "W_norm": float(Wn[i, j]), "W_prev_norm": float(Wpn[i, j]), "rel_diff": float(rd[i, j]),
                             "steady": bool(okv[i, j]), "W_norm_units": float(W[i, j]),
                             "W_Ncm": float(W[i, j]) * st["ys"] * st["us"] * st["dt"],
                             "random_meta": meta[int(top[i, jj])],
                             "input": {"T": T, "P": P, "alpha": [float(v) for v in pa[0]], "phi": [float(v) for v in pa[1]],
                                       "rho": float(pa[2]), "scale": float(amp_scale(pa[2]))},
                             "max_V_cm_s": float((um_m + st["us"] * cand_u[i, j]).abs().max())})
            per_seed[str(s)] = rows
        if a.kind != "subnet":                                            # 最良の行（定常のうち W_n が最小）の分解
            for i, s in enumerate(seeds):
                rows = per_seed[str(s)]
                ks = [j for j, r in enumerate(rows) if r["steady"]]
                if not ks:
                    continue
                j = min(ks, key=lambda t: rows[t]["W_norm"])
                dec = decompose_hystport(models[i], x_last[i, j:j + 1], cand_u[i, j:j + 1])
                rows[j]["decomposition"] = {k: (v[0].tolist() if v.dim() > 1 else float(v[0])) for k, v in dec.items()}
        n_neg = int((okv & (Wn < 0)).sum())
        rs.update({"grad_hist": hist, "verify": {"n_periods": int(n_ver), "per_seed": per_seed, "n_neg_steady": n_neg,
                                                 "n_steady": int(okv.sum()), "n_total": int(okv.numel())},
                   "time_s": time.time() - t0})
        Wmin = float(torch.where(okv, Wn, torch.full_like(Wn, float("inf"))).min())
        print(f"[{a.kind}] T = {T} s 確かめ：定常 {int(okv.sum())}/{okv.numel()}，W_n の最小 {Wmin:.4g}，負 {n_neg}，{time.time() - t0:.0f} s",
              flush=True)
        res["by_T"][str(T)] = rs
        (out / f"negwork_mr_{a.kind}{a.tag}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    # seed ごとのまとめ（全 T の確かめの定常の行の最小）
    summ = {}
    for s in seeds:
        rows = [r for T in res["by_T"].values() for r in T["verify"]["per_seed"][str(s)] if r["steady"]]
        if rows:
            b = min(rows, key=lambda r: r["W_norm"])
            summ[str(s)] = {"min_W_norm": b["W_norm"], "W_Ncm": b["W_Ncm"], "T": b["input"]["T"], "source": b["source"],
                            "n_steady_rows": len(rows), "n_neg_rows": sum(r["W_norm"] < 0 for r in rows)}
    res["summary"] = {"per_seed": summ, "n_seeds_neg": sum(v["min_W_norm"] < 0 for v in summ.values()),
                      "min_W_norm": min((v["min_W_norm"] for v in summ.values()), default=None), "time_s": time.time() - t_all}
    (out / f"negwork_mr_{a.kind}{a.tag}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(f"[{a.kind}] まとめ：W_n < 0 の seed {res['summary']['n_seeds_neg']}/{len(summ)}，最小 {res['summary']['min_W_norm']}，"
          f"{time.time() - t_all:.0f} s", flush=True)


# ---------------------------------------------------------------------------------------------------------------- Bouc–Wen
# 力 u [N] → 変位 y [m]，750 Hz。仕事は定理 1 のポート (U, Y) の供給 Σ_k s_k（step(…, return_supply=True)。補間した入力の力 ×
# 内部の速度，正規化した単位）。標本から計算した仕事ではない。受動的な版なら定常の 1 周期で Σ s_k ≥ 0 が保証される。
# 入力：物理の単位で零平均の周期的な力（基本周期 T の正弦波の和，300 Hz まで），|u| の最大を学習の入力の最大以内に抑える
#   （1 周期 180 N・1/8 174 N・外挿と記憶 147 N）。静止状態（エンコーダに入力 0・出力 0 の履歴）から回す。
BW_P2 = "phhyst_n_path-2_dg_iters-2_energy_fix-True_sym-True"
BW_CONDS = {"free": f"{BW_P2}_hyst-free_input_interp-quadratic_E45cont", "passive": f"{BW_P2}_input_interp-quadratic_E39cont"}
BW_DATA = ["boucwen_v1_1p", "boucwen_v1_L1024", "boucwen_extrap_v1", "boucwen_mem_v1"]
BW_FMAX = 300.0
BW_MIN_SEC, BW_VER_MIN_SEC, BW_VER_MAX_SEC = 8.0, 12.0, 32.0      # 既存の試験は 2 s の窓を 6〜16 個


class PHWrap(nn.Module):
    """PHHyst：1 標本の (y_k, x_{k+1}, 供給 s_k)."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x, u, un):
        y = self.m.output(x, u)
        x1, s = self.m.step(x, u, un, return_supply=True)
        return y, x1, s


class Ens3:
    """PHWrap を vmap でまとめる。x：(S, B, n_x)，u・un：(S, B, 1) か (B, 1)."""

    def __init__(self, wraps):
        from torch.func import functional_call, stack_module_state, vmap
        self.p, self.b = stack_module_state(wraps)
        base = copy.deepcopy(wraps[0]).to("meta")
        f = lambda p, b, x, u, un: functional_call(base, (p, b), (x, u, un))
        self.f_sep = vmap(f, in_dims=(0, 0, 0, 0, 0))
        self.f_shared = vmap(f, in_dims=(0, 0, 0, None, None))

    def __call__(self, x, u, un):
        return (self.f_sep if u.dim() == 3 else self.f_shared)(self.p, self.b, x, u, un)


def run_periods_bw(ens, x, uper, n_per, ramp=False, keep=2):
    """uper：正規化した 1 周期の入力 (B, P) か (S, B, P)。最後の keep 周期の y と供給 s（(S, B, keep·P)）と最後の状態."""
    P = uper.shape[-1]
    env = 0.5 * (1 - torch.cos(math.pi * torch.arange(P, dtype=torch.float64) / P))
    ys, ss = [], []
    for n in range(n_per):
        uu = uper * env if (ramp and n == 0) else uper
        for k in range(P):
            un = uu[..., k + 1:k + 2] if k + 1 < P else uper[..., :1]
            y, x, s = ens(x, uu[..., k:k + 1], un)
            if n >= n_per - keep:
                ys.append(y[..., 0]); ss.append(s[..., 0])
    if not ys:
        return None, None, x
    return torch.stack(ys, -1), torch.stack(ss, -1), x


def bw_models(kind, roots, data, seeds):
    from eval_hyst import load_run
    cond = BW_CONDS[kind]
    got, wraps, models, x0s, norm = [], [], [], [], None
    for s in seeds:
        for r in roots:
            d = Path(r) / data / cond / f"s{s}"
            if (d / "result.json").exists() and (d / "best.pt").exists():
                break
        else:
            print("見つからない：", data, cond, s, flush=True); continue
        args, cfg, ds, norm, model, enc = load_run(d)
        for p in model.parameters():
            p.requires_grad_(False)
        n_lag = args["n_lag"]
        with torch.no_grad():
            x0s.append(enc(torch.as_tensor(norm.u(np.zeros((1, n_lag, 1)))), torch.as_tensor(norm.y(np.zeros((1, n_lag, 1)))))[0])
        got.append((s, str(d))); wraps.append(PHWrap(model)); models.append(model)
        umax_phys = float(np.abs(ds["train"]["u"]).max())
    return [s for s, _ in got], [d for _, d in got], wraps, models, torch.stack(x0s), norm, umax_phys


def bw_random_candidates(n_per_family, T, fs, rng):
    P = int(round(T * fs)); K = min(int(BW_FMAX * T + 1e-9), P // 2 - 1)
    A, PH, R, meta = [], [], [], []
    for fam in ("multisine", "twotone", "sine"):
        for _ in range(n_per_family):
            a = np.zeros(K); ph = rng.uniform(0, 2 * np.pi, K)
            sc = rng.uniform(max(0.05, SMIN + 0.01), 1.0)
            if fam == "multisine":
                f_hi = rng.choice([5.0, 20.0, 80.0, 150.0, 300.0]); kh = max(1, min(K, int(f_hi * T)))
                a[:kh] = np.exp(rng.normal(0, 1, kh)) * (np.arange(1, kh + 1) ** rng.uniform(-1.5, 0.5))
                desc = {"family": fam, "f_hi": float(f_hi)}
            elif fam == "twotone":
                i2 = int(rng.integers(2, K + 1)); ratio = float(np.exp(rng.uniform(np.log(0.02), 0.0)))
                a[0] = 1.0; a[i2 - 1] = ratio
                desc = {"family": fam, "i2": i2, "f2": i2 / T, "ratio": ratio}
            else:
                i1 = int(rng.integers(1, K + 1)); a[i1 - 1] = 1.0
                desc = {"family": fam, "i": i1, "f": i1 / T}
            A.append(a); PH.append(ph); R.append(rho_of(sc)); meta.append({**desc, "scale": sc})
    t = lambda v: torch.as_tensor(np.array(v), dtype=torch.float64)
    return t(A), t(PH), t(R), meta, P, K


def port_work(s):
    """s：最後の 1 周期の供給 (..., P)。(Σs, Σ|s|)."""
    return s.sum(-1), s.abs().sum(-1)


def sampled_work(u_phys, y_phys, P):
    """標本から計算した仕事 Σ u_k (y_{k+1} − y_{k−1})/2（最後の周期。y は最後の 2 周期 + 1 点がないので，周期の中で円環に）."""
    yl = y_phys[..., P:]
    dy = 0.5 * (torch.roll(yl, -1, -1) - torch.roll(yl, 1, -1))
    w = u_phys * dy
    return w.sum(-1), w.abs().sum(-1)


def part_bw(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fs = 750.0
    seeds, runs, wraps, models, x0, norm, umax_phys = bw_models(a.kind, a.roots, a.data, range(a.n_seeds))
    S = len(seeds); ens = Ens3(wraps)
    us, um = float(norm.us[0]), float(norm.um[0])
    ys_, ym = float(norm.ys[0]), float(norm.ym[0])
    to_n = lambda u_phys: (u_phys - um) / us
    rng = np.random.default_rng(a.rng_seed)
    res = {"part": "bw", "kind": a.kind, "cond": BW_CONDS[a.kind], "data": a.data, "seeds": seeds, "runs": runs,
           "umax_phys_N": umax_phys, "f_max_hz": BW_FMAX, "T_list": a.T, "n_per_family": a.n_per_family, "grad_iters": a.iters,
           "top": a.top, "min_scale": SMIN, "norm": {"um": um, "us": us, "ym": ym, "ys": ys_}, "by_T": {}}
    t_all = time.time()
    for T in a.T:
        t0 = time.time()
        A_, PH_, R_, meta, P, K = bw_random_candidates(a.n_per_family, T, fs, rng)
        n_per = max(MIN_PER, int(math.ceil(BW_MIN_SEC / T)))
        B = A_.shape[0]
        with torch.no_grad():
            up = synth(A_, PH_, R_, P, umax_phys)                             # 物理の単位（N），零平均
            un_ = to_n(up)
            xx = x0[:, None, :].expand(S, B, x0.shape[-1]).clone()
            y2, s2, _ = run_periods_bw(ens, xx, un_, n_per, ramp=True)
            Wp, Ap = port_work(s2[..., P:])
            Wn = Wp / Ap.clamp_min(1e-300)
            rd = rel_diff(y2, P)
            ok = torch.isfinite(Wn) & (rd < TOL_OK)
            Wn_ok = torch.where(ok, Wn, torch.full_like(Wn, float("inf")))
        rs = {"P": P, "K": K, "n_periods_random": n_per, "random": {
            "min_Wn_per_seed": [float(v) for v in Wn_ok.min(1).values], "n_neg_steady": int((ok & (Wn < 0)).sum()),
            "n_steady": int(ok.sum()), "n_total": int(ok.numel()), "time_s": time.time() - t0}}
        print(f"[bw {a.kind} {a.data}] T = {T} s（P = {P}，K = {K}）乱数 {B} 個 × {S} 本：W_port_n の最小 {float(Wn_ok.min()):.4g}，"
              f"負 {rs['random']['n_neg_steady']}/{rs['random']['n_steady']}（定常），{time.time() - t0:.0f} s", flush=True)
        top = torch.argsort(Wn_ok, dim=1)[:, :a.top]
        al = A_[top].clone().requires_grad_(True); ph = PH_[top].clone().requires_grad_(True); rh = R_[top].clone().requires_grad_(True)
        opt = torch.optim.Adam([al, ph, rh], lr=a.lr)
        with torch.no_grad():
            xs = x0[:, None, :].expand(S, a.top, x0.shape[-1]).clone()
            _, _, xs = run_periods_bw(ens, xs, to_n(synth(al, ph, rh, P, umax_phys)), n_per, ramp=True, keep=0)
        best_Wn = torch.full((S, a.top), float("inf"), dtype=torch.float64)
        best = [al.detach().clone(), ph.detach().clone(), rh.detach().clone()]
        hist = []; t1 = time.time()
        ng = a.n_grad if a.n_grad else (1 if P >= 1000 else 2)
        for it in range(a.iters):
            with torch.no_grad():
                _, _, xs = run_periods_bw(ens, xs, to_n(synth(al, ph, rh, P, umax_phys)), 1, keep=0)
            u_g = to_n(synth(al, ph, rh, P, umax_phys))
            y2, s2, x_end = run_periods_bw(ens, xs.detach(), u_g, ng, keep=ng)
            Wg, Ag = port_work(s2[..., -P:])
            Wn_g = Wg / Ag.clamp_min(1e-300)
            rd_g = rel_diff(y2.detach(), P) if ng >= 2 else torch.zeros_like(Wn_g)
            fin = torch.isfinite(Wn_g)
            loss = torch.where(fin, Wn_g, torch.zeros_like(Wn_g)).sum()
            opt.zero_grad(); loss.backward()
            for p_ in (al, ph, rh):
                if p_.grad is not None:
                    p_.grad.nan_to_num_(0.0)
            with torch.no_grad():
                cand = Wn_g.detach().clone(); cand[~fin | (rd_g > TOL_OK)] = float("inf")
                imp = cand < best_Wn
                best_Wn = torch.where(imp, cand, best_Wn)
                for bb, p_ in zip(best, (al, ph, rh)):
                    bb[imp] = p_.detach()[imp]
            opt.step()
            xs = x_end.detach()
            if it % 10 == 0 or it == a.iters - 1:
                hist.append({"it": it, "min_Wn": float(best_Wn.min()), "median_best_per_seed": float(best_Wn.min(1).values.median())})
                print(f"[bw {a.kind} {a.data}] T = {T} s 勾配 {it}：最良の W_port_n の最小 {float(best_Wn.min()):.4g}，seed ごとの最良の"
                      f"中央値 {float(best_Wn.min(1).values.median()):.4g}，{time.time() - t1:.0f} s", flush=True)
        # 確かめ：既存の試験と同じ止め方（12 s 以上・6 周期以上，32 s か 16 周期まで，最後の 2 周期の出力の差 < 1e-7 で止める）
        with torch.no_grad():
            cand_p = torch.cat([synth(*best, P, umax_phys), up[top]], 1)      # (S, 2·top, P)，N
            src = ["grad"] * a.top + ["random"] * a.top
            k_min = max(6, int(math.ceil(BW_VER_MIN_SEC / T))); k_max = max(16, int(math.ceil(BW_VER_MAX_SEC / T)))
            env = 0.5 * (1 - torch.cos(math.pi * torch.arange(P, dtype=torch.float64) / P))
            x = x0[:, None, :].expand(S, cand_p.shape[1], x0.shape[-1]).clone()
            cn = to_n(cand_p)
            ys_l, ss_l, n = [], [], 0
            while n < k_max:
                uu = cn * env if n == 0 else cn
                yy, sss = [], []
                for k in range(P):
                    unx = uu[..., k + 1:k + 2] if k + 1 < P else cn[..., :1]
                    y, x, s = ens(x, uu[..., k:k + 1], unx)
                    yy.append(y[..., 0]); sss.append(s[..., 0])
                ys_l.append(torch.stack(yy, -1)); ss_l.append(torch.stack(sss, -1)); ys_l = ys_l[-2:]; ss_l = ss_l[-2:]
                n += 1
                if n >= k_min:
                    rdv = rel_diff(torch.cat(ys_l, -1), P)
                    bad = ~torch.isfinite(rdv) | (ys_l[-1].abs().amax(-1) > 1e8)
                    if bool(((rdv < TOL_STOP) | bad).all()):
                        break
            y2 = torch.cat(ys_l, -1); s2 = torch.cat(ss_l, -1)
            Wp, Ap = port_work(s2[..., P:]); Wpp, App = port_work(s2[..., :P])
            Wn = Wp / Ap.clamp_min(1e-300); Wpn = Wpp / App.clamp_min(1e-300)
            rd = rel_diff(y2, P)
            fin = torch.isfinite(y2).all(-1) & (y2.abs().amax(-1) < 1e6)
            okv = fin & torch.isfinite(Wn) & (rd < TOL_OK) & ((Wn - Wpn).abs() < TOL_DW)
            Wsam, Asam = sampled_work(cand_p, y2 * ys_ + ym, P)
        per_seed = {}
        for i, s in enumerate(seeds):
            rows = []
            for j in range(cand_p.shape[1]):
                src_j = src[j]; jj = j % a.top
                pa = ([p_[i, jj] for p_ in best] if src_j == "grad" else [A_[top[i, jj]], PH_[top[i, jj]], R_[top[i, jj]]])
                rows.append({"source": src_j, "W_port_norm": float(Wn[i, j]), "W_port_prev_norm": float(Wpn[i, j]),
                             "W_port_J": float(Wp[i, j]) * us * ys_, "rel_diff": float(rd[i, j]), "steady": bool(okv[i, j]),
                             "W_sampled_norm": float(Wsam[i, j] / Asam[i, j].clamp_min(1e-300)),
                             "random_meta": meta[int(top[i, jj])],
                             "input": {"T": T, "P": P, "alpha": [float(v) for v in pa[0]], "phi": [float(v) for v in pa[1]],
                                       "rho": float(pa[2]), "scale": float(amp_scale(pa[2]))},
                             "max_abs_u_N": float(cand_p[i, j].abs().max()), "rms_u_N": float(cand_p[i, j].pow(2).mean().sqrt())})
            per_seed[str(s)] = rows
        n_neg = int((okv & (Wn < 0)).sum())
        rs.update({"grad_hist": hist, "verify": {"n_periods": int(n), "per_seed": per_seed, "n_neg_steady": n_neg,
                                                 "n_steady": int(okv.sum()), "n_total": int(okv.numel())}, "time_s": time.time() - t0})
        Wmin = float(torch.where(okv, Wn, torch.full_like(Wn, float("inf"))).min())
        print(f"[bw {a.kind} {a.data}] T = {T} s 確かめ：定常 {int(okv.sum())}/{okv.numel()}，W_port_n の最小 {Wmin:.4g}，負 {n_neg}，"
              f"{time.time() - t0:.0f} s", flush=True)
        res["by_T"][str(T)] = rs
        (out / f"negwork_bw_{a.kind}_{a.data}{a.tag}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    res["time_s"] = time.time() - t_all
    (out / f"negwork_bw_{a.kind}_{a.data}{a.tag}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))


# ---------------------------------------------------------------------------------------------------------------- 突き合わせ
def part_check(a):
    """この探索の回し方（Ens・verify・cycle_work）が，既存の周期入力の試験（stress_cycle_work.py の mr・mr_subnet）と同じ値を出すか。
    既存の 112 通りの入力（速度の 0 を物理の 0 と ū の 2 通り）を 1 周期（4 s）ぶん作り，seed 0〜9 で回し，物理の仕事
    W [N·cm] = σ_F σ_V Δt · Σ s(y_k − ȳ)u_k を既存の json の W と比べる（Σ(y − ȳ) = 0 なので速度の偏りによらず同じ式）."""
    from stress_cycle_work import MR as MRP, input_specs, input_matrix, mr_data
    st = mr_data()
    specs = input_specs(MRP, st["us"], offsets=(0.0, st["um"]))
    P = MRP["chunk"]
    Vp = input_matrix(specs, MRP, 2 * P)[P:]                                # 2 周期目（余弦の立ち上がりの後）= 周期的な 1 周期
    uper = torch.as_tensor(((Vp - st["um"]) / st["us"]).T)                  # (B, P)
    ref = json.loads(Path(a.ref).read_text())
    label = {"free": "順序なし", "passive": "提案（内部変数 4）", "subnet": "SUBNET（3000 反復）"}[a.kind]
    rm = ref["models"][label]
    seeds, runs, wraps, models, x0 = mr_models(a.kind, a.roots, range(10), st)
    uper = torch.as_tensor(((Vp - models_center(models, st)) / st["us"]).T)   # その run の正規化
    ens = Ens(wraps)
    S, B = len(seeds), uper.shape[0]
    xx = x0[:, None, :].expand(S, B, x0.shape[-1]).clone()
    W, A_, Wp, Ap, rd, fin, n, y2, _ = verify(ens, xx, uper[None].expand(S, B, P).contiguous(), P, 1.0 / st["dt"], st["sign"])
    Wphys = (W * st["ys"] * st["us"] * st["dt"]).numpy()
    out = {"kind": a.kind, "label": label, "n_periods": int(n), "seeds": {}}
    worst = 0.0
    for i, s in enumerate(seeds):
        Wr = np.array([np.nan if v is None else v for v in rm["seeds"][str(s)]["W"]], float)
        d = np.abs(Wphys[i] - Wr); sc = np.nanmax(np.abs(Wr))
        off = np.array([sp["offset"] for sp in specs]) != 0.0               # 速度の 0 = ū の入力（u が零平均。立ち上がりも同じ）
        out["seeds"][str(s)] = {"max_abs_diff_Ncm": float(np.nanmax(d)), "max_abs_W_Ncm": float(sc),
                                "max_abs_diff_offset_um_Ncm": float(np.nanmax(d[off])),
                                "max_abs_diff_offset_0_Ncm": float(np.nanmax(d[~off])),
                                "n_neg_ref": int(np.sum(Wr < 0)), "n_neg_here": int(np.sum(Wphys[i] < 0))}
        print(f"  （速度の 0 = ū の 56 通り：差の最大 {np.nanmax(d[off]):.3g}，物理の 0 の 56 通り：{np.nanmax(d[~off]):.3g}）", flush=True)
        worst = max(worst, float(np.nanmax(d) / sc))
        print(f"[check {a.kind}] s{s}：既存との差の最大 {np.nanmax(d):.3g} N·cm（|W| の最大 {sc:.3g}），負の数 既存 {int(np.sum(Wr < 0))}・"
              f"ここ {int(np.sum(Wphys[i] < 0))}", flush=True)
    out["worst_rel_diff"] = worst
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / f"check_mr_{a.kind}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"[check {a.kind}] 既存との差の最大（|W| の最大に対する比）{worst:.3g}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["mr", "bw", "check"])
    ap.add_argument("--ref", default=None, help="check：既存の周期入力の試験の json（cycle_mr.json か cycle_mr_subnet.json）")
    ap.add_argument("--kind", choices=sorted(set(MR_CONDS) | set(BW_CONDS)), default="free")
    ap.add_argument("--data", default="boucwen_v1_1p", help="bw：データ")
    ap.add_argument("--n-grad", type=int, default=0, help="bw：逆伝播を通す周期の数（0 なら P ≥ 1000 で 1，それ以外 2）")
    ap.add_argument("--roots", nargs="*", default=None)
    ap.add_argument("--n-seeds", type=int, default=30)
    ap.add_argument("--T", type=float, nargs="+", default=T_LIST)
    ap.add_argument("--n-per-family", type=int, default=32)
    ap.add_argument("--top", type=int, default=2)
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--min-scale", type=float, default=0.0, help="振幅の下限（最大の振幅に対する比。MR は 0.1 で |V| の最大 ≥ 約 1.5 cm/s）")
    ap.add_argument("--rng-seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    torch.set_default_dtype(torch.float64)
    a.roots = a.roots or [str(ROOT / "runs" / "_passivity_checks_20261022" / "runs"), str(ROOT / "runs"),
                          str(ROOT / "runs" / "stress_20261021" / "runs")]
    a.tag = f"__{a.tag}" if a.tag else ""
    global SMIN
    SMIN = float(a.min_scale)
    if a.part == "bw" and a.kind == "subnet":
        raise SystemExit("bw は free と passive だけ")
    {"bw": part_bw, "mr": part_mr, "check": part_check}[a.part](a)


if __name__ == "__main__":
    main()
