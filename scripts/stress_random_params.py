#!/usr/bin/env python3
"""検証 2：ランダムなパラメータ・学習途中の重み・粗い刻み・大振幅で，離散時間のエネルギーの収支の破れと 1 周期の仕事を測る（10-21）.

離散時間受動性の追加検証。「どのパラメータでも離散時間で受動的」
という主張を数字で示し，保証のない版（傾きの順序の制約を外した hyst="free"）との差を見せる。

random：PHHyst の受動的な版（主の設定の model-kw）と順序なしの版を，学習していないランダムな重みで n 組ずつ作る
  重み：nn.Linear の重みと偏りは既定の初期化の範囲 U(−b, b)（b = 1/√fan_in）を scale 倍に広げて引き直す（減衰の MLP の
    出力の偏りは既定の値 log(expm1(0.05)) を中心に）。それ以外のパラメータ（κ，log τ，蓄積関数の w₀・w・v・log ℓ，出力の偏り）は
    既定の値に N(0, (0.5·scale)²) を足す。scale = 1, 3, 10。同じ番号の組は受動的な版と順序なしの版で同じ重み（対になった比較）
  入力：周期 256 点のランダムな位相の multisine（正規化した単位，周波数 1/256〜0.4 [1/標本] の 102 成分，RMS 3 と 10。学習の入力の
    RMS は 1）。静止状態（全状態 0）から 10 周期（最初の 1 周期は振幅を余弦で上げる）
  刻みの設定 (substeps, dg_iters)：(4, 2)（学習と同じ），(2, 2)，(1, 2)，(4, 1)，(4, 0)
  測るもの（モデル × 入力ごと）：
    刻みごとの収支の破れ v_k = E(x_{k+1}) − E(x_k) − s_k（step(…, return_supply=True) と energy）の最大と，
      相対値 v_k / max(|E_k|, |E_{k+1}|, |s_k|) の最大，相対値が 1e-10 を超えた刻みがあるか
    最後の 1 周期の仕事：端子の W = Σ u_k (y_{k+1} − y_{k−1})/2（検証 1 と同じ，正規化した値）と，端子の供給 s_k の和 W_port
      （蓄積関数を使わない。受動的な版なら定常で ≥ 0 が保証される）。最後の 2 周期の出力の差 rel_diff
trained：学習済みの重み（提案 E39cont・その途中 E34，順序なし E38・E45・E45cont，Verlet 版 E15。seed 0〜4）で同じことを。
  入力は Bouc–Wen の物理の単位の multisine（周期 1500 点，広帯域 0.5〜300 Hz と帯域の下 0.5〜5 Hz，RMS が学習の 1・3・10 倍），
  静止状態（エンコーダに入力 0・出力 0 の履歴）から 4 周期。刻みの設定は random と同じ（Verlet 版は dg_iters を使わないので substeps だけ）
slopes：学習済みの順序なしの版で，内部変数の通った範囲の中で L(z) ≤ U(z)（負荷の傾き ≤ 除荷の傾き ⇔ a_L(z) ≤ a_U(z)）か。
  満たしていれば，連続時間では φ̃ を L と U の間に置いた別の蓄積関数 S̃(z) = ∫ s/φ̃(s) ds で受動的になりうる（内部変数が 1 個のとき）。
  モデル自身の蓄積関数の条件（a_L ≤ 1 ≤ a_U）を満たさない範囲の割合も数える。範囲は学習の入力・検証 1 の入力・trained の入力で通った |z|
explode：random の順序なしの版で内部変数が爆発した組（と無作為の組）を，同じ重みの受動的な版と並べて回し直し，静止状態からの
  累積の供給（端子 Σ u_k(y_{k+1} − y_{k−1})/2 とポート Σ s_k）の最小を比べる。受動的な系は静止状態から始めればどの時刻でも
  累積の供給 ≥ 0（どの蓄積関数にもよらない。Willems の available storage が有限）。負に大きく振れれば，その組は静止状態から
  エネルギーを取り出せる（どの蓄積関数に対しても受動的でない）
summary：まとめ（stress_random_summary.json）

  OMP_NUM_THREADS=1 .venv/bin/python scripts/stress_random_params.py random --version passive --out <dir>
  OMP_NUM_THREADS=1 .venv/bin/python scripts/stress_random_params.py random --version free --out <dir>
  OMP_NUM_THREADS=1 .venv/bin/python scripts/stress_random_params.py explode --out <dir>
  OMP_NUM_THREADS=1 .venv/bin/python scripts/stress_random_params.py trained --out <dir>
  OMP_NUM_THREADS=1 .venv/bin/python scripts/stress_random_params.py slopes --out <dir>
  .venv/bin/python scripts/stress_random_params.py summary --out <dir>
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

MAIN_KW = {"n_path": 2, "dg_iters": 2, "energy_fix": True, "sym": True, "input_interp": "quadratic"}
# 版ごとの追加の model-kw（11-06：課題 M の緩和の型を足した。relax_path の g_max は振動子の規則の値 10）
VERSION_KW = {"passive": {}, "free": {"hyst": "free"}, "relax_input": {"relax": "input"}, "relax_path": {"relax": "path", "g_max": 10.0},
              # 型 3 からエネルギーの補正だけを外した版（同じ番号の組は relax_path と同じ重み。保証はない）
              "relax_path_nofix": {"relax": "path", "g_max": 10.0, "energy_fix": False},
              # 11-27（E67）：切り替えをなめらかにつなぐ RemaNet（sq，0.01）の 1 周期の最終の設定と，その補正なし。前の版の行は変えない
              "relax_path_sq": {"relax": "path", "g_max": 10.0, "switch": "sq", "switch_eps": 0.01, "n_hyst": 1, "width": 8},
              "relax_path_sq_nofix": {"relax": "path", "g_max": 10.0, "switch": "sq", "switch_eps": 0.01, "n_hyst": 1, "width": 8,
                                      "energy_fix": False}}
SETTINGS = [(4, 2), (2, 2), (1, 2), (4, 1), (4, 0)]          # (substeps, dg_iters)。(4, 2) が学習と同じ
SCALES = [1, 3, 10]
SIGMA0 = 0.5                                                 # Linear 以外のパラメータに足す乱数の標準偏差（scale = 1 のとき）
TOL_REL = 1e-10                                              # 収支の破れを「丸めを超える」とみなす相対値
P_RAND, N_PER_RAND, RMS_RAND = 256, 10, [3.0, 10.0]
P2 = "phhyst_n_path-2_dg_iters-2_energy_fix-True_sym-True"
TRAINED = [
    ("提案（受動的・2 次・250 エポック）", f"{P2}_input_interp-quadratic_E39cont", "passive"),
    ("提案の途中（2 次・100 エポック）", f"{P2}_input_interp-quadratic_E34", "passive"),
    ("提案の基本の設定（直線・100 エポック）", f"{P2}_E19", "passive"),
    ("順序なし（直線・100 エポック）", f"{P2}_hyst-free_E38", "free"),
    ("順序なし（2 次・100 エポック）", f"{P2}_hyst-free_input_interp-quadratic_E45", "free"),
    ("順序なし（2 次・250 エポック）", f"{P2}_hyst-free_input_interp-quadratic_E45cont", "free"),   # 10-22：途中の重みを最終に替えた
    ("Verlet 版（保証なし）", "phhyst_n_path-1_dg_iters-1_conservative-verlet_sym-True_E15", "verlet"),
    # 11-06 夜（型 3 を主にする前提）：静止で 0 になる緩和（記憶用・外挿用の学習済みの重み）と今の緩和
    # 最終の重みは 250 エポックの E55cont（E39cont と同じ長さ）。E55 は 100 エポックの途中の重み
    ("型 3（静止で 0 の緩和，1 周期）", f"{P2}_input_interp-quadratic_relax-path_g_max-10_E55cont", "relax_path"),
    ("型 3（静止で 0 の緩和，記憶用）", f"boucwen_mem_v1/{P2}_input_interp-quadratic_relax-path_g_max-10_E55cont", "relax_path"),
    ("型 3（静止で 0 の緩和，外挿用）", f"boucwen_extrap_v1/{P2}_input_interp-quadratic_relax-path_g_max-10_E55cont", "relax_path"),
    ("型 2（今の緩和，外挿用）", f"boucwen_extrap_v1/{P2}_input_interp-quadratic_relax-input_E55cont", "relax_input"),
    ("型 3 の途中（100 エポック，外挿用）", f"boucwen_extrap_v1/{P2}_input_interp-quadratic_relax-path_g_max-10_E55", "relax_path"),
    ("型 3 の途中（100 エポック，記憶用）", f"boucwen_mem_v1/{P2}_input_interp-quadratic_relax-path_g_max-10_E55", "relax_path"),
    # 11-27（E67）：sq の RemaNet の報告用の run（--roots runs_e67 で読む）。仕上げの前（Adam 250 エポック）と後（L-BFGS）
    ("sq（1 周期，仕上げ前）", f"{P2}_input_interp-quadratic_relax-path_g_max-10_switch-sq_switch_eps-0.01_n_hyst-1_width-8_lr3e-03_E67cont", "relax_path_sq"),
    ("sq（1 周期，仕上げ後）", f"{P2}_input_interp-quadratic_relax-path_g_max-10_switch-sq_switch_eps-0.01_n_hyst-1_width-8_lr3e-03_E67cont_lbfgs", "relax_path_sq"),
    ("sq（記憶用，仕上げ前）", f"boucwen_mem_v1/{P2}_input_interp-quadratic_relax-path_g_max-100_switch-sq_switch_eps-0.01_n_hyst-1_width-16_lr3e-03_E67cont", "relax_path_sq"),
    ("sq（記憶用，仕上げ後）", f"boucwen_mem_v1/{P2}_input_interp-quadratic_relax-path_g_max-100_switch-sq_switch_eps-0.01_n_hyst-1_width-16_lr3e-03_E67cont_lbfgs", "relax_path_sq"),
]
TR_PERIOD, TR_NPER = 1500, 4
TR_BANDS = [("広帯域", 0.5, 300.0), ("帯域の下", 0.5, 5.0)]
TR_RATIOS = [1.0, 3.0, 10.0]


# ---------------------------------------------------------------------------------------------------------------- 共通
class _Step(nn.Module):
    """functional_call 用：1 標本の (y_k, x_{k+1}, 供給 s_k, E(x_{k+1}))."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x, u, un):
        y = self.m.output(x, u)
        x1, s = self.m.step(x, u, un, return_supply=True)
        return y, x1, s, self.m.energy(x1)


class _Energy(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return self.m.energy(x)


class Ensemble:
    """同じ形の PHHyst をまとめて回す（torch.func.vmap）。刻みの設定は set() で全モデルに同時に."""

    def __init__(self, models):
        from torch.func import functional_call, stack_module_state, vmap
        wr = [_Step(m) for m in models]
        self.p, self.b = stack_module_state(wr)
        self.base = copy.deepcopy(wr[0]).to("meta")
        self.ebase = _Energy(self.base.m)
        base, ebase = self.base, self.ebase
        self.fn = vmap(lambda p, b, x, u, un: functional_call(base, (p, b), (x, u, un)), in_dims=(0, 0, 0, None, None))
        self.efn = vmap(lambda p, b, x: functional_call(ebase, (p, b), (x,)), in_dims=(0, 0, 0))
        self.n = len(models)

    def set(self, substeps, dg_iters):
        self.base.m.substeps, self.base.m.dg_iters = int(substeps), int(dg_iters)

    def step(self, x, u, un):
        return self.fn(self.p, self.b, x, u, un)

    def energy(self, x):
        return self.efn(self.p, self.b, x)


def multisine(P, f_lo, f_hi, rms, n_per, seed, ramp=True):
    """周期 P 点の multisine（周波数は 1/標本 の単位，f_lo〜f_hi の k/P）。最初の 1 周期は振幅を余弦で上げる。長さ n_per·P + 2."""
    k = np.arange(1, P // 2 + 1)
    f = k / P
    f = f[(f >= f_lo - 1e-12) & (f <= f_hi + 1e-12)]
    ph = np.random.default_rng(seed).uniform(0, 2 * np.pi, len(f))
    t = np.arange(n_per * P + 2)
    u = np.zeros(len(t))
    for fi, pi in zip(f, ph):
        u += np.cos(2 * np.pi * fi * t + pi)
    u *= rms * math.sqrt(2 / len(f))
    if ramp:
        u *= np.where(t < P, 0.5 * (1 - np.cos(np.pi * t / P)), 1.0)
    return u


@torch.no_grad()
def run_budget(ens, x, U, P, n_per):
    """U：(n_per·P + 2, B, 1)。返り値（モデル × 入力ごと）：破れの最大（絶対・相対），相対値が TOL_REL を超えた刻みがあるか，
    有限か，最後の周期の端子の W・W_port（正規化），rel_diff，|z| の最大."""
    S, B = x.shape[:2]
    E0 = ens.energy(x)[..., 0]
    vabs = torch.full((S, B), -float("inf"), dtype=torch.float64)
    vrel = torch.full((S, B), -float("inf"), dtype=torch.float64)
    nviol = torch.zeros(S, B, dtype=torch.long)
    fin = torch.ones(S, B, dtype=torch.bool)
    zmax = torch.zeros(S, B, dtype=torch.float64)
    m = ens.base.m.m
    ys, ss = [], []
    L = n_per * P + 1
    for k in range(L):
        y, x, s, E1 = ens.step(x, U[k], U[k + 1])
        s, E1 = s[..., 0], E1[..., 0]
        v = E1 - E0 - s
        scale = torch.maximum(torch.maximum(E0.abs(), E1.abs()), s.abs()).clamp_min(1e-300)
        ok = torch.isfinite(v) & torch.isfinite(E1)
        fin &= ok
        vabs = torch.where(ok, torch.maximum(vabs, v), vabs)
        vrel = torch.where(ok, torch.maximum(vrel, v / scale), vrel)
        nviol += (ok & (v / scale > TOL_REL)).long()
        zmax = torch.maximum(zmax, torch.nan_to_num(x[..., 2:2 + m].abs().amax(-1), nan=float("inf")))
        ys.append(y[..., 0]); ss.append(s)
        E0 = E1
    Y = torch.stack(ys).numpy(); Ss = torch.stack(ss).numpy()                   # (L, S, B)
    u = U[:L + 1, :, 0].numpy()
    k0 = (n_per - 1) * P
    dy = 0.5 * (Y[k0 + 1:k0 + P + 1] - Y[k0 - 1:k0 + P - 1])
    w = u[k0:k0 + P, None, :] * dy
    sp = Ss[k0:k0 + P]
    a, b = Y[k0 - P:k0], Y[k0:k0 + P]
    k9 = k0 - P                                                    # 1 つ前の周期の W（定常の確認）
    dy9 = 0.5 * (Y[k9 + 1:k9 + P + 1] - Y[k9 - 1:k9 + P - 1])
    w9 = u[k9:k9 + P, None, :] * dy9
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        Wn = w.sum(0) / np.abs(w).sum(0)
        Wn9 = w9.sum(0) / np.abs(w9).sum(0)
        Wpn = sp.sum(0) / np.abs(sp).sum(0)
        rd = np.abs(b - a).max(0) / np.maximum(np.abs(b - b.mean(0)).max(0), 1e-300)
    fin_np = fin.numpy() & np.isfinite(Y).all(0)
    return {"viol_abs": vabs.numpy(), "viol_rel": vrel.numpy(), "n_viol_steps": nviol.numpy(), "finite": fin_np,
            "W_norm": Wn, "W_prev_norm": Wn9, "W_port_norm": Wpn, "rel_diff": rd, "zmax": zmax.numpy()}


def stats(r, rd_tol=5e-2, dw_tol=1e-3):
    """run_budget の結果の集計（発散した行は破れの集計から除き，数だけ数える）。1 周期の仕事は，最後の 2 周期の出力の差 < rd_tol
    かつ W の 2 周期の差 < dw_tol の行で数える（stress_cycle_work.py と同じ基準）."""
    fin = r["finite"]
    with np.errstate(invalid="ignore"):
        st = fin & np.isfinite(r["W_norm"]) & (r["rel_diff"] < rd_tol) & (np.abs(r["W_norm"] - r["W_prev_norm"]) < dw_tol)
    va, vr = r["viol_abs"][fin], r["viol_rel"][fin]
    out = {"n_models": int(fin.shape[0]), "n_rows": int(fin.size), "n_diverged": int((~fin).sum()),
           "viol_abs_max": float(va.max()) if va.size else None, "viol_rel_max": float(vr.max()) if vr.size else None,
           "n_rows_viol": int((fin & (r["n_viol_steps"] > 0)).sum()),
           "n_models_viol": int((fin & (r["n_viol_steps"] > 0)).any(1).sum()),
           "max_n_viol_steps": int(r["n_viol_steps"][fin].max()) if fin.any() else None,
           "n_steady": int(st.sum()), "n_strictly_periodic": int((fin & (r["rel_diff"] < 1e-4)).sum()),
           "n_W_neg": int((st & (r["W_norm"] < 0)).sum()), "min_W_norm": float(r["W_norm"][st].min()) if st.any() else None,
           "n_W_port_neg": int((st & (r["W_port_norm"] < 0)).sum()),
           "min_W_port_norm": float(r["W_port_norm"][st].min()) if st.any() else None,
           "n_models_W_port_neg": int((st & (r["W_port_norm"] < 0)).any(1).sum())}
    return out


# ---------------------------------------------------------------------------------------------------------------- random
def make_random(version, scale, idx):
    """既定の初期化（torch.manual_seed(idx)）から，scale 倍に広げた分布で重みを引き直す（クラスの説明を参照）。
    受動的な版と順序なしの版で同じ乱数を使うので，同じ idx・scale なら同じ重みになる."""
    from oscsysid.models import PHHyst
    torch.manual_seed(idx)
    m = PHHyst(1, 1, **{**MAIN_KW, **VERSION_KW[version]})
    g = torch.Generator().manual_seed(1_000_003 * SCALES.index(scale) + idx)
    lin_ids = set()
    centers = {id(m.f[-1].bias): float(np.log(np.expm1(0.1 / 2)))}       # damp_init = 0.1 の既定の値
    with torch.no_grad():
        for mod in m.modules():
            if isinstance(mod, nn.Linear):
                bnd = 1 / math.sqrt(mod.in_features)
                mod.weight.copy_((torch.rand(mod.weight.shape, generator=g, dtype=torch.float64) * 2 - 1) * scale * bnd)
                lin_ids.add(id(mod.weight))
                if mod.bias is not None:
                    c = centers.get(id(mod.bias), 0.0)
                    mod.bias.copy_(c + (torch.rand(mod.bias.shape, generator=g, dtype=torch.float64) * 2 - 1) * scale * bnd)
                    lin_ids.add(id(mod.bias))
        for name, p in sorted(m.named_parameters()):
            if id(p) not in lin_ids:
                p.add_(SIGMA0 * scale * torch.randn(p.shape, generator=g, dtype=torch.float64))
    return m.double()


def part_random(a):
    out = Path(a.out)
    U = torch.as_tensor(np.stack([multisine(P_RAND, 1 / P_RAND, 0.4, r, N_PER_RAND, seed=7) for r in RMS_RAND], 1)[..., None])
    res_all = {}
    for scale in a.scales:
        t0 = time.time()
        models = [make_random(a.version, scale, i) for i in range(a.n)]
        ens = Ensemble(models)
        n_x = models[0].n_x
        del models
        res_all[str(scale)] = {}
        arrays = {}
        for (ns, ni) in SETTINGS:
            t1 = time.time()
            ens.set(ns, ni)
            x0 = torch.zeros(ens.n, U.shape[1], n_x, dtype=torch.float64)
            r = run_budget(ens, x0, U, P_RAND, N_PER_RAND)
            st = stats(r)
            st["time_s"] = time.time() - t1
            res_all[str(scale)][f"substeps{ns}_iters{ni}"] = st
            for k, v in r.items():
                arrays[f"s{scale}_n{ns}_i{ni}_{k}"] = v
            print(f"{a.version} ×{scale} substeps {ns} iters {ni}：破れの最大 {st['viol_abs_max']:.3g}（相対 {st['viol_rel_max']:.3g}），"
                  f"丸めを超える組 {st['n_models_viol']}/{st['n_models']}，発散 {st['n_diverged']}，"
                  f"W<0 {st['n_W_neg']}/{st['n_steady']}（最小 {st['min_W_norm']}），W_port<0 {st['n_W_port_neg']}"
                  f"（最小 {st['min_W_port_norm']}），{st['time_s']:.0f} s", flush=True)
            np.savez_compressed(out / f"random_{a.version}{a.tag}.npz", **arrays)
            (out / f"random_{a.version}{a.tag}.json").write_text(json.dumps(
                {"version": a.version, "n": a.n, "scales": a.scales, "settings": SETTINGS, "rms": RMS_RAND, "period": P_RAND,
                 "n_periods": N_PER_RAND, "sigma0": SIGMA0, "tol_rel": TOL_REL, "model_kw": {**MAIN_KW, **VERSION_KW[a.version]}, "results": res_all},
                ensure_ascii=False, indent=1))
        print(f"{a.version} ×{scale}：計 {time.time() - t0:.0f} s", flush=True)


# ---------------------------------------------------------------------------------------------------------------- explode
@torch.no_grad()
def run_cumulative(ens, x, U, L):
    """静止状態から回し，累積の供給の最小を返す（蓄積関数を使わない受動性の試験）。受動的な系は，静止状態（どの蓄積関数でも
    最小の状態とみなせる）から始めれば，どの時刻でも累積の供給 ≥ 0（Willems の available storage が有限）。
      端子：W_term(t) = Σ_{k<t} u_k (y_{k+1} − y_{k−1})/2，ポート：W_port(t) = Σ_{k<t} s_k
    返り値（モデル × 入力）：min_t W(t) / Σ|項|（最後まで），有限か."""
    S, B = x.shape[:2]
    wt = torch.zeros(S, B, dtype=torch.float64); at = torch.zeros_like(wt)
    wp = torch.zeros_like(wt); ap = torch.zeros_like(wt)
    mt = torch.zeros_like(wt); mp = torch.zeros_like(wt)
    y_prev = y_cur = None
    for k in range(L):
        y, x, s, _ = ens.step(x, U[k], U[k + 1])
        y = y[..., 0]; s = s[..., 0]
        wp = wp + s; ap = ap + s.abs(); mp = torch.minimum(mp, wp)
        if y_cur is not None and y_prev is not None:          # k − 1 の項：u_{k−1}(y_k − y_{k−2})/2
            term = U[k - 1, :, 0][None] * 0.5 * (y - y_prev)
            wt = wt + term; at = at + term.abs(); mt = torch.minimum(mt, wt)
        y_prev, y_cur = y_cur, y
    fin = torch.isfinite(wt) & torch.isfinite(wp) & torch.isfinite(at) & torch.isfinite(ap)
    with np.errstate(invalid="ignore", divide="ignore"):
        return {"min_term_norm": (mt / at.clamp_min(1e-300)).numpy(), "min_port_norm": (mp / ap.clamp_min(1e-300)).numpy(),
                "min_port": mp.numpy(), "finite": fin.numpy()}


def part_explode(a):
    """random の順序なしの版で内部変数 |z| が 1e6 を超えた（爆発した）組と，無作為に選んだ組（各 a.n_explode 個まで）を，
    同じ重みの受動的な版と並べて回し直し，静止状態からの累積の供給の最小を比べる（刻みの設定は学習と同じ (4, 2)）."""
    out = Path(a.out)
    F = {k: v for f in sorted(out.glob("random_free*.npz")) for k, v in np.load(f).items()}
    U = torch.as_tensor(np.stack([multisine(P_RAND, 1 / P_RAND, 0.4, r, N_PER_RAND, seed=7) for r in RMS_RAND], 1)[..., None])
    L = N_PER_RAND * P_RAND + 1
    res = {"note": "静止状態からの累積の供給の最小 / Σ|項|。受動的な系なら ≥ 0（端子は標本からの近似を含む，ポートは厳密）", "scales": {}}
    for scale in a.scales:
        key = f"s{scale}_n4_i2_zmax"
        if key not in F:
            continue
        zf = F[key]
        with np.errstate(invalid="ignore"):
            boom = np.flatnonzero((~np.isfinite(zf) | (zf > 1e6)).any(1))
        rng = np.random.default_rng(scale)
        sets = {"exploded": boom[:a.n_explode], "random": np.sort(rng.choice(a.n, min(a.n_explode, a.n), replace=False))}
        res["scales"][str(scale)] = {"n_exploded_total": int(len(boom))}
        for nm, idx in sets.items():
            if len(idx) == 0:
                continue
            r2 = {}
            for version in ("passive", "free"):
                t0 = time.time()
                models = [make_random(version, scale, int(i)) for i in idx]
                ens = Ensemble(models); ens.set(4, 2)
                x0 = torch.zeros(ens.n, U.shape[1], models[0].n_x, dtype=torch.float64)
                r = run_cumulative(ens, x0, U, L)
                fin = r["finite"]
                tol = 1e-9
                r2[version] = {"n_models": int(len(idx)), "n_nonfinite_rows": int((~fin).sum()),
                               "n_models_port_neg": int(((r["min_port_norm"] < -tol) & fin).any(1).sum()),
                               "n_models_term_neg": int(((r["min_term_norm"] < -1e-3) & fin).any(1).sum()),
                               "min_port_norm": float(np.min(r["min_port_norm"][fin])) if fin.any() else None,
                               "min_term_norm": float(np.min(r["min_term_norm"][fin])) if fin.any() else None,
                               "median_min_port_norm": float(np.median(r["min_port_norm"][fin])) if fin.any() else None,
                               "time_s": time.time() - t0}
                print(f"×{scale} {nm}（{len(idx)} 組）{version}：累積のポートの供給が負になった組 {r2[version]['n_models_port_neg']}，"
                      f"最小 {r2[version]['min_port_norm']}，端子で −1e-3 未満 {r2[version]['n_models_term_neg']}，"
                      f"最小 {r2[version]['min_term_norm']}，有限でない行 {r2[version]['n_nonfinite_rows']}，{r2[version]['time_s']:.0f} s",
                      flush=True)
            res["scales"][str(scale)][nm] = r2
            (out / f"explode{a.tag}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))


# ---------------------------------------------------------------------------------------------------------------- trained
def find_run(roots, cond, seed):
    data = "boucwen_v1_1p"
    if "/" in cond:                                              # "データ/条件" の形（11-06 夜：型 3 の記憶用・外挿用の重み）
        data, cond = cond.split("/", 1)
    for r in roots:
        d = Path(r) / data / cond / f"s{seed}"
        if (d / "result.json").exists() and (d / "best.pt").exists():
            return d
    return None


def tr_inputs():
    """Bouc–Wen の物理の単位の multisine（(L, B)，N）と，その説明."""
    fs = 750.0
    cols, meta = [], []
    for (name, lo, hi) in TR_BANDS:
        for r in TR_RATIOS:
            cols.append(multisine(TR_PERIOD, lo / fs, hi / fs, 50.0 * r, TR_NPER, seed=11))
            meta.append({"band": name, "lo_hz": lo, "hi_hz": hi, "rms_ratio": r})
    return np.stack(cols, 1), meta


def part_trained(a):
    from eval_hyst import load_run
    out = Path(a.out)
    Uphys, meta = tr_inputs()
    res = {"inputs": meta, "period": TR_PERIOD, "n_periods": TR_NPER, "settings": SETTINGS, "models": {}}
    arrays = {}
    for label, cond, kind in TRAINED:
        if a.only and not any(k in label or k in cond for k in a.only):
            continue
        got = [(s, find_run(a.roots, cond, s)) for s in range(5)]
        got = [(s, r) for s, r in got if r is not None]
        if not got:
            print("見つからない：", cond); continue
        models, x0s = [], []
        for s, r in got:
            args, cfg, ds, norm, model, enc = load_run(r)
            if a.perturb > 0:                                      # 学習済みの重みの近傍：各テンソルに N(0, (perturb·std)²) を足す（std が 0 なら perturb·max(|θ|, 1)）
                g = torch.Generator().manual_seed(1000 + s)
                with torch.no_grad():
                    for prm in model.parameters():
                        sc = float(prm.std()) if prm.numel() > 1 else 0.0
                        sc = sc if sc > 0 else max(float(prm.abs().max()), 1.0)
                        prm.add_(a.perturb * sc * torch.randn(prm.shape, generator=g, dtype=prm.dtype))
            B = Uphys.shape[1]; n_lag = args["n_lag"]
            with torch.no_grad():
                x0s.append(enc(torch.as_tensor(norm.u(np.zeros((B, n_lag, 1)))), torch.as_tensor(norm.y(np.zeros((B, n_lag, 1))))))
            models.append(model)
        trained_sub, trained_it = models[0].substeps, models[0].dg_iters
        ens = Ensemble(models)
        U = torch.as_tensor(norm.u(Uphys[..., None]))
        res["models"][label] = {"cond": cond, "kind": kind, "seeds": [s for s, _ in got],
                                "trained_substeps": trained_sub, "trained_dg_iters": trained_it, "settings": {}}
        for (ns, ni) in SETTINGS:
            if kind == "verlet" and ni != SETTINGS[0][1]:
                continue                                         # Verlet の中核は dg_iters を使わない
            t1 = time.time()
            ens.set(ns, ni)
            r = run_budget(ens, torch.stack(x0s), U, TR_PERIOD, TR_NPER)
            st = stats(r)
            st["time_s"] = time.time() - t1
            st["zmax"] = float(np.nanmax(np.where(np.isfinite(r["zmax"]), r["zmax"], np.nan)))
            st["per_seed"] = {k: [[None if not np.isfinite(v) else float(v) for v in row] for row in r[k]]
                              for k in ("viol_rel", "W_norm", "W_port_norm", "rel_diff", "zmax")}
            res["models"][label]["settings"][f"substeps{ns}_iters{ni}"] = st
            for k, v in r.items():
                arrays[f"{cond}_n{ns}_i{ni}_{k}"] = v
            print(f"{label} substeps {ns} iters {ni}：破れの最大 {st['viol_abs_max']:.3g}（相対 {st['viol_rel_max']:.3g}），"
                  f"丸めを超える seed {st['n_models_viol']}/{st['n_models']}，発散 {st['n_diverged']}，W<0 {st['n_W_neg']}/{st['n_steady']}"
                  f"（最小 {st['min_W_norm']}），W_port<0 {st['n_W_port_neg']}（最小 {st['min_W_port_norm']}），|z| の最大 {st['zmax']:.3g}，"
                  f"{st['time_s']:.0f} s", flush=True)
            (out / f"trained{a.tag}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
            np.savez_compressed(out / f"trained{a.tag}.npz", **arrays)


# ---------------------------------------------------------------------------------------------------------------- slopes
@torch.no_grad()
def train_zmax(models, encs, norm, ds, n_lag):
    """学習の入力（8192 点）を静止状態から回したときの |z| の最大（正規化した単位，seed ごと）。seed をまとめて vmap で回す."""
    u = torch.as_tensor(norm.u(ds["train"]["u"][0]))                 # (N, 1)
    x = torch.stack([enc(torch.as_tensor(norm.u(np.zeros((1, n_lag, 1)))), torch.as_tensor(norm.y(np.zeros((1, n_lag, 1)))))
                     for enc in encs])                               # (S, 1, n_x)
    ens = Ensemble(models)
    m = models[0].m
    zm = torch.zeros(len(models), dtype=torch.float64)
    N = u.shape[0]
    for k in range(N):
        _, x, _, _ = ens.step(x, u[k:k + 1], u[min(k + 1, N - 1):min(k + 1, N - 1) + 1])
        zm = torch.maximum(zm, x[:, 0, 2:2 + m].abs().amax(-1))
    return zm.numpy()


@torch.no_grad()
def part_slopes(a):
    from eval_hyst import load_run
    out = Path(a.out)
    zc = {}                                                      # 検証 1 で通った |z| の最大（cycle_bw*.json の zmax）
    for f in sorted(out.glob("cycle_bw*.json")):
        d = json.loads(f.read_text())
        for label, mm in d.get("models", {}).items():
            for sd, dd in mm["seeds"].items():
                if "zmax" in dd:
                    v = [t for t in dd["zmax"] if t is not None and np.isfinite(t)]
                    if v:
                        zc[(mm["cond"], sd)] = max(v)
    zt = {}                                                      # trained で通った |z| の最大
    ft = out / f"trained{a.tag}.json"
    if ft.exists():
        d = json.loads(ft.read_text())
        for label, mm in d["models"].items():
            for key, st in mm["settings"].items():
                if key != "substeps4_iters2":
                    continue
                for i, sd in enumerate(mm["seeds"]):
                    v = [t for t in st["per_seed"]["zmax"][i] if t is not None]
                    if v:
                        zt[(mm["cond"], str(sd))] = max(v)
    res = {"note": "z は正規化した単位（内部変数の力 / 入力の標準偏差）。sym=True なので a は |z| の関数。L ≤ U ⇔ a_L ≤ a_U", "models": {}}
    for label, cond, kind in TRAINED:
        if kind == "verlet":
            continue
        rows = {}
        got = [(s, find_run(a.roots, cond, s)) for s in range(5)]
        got = [(s, r) for s, r in got if r is not None]
        loaded = [load_run(r) for s, r in got]
        args, cfg, ds, norm = loaded[0][:4]
        z_trs = train_zmax([l[4] for l in loaded], [l[5] for l in loaded], norm, ds, args["n_lag"])
        for i, (s, r) in enumerate(got):
            model = loaded[i][4]
            z_tr = float(z_trs[i])
            z_cy = zc.get((cond, str(s)), float("nan"))
            z_st = zt.get((cond, str(s)), float("nan"))
            zref = np.nanmax([z_tr, z_cy, z_st])
            Z = max(5 * zref, 1.0)
            zg = torch.linspace(0, Z, 20001, dtype=torch.float64)[:, None]
            aL, aU = model._a(zg)
            phi = model.phi_ref(zg)
            aL, aU, phi, zz = aL[:, 0].numpy(), aU[:, 0].numpy(), phi[:, 0].numpy(), zg[:, 0].numpy()
            margin = aU - aL                                     # U − L = φ_ref·(a_U − a_L)
            d = {"z_train": z_tr, "z_cycle": z_cy, "z_stress": z_st, "grid_max": Z}
            for nm, zr in (("train", z_tr), ("cycle", z_cy), ("stress", z_st), ("2x_max", 2 * zref), ("5x_max", 5 * zref)):
                if not np.isfinite(zr):
                    continue
                sel = zz <= zr
                d[f"min_aU_minus_aL_{nm}"] = float(margin[sel].min())
                d[f"L_le_U_{nm}"] = bool(margin[sel].min() >= 0)
                d[f"frac_aL_gt_1_{nm}"] = float((aL[sel] > 1).mean())     # モデル自身の蓄積関数の条件 a_L ≤ 1 の破れ
                d[f"frac_aU_lt_1_{nm}"] = float((aU[sel] < 1).mean())     # 同じく 1 ≤ a_U の破れ
                d[f"max_aL_{nm}"] = float(aL[sel].max()); d[f"min_aU_{nm}"] = float(aU[sel].min())
            neg = np.flatnonzero(margin < 0)
            d["first_z_L_gt_U"] = float(zz[neg[0]]) if neg.size else None
            d["aL_at_0"], d["aU_at_0"] = float(aL[0]), float(aU[0])
            rows[str(s)] = d
            print(f"{label} s{s}：|z| 学習 {z_tr:.3g}・検証 1 {z_cy:.3g}・trained {z_st:.3g}，"
                  f"min(a_U − a_L)（通った範囲）{d.get('min_aU_minus_aL_stress', d.get('min_aU_minus_aL_train')):.3g}，"
                  f"L > U になる最初の |z| {d['first_z_L_gt_U']}，a_L > 1 の割合（学習の範囲）{d['frac_aL_gt_1_train']:.2f}，"
                  f"a_U < 1 の割合 {d['frac_aU_lt_1_train']:.2f}", flush=True)
        res["models"][label] = {"cond": cond, "kind": kind, "seeds": rows}
        (out / f"slopes{a.tag}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    res["mr_hystport_free"] = slopes_mr(a)
    (out / f"slopes{a.tag}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))


@torch.no_grad()
def slopes_mr(a, conds=("hystport_n_hyst-4_hyst-free", "hystport_n_hyst-4")):
    """MR ダンパの hystport（内部変数 4 個）。a_L,j・a_U,j は 4 個の |z| すべての関数なので，格子ではなく通った状態の上で
    a_L,j(z) ≤ a_U,j(z) を調べる（内部変数が複数なら，分けた蓄積関数で受動的と言うための必要条件にとどまる）。
    状態は，学習の記録（3499 点，状態 0 から）と検証 1 の正弦波・multisine（速度の 0 = 物理の 0，6 窓）で通ったもの."""
    from stress_cycle_work import MR, input_matrix, input_specs, load_mr_torch, mr_data
    st = mr_data()
    d = np.load(ROOT / "data" / "mrdamper" / "data.npz")
    specs = input_specs(MR, st["us"])
    Vs = input_matrix(specs, MR, 6 * MR["chunk"])
    out = {}
    for cond in conds:
        rows = {}
        for s in range(10):
            run = None
            for r in a.roots:
                q = Path(r) / "mrdamper" / cond / f"s{s}"
                if (q / "best.pt").exists():
                    run = q; break
            if run is None:
                continue
            _, model = load_mr_torch(run, st)
            U = ((d["V"] - model.vel_um) / st["us"])[:, None]               # 学習の記録（1 行）。その run の速度の中心で正規化
            U2 = (Vs - model.vel_um) / st["us"]                               # 検証 1 の入力（速度の 0 = 物理の 0）
            res_s = {}
            for nm, UU in (("train", U), ("cycle", U2)):
                Ut = torch.as_tensor(UU)
                x = torch.zeros(Ut.shape[1], model.n_x, dtype=torch.float64)
                mins = torch.full((model.m,), float("inf"), dtype=torch.float64); nviol = 0; ntot = 0
                aLmax = torch.zeros(model.m, dtype=torch.float64); aUmin = torch.full((model.m,), float("inf"), dtype=torch.float64)
                zmax = torch.zeros(model.m, dtype=torch.float64)
                for k in range(Ut.shape[0]):
                    z = x[:, 1:]
                    aL, aU = model._a(z)
                    mrg = aU - aL
                    mins = torch.minimum(mins, mrg.amin(0)); nviol += int((mrg < 0).any(1).sum()); ntot += z.shape[0]
                    aLmax = torch.maximum(aLmax, aL.amax(0)); aUmin = torch.minimum(aUmin, aU.amin(0))
                    zmax = torch.maximum(zmax, z.abs().amax(0))
                    x = model.step(x, Ut[k][:, None])
                res_s[nm] = {"min_aU_minus_aL": [float(v) for v in mins], "frac_states_L_gt_U": nviol / max(ntot, 1),
                             "max_aL": [float(v) for v in aLmax], "min_aU": [float(v) for v in aUmin], "zmax": [float(v) for v in zmax]}
            rows[str(s)] = res_s
            print(f"MR {cond} s{s}：min(a_U − a_L) 学習 {min(res_s['train']['min_aU_minus_aL']):.3g}・検証 1 "
                  f"{min(res_s['cycle']['min_aU_minus_aL']):.3g}，L > U の状態の割合 {res_s['cycle']['frac_states_L_gt_U']:.3g}，"
                  f"a_L の最大 {max(res_s['cycle']['max_aL']):.3g}，a_U の最小 {min(res_s['cycle']['min_aU']):.3g}", flush=True)
        out[cond] = rows
    return out


# ---------------------------------------------------------------------------------------------------------------- summary
def part_summary(a):
    out = Path(a.out)
    summ = {}
    for v in ("passive", "free"):
        fs = sorted(out.glob(f"random_{v}*.json"))
        for f in fs:
            d = json.loads(f.read_text())
            summ.setdefault("random", {}).setdefault(v, {}).update(d["results"])
    # 対になった比較（同じ重みで受動的な版と順序なし）
    pairs = {}
    fp, ff = sorted(out.glob("random_passive*.npz")), sorted(out.glob("random_free*.npz"))
    if fp and ff:
        P = {k: v for f in fp for k, v in np.load(f).items()}
        F = {k: v for f in ff for k, v in np.load(f).items()}
        for key in P:
            if not key.endswith("_n_viol_steps") or key not in F:
                continue
            base = key[:-len("_n_viol_steps")]
            pv, fv = (P[key] > 0) & P[base + "_finite"], (F[key] > 0) & F[base + "_finite"]
            zp, zf = P[base + "_zmax"], F[base + "_zmax"]
            with np.errstate(invalid="ignore"):
                big_f = ~np.isfinite(zf) | (zf > 1e6)
                big_p = ~np.isfinite(zp) | (zp > 1e6)
            sp_, sf_ = P[base + "_rel_diff"], F[base + "_rel_diff"]
            pairs[base] = {"passive_viol_models": int(pv.any(1).sum()), "free_viol_models": int(fv.any(1).sum()),
                           "free_only": int((fv.any(1) & ~pv.any(1)).sum()),
                           "free_diverged_models": int((~F[base + "_finite"]).any(1).sum()),
                           "passive_diverged_models": int((~P[base + "_finite"]).any(1).sum()),
                           # 内部変数 |z| が 1e6 を超えた（爆発した）組。同じ重みの受動的な版と比べる（学習の入力の |z| は 1 程度）
                           "free_zmax_gt_1e6_models": int(big_f.any(1).sum()),
                           "passive_zmax_gt_1e6_models": int(big_p.any(1).sum()),
                           "free_only_zmax_gt_1e6": int((big_f.any(1) & ~big_p.any(1)).sum()),
                           "median_zmax_passive": float(np.nanmedian(np.where(np.isfinite(zp), zp, np.nan))),
                           "median_zmax_free": float(np.nanmedian(np.where(np.isfinite(zf), zf, np.nan))),
                           "steady_rows_passive": int((np.nan_to_num(sp_, nan=1.0) < 5e-2).sum()),
                           "steady_rows_free": int((np.nan_to_num(sf_, nan=1.0) < 5e-2).sum())}
    summ["random_pairs"] = pairs
    for nm in ("trained", "slopes", "explode"):
        f = out / f"{nm}.json"
        if f.exists():
            d = json.loads(f.read_text())
            if nm == "trained":
                for label, mm in d["models"].items():
                    for key, st in mm["settings"].items():
                        st.pop("per_seed", None)
            summ[nm] = d
    (out / "stress_random_summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1))
    # 表示
    for v, dv in summ.get("random", {}).items():
        for sc, ds in dv.items():
            for key, st in ds.items():
                print(f"random {v} ×{sc} {key}：破れの最大 {st['viol_abs_max']:.3g}（相対 {st['viol_rel_max']:.3g}），"
                      f"丸めを超える組 {st['n_models_viol']}/{st['n_models']}，発散 {st['n_diverged']}，W<0 {st['n_W_neg']}/{st['n_steady']}，"
                      f"W_port<0 {st['n_W_port_neg']}（最小 {st['min_W_port_norm']}）")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["random", "explode", "trained", "slopes", "summary"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--version", choices=list(VERSION_KW), default="passive")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--n-explode", type=int, default=100, help="explode：回し直す組の数（爆発した組・無作為の組それぞれ）")
    ap.add_argument("--scales", type=int, nargs="+", default=SCALES)
    ap.add_argument("--roots", nargs="*", default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--only", nargs="*", default=None, help="trained：条件の名前か札にこの文字列を含むものだけ")
    ap.add_argument("--perturb", type=float, default=0.0, help="trained：学習済みの重みの近傍（各テンソルに N(0, (perturb·std)²) を足す。--tag で結果を分ける）")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    torch.set_default_dtype(torch.float64)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    a.roots = a.roots or [str(out / "runs"), str(ROOT / "runs")]
    a.tag = f"__{a.tag}" if a.tag else ""
    t0 = time.time()
    {"random": part_random, "explode": part_explode, "trained": part_trained, "slopes": part_slopes,
     "summary": part_summary}[a.part](a)
    print(f"{a.part}：計 {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
