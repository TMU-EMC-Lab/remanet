#!/usr/bin/env python3
"""検証 1：周期的な入力で定常になるまで回し，最後の 1 周期の仕事 W を測る（モデルの蓄積関数によらない受動性の試験，10-21）.

離散時間受動性の追加検証。順序なしの版の受動性の破れは，
そのモデル自身の蓄積関数に対して測っただけで，受動でないことの証明にならない。そこで，どの蓄積関数にもよらない量
（定常の 1 周期で入力がする仕事）を，学習済みのすべてのモデルで測る。

量（受動的な系なら，定常の周期では蓄積が元に戻るので，どの蓄積関数に対しても W ≥ 0。W < 0 なら周期ごとにエネルギーを生む）
  Bouc–Wen（力 u [N] → 変位 y [m]，750 Hz）：W = Σ_k u_k (y_{k+1} − y_{k−1})/2 [J]（1 窓 = 1500 点 = 2 s。どの入力でも整数個の
    周期）。周期的な列なら，台形の和 Σ ½(u_k + u_{k+1})(y_{k+1} − y_k) と厳密に同じ値になる（和を並べ替えると一致する）
  MR ダンパ（速度 V [cm/s] → 力 F [N]，200 Hz）：W = s Σ_k (F_k − F̄) V_k Δt [N·cm]（s = sign(mean(F·V)) = −1：データの力は
    ダンパが加振機を押し返す向き。F̄ は窓の平均。1 窓 = 800 点 = 4 s）。窓の中で ΣV_k = 0（入力の作り方による）なので，
    力の一定の偏り F_0（hystport の y0 など）を引いても引かなくても同じ値。速度の一定の偏り c にもよらない
    （Σ(F_k − F̄)(V_k − c) = Σ(F_k − F̄)V_k）
  正規化した W：W / Σ_k |各項|（−1〜1）。最後の 2 窓の出力の差 max|Δy| / max|y − ȳ| で定常を確かめる（rel_diff）。
    集計には rel_diff < 0.05 かつ 最後の 2 窓の正規化した W の差 < 1e-3 の行を使い，rel_diff < 1e-4（厳密に周期的）の行の数も残す
    （学習したモデルには，強制振動に重なった小さな非整合な振動が 32 s 回しても 1 % ほど残る行がある。そのような行でも W は
    窓ごとに 1e-5 程度しか変わらない）
  提案の型（PHHyst）は，端子の供給 s_k（補間した入力の力 × 内部の運動量。step(…, return_supply=True)）の 1 周期の和 W_port も残す。
    蓄積関数を使わない量で，受動的な版なら定常で W_port ≥ 0 が保証される。端子の標本から計算した W との差は，入力の補間と
    標本の間の仕事の近似の違い
入力（どのモデルにも同じもの。静止状態から始め，最初の 1 窓は振幅を 0 から 1 へ余弦で上げる）
  正弦波：Bouc–Wen は 0.5, 1, 2, 5, 20, 80, 150, 250 Hz（学習の帯域は 5〜150 Hz），MR は 0.25, 0.5, 1, 2, 5, 10, 20, 40 Hz
    （学習の速度の 90 % のパワーは 1〜10 Hz）。振幅は正弦波の RMS が学習の RMS（50 N，6.54 cm/s）の 0.5, 0.71, 1, 1.41, 2 倍
  multisine：周期 1 窓，位相はランダム（2 通り），振幅は平ら。帯域の中・下・上・広帯域 × RMS が学習の 1, 2 倍
  MR は速度の 0 を物理の 0（c = 0，変位も周期的になる。主）と，学習データの平均 c = ū（正規化した速度の 0。hystport・受動 REN の
  保証はこちらの速度について）の 2 通りで回す
真の系（Bouc–Wen，scripts/boucwen_sim.py と同じ式・同じ Newmark 法・15 kHz の積分と decimate）でも同じ量を計算し，750 Hz の
  標本だけから W を計算することの誤差（15 kHz の値との差）と，真の系の正規化した W の最小を誤差の床として示す。
提案の型（PHHyst，hystport，受動 REN）は，モデル自身の供給と蓄積関数の収支（own_diss = Σ供給 − ΔE，受動的なら ≥ 0）も残す。

  OMP_NUM_THREADS=1 .venv/bin/python scripts/stress_cycle_work.py bw --out <dir>          # Bouc–Wen の torch のモデル
  OMP_NUM_THREADS=1 .venv/bin/python scripts/stress_cycle_work.py bw_true --out <dir>     # 真の Bouc–Wen
  OMP_NUM_THREADS=1 .venv_deepsi/bin/python scripts/stress_cycle_work.py bw_subnet --out <dir>
  OMP_NUM_THREADS=1 .venv/bin/python scripts/stress_cycle_work.py mr --out <dir>
  OMP_NUM_THREADS=1 .venv_deepsi/bin/python scripts/stress_cycle_work.py mr_subnet --out <dir>
  .venv/bin/python scripts/stress_cycle_work.py figs --out <dir>                          # まとめ（json）と図 2 枚
重みは --roots の順に探す（既定：<out>/runs，リポジトリの runs）。結果は <out>/cycle_<part>.json。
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

P2 = "phhyst_n_path-2_dg_iters-2_energy_fix-True_sym-True"
# （表示名，条件，seed，種類）。種類：phhyst・greybox は seed をまとめて vmap，seq は seed ごと，subnet は deepSI
BW_MODELS = [
    ("提案（受動的・2 次・250 エポック）", f"{P2}_input_interp-quadratic_E39cont", range(5), "phhyst"),
    ("順序なし（直線・100 エポック）", f"{P2}_hyst-free_E38", range(5), "phhyst"),
    ("順序なし（2 次・100 エポック）", f"{P2}_hyst-free_input_interp-quadratic_E45", range(5), "phhyst"),
    ("提案の基本の設定（直線・100 エポック）", f"{P2}_E19", range(5), "phhyst"),     # E38 の対照（順序の制約だけが違う）
    ("提案の途中（2 次・100 エポック）", f"{P2}_input_interp-quadratic_E34", range(5), "phhyst"),     # E45 の対照
    ("順序なし（2 次・250 エポック）", f"{P2}_hyst-free_input_interp-quadratic_E45cont", range(5), "phhyst"),   # 10-22：途中の重みを最終に替えた
    ("Verlet 版（保証なし）", "phhyst_n_path-1_dg_iters-1_conservative-verlet_sym-True_E15", range(5), "phhyst"),
    ("灰色の箱＋L-BFGS", "phhyst_mlpz_n_path-1_conservative-verlet_sym-True_E31_lbfgs", range(5), "greybox"),
    ("pH NN（RK4）", "phnn_n_x-3_dt-0.3_input_interp-linear_E15", range(5), "seq"),
    ("SUBNET（15 万反復）", "subnet_deepsi_default_150k", range(5), "subnet"),
]
MR_MODELS = [
    ("提案（内部変数 4）", "hystport_n_hyst-4", "torch"),
    ("順序なし", "hystport_n_hyst-4_hyst-free", "torch"),
    ("緩和なし", "hystport_n_hyst-4_relax-none", "torch"),
    ("SUBNET（2 万反復）", "subnet_deepsi_default", "subnet"),
    ("SUBNET（3000 反復）", "subnet_deepsi_it3000", "subnet"),
    ("SS-NN", "ssnn_n_x-4_width-15", "torch"),
    ("GRU", "gru_n_h-8", "torch"),
    ("LSTM", "lstm_n_h-8", "torch"),
    ("受動 REN", "ren_passive_n_x-4_n_v-16", "torch"),          # paper_tables の MR_MODELS で検証の中央値が最小の設定
    ("dynoNet 型", "wh_nn_n_ch-8_n_mid-4_f2-True", "torch"),   # 同上
    ("GP-NARX", "gp_narx_valsel", "gp"),
    ("Bouc–Wen＋粘性", "mr_boucwen", "torch"),
    ("Spencer ら", "mr_spencer", "torch"),
]
# 速度の中心を物理の 0 にして学習し直した版（mrdamper.py --vel-center zero，10-24）。MR_MODELS の番号を変えないよう別に置き，
# cyclework_reeval.py の --only 13 14 で選ぶ（MR_MODELS_ALL の番号）
MR_MODELS_VZERO = [
    ("提案（物理の 0）", "hystport_n_hyst-4_vzero", "torch"),
    ("順序なし（物理の 0）", "hystport_n_hyst-4_hyst-free_vzero", "torch"),
]
# 11-05（E55）：MR ダンパの pH NN（RK4・離散勾配）と DMLP（物理の 0 点）。cyclework_reeval.py の --only 15 16 17。条件は検証で選んだ大きさに合わせて書き換える
MR_MODELS_E55 = [
    ("pH NN（RK4，物理の 0）", "phnn_port_n_x-3_dt-0.3_vzero", "torch"),
    ("pH NN（離散勾配，物理の 0）", "phnn_dg_port_n_x-3_dt-0.3_dg_iters-5_energy_fix-True_vzero", "torch"),
    ("DMLP（物理の 0）", "dmlp_n_x-4_width-32_layers-2_vzero", "torch"),
    ("散逸的な neural ODE（公式のモデル，物理の 0）", "ddm_port_n_x-3_dt-0.3_eps_P-1.0_vzero", "torch"),      # --only 18（11-06，課題 I）
    ("提案の緩和なし（物理の 0）", "hystport_n_hyst-4_relax-none_vzero", "torch"),                                  # --only 19（11-06，課題 J）
    ("提案の静止で 0 の緩和（物理の 0）", "hystport_n_hyst-4_relax-path_g_max-100_vzero", "torch"),                   # --only 20（11-06，課題 M）
]
MR_MODELS_ALL = MR_MODELS + MR_MODELS_VZERO + MR_MODELS_E55
MR_SEEDS = range(10)

BW = dict(fs=750.0, chunk=1500, rms=50.0, freqs=[0.5, 1, 2, 5, 20, 80, 150, 250],
          bands=[("帯域の中", 5.0, 150.0), ("帯域の下", 0.5, 5.0), ("帯域の上", 150.0, 300.0), ("広帯域", 0.5, 300.0)])
MR = dict(fs=200.0, chunk=800, rms=None, freqs=[0.25, 0.5, 1, 2, 5, 10, 20, 40],
          bands=[("帯域の中", 1.0, 10.0), ("帯域の下", 0.25, 1.0), ("帯域の上", 10.0, 40.0), ("広帯域", 0.25, 40.0)])
AMP_RATIOS = [0.5, 0.7071, 1.0, 1.4142, 2.0]          # 正弦波の RMS / 学習の RMS
MS_RATIOS = [1.0, 2.0]                                # multisine の RMS / 学習の RMS
MS_REAL = 2                                           # multisine の位相の実現の数
K_MIN, K_MAX = 6, 16                                  # 窓の数の最小・最大
TOL_STOP = 1e-7                                       # すべての行の rel_diff がこれ未満なら止める
TOL_STRICT = 1e-4                                     # 厳密に周期的とみなす rel_diff（数だけ報告する）
TOL_OK = 5e-2                                         # 集計に使う行：rel_diff < TOL_OK かつ 最後の 2 窓の正規化した W の差 < TOL_DW
TOL_DW = 1e-3                                         # （出力に小さな非整合な振動が残っても，W は窓ごとに 1e-5 程度しか変わらない）
MR_SIGN = None                                        # main で config から読む（−1）


# ---------------------------------------------------------------------------------------------------------------- 入力
def input_specs(P: dict, rms: float, offsets=(0.0,)):
    """入力の一覧（dict のリスト）。時刻の関数として何点でも評価できる（真の系の 15 kHz でも同じ信号）."""
    T = P["chunk"] / P["fs"]
    specs = []
    for c0 in offsets:
        for f in P["freqs"]:
            for r in AMP_RATIOS:
                specs.append({"kind": "sine", "f": float(f), "ratio": r, "amp": r * rms * math.sqrt(2), "offset": c0})
        for (name, lo, hi) in P["bands"]:
            fk = np.arange(1, int(round(hi * T)) + 1) / T
            fk = fk[(fk >= lo - 1e-9) & (fk <= hi + 1e-9)]
            for r in MS_RATIOS:
                for s in range(MS_REAL):
                    ph = np.random.default_rng([s, int(lo * 100), int(hi * 100)]).uniform(0, 2 * np.pi, len(fk))
                    a = r * rms * math.sqrt(2 / len(fk))           # 周期の上で直交するので RMS = a√(n/2)
                    specs.append({"kind": "multisine", "band": name, "lo": lo, "hi": hi, "ratio": r, "real": s, "offset": c0,
                                  "freqs": fk.tolist(), "phases": ph.tolist(), "a": a})
    return specs


def eval_input(spec: dict, t: np.ndarray, t_ramp: float) -> np.ndarray:
    env = np.where(t < t_ramp, 0.5 * (1 - np.cos(np.pi * np.clip(t / t_ramp, 0, 1))), 1.0)
    if spec["kind"] == "sine":
        v = spec["amp"] * np.sin(2 * np.pi * spec["f"] * t)
    else:
        f, ph = np.asarray(spec["freqs"]), np.asarray(spec["phases"])
        v = np.zeros_like(t)
        for fi, pi in zip(f, ph):                                 # 成分ごとに足す（大きな配列を作らない）
            v += np.cos(2 * np.pi * fi * t + pi)
        v *= spec["a"]
    return spec["offset"] + env * v


def input_matrix(specs, P, n_samples):
    t = np.arange(n_samples) / P["fs"]
    return np.stack([eval_input(s, t, P["chunk"] / P["fs"]) for s in specs], 1)        # (L, B)


# ---------------------------------------------------------------------------------------------------------------- 回し方
class _OneStep(nn.Module):
    """functional_call で seed をまとめて回すための包み：1 標本の (y_k, x_{k+1}, 供給 s_k, E(x_k))."""

    def __init__(self, m, supply: bool):
        super().__init__()
        self.m, self.supply = m, supply

    def forward(self, x, u, un):
        y = self.m.output(x, u)
        if self.supply:
            x1, s = self.m.step(x, u, un, return_supply=True)
            return y, x1, s, self.m.energy(x)
        x1 = self.m.step(x, u, un) if getattr(self.m, "uses_next_input", False) else self.m.step(x, u)
        z = torch.zeros_like(y)
        return y, x1, z, z


class Stepper:
    """同じ形のモデル（seed 違い）をまとめて 1 標本進める。x：(S, B, n_x)，u・un：(B, n_u)（全 seed で共通）."""

    def __init__(self, models, supply=False, use_vmap=True):
        self.wraps = [_OneStep(m, supply) for m in models]
        self.vm = use_vmap and len(models) > 1
        if self.vm:
            from torch.func import functional_call, stack_module_state, vmap
            params, bufs = stack_module_state(self.wraps)
            base = copy.deepcopy(self.wraps[0]).to("meta")
            self.fn = vmap(lambda p, b, x, u, un: functional_call(base, (p, b), (x, u, un)), in_dims=(0, 0, 0, None, None))
            self.pb = (params, bufs)

    def __call__(self, x, u, un):
        if self.vm:
            return self.fn(*self.pb, x, u, un)
        outs = [w(x[i], u, un) for i, w in enumerate(self.wraps)]
        return tuple(torch.stack(t) for t in zip(*outs))


@torch.no_grad()
def run_periodic(stepper, x, U, chunk, k_min=None, k_max=None, tol=TOL_STOP, zsl=None):
    """1 窓（chunk 点）ずつ回し，k_min 窓以降，最後の 2 窓の出力の差 rel_diff がすべての行で tol 未満（か発散）なら止める.
    U：(k_max·chunk + 2, B, n_u)（正規化）。返り値：y・s・E（(n·chunk + 1, S, B)），窓の数 n，|z| の最大（(S, B)）."""
    k_min, k_max = k_min or K_MIN, k_max or K_MAX
    ys, ss, Es = [], [], []
    S, B = x.shape[0], U.shape[1]
    zmax = torch.zeros(S, B, dtype=torch.float64)
    k, n = 0, 0
    while n < k_max:
        for _ in range(chunk):
            y, x, s, E = stepper(x, U[k], U[k + 1])
            ys.append(y[..., 0]); ss.append(s[..., 0]); Es.append(E[..., 0])
            if zsl is not None:
                zmax = torch.maximum(zmax, torch.nan_to_num(x[..., zsl].abs().amax(-1), nan=float("inf")))
            k += 1
        n += 1
        if n >= k_min:
            Yc = torch.stack(ys[-2 * chunk:])
            a, b = Yc[:chunk], Yc[chunk:]
            rd = (b - a).abs().amax(0) / (b - b.mean(0)).abs().amax(0).clamp_min(1e-300)
            bad = ~torch.isfinite(rd) | (b.abs().amax(0) > 1e8)
            if bool(((rd < tol) | bad).all()):
                break
    y, x, s, E = stepper(x, U[k], U[k + 1])                       # 最後の窓の中心差分に要る y_{n·chunk} と E_{n·chunk}
    ys.append(y[..., 0]); ss.append(s[..., 0]); Es.append(E[..., 0])
    return torch.stack(ys).numpy(), torch.stack(ss).numpy(), torch.stack(Es).numpy(), n, zmax.numpy()


# ---------------------------------------------------------------------------------------------------------------- 仕事
def windows(n, chunk):
    return (n - 1) * chunk, (n - 2) * chunk                         # 最後の窓と，その前の窓の始まり


def rel_diff(y, n, chunk):
    """最後の 2 窓の出力の差 max|Δy| / max|y − ȳ|（y：(L, …)）."""
    k1, k0 = windows(n, chunk)
    a, b = y[k0:k0 + chunk], y[k1:k1 + chunk]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.abs(b - a).max(0) / np.maximum(np.abs(b - b.mean(0)).max(0), 1e-300)


def work_bw(u, y, k0, chunk):
    """Σ_{k ∈ 窓} u_k (y_{k+1} − y_{k−1})/2 と Σ|·|（u：(L, B)，y：(L, …, B)。u は後ろの軸でそろえる）."""
    dy = 0.5 * (y[k0 + 1:k0 + chunk + 1] - y[k0 - 1:k0 + chunk - 1])
    uu = u[k0:k0 + chunk].reshape((chunk,) + (1,) * (dy.ndim - 2) + (u.shape[-1],))
    w = uu * dy
    return w.sum(0), np.abs(w).sum(0)


def work_mr(V, F, k0, chunk, dt, sign):
    """s Σ_{k ∈ 窓} (F_k − F̄) V_k Δt と Σ|·|（V：(L, B)，F：(L, …, B)）."""
    Fw = F[k0:k0 + chunk]; Fw = Fw - Fw.mean(0)
    Vw = V[k0:k0 + chunk].reshape((chunk,) + (1,) * (Fw.ndim - 2) + (V.shape[-1],))
    w = sign * Fw * Vw * dt
    return w.sum(0), np.abs(w).sum(0)


def summarize_rows(W, A, Wp, Ap, rd, fin):
    """seed ごと・入力ごとの値を json にする形に."""
    with np.errstate(invalid="ignore", divide="ignore"):
        Wn, Wpn = W / A, Wp / Ap
    f = lambda a: [None if not np.isfinite(v) else float(v) for v in np.asarray(a, float).ravel()]
    return {"W": f(W), "W_norm": f(Wn), "W_prev_norm": f(Wpn), "abs_work": f(A), "rel_diff": f(rd),
            "finite": [bool(v) for v in np.asarray(fin).ravel()]}


def coarse_input(spec, P):
    """1 周期が 5 標本以下の成分（Bouc–Wen は 150 Hz 以上，MR は 40 Hz）を含む入力か."""
    fmax = spec["f"] if spec["kind"] == "sine" else spec["hi"]
    return bool(P["fs"] / fmax <= 5 + 1e-9)


def find_run(roots, data, cond, seed, files=("best.pt", "best_state.pt", "gp.pt")):
    for r in roots:
        d = Path(r) / data / cond / f"s{seed}"
        if (d / "result.json").exists() and any((d / f).exists() for f in files):
            return d
    return None


# ---------------------------------------------------------------------------------------------------------------- Bouc–Wen
def part_bw(a):
    from eval_hyst import load_run
    specs = input_specs(BW, BW["rms"])
    L = K_MAX * BW["chunk"] + 2
    Uphys = input_matrix(specs, BW, L)                             # (L, B)
    res = {"part": "bw", "inputs": specs, "fs": BW["fs"], "chunk": BW["chunk"], "models": {}}
    for i_m, (label, cond, seeds, kind) in enumerate(BW_MODELS):
        if kind == "subnet" or (a.only and i_m not in a.only):
            continue
        runs = [find_run(a.roots, "boucwen_v1_1p", cond, s) for s in seeds]
        got = [(s, r) for s, r in zip(seeds, runs) if r is not None]
        if not got:
            print("見つからない：", cond, flush=True); continue
        t0 = time.time()
        models, x0s = [], []
        for s, r in got:
            args, cfg, ds, norm, model, enc = load_run(r)
            n_lag = args["n_lag"]; B = len(specs)
            u0 = torch.as_tensor(norm.u(np.zeros((B, n_lag, 1)))); y0 = torch.as_tensor(norm.y(np.zeros((B, n_lag, 1))))
            with torch.no_grad():
                x0s.append(enc(u0, y0))
            models.append(model)
        is_ph = models[0].__class__.__name__ == "PHHyst"
        st = Stepper(models, supply=is_ph, use_vmap=kind in ("phhyst", "greybox"))
        Un = torch.as_tensor(norm.u(Uphys[..., None]))             # 正規化（全 seed で同じ正規化：学習データの統計）
        zsl = slice(2, 2 + models[0].m) if hasattr(models[0], "m") and getattr(models[0], "m", 0) else None
        y, s_, E, n, zmax = run_periodic(st, torch.stack(x0s), Un, BW["chunk"], zsl=zsl)
        yp = norm.y_inv(y)                                         # (n·chunk + 1, S, B)，m
        k1, k0 = windows(n, BW["chunk"])
        W, A = work_bw(Uphys, yp, k1, BW["chunk"]); Wp, Ap = work_bw(Uphys, yp, k0, BW["chunk"])
        rd = rel_diff(yp, n, BW["chunk"])
        fin = np.isfinite(yp).all(0) & (np.abs(yp).max(0) < 1e3)
        out = {"cond": cond, "n_chunks": int(n), "seeds": {}}
        for i, (sd, r) in enumerate(got):
            d = summarize_rows(W[i], A[i], Wp[i], Ap[i], rd[i], fin[i])
            d["run"] = str(r)
            if is_ph:
                # モデルの端子（補間した入力の力 × 内部の運動量）の供給 s_k の 1 周期の和 W_port。蓄積関数を使わない量で，
                # 受動的な版なら定常で ≥ 0 が保証される。own_diss = Σs − ΔE はモデル自身の蓄積関数との収支（≥ 0 が保証）
                sw = s_[k1:k1 + BW["chunk"], i]; dE = E[k1 + BW["chunk"], i] - E[k1, i]
                fl = lambda v: [None if not np.isfinite(t) else float(t) for t in v]
                with np.errstate(invalid="ignore", divide="ignore"):
                    A_s = np.abs(sw).sum(0)
                    d["W_port_norm"] = fl(sw.sum(0) / A_s)
                    d["W_port"] = fl(sw.sum(0) * float(norm.us[0]) * float(norm.ys[0]))     # J（正規化の定数を掛ける）
                    d["own_diss_norm"] = fl((sw.sum(0) - dE) / A_s)
                    d["dE_norm"] = fl(dE / A_s)
                d["zmax"] = [float(v) for v in zmax[i]]
            out["seeds"][str(sd)] = d
        res["models"][label] = out
        wn = np.array([v if v is not None else np.nan for d in out["seeds"].values() for v in d["W_norm"]])
        print(f"{label}：{len(got)} seed，{n} 窓，{time.time() - t0:.0f} s，W_norm の最小 {np.nanmin(wn):.3g}，"
              f"負 {int(np.sum(wn < 0))}/{np.isfinite(wn).sum()}", flush=True)
        (Path(a.out) / f"cycle_bw{a.tag}.json").write_text(json.dumps(res, ensure_ascii=False))
    return res


def newmark_batch(u_int, h):
    """scripts/boucwen_sim.py の newmark_states と同じ式（Newmark 法＋2 変数のニュートン法）を，入力の列（(N, B)）ごとに
    まとめて回す。行ごとの打ち切りの条件も同じ（|Δa| < 1e-12 かつ |Δz| < 1e-14 で止める）。返り値は変位 (N, B)."""
    import boucwen_sim as bs
    P = bs.PARAMS_BENCH
    M, C, K, AL, BE, GA, DE = (P[k] for k in ("m", "c", "k", "alpha", "beta", "gamma", "delta"))
    zdot = lambda v, z: AL * v - BE * (GA * np.abs(v) * z + DE * v * np.abs(z))
    N, B = u_int.shape
    y = np.zeros(B); v = np.zeros(B); z = np.zeros(B)
    a = (u_int[0] - K * y - C * v - z) / M
    out = np.empty((N, B))
    J11 = M + K * h * h / 4 + C * h / 2
    for i in range(N):
        out[i] = y
        if i + 1 == N:
            break
        u1, zd0 = u_int[i + 1], zdot(v, z)
        a1, z1 = a.copy(), z.copy()
        act = np.ones(B, bool)
        for _ in range(20):
            sa = a + a1
            v1 = v + h / 2 * sa; y1 = y + h * v + h * h / 4 * sa
            r1 = M * a1 + K * y1 + C * v1 + z1 - u1
            r2 = z1 - z - h / 2 * (zd0 + zdot(v1, z1))
            dzd_dv = AL - BE * (GA * np.sign(v1) * z1 + DE * np.abs(z1)); dzd_dz = -BE * (GA * np.abs(v1) + DE * v1 * np.sign(z1))
            J21 = -h / 2 * dzd_dv * h / 2; J22 = 1 - h / 2 * dzd_dz
            det = J11 * J22 - J21
            d0 = (J22 * r1 - r2) / det; d1 = (J11 * r2 - J21 * r1) / det
            a1 = np.where(act, a1 - d0, a1); z1 = np.where(act, z1 - d1, z1)
            act &= ~((np.abs(d0) < 1e-12) & (np.abs(d1) < 1e-14))
            if not act.any():
                break
        sa = a + a1
        y, v = y + h * v + h * h / 4 * sa, v + h / 2 * sa
        z, a = z1, a1
    return out


def part_bw_true(a):
    """真の Bouc–Wen：15 kHz で積分して公式と同じ decimate で 750 Hz に。K_TRUE 窓＋decimate の端の 1 窓."""
    import boucwen_sim as bs
    K_TRUE = 8
    specs = input_specs(BW, BW["rms"])
    up = bs.UP
    n750 = (K_TRUE + 1) * BW["chunk"]
    t_int = np.arange(n750 * up) / (BW["fs"] * up)
    t0 = time.time()
    U_int = np.stack([eval_input(s, t_int, BW["chunk"] / BW["fs"]) for s in specs], 1)
    Y_int = newmark_batch(U_int, 1 / (BW["fs"] * up))
    Y = np.stack([bs.decimate(Y_int[:, j]) for j in range(Y_int.shape[1])], 1)        # (n750, B)
    U = U_int[::up]                                                # 750 Hz の入力は 15 kHz の 20 点ごと（帯域制限の信号）
    print(f"真の系：{time.time() - t0:.0f} s", flush=True)
    n = K_TRUE
    k1, k0 = windows(n, BW["chunk"])
    W, A = work_bw(U, Y[:, None], k1, BW["chunk"]); Wp, Ap = work_bw(U, Y[:, None], k0, BW["chunk"])
    rd = rel_diff(Y, n, BW["chunk"])
    # 15 kHz の値（ほぼ連続時間の ∮u dy）。同じ窓を 15 kHz の点で
    W_c, A_c = work_bw(U_int, Y_int[:, None], k1 * up, BW["chunk"] * up)
    d = summarize_rows(W[0], A[0], Wp[0], Ap[0], rd, np.isfinite(Y).all(0))
    with np.errstate(invalid="ignore", divide="ignore"):
        d["W_cont_norm"] = [float(v) for v in (W_c[0] / A_c[0])]
        d["W_cont"] = [float(v) for v in W_c[0]]
    res = {"part": "bw_true", "inputs": specs, "fs": BW["fs"], "chunk": BW["chunk"],
           "models": {"真の系": {"cond": "boucwen_sim（15 kHz，Newmark＋decimate）", "n_chunks": n, "seeds": {"0": d}}}}
    (Path(a.out) / "cycle_bw_true.json").write_text(json.dumps(res, ensure_ascii=False))
    wn = np.array(d["W_norm"]); wc = np.array(d["W_cont_norm"])
    print(f"真の系：W_norm の最小 {wn.min():.4g}，15 kHz との差の最大 {np.abs(wn - wc).max():.3g}，rel_diff の最大 {np.nanmax(rd):.2g}")
    return res


# ---------------------------------------------------------------------------------------------------------------- SUBNET（deepSI）
def load_subnet(run: Path):
    import deepsi_subnet as D
    r = json.loads((run / "result.json").read_text())
    a = argparse.Namespace(**{**{"lookahead": False, "feedthrough": False, "layers": 2, "hidden": 64}, **r["args"]})
    D.LOOKAHEAD = bool(a.lookahead)
    model = D.build(a)
    model.load_state_dict(torch.load(run / "best_state.pt", map_location="cpu"))
    return r, a, model.eval()


@torch.no_grad()
def subnet_run(model, Un, u0n, y0n, lookahead):
    """静止状態（エンコーダに一定値 u0n・y0n の履歴）から，正規化した入力 Un（(L, B)）で回す。返り値は正規化した (L, B)."""
    B = Un.shape[1]
    full = np.concatenate([np.full((model.nb, B), float(u0n)), Un], 0).T          # (B, nb + L)
    if lookahead:
        full = np.stack([full, np.concatenate([full[:, 1:], full[:, -1:]], 1)], -1)
    up = torch.as_tensor(full[:, :model.nb], dtype=torch.float32)
    yp = torch.full((B, model.na), float(y0n))
    uf = torch.as_tensor(full[:, model.nb:], dtype=torch.float32)
    return model(up, yp, uf).numpy().astype(float).T


def part_bw_subnet(a):
    specs = input_specs(BW, BW["rms"])
    L = K_MAX * BW["chunk"] + 1
    Uphys = input_matrix(specs, BW, L)
    res = {"part": "bw_subnet", "inputs": specs, "fs": BW["fs"], "chunk": BW["chunk"], "models": {}}
    for label, cond, seeds, kind in BW_MODELS:
        if kind != "subnet":
            continue
        out = {"cond": cond, "n_chunks": K_MAX, "seeds": {}}
        for s in seeds:
            run = find_run(a.roots, "boucwen_v1_1p", cond, s)
            if run is None:
                print("見つからない：", cond, s); continue
            t0 = time.time()
            r, args, model = load_subnet(run)
            nm = r["norm"]
            U = lambda u: (u - nm["umean"]) / nm["ustd"]
            yn = subnet_run(model, U(Uphys), U(0.0), (0.0 - nm["ymean"]) / nm["ystd"], args.lookahead)
            yp = yn * nm["ystd"] + nm["ymean"]
            k1, k0 = windows(K_MAX, BW["chunk"])
            W, A = work_bw(Uphys, yp[:, None], k1, BW["chunk"]); Wp, Ap = work_bw(Uphys, yp[:, None], k0, BW["chunk"])
            d = summarize_rows(W[0], A[0], Wp[0], Ap[0], rel_diff(yp, K_MAX, BW["chunk"]), np.isfinite(yp).all(0))
            d["run"] = str(run)
            out["seeds"][str(s)] = d
            print(f"{label} s{s}：{time.time() - t0:.0f} s，W_norm の最小 {np.nanmin(np.array(d['W_norm'], float)):.3g}", flush=True)
        res["models"][label] = out
    (Path(a.out) / "cycle_bw_subnet.json").write_text(json.dumps(res, ensure_ascii=False))
    return res


# ---------------------------------------------------------------------------------------------------------------- MR ダンパ
def mr_data():
    d = np.load(ROOT / "data" / "mrdamper" / "data.npz"); V, Fo = d["V"], d["F"]
    cfg = json.loads((ROOT / "data" / "mrdamper" / "config.json").read_text())
    n = 2000
    return {"um": float(V[:n].mean()), "us": float(V[:n].std()), "ym": float(Fo[:n].mean()), "ys": float(Fo[:n].std()),
            "sign": float(np.sign(cfg["mean_FV_train"])), "dt": float(cfg["Ts"])}


def mr_center(run: Path, st):
    """その run の正規化した速度の 0 に当たる物理の速度 [cm/s]：従来（vel_center = mean）は ū = st["um"]，zero なら 0."""
    import mrdamper as MD
    return 0.0 if MD.run_vel_center(run) == "zero" else st["um"]


def load_mr_torch(run: Path, st):
    """mrdamper.py で学習した torch のモデル。model.vel_um にその run の速度の中心 [cm/s] を付ける（正規化は (V − vel_um)/σ_V）."""
    import mrdamper as MD
    r = json.loads((run / "result.json").read_text())
    a = argparse.Namespace(**r["args"])
    if not hasattr(a, "sign"):
        a.sign = st["sign"]
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    d = np.load(ROOT / "data" / "mrdamper" / "data.npz")
    um = mr_center(run, st)
    un, yn = (d["V"] - um) / st["us"], (d["F"] - st["ym"]) / st["ys"]
    model = MD.build(a, un[:a.n_fit], yn[:a.n_fit])
    model.load_state_dict(torch.load(run / "best.pt", map_location="cpu"))
    model = model.double().eval()
    model.vel_um = float(um)
    return a, model


def load_mr_gp(run: Path):
    import gp_narx as G
    ck = torch.load(run / "gp.pt", map_location="cpu")
    sel = ck["selected"]
    task = G.MRTask()
    X, y = task.train_set(sel["na"], sel["nb"], np.asarray(ck["subset"]))
    pred = G.Predictor(G.GP(X.shape[1], sel["kernel"]), ck["params"], X, y)
    return sel, pred


def part_mr(a, subnet=False):
    st = mr_data()
    specs = input_specs(MR, st["us"], offsets=(0.0, st["um"]))
    L = K_MAX * MR["chunk"] + 2
    Vphys = input_matrix(specs, MR, L)                             # (L, B)
    Un = (Vphys - st["um"]) / st["us"]
    res = {"part": "mr_subnet" if subnet else "mr", "inputs": specs, "fs": MR["fs"], "chunk": MR["chunk"], "stats": st,
           "models": {}}
    for i_m, (label, cond, kind) in enumerate(MR_MODELS):
        if (kind == "subnet") != subnet or (a.only and i_m not in a.only):
            continue
        out = {"cond": cond, "seeds": {}}
        t0 = time.time()
        for s in MR_SEEDS:
            run = find_run(a.roots, "mrdamper", cond, s)
            if run is None:
                print("見つからない：", cond, s, flush=True); continue
            own = None
            if kind == "subnet":
                r, args, model = load_subnet(run)
                yn = subnet_run(model, Un[:-1], -st["um"] / st["us"], -st["ym"] / st["ys"], False)[:, None]
                n = K_MAX
            elif kind == "gp":
                import gp_narx as G
                sel, pred = load_mr_gp(run)
                h = 20
                uu = np.concatenate([np.zeros((h, Un.shape[1])), Un[:-1]], 0).T
                yn = G.free_run(pred, uu, np.zeros((Un.shape[1], h)), sel["na"], sel["nb"])[:, h:].T[:, None]
                n = K_MAX
            else:
                args, model = load_mr_torch(run, st)
                Um = (Vphys - model.vel_um) / st["us"]                 # その run の正規化（速度の中心）
                x0 = torch.zeros(1, Um.shape[1], model.n_x, dtype=torch.float64)
                stp = Stepper([model], supply=False, use_vmap=False)
                yn, _, _, n, _ = run_periodic(stp, x0, torch.as_tensor(Um[..., None]), MR["chunk"])
                if model.__class__.__name__ in ("HystPort", "RENPassive"):
                    own = mr_own_supply(model, Um, n)
            Fp = yn * st["ys"] + st["ym"]                           # (L', 1, B)，N
            k1, k0 = windows(n, MR["chunk"])
            W, A = work_mr(Vphys, Fp, k1, MR["chunk"], st["dt"], st["sign"])
            Wp, Ap = work_mr(Vphys, Fp, k0, MR["chunk"], st["dt"], st["sign"])
            fin = np.isfinite(Fp).all(0) & (np.abs(Fp).max(0) < 1e6)
            d = summarize_rows(W[0], A[0], Wp[0], Ap[0], rel_diff(Fp[:, 0], n, MR["chunk"]), fin[0])
            d["run"] = str(run); d["n_chunks"] = int(n)
            if own is not None:
                d.update(own)
            out["seeds"][str(s)] = d
        res["models"][label] = out
        wn = np.array([v if v is not None else np.nan for d in out["seeds"].values() for v in d["W_norm"]], float)
        print(f"{label}：{len(out['seeds'])} seed，{time.time() - t0:.0f} s，W_norm の最小 {np.nanmin(wn):.3g}，"
              f"負 {int(np.sum(wn < 0))}/{np.isfinite(wn).sum()}", flush=True)
        (Path(a.out) / f"cycle_{res['part']}{a.tag}.json").write_text(json.dumps(res, ensure_ascii=False))
    return res


@torch.no_grad()
def mr_own_supply(model, Un, n):
    """hystport・受動 REN の，モデル自身の供給と蓄積関数の収支（最後の窓，正規化した単位）.
    hystport：Σ s(y_k − y₀)·g·u_k / r ≥ H_N − H_0（mrdamper.py の passivity_min_margin と同じ式）
    受動 REN：Σ u_k·s(y_k − F₀) ≥ E_N − E_0（energy は (r/2)xᵀPx）。返り値は (Σ供給 − ΔH)/Σ|供給|（行ごと）."""
    chunk = MR["chunk"]; k1 = (n - 1) * chunk
    U = torch.as_tensor(Un[..., None])
    x = torch.zeros(Un.shape[1], model.n_x, dtype=torch.float64)
    sup, H0 = [], None
    for k in range(k1 + chunk + 1):
        if k == k1:
            H0 = model.energy(x)[:, 0]
        if k == k1 + chunk:
            H1 = model.energy(x)[:, 0]; break
        y = model.output(x, U[k])[:, 0]
        if k >= k1:
            if model.__class__.__name__ == "HystPort":
                sup.append(model.sign * (y - model.y0) * torch.exp(model.log_g) * U[k][:, 0] / torch.exp(model.log_r))
            else:
                y0 = model.y0 if model.y0 is not None else 0.0
                sup.append(U[k][:, 0] * model.sign * (y - y0))
        x = model.step(x, U[k])
    sp = torch.stack(sup)
    fl = lambda v: [None if not np.isfinite(t) else float(t) for t in v.numpy()]
    return {"own_diss_norm": fl((sp.sum(0) - (H1 - H0)) / sp.abs().sum(0)), "W_port_norm": fl(sp.sum(0) / sp.abs().sum(0))}


# ---------------------------------------------------------------------------------------------------------------- まとめと図
def load_parts(out: Path):
    """cycle_<part>.json と，--tag で分けて回した cycle_<part>__<tag>.json をまとめる."""
    parts = {}
    for p in ("bw", "bw_true", "bw_subnet", "mr", "mr_subnet"):
        for f in [out / f"cycle_{p}.json"] + sorted(out.glob(f"cycle_{p}__*.json")):
            if f.exists():
                d = json.loads(f.read_text())
                if p in parts:
                    parts[p]["models"].update(d["models"])
                else:
                    parts[p] = d
    return parts


def model_table(part):
    """モデルごとに (W_norm, rel_diff, finite)（形 (seed, 入力)）と入力の一覧."""
    out = {}
    for label, m in part["models"].items():
        Wn = np.array([[np.nan if v is None else v for v in d["W_norm"]] for d in m["seeds"].values()], float)
        Wpn = np.array([[np.nan if v is None else v for v in d["W_prev_norm"]] for d in m["seeds"].values()], float)
        rd = np.array([[np.nan if v is None else v for v in d["rel_diff"]] for d in m["seeds"].values()], float)
        fin = np.array([d["finite"] for d in m["seeds"].values()], bool)
        with np.errstate(invalid="ignore"):
            ok = fin & np.isfinite(Wn) & (rd < TOL_OK) & (np.abs(Wn - Wpn) < TOL_DW)
        own = port = None
        if all("own_diss_norm" in d for d in m["seeds"].values()) and m["seeds"]:
            own = np.array([[np.nan if v is None else v for v in d["own_diss_norm"]] for d in m["seeds"].values()], float)
        if all("W_port_norm" in d for d in m["seeds"].values()) and m["seeds"]:
            port = np.array([[np.nan if v is None else v for v in d["W_port_norm"]] for d in m["seeds"].values()], float)
        out[label] = {"W_norm": Wn, "rel_diff": rd, "finite": fin, "ok": ok, "own": own, "port": port,
                      "seeds": list(m["seeds"].keys())}
    return out


def summarize(parts, floor):
    """モデルごとの集計：集計に使う (seed, 入力)（model_table の ok）のうち W < 0 の割合，W < −床 の割合，最小の正規化した W."""
    summ = {}
    for key in ("bw", "bw_subnet", "bw_true", "mr", "mr_subnet"):
        if key not in parts:
            continue
        specs = parts[key]["inputs"]
        offs = np.array([s["offset"] for s in specs])
        for label, t in model_table(parts[key]).items():
            ok = t["ok"]
            groups = {"": np.ones(len(specs), bool)}
            if key.startswith("mr"):
                groups = {"（速度の 0 = 物理の 0）": offs == 0.0, "（速度の 0 = 学習の平均）": offs != 0.0}
            for gname, gm in groups.items():
                okg = ok[:, gm]; W = t["W_norm"][:, gm]
                n_ok = int(okg.sum())
                neg = (W < 0) & okg
                d = {"data": "Bouc–Wen" if key.startswith("bw") else "MR ダンパ", "n_seeds": int(W.shape[0]),
                     "n_cases": int(W.size), "n_steady": n_ok, "n_not_steady": int((t["finite"][:, gm] & ~okg).sum()),
                     "n_strictly_periodic": int((t["finite"][:, gm] & (t["rel_diff"][:, gm] < TOL_STRICT)).sum()),
                     "n_diverged": int((~t["finite"][:, gm]).sum()),
                     "frac_W_neg": float(neg.sum() / max(n_ok, 1)), "n_W_neg": int(neg.sum()),
                     "min_W_norm": float(np.min(W[okg])) if n_ok else None,
                     "seeds_with_W_neg": int(neg.any(1).sum())}
                if key.startswith("bw") and floor is not None:
                    d["frac_W_below_floor"] = float(((W < -floor) & okg).sum() / max(n_ok, 1))
                # 1 周期 5 標本以下の成分を含む入力（coarse）とそれ以外（fine）に分けた集計
                cz = np.array([coarse_input(sp, BW if key.startswith("bw") else MR) for sp in specs])[gm]
                for nm, cm in (("fine", ~cz), ("coarse", cz)):
                    o2 = okg[:, cm]; W2 = W[:, cm]
                    d[f"n_steady_{nm}"] = int(o2.sum()); d[f"n_W_neg_{nm}"] = int(((W2 < 0) & o2).sum())
                    d[f"frac_W_neg_{nm}"] = float(((W2 < 0) & o2).sum() / max(int(o2.sum()), 1))
                    d[f"min_W_norm_{nm}"] = float(np.min(W2[o2])) if o2.any() else None
                    d[f"seeds_with_W_neg_{nm}"] = int(((W2 < 0) & o2).any(1).sum())
                    if t["port"] is not None:
                        P2_ = t["port"][:, gm][:, cm]
                        d[f"n_W_port_neg_{nm}"] = int(((P2_ < 0) & o2).sum())
                        d[f"min_W_port_norm_{nm}"] = float(np.min(P2_[o2])) if o2.any() else None
                if t["own"] is not None:
                    o = t["own"][:, gm][okg]
                    d["min_own_diss_norm"] = float(np.min(o)) if o.size else None
                if t["port"] is not None:                         # 端子の供給の 1 周期の和（蓄積関数によらない。提案の型のみ）
                    pw = t["port"][:, gm]
                    pn = (pw < 0) & okg
                    d["W_port_neg"] = int(pn.sum()); d["frac_W_port_neg"] = float(pn.sum() / max(n_ok, 1))
                    d["min_W_port_norm"] = float(np.min(pw[okg])) if n_ok else None
                    if pn.any():
                        idx = np.flatnonzero(pn.any(0)); gidx = np.flatnonzero(gm)[idx]
                        d["port_neg_inputs"] = [{**{k: v for k, v in specs[j].items() if k not in ("freqs", "phases")},
                                                 "n_seeds": int(pn[:, i].sum()), "min_W_port_norm": float(np.min(pw[:, i][pn[:, i]]))}
                                                for i, j in zip(idx, gidx)]
                if neg.any():                                    # どの入力で負になったか（入力の番号ごとの seed の数）
                    idx = np.flatnonzero(neg.any(0))
                    gidx = np.flatnonzero(gm)[idx]
                    d["neg_inputs"] = [{**{k: v for k, v in specs[j].items() if k not in ("freqs", "phases")},
                                        "n_seeds": int(neg[:, i].sum()), "min_W_norm": float(np.min(W[:, i][neg[:, i]]))}
                                       for i, j in zip(idx, gidx)]
                summ[label + gname] = d
    return summ


def part_figs(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager  # noqa: F401
    plt.rcParams["font.family"] = "Hiragino Sans"
    plt.rcParams["axes.unicode_minus"] = False
    out = Path(a.out)
    parts = load_parts(out)
    floor = None
    if "bw_true" in parts:
        d = parts["bw_true"]["models"]["真の系"]["seeds"]["0"]
        wn, wc = np.array(d["W_norm"]), np.array(d["W_cont_norm"])
        floor = float(np.abs(wn - wc).max())
    summ = summarize(parts, floor)
    true_info = None
    if "bw_true" in parts:
        true_info = {"min_W_norm_750Hz": float(wn.min()), "min_W_norm_15kHz": float(wc.min()),
                     "max_abs_diff_750_vs_15k": floor, "max_rel_diff": float(np.nanmax(d["rel_diff"])),
                     "note": "750 Hz の標本から計算した正規化した W と，15 kHz の積分の点から計算した値の差の最大を誤差の床とする"}
    (out / "cycle_work_summary.json").write_text(json.dumps(
        {"true_system": true_info, "models": summ,
         "criteria": {"rel_diff_max": TOL_OK, "dW_norm_max": TOL_DW, "strict_rel_diff": TOL_STRICT,
                      "note": "集計に使う行：有限，最後の 2 窓の出力の差 rel_diff < rel_diff_max，正規化した W の 2 窓の差 < dW_norm_max"}},
        ensure_ascii=False, indent=1))
    # ---- 図 1：モデルごとの正規化した W（seed × 入力）
    INK, INK2, GRID, BAND = "#0b0b0b", "#52514e", "#e1e0d9", "#f0efec"
    POS, NEG = "#2a78d6", "#e34948"                              # 発散する 2 色（青 = W ≥ 0，赤 = W < 0）
    rows = []
    for key, data in (("bw_true", "BW"), ("bw", "BW"), ("bw_subnet", "BW"), ("mr", "MR"), ("mr_subnet", "MR")):
        if key not in parts:
            continue
        specs = parts[key]["inputs"]
        P = BW if data == "BW" else MR
        offs = np.array([s["offset"] for s in specs])
        coarse = np.array([coarse_input(s, P) for s in specs])
        for label, t in model_table(parts[key]).items():
            sel = np.ones(len(specs), bool) if data == "BW" else offs == 0.0
            ok = t["ok"][:, sel]
            cz = np.broadcast_to(coarse[sel], ok.shape)
            rows.append((data, label, t["W_norm"][:, sel][ok], cz[ok], int((~ok).sum()), False))
            if t["port"] is not None and data == "BW":
                rows.append((data, label + "：端子の供給 W_port", t["port"][:, sel][ok], cz[ok], 0, True))
    order_bw = ["真の系"] + [m[0] for m in BW_MODELS]
    order_mr = [m[0] for m in MR_MODELS]
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 8.6), gridspec_kw={"width_ratios": [1.1, 1]})
    for ax, data, order, title in ((axes[0], "BW", order_bw, "Bouc–Wen（力 → 変位，750 Hz）"),
                                   (axes[1], "MR", order_mr, "MR ダンパ（速度 → 力，200 Hz，速度の 0 は物理の 0）")):
        rr = []
        for o in order:
            rr += [r for r in rows if r[0] == data and (r[1] == o or r[1] == o + "：端子の供給 W_port")]
        for i, (_, label, w, cz, nbad, is_port) in enumerate(rr[::-1]):
            yj = i + np.random.default_rng(i).uniform(-0.27, 0.27, len(w))
            for mk, sel_c in (("o", ~cz), ("^", cz)):
                for col, sel_s in ((POS, w >= 0), (NEG, w < 0)):
                    m_ = sel_c & sel_s
                    if not m_.any():
                        continue
                    if is_port:
                        ax.scatter(w[m_], yj[m_], s=13, marker=mk, facecolors="none", edgecolors=col, lw=0.6, alpha=0.7)
                    else:
                        ax.scatter(w[m_], yj[m_], s=11 if col == POS else 16, marker=mk, color=col,
                                   alpha=0.45 if col == POS else 0.9, lw=0)
            n_neg = int((w < 0).sum())
            txt = f"負 {n_neg}/{len(w)}" + (f"（定常でない・発散 {nbad}）" if nbad else "")
            ax.text(1.01, i, txt, va="center", fontsize=7, transform=ax.get_yaxis_transform(),
                    color=INK if n_neg else INK2, fontweight="bold" if n_neg else "normal")
        ax.set_yticks(range(len(rr)))
        ax.set_yticklabels([("　└ 端子の供給 W_port" if r[5] else r[1]) for r in rr[::-1]], fontsize=8, color=INK)
        ax.set_xscale("symlog", linthresh=1e-3, linscale=0.6)
        ax.axvline(0, color=INK2, lw=0.8)
        if data == "BW" and floor is not None:
            ax.axvspan(-floor, floor, color=BAND, zorder=0, lw=0)
        ax.set_xlim(-1.05, 1.05)
        ax.set_xlabel("正規化した 1 周期の仕事 W / Σ|各項|（負なら周期ごとにエネルギーを生む）", fontsize=8.5, color=INK)
        ax.set_title(title, fontsize=10, color=INK)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.tick_params(colors=INK2, labelsize=7.5)
        for sp in ax.spines.values():
            sp.set_color(GRID)
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], ls="", marker="o", color=POS, label="W ≥ 0"), Line2D([], [], ls="", marker="o", color=NEG, label="W < 0"),
          Line2D([], [], ls="", marker="o", color=INK2, label="入力の成分はすべて 1 周期 6 標本以上"),
          Line2D([], [], ls="", marker="^", color=INK2, label="1 周期 5 標本以下の成分を含む入力（BW は 150 Hz 以上，MR は 40 Hz）"),
          Line2D([], [], ls="", marker="o", markerfacecolor="none", markeredgecolor=INK2,
                 label="中抜き：提案の型の端子の供給 s_k の 1 周期の和（蓄積関数を使わない）")]
    fig.legend(handles=hs, loc="lower center", ncol=3, fontsize=7.5, frameon=False)
    fig.suptitle("定常の 1 周期の仕事（全 seed × 全入力。灰色の帯は 750 Hz の標本で計算する誤差の床＝真の系の 15 kHz の値との差）",
                 fontsize=10.5, color=INK)
    fig.tight_layout(rect=(0, 0.06, 0.95, 0.965))
    fig.savefig(out / "fig_cycle_work_dist.png", dpi=170)
    plt.close(fig)
    # ---- 図 2：W < 0 になる正弦波の周波数・振幅（seed のうち W < 0 の割合）
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("neg", ["#fcfcfb", "#f4b3ad", NEG, "#8f1d1d"])
    panels = []
    for key, data, P in (("bw", "BW", BW), ("bw_subnet", "BW", BW), ("mr", "MR", MR), ("mr_subnet", "MR", MR)):
        if key not in parts:
            continue
        specs = parts[key]["inputs"]
        for label, t in model_table(parts[key]).items():
            M = np.full((len(AMP_RATIOS), len(P["freqs"])), np.nan); X = np.zeros_like(M, bool)
            for j, s in enumerate(specs):
                if s["kind"] != "sine" or s["offset"] != 0.0:
                    continue
                fi, ai = P["freqs"].index(s["f"]), AMP_RATIOS.index(s["ratio"])
                ok = t["ok"][:, j]
                M[ai, fi] = float(((t["W_norm"][:, j] < 0) & ok).sum() / max(len(ok), 1))
                X[ai, fi] = bool((~ok).any())
            panels.append((data, label, M, X, P))
    order = [("BW", o) for o in order_bw[1:]] + [("MR", o) for o in order_mr]
    panels = [p for o in order for p in panels if (p[0], p[1]) == o]
    nc = 6; nr = int(math.ceil(len(panels) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(2.6 * nc, 2.3 * nr + 0.8), squeeze=False)
    im = None
    for ax, (data, label, M, X, P) in zip(axes.flat, panels):
        im = ax.imshow(M, origin="lower", cmap=cmap, vmin=0, vmax=1, aspect="auto")
        for (i, j), v in np.ndenumerate(M):
            if v > 0:
                ax.text(j, i, f"{v:.1f}".replace("1.0", "1"), ha="center", va="center", fontsize=5.5,
                        color="white" if v > 0.55 else INK)
            if X[i, j]:
                ax.text(j + 0.32, i + 0.28, "×", ha="center", va="center", fontsize=6, color=INK2)
        ax.set_xticks(range(len(P["freqs"]))); ax.set_xticklabels([f"{f:g}" for f in P["freqs"]], fontsize=6, rotation=90)
        ax.set_yticks(range(len(AMP_RATIOS))); ax.set_yticklabels([f"{r:.2g}" for r in AMP_RATIOS], fontsize=6)
        ax.set_title(("BW：" if data == "BW" else "MR：") + label, fontsize=7.2, color=INK)
        ax.tick_params(colors=INK2, length=2)
        for sp in ax.spines.values():
            sp.set_color(GRID)
    for ax in axes.flat[len(panels):]:
        ax.axis("off")
    fig.supxlabel("正弦波の周波数 [Hz]（BW の学習は 5〜150 Hz，MR の学習の速度のパワーの 90 % は 1〜10 Hz）", fontsize=9, color=INK)
    fig.supylabel("正弦波の RMS / 学習の RMS", fontsize=9, color=INK)
    fig.suptitle("W < 0 になった seed の割合（正弦波の入力，MR は速度の 0 が物理の 0。× は定常にならなかった・発散した seed を含む）",
                 fontsize=10.5, color=INK)
    if im is not None:
        cb = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.55, pad=0.01)
        cb.set_label("W < 0 の seed の割合", fontsize=8, color=INK)
        cb.ax.tick_params(labelsize=7, colors=INK2)
    fig.savefig(out / "fig_cycle_work_map.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    for k, v in summ.items():
        print(f"{k}：W<0 {v['n_W_neg']}/{v['n_steady']}（{100 * v['frac_W_neg']:.1f} %），最小 {v['min_W_norm']}，"
              f"定常でない {v['n_not_steady']}，発散 {v['n_diverged']}" + (f"，自身の収支の最小 {v.get('min_own_diss_norm')}"
                                                                         if "min_own_diss_norm" in v else ""))
    if true_info:
        print("真の系：", true_info)


def main():
    global MR_SIGN
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["bw", "bw_true", "bw_subnet", "mr", "mr_subnet", "figs"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--roots", nargs="*", default=None, help="重みを探す runs の根（順に）。既定：<out>/runs，リポジトリの runs")
    ap.add_argument("--only", type=int, nargs="*", default=None, help="BW_MODELS・MR_MODELS の番号で絞る（2 本に分けて回すとき）")
    ap.add_argument("--tag", default="", help="出力の名前 cycle_<part>__<tag>.json（--only で分けたとき）")
    ap.add_argument("--kmin", type=int, default=None, help="試しに回すとき：窓の数の最小")
    ap.add_argument("--kmax", type=int, default=None, help="試しに回すとき：窓の数の最大")
    a = ap.parse_args()
    global K_MIN, K_MAX
    K_MIN, K_MAX = max(a.kmin or K_MIN, 3), max(a.kmax or K_MAX, 3)   # 前の窓の中心差分に 1 点前が要る
    a.tag = f"__{a.tag}" if a.tag else ""
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    a.roots = a.roots or [str(out / "runs"), str(ROOT / "runs")]
    t0 = time.time()
    {"bw": part_bw, "bw_true": part_bw_true, "bw_subnet": part_bw_subnet, "mr": lambda a: part_mr(a, False),
     "mr_subnet": lambda a: part_mr(a, True), "figs": part_figs}[a.part](a)
    print(f"{a.part}：計 {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
