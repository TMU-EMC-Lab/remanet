#!/usr/bin/env python3
"""記憶（除荷後の残留変位，系 1）とポートでつないだときの受動性（定理 1）を，同じ学習済みモデルで同時に確かめる（11-05，推論だけ）.

対象：記憶のデータ（boucwen_mem_v1，ばね k をベンチマークの 1/10 の 5000 N/m にした Bouc--Wen）で学習した主の設定（2 次の補間，
E39cont）の 10 本（s0〜s9，収束しなかった s6 も含める）。

つなぎ方（scripts/check_port_coupling.py・scripts/check_port_reference.py と同じ中点則のポート）
  モデル ─ ばね k2 ─ 減衰のない質量 m2（構造）。外力 F(t) を構造の質量にかけ（荷重），F を 0 に戻して（除荷）静止させる。
  外の系の入力の半刻み（長さ τ = h/2，1 標本に 2 n_s 回）：
    u = k2·ē（ē = (e + e⁺)/2），p⁺ = p + τ·b·u，Y = b(p + p⁺)/2，
    p2⁺ = p2 + τ(F − u)，v̄2 = (p2 + p2⁺)/(2 m2 dt²)，e⁺ = e + τ(v̄2 − Y)，x2⁺ = x2 + τ·v̄2
  u について線形なので閉じた形で解ける：
    u = k2[e + (τ/2)(p2/(m2 dt²) − b p) + τ² F/(4 m2 dt²)] / (1 + k2 τ²(1/(m2 dt²) + b²)/4)
  F = 0 なら check_port_coupling.step_port と同じ式（--self-test でビット単位の一致を確かめる）。
  外の系のエネルギー E2 = p2²/(2 m2 dt²) + ½ k2 e² の変化は τ·F·v̄2 − τ·u·Y（外力の仕事 − モデルへの供給）。
  したがって定理 1 から，全体 E_tot = E(x) + E2 について E_tot(t) ≤ E_tot(0) + W(t)，W は外力の仕事 Σ τ·F·v̄2。
  F は各半刻みの中点の時刻で評価する（標本 k の j 番目の半刻み，j = 0..2n_s−1：t = (k + (j + ½)/(2 n_s))·Ts）。
  力の正規化の平均 μ_f は −1.5e−17 N（σ_f = 28.8 N）なので，正規化の力の 0 と物理の力の 0 は一致する（1e−10 σ_f で確かめる）。

荷重（外力の形，結果を見る前に真の系だけで決めた。--explore で真の系の静止の具合を見た）
  F(t) = A σ_f s(t)。s は sin² で RAMP 標本かけて 0 → 1，HOLD 標本 1，cos² で RAMP 標本かけて 1 → 0，そのあと REST 標本 0。
  A ∈ {2, 4}（σ_f = 28.8 N なので 57.6 N と 115.2 N。学習の |u| の最大は 147 N）。
  (k2, m2) ∈ {(0.1, 30), (1, 10), (3, 3)}（正規化した単位。check_port_reference.py と同じ 3 組）。
  物理の値はばね k2 σ_f/σ_y [N/m]，質量 m2 σ_f Ts²/σ_y [kg]。

始め方：真の系はすべて 0（静止，ばねは自然長）から。モデルは check_port_reference.py と同じく，物理の 0 の履歴
  （入力 −μ_f/σ_f，出力 −μ_y/σ_y）をエンコーダに入れ，入力 0 で SETTLE 標本落ち着かせ，その出力 y0 の位置に構造の質量を置く（e = 0，p2 = 0）。
真の系：連続時間の Bouc--Wen（記憶のデータのパラメータ）＋外の質量の 5 状態を DOP853 で解き，標本の時刻の値を使う（間引きのフィルタなし）。
  最大の刻みを半分にし許容誤差を締めた解との差が 1e−4（構造の最大変位に対して）を超えたら止める。

出す値（設定ごと，seed ごと）
  残留変位：最後の STOP_TAIL = 2048 標本のモデルの変位 y（= 静止では構造の質量の位置）の平均。予測 ÷ 真の比。
    最後の 2048 標本の標準偏差（残る振動）も両方。論文の停止の試験と同じ窓の長さ
  構造の変位 x2 の RMS 誤差（つないでいる全区間），真の x2 の最大の大きさに対する比。モデルの変位 y の RMS 誤差
  エネルギー：max_t E_tot(t)/(E_tot(0) + W(t))（≤ 1 が定理），max_t [E_tot(t) − E_tot(0) − W(t)]/S，
    1 標本の [ΔE_tot − ΔW] の最大/S，除荷のあとの 1 標本の ΔE_tot の最大/S（S = max_t (E_tot(0) + W(t))），
    外の系の収支 |ΔE2 − τFv̄2 + τuY| の最大/S，閉じた形の u の残差

  CPU で（serverA の手順は runs/_memory_port_20261105/README.txt）：
  OMP_NUM_THREADS=1 python scripts/check_port_memory.py --self-test
  OMP_NUM_THREADS=1 python scripts/check_port_memory.py --explore            # 真の系だけ（設計を決めるため）
  OMP_NUM_THREADS=1 python scripts/check_port_memory.py --out <新しいフォルダ> --workers 10
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from scipy.integrate import solve_ivp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from boucwen_sim import PARAMS_BENCH  # noqa: E402

DATASET = "boucwen_mem_v1"
ALLOW_RELAX = False                                            # --condition で緩和のある条件（課題 L・M）を選ぶと True
CONDITION = "phhyst_n_path-2_dg_iters-2_energy_fix-True_sym-True_input_interp-quadratic_E39cont"
PARAMS_MEM = PARAMS_BENCH | {"k": 5000.0}
PAIRS = ((0.1, 30.0), (1.0, 10.0), (3.0, 3.0))
AMPS = (2.0, 4.0)
CONFIGS = [(k, m, a) for k, m in PAIRS for a in AMPS]
RAMP, HOLD, REST = 750, 375, 6144          # 1 s，0.5 s，8.19 s（750 Hz）
STOP_TAIL = 2048
SETTLE = 2000


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_shape(t, ts, ramp, hold):
    """荷重の形 s(t)（t は秒）：sin² で 0 → 1（ramp 標本），1（hold 標本），cos² で 1 → 0（ramp 標本），以後 0."""
    t = np.asarray(t, dtype=float)
    tr, th = ramp * ts, hold * ts
    up = np.sin(0.5 * np.pi * np.clip(t / tr, 0.0, 1.0))**2
    down = np.cos(0.5 * np.pi * np.clip((t - tr - th) / tr, 0.0, 1.0))**2
    s = np.where(t < tr + th, up, down)
    return np.where((t < 0) | (t >= 2 * tr + th), 0.0, s)


def load_shape_scalar(t, ts, ramp, hold):
    """load_shape のスカラー版（ODE の右辺用）."""
    tr, th = ramp * ts, hold * ts
    if t < 0 or t >= 2 * tr + th:
        return 0.0
    if t < tr:
        return math.sin(0.5 * math.pi * t / tr)**2
    if t < tr + th:
        return 1.0
    return math.cos(0.5 * math.pi * (t - tr - th) / tr)**2


def reference(k2, m2, force, *, u_std, y_std, ts, n_steps, max_subdivisions, params=None, rtol=1e-9):
    """真の系（SI 単位）。k2, m2 は正規化した値，force(t) は構造の質量にかける物理の力 [N]。状態 (y, v, z, x2, v2)，すべて 0 から."""
    p = PARAMS_MEM | (params or {})
    k_outer = k2 * u_std / y_std
    m_outer = m2 * u_std * ts**2 / y_std
    t_eval = np.arange(n_steps + 1, dtype=float) * ts

    def rhs(t, state):
        y, v, z, outer, outer_v = state
        spring = k_outer * (outer - y)
        zdot = p["alpha"] * v - p["beta"] * (p["gamma"] * abs(v) * z + p["delta"] * v * abs(z))
        return (v, (spring - p["c"] * v - p["k"] * y - z) / p["m"], zdot,
                outer_v, (force(t) - spring) / m_outer)

    result = solve_ivp(rhs, (0.0, n_steps * ts), [0.0, 0.0, 0.0, 0.0, 0.0],
                       method="DOP853", t_eval=t_eval, rtol=rtol,
                       atol=[1e-11, 1e-9, 1e-8, 1e-11, 1e-9], max_step=ts / max_subdivisions)
    if not result.success or result.y.shape != (5, n_steps + 1) or not np.isfinite(result.y).all():
        raise RuntimeError(f"Reference integration failed: {result.message}")
    return result.y


def reference_self_test():
    """2 つの質量をばねでつなぎ，質量 2 に一定の力：重心は等加速度，相対変位は (F m1/(K M))(1 − cos ωt)."""
    ts, steps, m1, m2, stiffness, f0 = 0.01, 200, 2.0, 3.0, 4.0, 0.7
    u_std = y_std = 1.0
    p = {"m": m1, "c": 0.0, "k": 0.0, "alpha": 0.0, "beta": 0.0}
    sol = reference(stiffness, m2 / ts**2, lambda t: f0, u_std=u_std, y_std=y_std, ts=ts, n_steps=steps,
                    max_subdivisions=8, params=p, rtol=1e-11)
    t = np.arange(steps + 1) * ts
    mt = m1 + m2
    w = np.sqrt(stiffness * (1 / m1 + 1 / m2))
    rel = f0 * m1 / (stiffness * mt) * (1 - np.cos(w * t))
    com = f0 * t**2 / (2 * mt)
    ey, ex = com - m2 * rel / mt, com + m1 * rel / mt
    err = max(float(np.max(np.abs(sol[0] - ey))), float(np.max(np.abs(sol[3] - ex))))
    if err > 1e-9:
        raise AssertionError(f"Forced two-mass analytical solution differs by {err:g}")
    s = load_shape(np.arange(4000) * 1e-3, 1e-3, 1000, 500)
    if not (s[0] == 0 and abs(s[1500] - 1) < 1e-12 and s[2500:].max() == 0 and np.all(np.diff(s[:1000]) >= 0)):
        raise AssertionError("load shape")
    tt = np.linspace(-0.1, 3.0, 3101)
    if max(abs(load_shape_scalar(t, 1e-3, 1000, 500) - float(load_shape(t, 1e-3, 1000, 500))) for t in tt) > 1e-15:
        raise AssertionError("scalar load shape")
    print(f"Forced two-mass analytical check passed: maximum error {err:.3g} m")


def port_half_forced(p, e, p2, x2, k2, m2t, b, tau, F, ret_y=False):
    """入力の半刻み 1 回（モデルの p と外の系 e, p2, x2 を中点則で同時に）。外の質量に外力 F（正規化）.
    返り値：p, e, p2, x2, モデルへの供給 τ·u·Y，外力の仕事 τ·F·v̄2，閉じた形の残差（ret_y なら最後に τ·Y も）."""
    u = k2 * (e + 0.5 * tau * (p2 / m2t - b * p) + tau**2 * F / (4 * m2t)) / (1 + k2 * tau**2 * (1 / m2t + b**2) / 4)
    p_new = p + tau * b * u
    Y = b * (p + p_new) / 2
    p2_new = p2 + tau * (F - u)
    vbar = (p2 + p2_new) / (2 * m2t)
    e_new = e + tau * (vbar - Y)
    x2_new = x2 + tau * vbar
    resid = (u - k2 * (e + e_new) / 2).abs()
    if ret_y:
        return p_new, e_new, p2_new, x2_new, tau * u * Y, tau * F * vbar, resid, tau * Y
    return p_new, e_new, p2_new, x2_new, tau * u * Y, tau * F * vbar, resid


def step_port_forced(model, x, e, p2, x2, k2, m2t, b, F, with_iy=False):
    """check_port_coupling.step_port と同じ順の 1 標本。F は (B, 2 n_s)：各入力の半刻みの外力（正規化）.
    with_iy なら最後にポートの速度の積分 Σ τ·Y（この標本の分）も返す（11-08：計算の中身は同じ。値を足して返すだけ）."""
    import torch
    m = model.m
    q, p, z = x[:, :1], x[:, 1:2], x[:, 2:2 + m]
    n = model.substeps; h = model.dt / n; tau = h / 2
    sup = torch.zeros_like(q); work = torch.zeros_like(q); rmax = torch.zeros_like(q); iy = torch.zeros_like(q)
    for i in range(n):
        ud = k2 * e
        p = p / (1 + h / 2 * model.damping_rate(q, p, ud))
        if m and model.relax != "none":
            z = z / (1 + h / 2 * model.relax_rate(q, p, ud))
        p, e, p2, x2, s, w, r, ty = port_half_forced(p, e, p2, x2, k2, m2t, b, tau, F[:, 2 * i:2 * i + 1], ret_y=True)
        sup = sup + s; work = work + w; rmax = torch.maximum(rmax, r); iy = iy + ty
        q, p, z = model._core(q, p, z, h)
        p, e, p2, x2, s, w, r, ty = port_half_forced(p, e, p2, x2, k2, m2t, b, tau, F[:, 2 * i + 1:2 * i + 2], ret_y=True)
        sup = sup + s; work = work + w; rmax = torch.maximum(rmax, r); iy = iy + ty
        ud = k2 * e
        if m and model.relax != "none":
            z = z / (1 + h / 2 * model.relax_rate(q, p, ud))
        p = p / (1 + h / 2 * model.damping_rate(q, p, ud))
    x1 = torch.cat([q, p, z, x[:, 2 + m:]], 1)               # 2 次の補間の u_{k−1} はそのまま（使わない）
    if with_iy:
        return x1, e, p2, x2, sup, work, rmax, iy
    return x1, e, p2, x2, sup, work, rmax


def load_checked(seed):
    import torch
    from eval_hyst import load_run
    path = ROOT / "runs" / DATASET / CONDITION / seed
    args, cfg, ds, norm, model, encoder = load_run(path)
    ck = torch.load(path / "best.pt", map_location="cpu")
    for name, module in (("model", model), ("enc", encoder)):
        if any(not torch.equal(value.cpu(), ck[name][key].to(value.dtype).cpu())
               for key, value in module.state_dict().items()):
            raise ValueError(f"Checkpoint changed while loading {path}/{name}")
    if model.n_force != 1 or model.f0 is not None or (model.m and model.relax != "none" and not ALLOW_RELAX):
        raise ValueError(f"Unexpected model: {path}")
    return path, args, cfg, norm, model, encoder


def model_self_test(seed="s0", steps=50):
    """F = 0 で step_port_forced が check_port_coupling.step_port とビット単位で一致すること."""
    import torch
    from check_port_coupling import step_port
    torch.set_num_threads(1)
    _, args, _, norm, model, encoder = load_checked(seed)
    B = len(CONFIGS)
    k2 = torch.tensor([c[0] for c in CONFIGS], dtype=torch.float64)[:, None]
    m2 = torch.tensor([c[1] for c in CONFIGS], dtype=torch.float64)[:, None]
    with torch.no_grad():
        x = encoder(torch.zeros(1, args["n_lag"], 1, dtype=torch.float64), torch.zeros(1, args["n_lag"], 1, dtype=torch.float64))
        u0 = torch.zeros(1, 1, dtype=torch.float64)
        for _ in range(20):
            x = model.step(x, u0, u0)
        x = x.expand(B, -1).contiguous()
        m2t = m2 * float(model.dt)**2; b = model.B.weight[0, 0].detach().double()
        e = torch.linspace(0.5, 3.0, B, dtype=torch.float64)[:, None]
        sa = (x.clone(), e.clone(), torch.zeros_like(e), e.clone())
        sb = (x.clone(), e.clone(), torch.zeros_like(e), e.clone())
        F0 = torch.zeros(B, 2 * model.substeps, dtype=torch.float64)
        for _ in range(steps):
            xa, ea, pa, wa, *_ = step_port(model, *sa, k2, m2t, b); sa = (xa, ea, pa, wa)
            xb, eb, pb, wb, *_ = step_port_forced(model, *sb, k2, m2t, b, F0); sb = (xb, eb, pb, wb)
    if not all(torch.equal(u, v) for u, v in zip(sa, sb)):
        raise AssertionError("step_port_forced(F = 0) differs from step_port")
    print(f"step_port_forced with F = 0 matches step_port bit for bit over {steps} samples ({seed})")


def model_trial(job):
    seed, n_steps, settle, evaluation_substeps, design, ref = job
    import torch
    torch.set_num_threads(1)
    path, args, cfg, norm, model, encoder = load_checked(seed)
    u_mean, u_std = float(norm.um[0]), float(norm.us[0])
    y_mean, y_std = float(norm.ym[0]), float(norm.ys[0])
    ts = float(cfg["Ts"])
    if abs(u_mean) > 1e-10 * u_std:
        raise ValueError("Physical and centered force zeros differ")
    B = len(CONFIGS)
    k2 = torch.tensor([c[0] for c in CONFIGS], dtype=torch.float64)[:, None]
    m2 = torch.tensor([c[1] for c in CONFIGS], dtype=torch.float64)[:, None]
    amps = torch.tensor([c[2] for c in CONFIGS], dtype=torch.float64)[:, None]
    u0 = torch.full((1, 1), -u_mean / u_std, dtype=torch.float64)
    yp = torch.full((1, args["n_lag"], 1), -y_mean / y_std, dtype=torch.float64)
    up = u0[:, None, :].expand(1, args["n_lag"], 1)
    started = time.monotonic()
    with torch.no_grad():
        state = encoder(up, yp)
        for _ in range(settle):
            state = model.step(state, u0, u0)
        trained_substeps = int(model.substeps)
        if evaluation_substeps is not None:
            model.substeps = evaluation_substeps
        n = int(model.substeps)
        # 各入力の半刻みの中点の時刻での荷重の形（標本 k，半刻み j）
        tt = (np.arange(n_steps)[:, None] + (np.arange(2 * n)[None, :] + 0.5) / (2 * n)) * ts
        shape = torch.as_tensor(load_shape(tt, ts, design["ramp"], design["hold"]), dtype=torch.float64)
        load_end = 2 * design["ramp"] + design["hold"]
        state = state.expand(B, -1).contiguous()
        u0b = u0.expand(B, -1)
        y0 = model.output(state, u0b)[:, :1]
        x2 = y0.clone(); e = torch.zeros_like(y0); p2 = torch.zeros_like(y0)
        m2t = m2 * float(model.dt)**2
        b = model.B.weight[0, 0].detach().double()
        E2f = lambda e, p2: p2**2 / (2 * m2t) + 0.5 * k2 * e**2
        tot0 = model.energy(state) + E2f(e, p2)
        if bool((tot0 <= 0).any()):
            raise ValueError("Initial total energy must be positive")
        W = torch.zeros_like(tot0)
        tot_prev, W_prev, E2_prev = tot0.clone(), W.clone(), E2f(e, p2)
        bound_max = tot0.clone()
        ratio_max = torch.zeros_like(tot0)
        excess_max = torch.full_like(tot0, -float("inf"))
        step_excess_max = torch.full_like(tot0, -float("inf"))
        after_unload_inc_max = torch.full_like(tot0, -float("inf"))
        outer_bal_max = torch.zeros_like(tot0)
        resid_max = torch.zeros_like(tot0)
        drift_max = torch.zeros_like(tot0)
        n_excess_pos = torch.zeros_like(tot0)
        traces_y, traces_x2 = [y0[:, 0].clone()], [x2[:, 0].clone()]
        IY = y0.clone(); traces_iy = [IY[:, 0].clone()]          # ポートの変位 y0 + Σ τ·Y
        for k in range(n_steps):
            F = amps * shape[k][None, :]
            state, e, p2, x2, sup, work, rr, iy = step_port_forced(model, state, e, p2, x2, k2, m2t, b, F, with_iy=True)
            IY = IY + iy
            W = W + work
            E2 = E2f(e, p2)
            tot = model.energy(state) + E2
            bound = tot0 + W
            bound_max = torch.maximum(bound_max, bound)
            ratio_max = torch.maximum(ratio_max, tot / bound)
            excess_max = torch.maximum(excess_max, tot - bound)
            n_excess_pos = n_excess_pos + (tot > bound).double()
            step_excess_max = torch.maximum(step_excess_max, (tot - tot_prev) - (W - W_prev))
            if k >= load_end:
                after_unload_inc_max = torch.maximum(after_unload_inc_max, tot - tot_prev)
            outer_bal_max = torch.maximum(outer_bal_max, ((E2 - E2_prev) - work + sup).abs())
            resid_max = torch.maximum(resid_max, rr)
            y = model.output(state, u0b)[:, :1]
            drift_max = torch.maximum(drift_max, (e - (x2 - y)).abs())
            tot_prev, W_prev, E2_prev = tot, W.clone(), E2
            traces_y.append(y[:, 0].clone()); traces_x2.append(x2[:, 0].clone()); traces_iy.append(IY[:, 0].clone())
        final_tot = tot
    ys = torch.stack(traces_y, 1).numpy() * y_std + y_mean
    xs = torch.stack(traces_x2, 1).numpy() * y_std + y_mean
    iys = torch.stack(traces_iy, 1).numpy() * y_std + y_mean
    if not np.isfinite(ys).all() or not np.isfinite(xs).all():
        raise ValueError(f"Nonfinite learned trajectory: {path}")
    rows = []
    for i, (kk, mm, aa) in enumerate(CONFIGS):
        S = float(bound_max[i, 0])
        ry, rx = ref[i, 0], ref[i, 3]
        res_pred, res_true = float(ys[i, -STOP_TAIL:].mean()), float(ry[-STOP_TAIL:].mean())
        xerr, yerr = xs[i] - rx, ys[i] - ry
        rows.append({"k2": kk, "m2": mm, "A": aa,
                     "residual_pred_um": res_pred * 1e6, "residual_true_um": res_true * 1e6,
                     "residual_ratio": res_pred / res_true,
                     "residual_outer_pred_um": float(xs[i, -STOP_TAIL:].mean()) * 1e6,
                     "residual_outer_true_um": float(rx[-STOP_TAIL:].mean()) * 1e6,
                     "rest_std_pred_um": float(ys[i, -STOP_TAIL:].std()) * 1e6,
                     "rest_std_true_um": float(ry[-STOP_TAIL:].std()) * 1e6,
                     "outer_rmse_um": float(np.sqrt(np.mean(xerr**2))) * 1e6,
                     "outer_rmse_over_peak_true": float(np.sqrt(np.mean(xerr**2)) / np.max(np.abs(rx))),
                     "model_rmse_um": float(np.sqrt(np.mean(yerr**2))) * 1e6,
                     "peak_y_pred_um": float(np.max(np.abs(ys[i]))) * 1e6,
                     "peak_y_true_um": float(np.max(np.abs(ry))) * 1e6,
                     "initial_model_displacement_um": float(ys[i, 0]) * 1e6,
                     "E_tot0": float(tot0[i, 0]), "max_bound": S,
                     "max_total_ratio": float(ratio_max[i, 0]),
                     "max_excess_over_bound": float(excess_max[i, 0]) / S,
                     "n_samples_excess_positive": int(n_excess_pos[i, 0]),
                     "max_step_excess_over_bound": float(step_excess_max[i, 0]) / S,
                     "max_step_increase_after_unloading_over_bound": float(after_unload_inc_max[i, 0]) / S,
                     "final_total_over_bound": float(final_tot[i, 0]) / S,
                     "max_outer_balance_error_over_bound": float(outer_bal_max[i, 0]) / S,
                     "max_closed_form_residual": float(resid_max[i, 0]),
                     "max_port_extension_difference": float(drift_max[i, 0]),
                     # ポートの変位 ∫Y = y0 + Σ τ·Y とモデルの出力 b q_k + y0 の差 [µm]，∫Y で数えた残留変位
                     "port_disp_minus_output_max_um": float(np.max(np.abs(iys[i] - ys[i]))) * 1e6,
                     "port_disp_minus_output_final_um": float(abs(iys[i, -1] - ys[i, -1])) * 1e6,
                     "port_disp_minus_output_tailmean_um": float(abs(iys[i, -STOP_TAIL:].mean() - ys[i, -STOP_TAIL:].mean())) * 1e6,
                     "residual_port_disp_um": float(iys[i, -STOP_TAIL:].mean()) * 1e6,
                     "residual_ratio_port_disp": float(iys[i, -STOP_TAIL:].mean()) / res_true})
    return {"seed": seed, "checkpoint_sha256": sha256(path / "best.pt"),
            "trained_substeps": trained_substeps, "evaluation_substeps": int(model.substeps),
            "seconds": time.monotonic() - started, "rows": rows}, ys, xs, iys


def build_references(u_std, y_std, ts, n_steps, design, check=True):
    refs, checks = [], []
    for k, m, a in CONFIGS:
        force = lambda t, a=a: a * u_std * load_shape_scalar(t, ts, design["ramp"], design["hold"])
        coarse = reference(k, m, force, u_std=u_std, y_std=y_std, ts=ts, n_steps=n_steps, max_subdivisions=8)
        if check:
            fine = reference(k, m, force, u_std=u_std, y_std=y_std, ts=ts, n_steps=n_steps,
                             max_subdivisions=16, rtol=1e-10)
            scale = float(np.max(np.abs(fine[3])))
            delta = float(np.max(np.abs(coarse[[0, 3]] - fine[[0, 3]])) / scale)
            if delta > 1e-4:
                raise ValueError(f"Reference did not converge for {(k, m, a)}: {delta:g} of the peak")
        else:
            fine, delta = coarse, None
        y, x2 = fine[0], fine[3]
        spring = k * u_std / y_std * (x2 - y)
        checks.append({"k2": k, "m2": m, "A": a,
                       "outer_mass_kg": m * u_std * ts**2 / y_std, "spring_N_per_m": k * u_std / y_std,
                       "peak_force_N": a * u_std,
                       "max_coarse_fine_difference_over_peak_outer": delta,
                       "residual_um": float(y[-STOP_TAIL:].mean()) * 1e6,
                       "rest_std_um": float(y[-STOP_TAIL:].std()) * 1e6,
                       "rest_std_outer_um": float(x2[-STOP_TAIL:].std()) * 1e6,
                       "peak_y_um": float(np.max(np.abs(y))) * 1e6,
                       "peak_outer_um": float(np.max(np.abs(x2))) * 1e6,
                       "peak_port_force_N": float(np.max(np.abs(spring)))})
        refs.append(fine)
        c = checks[-1]
        print(f"Reference {(k, m, a)}: residual {c['residual_um']:+.2f} um, rest std {c['rest_std_um']:.3g} um "
              f"(outer {c['rest_std_outer_um']:.3g}), peak |y| {c['peak_y_um']:.0f} um, peak port force {c['peak_port_force_N']:.1f} N, "
              f"coarse/fine {delta}", flush=True)
    return np.stack(refs), checks


def summarize(results):
    keys = ["residual_ratio", "residual_pred_um", "residual_true_um", "rest_std_pred_um", "rest_std_true_um",
            "outer_rmse_um", "outer_rmse_over_peak_true", "model_rmse_um", "max_total_ratio", "max_excess_over_bound",
            "max_step_excess_over_bound", "max_step_increase_after_unloading_over_bound", "final_total_over_bound",
            "peak_y_pred_um"]
    out = []
    for i, (k, m, a) in enumerate(CONFIGS):
        vals = {key: [r["rows"][i][key] for r in results] for key in keys}
        out.append({"k2": k, "m2": m, "A": a, "n_seeds": len(results),
                    "median": {key: float(np.median(v)) for key, v in vals.items()},
                    "min": {key: float(np.min(v)) for key, v in vals.items()},
                    "max": {key: float(np.max(v)) for key, v in vals.items()}})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, help="New output directory; must not exist")
    ap.add_argument("--seeds", nargs="+", default=[f"s{i}" for i in range(10)])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--ramp", type=int, default=RAMP)
    ap.add_argument("--hold", type=int, default=HOLD)
    ap.add_argument("--rest", type=int, default=REST)
    ap.add_argument("--settle", type=int, default=SETTLE)
    ap.add_argument("--substeps", type=int, help="Override substeps only after the settling period")
    ap.add_argument("--condition", default=None, help="runs/boucwen_mem_v1 の下の条件（既定は緩和なしの主の提案）。課題 L・M の緩和ありで使う")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--explore", action="store_true", help="Reference only (true system); no model is run")
    args = ap.parse_args()
    if args.self_test:
        reference_self_test()
        model_self_test()
        return
    design = {"ramp": args.ramp, "hold": args.hold, "rest": args.rest}
    if args.condition:
        global CONDITION, ALLOW_RELAX
        CONDITION, ALLOW_RELAX = args.condition, True
    n_steps = 2 * args.ramp + args.hold + args.rest
    if args.rest < STOP_TAIL or args.ramp < 1 or args.hold < 0:
        ap.error("rest must cover the final window; ramp positive; hold nonnegative")
    cfg = json.loads((ROOT / "data" / DATASET / "config.json").read_text())
    if any(float(cfg["params"][key]) != value for key, value in PARAMS_MEM.items()):
        raise ValueError("Dataset parameters do not match the low-stiffness Bouc--Wen system")
    from eval_hyst import load_run
    _, cfg_run, _, norm, _, _ = load_run(ROOT / "runs" / DATASET / CONDITION / args.seeds[0])
    u_std, y_std, ts = float(norm.us[0]), float(norm.ys[0]), float(cfg_run["Ts"])
    if abs(float(norm.um[0])) > 1e-10 * u_std:
        raise ValueError("This comparison requires physical and normalized force zero to agree")
    if args.explore:
        build_references(u_std, y_std, ts, n_steps, design, check=False)
        return
    if args.out is None or args.workers < 1 or args.settle < 0 or (args.substeps is not None and args.substeps < 1):
        ap.error("--out, positive --workers, and nonnegative --settle are required")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    ref, checks = build_references(u_std, y_std, ts, n_steps, design)
    np.savez_compressed(out / "reference.npz", reference=ref)
    results, errors = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(model_trial, (seed, n_steps, args.settle, args.substeps, design, ref)): seed
                   for seed in args.seeds}
        for future in as_completed(futures):
            seed = futures[future]
            try:
                result, ys, xs, iys = future.result()
                results.append(result)
                np.savez_compressed(out / f"{seed}_trajectories.npz", y=ys, outer=xs, port_disp=iys)
                worst = max(r["max_total_ratio"] for r in result["rows"])
                print(f"{seed} done in {result['seconds']:.1f} s; residual ratios "
                      f"{[round(r['residual_ratio'], 3) for r in result['rows']]}; max total ratio {worst:.12g}", flush=True)
            except Exception as exc:
                errors.append({"seed": seed, "error": f"{type(exc).__name__}: {exc}"})
                print(f"{seed} FAILED: {exc}", flush=True)
    results.sort(key=lambda row: int(row["seed"][1:]))
    meta = {"dataset": DATASET, "condition": CONDITION, "configs": CONFIGS, "design_samples": design,
            "n_steps_connected": n_steps, "settle_steps": args.settle, "sampling_seconds": ts,
            "stop_tail_samples": STOP_TAIL, "evaluation_substeps": args.substeps,
            "params": PARAMS_MEM, "input_mean_N": float(norm.um[0]), "input_std_N": u_std,
            "output_mean_m": float(norm.ym[0]), "output_std_m": y_std,
            "data_sha256": sha256(ROOT / "data" / DATASET / "data.npz"),
            "load": "force A*sigma_f*s(t) on the outer mass: sin^2 ramp up, hold, cos^2 ramp down, then zero",
            "reference": "continuous Bouc--Wen (memory parameters) + outer mass, sampled output; no decimation filter",
            "initialization": f"model: physical-zero history, {args.settle}-step zero-force settling, outer mass at y0 "
                              "with unstretched spring; reference: all zero",
            "reference_checks": checks}
    summary = summarize(results)
    (out / "results.json").write_text(json.dumps({"metadata": meta, "runs": results, "summary": summary,
                                                  "errors": errors}, indent=2) + "\n")
    for row in summary:
        med = row["median"]
        print(f"{(row['k2'], row['m2'], row['A'])}: median residual ratio {med['residual_ratio']:.3f} "
              f"(range {row['min']['residual_ratio']:.3f}-{row['max']['residual_ratio']:.3f}), "
              f"outer RMSE {med['outer_rmse_um']:.1f} um ({100 * med['outer_rmse_over_peak_true']:.2f}% of peak), "
              f"max total ratio {row['max']['max_total_ratio']:.12g}", flush=True)
    if errors:
        raise SystemExit(f"{len(errors)} models failed; see results.json")


if __name__ == "__main__":
    main()
