#!/usr/bin/env python3
"""定理 1 のポート (U, Y) で外の系とつなぐ結合の試験と，k2 = m2 = 3 の自励振動の診断（10-22，推論だけ）.

標本でつなぐ結合の試験（check_coupling.py，eval_hyst.reconnect と同じ）では，2 次の補間で学習した提案が k2 = m2 = 3 で
自励振動になった（直線の補間ではならない）。定理 1 が保証するのはポート (U, Y) についての受動性なので，外の系もこのポートで
つなげば，全体のエネルギー（外の系 + モデルの蓄積）は丸めの範囲で増えないはずである。それを確かめる。

ポートでつなぐ（part run）
  外の系：質量 m2・ばね k2（減衰なし）。状態はばねの伸び e と運動量 p2。モデルの時間（1 標本 = dt，PHHyst の dt）で書くので，
    標本でつなぐ試験（1 標本 = 時間 1）と同じ物理の系にするため質量は m2·dt² にする（運動エネルギーも同じ値になる）。
  モデルの 1 標本は substeps 個の小刻み（長さ h）で，各小刻みに入力の半刻み（p ← p + (h/2)·b·u）が 2 回ある（PHHyst.step と同じ順：
    減衰½ → 緩和½ → 入力½ → 中核 → 入力½ → 緩和½ → 減衰½）。入力の半刻みごとに，外の系を同じ長さ τ = h/2 の中点則で進め，
    ポートの値をやり取りする：
      u = k2·ē（ē = (e + e⁺)/2），p⁺ = p + τ·b·u，Y = b(p + p⁺)/2，
      p2⁺ = p2 − τ·u，v̄2 = (p2 + p2⁺)/(2 m2 dt²)，e⁺ = e + τ(v̄2 − Y)，x2⁺ = x2 + τ·v̄2
    u について線形なので閉じた形で解ける：u = k2[e + (τ/2)(p2/(m2 dt²) − b p)] / (1 + k2 τ²(1/(m2 dt²) + b²)/4)。
    外の系のエネルギー E2 = p2²/(2 m2 dt²) + ½ k2 e² の変化は −τ·u·Y（モデルの供給の符号を変えたもの）に丸めの範囲で一致する。
    減衰・緩和の MLP に渡す入力は，その時点のばねの力 k2·e（何を渡しても散逸だけなので受動性は変わらない）。
    2 次の補間に使う状態の u_{k−1} は使わない（そのまま持ち回る）。
  始め方は標本でつなぐ試験と同じ：エンコーダに入力 0・出力 0（正規化）の履歴，入力 0 で 2000 標本落ち着かせ，e = A，p2 = 0，
    x2 = y + A。32 通り（k2 ∈ {0.1, 0.3, 1, 3}，m2 ∈ {3, 10, 30, 100}，A ∈ {1, 4}），12000 標本。
  出す値：(a) E2 の最大 / E2(0)，(b) 全体 (E2 + E)/(E2(0) + E(x₀)) の最大（標本ごと）と，1 標本での全体の増え方の最大，
    (c) k2 = m2 = 3 の E2 の最大・最後の 1/4 の平均，(d) k2 ≤ 1 の 24 通りで，ポートでつないだ x2 の軌道と標本でつないだ x2 の
    軌道の相対 RMS 差（12000 標本，分母は標本でつないだ x2 の結合の時点の y からのずれの RMS）。e と x2 − y のずれの最大も残す
標本でつなぐ（同じ run で回し直す）：k2 ≤ 1 の 24 通りと k2 = m2 = 3 の 2 通り（x2 の軌道を残す。check_coupling.reconnect_v2）
自励振動の周波数：k2 = m2 = 3（A = 1・4）の標本でつないだ x2 の最後の 4096 標本の FFT の山（標本あたりの周期数と，750 Hz で Hz）。
  線形化した結合系のモード：静止の状態 (q*, z*) で V''(q*) と内部変数の傾き φ_ref(z*)·a(z*)（負荷 a_L と除荷 a_U の 2 通り）を
  ばねにした 1 自由度 + 外の質量の 2 自由度の固有振動数。2 次の補間と直線の補間の平均の力の差 −(u_{k+1} − 2u_k + u_{k−1})/12 は，
  正弦波 u_k = cos(ωk) では力の振幅の sin²(ω/2)/3 倍なので，その値も出す

  OMP_NUM_THREADS=1 $REMANET_PYTHON scripts/check_port_coupling.py run <run dir> [...] --out runs/_passivity_checks_20261022/port_coupling
  $REMANET_PYTHON scripts/check_port_coupling.py summary --out runs/_passivity_checks_20261022/port_coupling
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from check_coupling import CFG_K3, CFG_MAIN, load_any, reconnect_v2  # noqa: E402

N_STEPS, SETTLE = 12000, 2000
FS = 750.0
CFG_ALL = CFG_MAIN + CFG_K3                                   # 32 通り（表の 24 通り + k2 = 3）
CFG_SAMPLE = CFG_MAIN + [(3.0, 3.0, 1.0), (3.0, 3.0, 4.0)]     # 標本でつなぐ方：k2 ≤ 1 と k2 = m2 = 3


@torch.no_grad()
def settle(model, enc, n_lag, B):
    x = enc(torch.zeros(B, n_lag, 1, dtype=torch.float64), torch.zeros(B, n_lag, 1, dtype=torch.float64))
    u0 = torch.zeros(B, 1, dtype=torch.float64)
    for _ in range(SETTLE):
        x = model.step(x, u0, u0)
    return x


def port_half(p, e, p2, x2, k2, m2t, b, tau):
    """入力の半刻み 1 回（モデルの p と外の系 e, p2, x2 を中点則で同時に）。返り値の s はモデルの供給 τ·u·Y."""
    u = k2 * (e + 0.5 * tau * (p2 / m2t - b * p)) / (1 + k2 * tau**2 * (1 / m2t + b**2) / 4)
    p_new = p + tau * b * u
    Y = b * (p + p_new) / 2
    p2_new = p2 - tau * u
    vbar = (p2 + p2_new) / (2 * m2t)
    e_new = e + tau * (vbar - Y)
    x2_new = x2 + tau * vbar
    resid = (u - k2 * (e + e_new) / 2).abs()                   # 閉じた形が u = k2·ē を満たすかの確かめ
    return p_new, e_new, p2_new, x2_new, tau * u * Y, resid


def step_port(model, x, e, p2, x2, k2, m2t, b):
    """PHHyst.step と同じ順の 1 標本を，入力の半刻みだけポートでつないで進める."""
    m = model.m
    q, p, z = x[:, :1], x[:, 1:2], x[:, 2:2 + m]
    n = model.substeps; h = model.dt / n; tau = h / 2
    sup = torch.zeros_like(q); rmax = torch.zeros_like(q)
    for _ in range(n):
        ud = k2 * e
        p = p / (1 + h / 2 * model.damping_rate(q, p, ud))
        if m and model.relax != "none":
            z = z / (1 + h / 2 * model.relax_rate(q, p, ud))
        p, e, p2, x2, s, r = port_half(p, e, p2, x2, k2, m2t, b, tau); sup = sup + s; rmax = torch.maximum(rmax, r)
        q, p, z = model._core(q, p, z, h)
        p, e, p2, x2, s, r = port_half(p, e, p2, x2, k2, m2t, b, tau); sup = sup + s; rmax = torch.maximum(rmax, r)
        ud = k2 * e
        if m and model.relax != "none":
            z = z / (1 + h / 2 * model.relax_rate(q, p, ud))
        p = p / (1 + h / 2 * model.damping_rate(q, p, ud))
    x1 = torch.cat([q, p, z, x[:, 2 + m:]], 1)               # 2 次の補間の u_{k−1} はそのまま（使わない）
    return x1, e, p2, x2, sup, rmax


@torch.no_grad()
def reconnect_port(model, x0, cfgs, n=N_STEPS):
    B = len(cfgs)
    k2, m2, A = (torch.tensor([c[i] for c in cfgs], dtype=torch.float64)[:, None] for i in range(3))
    dt = float(model.dt)
    m2t = m2 * dt**2
    b = model.B.weight[0, 0].detach().double()
    assert model.f0 is None and model.n_force == 1, "力の偏りや複数の力の入力には対応していない"
    x = x0.clone()
    y0 = model.output(x, torch.zeros(B, 1, dtype=torch.float64))[:, :1]
    e, p2, x2 = A.clone(), torch.zeros_like(A), y0 + A
    E2f = lambda e, p2: p2**2 / (2 * m2t) + 0.5 * k2 * e**2
    e20 = E2f(e, p2); Em0 = model.energy(x); tot0 = e20 + Em0
    e2max = torch.zeros_like(e20); e2last = torch.zeros_like(e20); totmax = torch.zeros_like(e20)
    dtot_max = torch.full_like(e20, -float("inf")); bal_max = torch.zeros_like(e20); drift = torch.zeros_like(e20)
    rmax = torch.zeros_like(e20)
    tot_prev = tot0.clone(); dead = torch.zeros_like(e20, dtype=torch.bool)
    tx2, ty = [], []
    n_last = n // 4
    for k in range(n):
        E2_prev = E2f(e, p2)
        x, e, p2, x2, sup, rr = step_port(model, x, e, p2, x2, k2, m2t, b)
        y = model.output(x, torch.zeros(B, 1, dtype=torch.float64))[:, :1]
        e2 = E2f(e, p2); Em = model.energy(x); tot = e2 + Em
        dead |= ~torch.isfinite(tot) | (y.abs() > 1e6)
        bal_max = torch.maximum(bal_max, ((e2 - E2_prev) + sup).abs())            # 外の系：ΔE2 = −供給（丸めの範囲で 0）
        dtot_max = torch.maximum(dtot_max, (tot - tot_prev) / tot0)               # 全体の 1 標本の増え方（≤ 0 が定理）
        totmax = torch.maximum(totmax, tot); e2max = torch.maximum(e2max, e2)
        drift = torch.maximum(drift, (e - (x2 - y)).abs() / A)
        rmax = torch.maximum(rmax, rr)
        if k >= n - n_last:
            e2last = e2last + e2 / n_last
        tot_prev = tot
        tx2.append(x2[:, 0].clone()); ty.append(y[:, 0].clone())
    rows = []
    for i, (kk, mm, aa) in enumerate(cfgs):
        rows.append({"k2": kk, "m2": mm, "A": aa, "E2_0": float(e20[i, 0]), "E_x0": float(Em0[i, 0]),
                     "E2_max_ratio": float(e2max[i, 0] / e20[i, 0]) if not dead[i, 0] else float("inf"),
                     "E2_last_ratio": float(e2last[i, 0] / e20[i, 0]),
                     "total_max_ratio": float(totmax[i, 0] / tot0[i, 0]),
                     "max_step_total_increase_rel": float(dtot_max[i, 0]),
                     "max_outer_balance_err": float(bal_max[i, 0]), "max_drift_e_vs_x2_minus_y_over_A": float(drift[i, 0]),
                     "max_closed_form_resid": float(rmax[i, 0]), "diverged": bool(dead[i, 0])})
    return rows, {"x2": torch.stack(tx2, 1), "y": torch.stack(ty, 1)}, float(y0[0, 0])


def peak_freq(sig):
    """sig：(L,)。平均を引いて Hann 窓をかけた FFT の山の周波数（標本あたりの周期数）。0 周波数を除く."""
    s = np.asarray(sig, float); s = s - s.mean()
    w = np.hanning(len(s))
    F = np.abs(np.fft.rfft(s * w)); f = np.fft.rfftfreq(len(s))
    F[0] = 0
    i = int(np.argmax(F))
    if 0 < i < len(F) - 1:                                     # 放物線で山を補間
        a, b_, c = F[i - 1], F[i], F[i + 1]
        d = 0.5 * (a - c) / (a - 2 * b_ + c) if (a - 2 * b_ + c) != 0 else 0.0
        return float(f[i] + d * (f[1] - f[0])), float(F[i])
    return float(f[i]), float(F[i])


@torch.no_grad()
def linear_modes(model, x0, k2=3.0, m2=3.0):
    """静止の状態での線形化した結合系（モデルの 1 自由度 + 外の質量）の固有振動数（標本あたりの周期数）。
    内部変数の傾きは負荷 φ_ref·a_L と除荷 φ_ref·a_U の 2 通り（小さな往復では向きで傾きが変わり，線形でない）."""
    m = model.m; dt = float(model.dt)
    q = x0[:1, :1]; z = x0[:1, 2:2 + m]
    kV = float(model._jet(q)[2][0, 0])
    phi = model.phi_ref(z)[0]; aL, aU = model._a(z)
    b = float(model.B.weight[0, 0])
    out = {"kV": kV, "b": b, "dt": dt, "q_star": float(q[0, 0]), "z_star": [float(v) for v in z[0]],
           "phi_ref": [float(v) for v in phi], "aL": [float(v) for v in aL[0]], "aU": [float(v) for v in aU[0]]}
    for nm, a in (("loading", aL[0]), ("unloading", aU[0]), ("reference", torch.ones_like(aL[0]))):
        km = kV + float((phi * a).sum())
        M = np.diag([1.0, m2 * dt**2])
        K = np.array([[km + b * b * k2, -b * k2], [-b * k2, k2]])
        w2 = np.sort(np.linalg.eigvals(np.linalg.solve(M, K)).real)
        fs = [float(np.sqrt(max(v, 0.0)) * dt / (2 * np.pi)) for v in w2]   # 標本あたりの周期数
        out[nm] = {"k_model": km, "f_cycles_per_sample": fs, "f_hz": [v * FS for v in fs], "f_over_nyquist": [v / 0.5 for v in fs],
                   "mean_force_diff_ratio": [float(np.sin(np.pi * v)**2 / 3) for v in fs]}
    # 外の系だけの振動数（標本でつなぐ試験の単位：時間 1 = 1 標本）
    out["outer_alone_f_cycles_per_sample"] = float(np.sqrt(k2 / m2) / (2 * np.pi))
    return out


def run_one(run: Path, out_root: Path, n=N_STEPS):
    kind, model, enc, n_lag, info = load_any(run)
    assert kind == "phhyst"
    data, cond, seed = run.parent.parent.name, run.parent.name, run.name
    dst = out_root / data / cond / f"{seed}.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    out = {"run": str(run), "info": info, "n_steps": n, "settle": SETTLE, "dt": float(model.dt), "substeps": int(model.substeps),
           "interp": model.interp}
    t0 = time.time()
    x0 = settle(model, enc, n_lag, 1)
    rows_p, tr_p, y0 = reconnect_port(model, x0.expand(len(CFG_ALL), -1).contiguous(), CFG_ALL, n=n)
    out["port"] = {"rows": rows_p, "y_at_connect": y0, "time_s": time.time() - t0}
    mx = max(r["total_max_ratio"] for r in rows_p)
    print(f"{data}/{cond}/{seed} ポート：全体の最大比 {mx:.6g}，k2 = m2 = 3 の E2 の最大比 "
          f"{[round(r['E2_max_ratio'], 4) for r in rows_p if r['k2'] == 3.0 and r['m2'] == 3.0]}，{time.time() - t0:.0f} s", flush=True)
    dst.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    # 標本でつなぐ（軌道を残す）
    t1 = time.time()
    rows_s, at_c, st, tr_s = reconnect_v2(model, enc, n_lag, CFG_SAMPLE, n=n, traj=True)
    out["sample"] = {"rows": rows_s, "at_connect": at_c, "iter_stats": st, "time_s": time.time() - t1}
    # (d) k2 ≤ 1 の x2 の軌道の比較
    comp = []
    for j, c in enumerate(CFG_SAMPLE):
        if c[0] > 1.0:
            continue
        i = CFG_ALL.index(c)
        xs = tr_s["x2"][j].numpy(); xp = tr_p["x2"][i].numpy()
        scale = np.sqrt(np.mean((xs - y0)**2))
        d = np.sqrt(np.mean((xp - xs)**2))
        d2 = np.sqrt(np.mean((xp[:2000] - xs[:2000])**2)); sc2 = np.sqrt(np.mean((xs[:2000] - y0)**2))
        comp.append({"k2": c[0], "m2": c[1], "A": c[2], "rel_rms_diff": float(d / scale), "rel_rms_diff_first2000": float(d2 / sc2),
                     "rms_diff_over_A": float(d / c[2])})
    out["traj_compare_k2_le_1"] = comp
    # 自励振動の周波数（k2 = m2 = 3）
    freq = {}
    for j, c in enumerate(CFG_SAMPLE):
        if c[0] == 3.0 and c[1] == 3.0:
            fs, _ = peak_freq(tr_s["x2"][j].numpy()[-4096:])
            fy, _ = peak_freq(tr_s["y"][j].numpy()[-4096:])
            i = CFG_ALL.index(c)
            fp, _ = peak_freq(tr_p["x2"][i].numpy()[-4096:])
            freq[f"A{c[2]:g}"] = {"sample_x2_f_cycles_per_sample": fs, "sample_x2_f_hz": fs * FS, "sample_y_f_cycles_per_sample": fy,
                                  "sample_f_over_nyquist": fs / 0.5, "mean_force_diff_ratio": float(np.sin(np.pi * fs)**2 / 3),
                                  "port_x2_f_cycles_per_sample": fp,
                                  "sample_E2_max_ratio": rows_s[j]["E2_max_ratio"], "sample_E2_last_ratio": rows_s[j]["E2_last_ratio"],
                                  "sample_x2_rms_last4096": float(np.std(tr_s["x2"][j].numpy()[-4096:]))}
    out["self_excitation_freq"] = freq
    out["linear_modes_k2_3_m2_3"] = linear_modes(model, x0)
    out["time_s"] = time.time() - t0
    dst.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    np.savez_compressed(dst.with_suffix(".npz"), port_x2_k3m3=tr_p["x2"][[CFG_ALL.index((3.0, 3.0, 1.0)), CFG_ALL.index((3.0, 3.0, 4.0))]].numpy().astype(np.float32),
                        sample_x2_k3m3=tr_s["x2"][[CFG_SAMPLE.index((3.0, 3.0, 1.0)), CFG_SAMPLE.index((3.0, 3.0, 4.0))]].numpy().astype(np.float32))
    print(f"{data}/{cond}/{seed} 標本：k2 = m2 = 3 の周波数 {[round(v['sample_x2_f_cycles_per_sample'], 4) for v in freq.values()]} /標本，"
          f"x2 の相対 RMS 差（k2 ≤ 1）の最大 {max(c['rel_rms_diff'] for c in comp):.3g}，{time.time() - t0:.0f} s", flush=True)
    return out


def run_traj(run: Path, out_root: Path, n=N_STEPS):
    """k2 ≤ 1 の 24 通りで，ポートでつないだ軌道と標本でつないだ軌道を詳しく比べる（両方の x2 の軌道を npz に残す）.
    12000 標本の相対 RMS 差は，わずかな振動数のずれでも位相がずれて大きくなるので，次も出す：
      最初の 200・1000 標本の RMS 差 / A，x2 − y の主な振動数（最初の 2000 標本の FFT の山，両方），
      x2 − y の RMS の減り方（[1500, 2000) の RMS / [0, 500) の RMS，両方）"""
    kind, model, enc, n_lag, info = load_any(run)
    data, cond, seed = run.parent.parent.name, run.parent.name, run.name
    dst = out_root / "traj" / data / cond / f"{seed}.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    x0 = settle(model, enc, n_lag, 1)
    rows_p, tr_p, y0 = reconnect_port(model, x0.expand(len(CFG_MAIN), -1).contiguous(), CFG_MAIN, n=n)
    rows_s, at_c, st, tr_s = reconnect_v2(model, enc, n_lag, CFG_MAIN, n=n, traj=True)
    comp = []
    for i, c in enumerate(CFG_MAIN):
        xp = tr_p["x2"][i].numpy() - tr_p["y"][i].numpy(); xs = tr_s["x2"][i].numpy() - tr_s["y"][i].numpy()   # ばねの伸び（外の質量と出力の差）
        Xp = tr_p["x2"][i].numpy(); Xs = tr_s["x2"][i].numpy()
        fp, _ = peak_freq(xp[:2000]); fs_, _ = peak_freq(xs[:2000])
        rms = lambda v: float(np.sqrt(np.mean(v**2)))
        comp.append({"k2": c[0], "m2": c[1], "A": c[2],
                     "rms_diff_x2_first200_over_A": rms(Xp[:200] - Xs[:200]) / c[2],
                     "rms_diff_x2_first1000_over_A": rms(Xp[:1000] - Xs[:1000]) / c[2],
                     "rel_rms_diff_x2_12000": rms(Xp - Xs) / rms(Xs - y0),
                     "f_port": fp, "f_sample": fs_, "f_rel_diff": (fp - fs_) / fs_ if fs_ > 0 else None,
                     "decay_port": rms(xp[1500:2000]) / max(rms(xp[:500]), 1e-300),
                     "decay_sample": rms(xs[1500:2000]) / max(rms(xs[:500]), 1e-300),
                     "E2_last_ratio_port": rows_p[i]["E2_last_ratio"], "E2_last_ratio_sample": rows_s[i]["E2_last_ratio"]})
    out = {"run": str(run), "n_steps": n, "configs": comp, "time_s": time.time() - t0}
    dst.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    np.savez_compressed(dst.with_suffix(".npz"), port_x2=tr_p["x2"].numpy().astype(np.float32), port_y=tr_p["y"].numpy().astype(np.float32),
                        sample_x2=tr_s["x2"].numpy().astype(np.float32), sample_y=tr_s["y"].numpy().astype(np.float32),
                        configs=np.array(CFG_MAIN))
    print(f"{data}/{cond}/{seed} 軌道：振動数の相対差の最大 {max(abs(c['f_rel_diff'] or 0) for c in comp):.3g}，"
          f"最初の 200 標本の RMS 差 / A の最大 {max(c['rms_diff_x2_first200_over_A'] for c in comp):.3g}，{time.time() - t0:.0f} s", flush=True)
    return out


def part_summary(a):
    """seed ごとの json をまとめる（summary_port.json）。表は summarize_passivity_checks.py が書く."""
    root = Path(a.out)
    summ = {}
    for f in sorted(root.glob("*/*/s*.json")):
        d = json.loads(f.read_text())
        if "port" not in d:
            continue
        data, cond, seed = f.parent.parent.name, f.parent.name, f.stem
        summ.setdefault(data, {}).setdefault(cond, {})[seed] = d
    (root / "summary_port.json").write_text(json.dumps({k: {c: sorted(v.keys()) for c, v in vv.items()} for k, vv in summ.items()},
                                                       indent=1, ensure_ascii=False))
    print(json.dumps({k: {c: len(v) for c, v in vv.items()} for k, vv in summ.items()}, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["run", "traj", "summary"])
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=N_STEPS)
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    torch.set_default_dtype(torch.float64)
    if a.part == "summary":
        return part_summary(a)
    for r in a.runs:
        (run_traj if a.part == "traj" else run_one)(Path(r), Path(a.out), n=a.n)


if __name__ == "__main__":
    main()
