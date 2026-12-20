#!/usr/bin/env python3
"""追加検証：硬い構造で振動が残る原因を，「サンプルでの接続」と「ポートでの接続」の 3 つの違いに切り分ける（12-01，推論だけ）.

  python scripts/e67_check_connection_factors.py selftest            # 部品の確かめ（既存の結合を短く回して一致を見る，数分）
  python scripts/e67_check_connection_factors.py run --workers 40    # 全部のジョブ（済んだものは飛ばす）→ 最後に table
  python scripts/e67_check_connection_factors.py table               # 表（runs_e67/_final/extra_checks_connection_factors.{json,md}）
  python scripts/e67_check_connection_factors.py job <model> <seed> <conn>   # 1 本だけ（確かめ用）

既存のスクリプトと結果は書き換えない。読むのは参照解（runs/_e58_ref の closed_ref_*.npz と closed_port_ref_zoh8_*.npz，無ければ止まる。
作らない），学習済みの重み，既存の評価の結果（再現の照合だけ）。書くのは runs_e67/_final/extra_checks_connection_factors_parts/ と上の 2 つ。

構造・外力・正解・指標は scripts/e58_eval_closed.py と同じ（そのまま import する）。組は forced（24 条件），forced_k3（硬い構造 k2 = 3，8 条件），
pulse（荷重 → 除荷 → 静止，(k2, m2) ∈ {(0.1, 30), (1, 10), (3, 3)} × A ∈ {2, 4}）。free・free_k3 は回さない（依頼の範囲外）。
正解は連続時間でつないだ真の系（closed_ref の y_cont・x2_cont・v2_cont。論文の表と同じ）。

接続（モデル側の 3 つの違い：(1) 交換する量，(2) 構造を進める刻み，(3) ばねのモデル側の変位）
  S   ：既存のサンプルでの接続（e58_eval_closed.couple と同じ式。モデルは f_k, f_{k+1} を受け取り，内部で 2 次の補間をした力で 1 標本進む。
        構造は 1 標本に 1 回，力の台形則。ばねのモデル側の変位は予測の y。f_{k+1} = k(x2' − y_{k+1}) を割線法で解く）
  Sl  ：S のまま，モデルの標本の中の入力の補間だけを 2 次から 1 次（f_k → f_{k+1} の直線）にする（追加の診断。落ち着かせたあとに替える）
  S8a ：S のまま構造だけを 1 標本に 8 回（中点則）進める。構造にかかるばねの力は f_k → f_{k+1} の直線（「力を線形補間」と読んだ版）
  S8b ：S のまま構造だけを 1 標本に 8 回（陰的中点則）進める。ばねの力は刻みごとに k(x2(t) − y(t))，y(t) は y_k → y_{k+1} の直線
        （「変位 y を線形補間」と読んだ版）。どちらも f_{k+1} = k(x2' − y_{k+1}) を S と同じ割線法で解き，モデルに渡すのは f_k, f_{k+1}。
        外力は 8 個の刻みの中点の値（P と同じ格子）
  P   ：既存のポートでの接続（kick のモデルは check_port_memory.step_port_forced，物理モデルは e58_eval_closed_port.implicit_stepper）
  Py  ：P のまま，ばねのモデル側の変位を予測の変位 y(q) = b q + y_bias にする（入力の半刻みの間は q が動かないので，
        その半刻みの y は中心の段階の前（前半）・あと（後半）の値）。u = k2 ē，ē = (x2 + x2⁺)/2 − y(q)（閉じた形）
  C   ：1 標本の中の力を 1 つの値 ū に保つ（モデルの入力の半刻み 2 n_s 回をすべて ū に）。モデルは内部で積分したポートの変位の増分
        ΔQ = Σ τ Y（Y = b(p + p⁺)/2）を返す。構造は 1 標本に 1 回（中点則，外力は 8 個の中点の値の平均），ばねの伸び e' = e + Δx2 − ΔQ，
        ū = k2 (e + e')/2 を割線法で解く（e58_eval_closed_port.solve_port と同じ解き方）。定理 1 の仕事 Σ τ ū Y = ū ΔQ と構造が渡す仕事が一致する
  Cy  ：C のまま ΔQ を予測の変位の増分 Δy = b Δq に替える（C に対して (3) だけを替えた版。仕事は一致しない）
  C8  ：C のまま構造を 1 標本に 8 回（中点則，力 ū は一定，外力は刻みの中点の値）。力が一定の質量は中点則で厳密に積分されるので，
        C との違いは外力の標本の中の時刻の扱いだけ
  物理モデル（boucwen_phys）：ポートは「1/8 標本の間 ū 一定の RK4 の 1 段，Δs = Δy」なので，ばねのモデル側の変位は初めから予測の変位
        （(3) の違いがない）。Py は P と同じ，Cy は C と同じなので回さない。C は 1 標本の間 ū 一定で RK4 を 8 段（P と同じ細かさ）
  真の系（Bouc–Wen の真のパラメータ，小刻み 80 の RK4）：S は既存の参照解（標本でつないだ真の系），P は既存の closed_port_ref_zoh8。
        ここでは S8a・S8b・C・C8 を足す（C の真の系は 1 標本の間 ū 一定，Δs = Δy）

測る量（行ごと。EC.row_metrics を連続時間の正解に対して）
  rel_rms_x2：構造の変位の RMS 誤差 / 正解の RMS。組の値は行の中央値（発散・反復の失敗の行を除く）→ seed の中央値（最小〜最大）
  rest_std_y・rest_std_x2：最後の 2048 標本のモデルの変位・構造の変位の標準偏差。residual_ratio，rested（check_memory_baselines.rested と同じ）
  osc：静止の区間の振動が max(真の 3 倍, 1 µm) を超えるか発散（e67_paper_aggregates.osc と同じ）
  struct_excess_over_S：max_t [E2 − E2(0) − W] / max_t [E2(0) + W]（E2 は構造の質量とばねのエネルギー，ばねの伸びは各接続のもの，
        W は外力の仕事（各接続の積分のまま））。> 1e-6 の行がある seed を数える（check_memory_baselines と同じ定義）
  total_excess_over_S：E2 にモデルの蓄積 E(x) を足した全体で同じもの（RemaNet だけ。ポートの記憶の試験の数え方）
  仕事の食い違い：標本ごとに d_k = (定理 1 の仕事) − (構造が渡した仕事)，構造が渡した仕事 = W_k − ΔE2_k。
        定理 1 の仕事はモデルの step の供給（入力の半刻みの力 × 速度の和。サンプルの接続は model.step(return_supply=True)，
        ポートは τ u Y の和）。累積 D_t = Σ d_k を，正解（連続時間）の構造のエネルギーの最大で割る（mis_final：最後の値，
        mis_max：|D_t| の最大）。D > 0 は「モデルが受け取ったと数えた仕事が構造の渡した仕事より多い」（全体のエネルギーが増えうる向き）。
        物理モデルのサンプルの接続は定理 1 の供給が定義されないので –
  port_disp_minus_output_max_um：ポートの変位（∫Y，C では ΣΔQ）と予測の変位 y の差の最大 [µm]（(3) の大きさ）
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import e58_common as C  # noqa: E402
import e58_eval_closed as EC  # noqa: E402
import e58_eval_closed_port as EP  # noqa: E402

FINAL = ROOT / "runs_e67" / "_final"
PARTS = FINAL / "extra_checks_connection_factors_parts"
REF = ROOT / "runs" / "_e58_ref"
CLOSED = ROOT / "runs_e67" / "_closed"
GROUPS = ("forced", "forced_k3", "pulse")
NSUB = 8
EXC = 1e-6
SQ = "phhyst_n_path-2_dg_iters-2_energy_fix-True_sym-True_input_interp-quadratic_relax-path_g_max-{g}_switch-sq_switch_eps-0.01_n_hyst-1_width-{w}_lr3e-03_E67cont_lbfgs"
MODELS = {
    "rema_1p": ("boucwen_v1_1p", "runs_e67/boucwen_v1_1p/" + SQ.format(g=10, w=8)),
    "phys_1p": ("boucwen_v1_1p", "runs_e67/boucwen_v1_1p/boucwen_phys_lin_init-False_lr1e-03_E67cont_lbfgs"),
    "rema_mem": ("boucwen_mem_v1", "runs_e67/boucwen_mem_v1/" + SQ.format(g=100, w=16)),
    "phys_mem": ("boucwen_mem_v1", "runs_e67/boucwen_mem_v1/boucwen_phys_lr3e-04_E67cont_lbfgs"),
    "truth_1p": ("boucwen_v1_1p", None),
    "truth_mem": ("boucwen_mem_v1", None),
}
CONNS = {"rema": ("S", "Sl", "S8a", "S8b", "P", "Py", "C", "Cy", "C8"),
         "phys": ("S", "Sl", "S8a", "S8b", "P", "C", "C8"),
         "truth": ("S", "S8a", "S8b", "P", "C", "C8")}
ITERS, TOL_FAIL = 50, 1e-3
CTOL = 1e-10   # C・Cy・C8 の ū の許容（σ_u 単位。e58_eval_closed の TOL と同じ。1e-12 では丸めで止まり 50 回まで回った，12-01）


# ---------------------------------------------------------------------------------------------------------------- 準備
def setup(data):
    st = C.data_stats(data)
    npz, js, key = EC.ref_paths(REF, data, st)
    if not npz.exists():
        raise SystemExit(f"参照解がない（作らない）：{npz}")
    meta = json.loads(js.read_text())
    z = np.load(npz); ref = {k: z[k] for k in z.files}
    sel = [i for i, r in enumerate(meta["rows"]) if r["group"] in GROUPS]
    rows = [meta["rows"][i] for i in sel]
    assert all(EC.KIND[r["group"]] != 0 for r in rows)              # 自由振動は含めない（x2_off = 0，e0 = 0）
    plan = EC.make_plan(st, rows, np.asarray(meta["amps_N"])[sel])
    pnpz, _ = EP.port_truth_paths(REF, data, key, "zoh", NSUB)
    if not pnpz.exists():
        raise SystemExit(f"ポートでつないだ真の系の参照解がない（作らない）：{pnpz}")
    pz = np.load(pnpz)
    cont = {k: ref[k + "_cont"][sel] for k in ("y", "x2", "v2")}
    peak = np.array([max(np.nanmax(np.abs(cont["y"][j, :r["n"] + 1])), np.nanmax(np.abs(cont["x2"][j, :r["n"] + 1])), st["ys"])
                     for j, r in enumerate(rows)])
    plan["ybound"] = EC.DEAD * peak
    base, kd, ends = EP.forcing(st, rows, plan["amps"], NSUB, plan["N"])
    Fmid = plan["amps"][:, None, None] * base[kd]                   # (B, N, 8) 物理の外力 [N]，刻みの中点
    Eref = np.array([float(np.max(0.5 * r["m"] * cont["v2"][j, :r["n"] + 1]**2 + 0.5 * r["k"] * (cont["x2"][j, :r["n"] + 1] - cont["y"][j, :r["n"] + 1])**2))
                     for j, r in enumerate(rows)])
    return {"st": st, "meta": meta, "key": key, "sel": sel, "rows": rows, "plan": plan, "cont": cont, "Fmid": Fmid, "Eref": Eref,
            "ref_S": {k: ref[k][sel] for k in ("y", "x2", "v2")}, "ref_P": {k: pz[k][sel] for k in ("y", "x2", "v2")},
            "ref_file": str(npz), "port_ref_file": str(pnpz)}


def secant(gfun, u0, S0, alive, tol, iters=ITERS):
    """gfun(u) → (g, payload)。g は u について減る（e58_eval_closed_port.solve_port と同じ割線法：根を挟んだら外に出る一歩は二分）."""
    u, S = u0.clone(), S0.clone()
    lo = torch.full_like(u, -float("inf")); hi = torch.full_like(u, float("inf"))
    up = gp = None
    for it in range(iters):
        g, pay = gfun(u)
        conv = (g.abs() <= tol) | ~alive | ~torch.isfinite(g)
        if bool(conv.all()) or it == iters - 1:
            return u, torch.where(alive, g, torch.zeros_like(g)), S, pay, it + 1
        pos = g > 0
        lo = torch.where(pos & ~conv, torch.maximum(lo, u), lo); hi = torch.where(~pos & ~conv, torch.minimum(hi, u), hi)
        if gp is not None:
            du = u - up
            Ss = (g - gp) / torch.where(du == 0, torch.ones_like(du), du)
            ok = torch.isfinite(Ss) & (du != 0) & (Ss < -1e-3) & ~conv
            S = torch.where(ok, Ss, S)
        up, gp = u, g
        step = -g / S
        un = u + step
        both = torch.isfinite(lo) & torch.isfinite(hi)
        un = torch.where(both & ((un <= lo) | (un >= hi)), 0.5 * (lo + hi), un)
        only_lo = torch.isfinite(lo) & ~both; only_hi = torch.isfinite(hi) & ~both
        un = torch.where(only_lo & (un <= lo), lo + step.abs(), un)
        un = torch.where(only_hi & (un >= hi), hi - step.abs(), un)
        u = torch.where(conv, u, un)


# ---------------------------------------------------------------------------------------------------------------- サンプルでの接続（S・Sl・S8a・S8b）
def struct_sample(kind, x2, v2, fk, f1, y, y1, Fbar, Fj, k, m, ts):
    """構造の 1 標本。返り値 x2', v2', 外力の仕事 W_k."""
    if kind == "trap":                                               # e58_eval_closed.couple と同じ式
        v21 = v2 + ts / m * (Fbar - 0.5 * (fk + f1)); x21 = x2 + 0.5 * ts * (v2 + v21)
        return x21, v21, Fbar * (x21 - x2)
    P = Fj.shape[1]; tau = ts / P
    x, v, W = x2, v2, torch.zeros_like(x2)
    for j in range(P):
        F = Fj[:, j:j + 1]
        if kind == "lin8":                                           # ばねの力は f_k → f_{k+1} の直線（刻みの中点の値）
            f = fk + (f1 - fk) * ((j + 0.5) / P)
            vn = v + tau / m * (F - f)
        else:                                                        # spring8：f = k ē，ē = 刻みの x2 の平均 − y の直線の刻みの平均
            yb = y + (y1 - y) * ((j + 0.5) / P)
            vn = (v + tau / m * (F - k * (x - yb + tau * v / 4))) / (1 + k * tau**2 / (4 * m))
        xn = x + 0.5 * tau * (v + vn)
        W = W + F * (xn - x)
        x, v = xn, vn
    return x, v, W


def model_fns(sim):
    """(step(s, f_k, f_{k+1}) → (s', 供給 [J] か None)，energy(s) → [J] か None)。物理の単位の力."""
    mdl = getattr(sim, "model", None)
    if mdl is not None and type(mdl).__name__ == "PHHyst":
        sc = float(sim.us[0]) * float(sim.ys[0])

        def step(s, a, b):
            s1, sup = mdl.step(s, sim._u(a), sim._u(b), return_supply=True)
            return s1, sup * sc
        return step, (lambda s: mdl.energy(s) * sc)
    return (lambda s, a, b: (sim.step(s, a, b), None)), None


@torch.no_grad()
def couple_sample(sim, plan, Fmid, kind, settle=EC.SETTLE, linear_after_settle=False, iters=ITERS, tol=EC.TOL):
    """e58_eval_closed.couple を，構造の進め方（kind：trap / lin8 / spring8）と仕事の記録で広げたもの。kind = trap なら同じ計算."""
    B, ts, us = plan["B"], plan["ts"], plan["us"]
    N = int(plan["N"])
    T = lambda a: torch.as_tensor(np.asarray(a, float), dtype=torch.float64)
    k, m, ybound = T(plan["k"])[:, None], T(plan["m"])[:, None], T(plan["ybound"])[:, None]
    F = T(plan["F"]); Fm = torch.as_tensor(Fmid, dtype=torch.float64)
    n_lag = int(getattr(sim, "n_lag", 0))
    z0 = torch.zeros(B, 1, dtype=torch.float64)
    s = sim.init(torch.zeros(B, n_lag, 1, dtype=torch.float64), torch.zeros(B, n_lag, 1, dtype=torch.float64))
    for _ in range(settle):
        s = sim.step(s, z0, z0)
    if linear_after_settle:
        sim.model.interp = "linear"
    mstep, menergy = model_fns(sim)
    y = sim.output(s, z0)[:, :1].clone()
    y0 = y.clone()
    x2 = y.clone(); v2 = torch.zeros_like(y); fk = k * (x2 - y); f_km1 = fk.clone()
    S = -(1 + k * ts**2 / (4 * m))
    alive = torch.ones(B, 1, dtype=torch.bool); dead = torch.zeros_like(alive); ifail = torch.zeros_like(alive)
    stop_step = torch.full((B, 1), -1, dtype=torch.long)
    nan = float("nan")
    Y, X2, V2 = (torch.full((B, N + 1), nan, dtype=torch.float64) for _ in range(3))
    Y[:, 0], X2[:, 0], V2[:, 0] = y[:, 0], x2[:, 0], v2[:, 0]
    E2f = lambda x2, v2, y: 0.5 * m * v2**2 + 0.5 * k * (x2 - y)**2
    E2 = E2f(x2, v2, y); E20 = E2.clone(); W = torch.zeros_like(y); Smax = E20.clone(); sexc = torch.full_like(y, -float("inf"))
    Em0 = menergy(s) if menergy else None
    tot_S = (E20 + Em0) if menergy else None; texc = torch.full_like(y, -float("inf"))
    cum = torch.zeros_like(y); cmax = torch.zeros_like(y); have_sup = None
    n_evals = 0; tolF = tol * us; t1 = time.time()
    for kk in range(N):
        Fbar = 0.5 * (F[:, kk:kk + 1] + F[:, kk + 1:kk + 2]); Fj = Fm[:, kk, :]
        f1 = 2 * fk - f_km1
        f1 = torch.where(alive, f1, z0); fin_k = torch.where(alive, fk, z0)
        done = ~alive
        fprev = gprev = None
        lo = torch.full_like(f1, -float("inf")); hi = torch.full_like(f1, float("inf"))
        for it in range(iters):
            s1, sup = mstep(sim.clone(s), fin_k, f1)
            y1 = sim.output(s1, f1)[:, :1]
            x21, v21, Wk = struct_sample(kind, x2, v2, fin_k, f1, y, y1, Fbar, Fj, k, m, ts)
            g = k * (x21 - y1) - f1
            n_evals += 1
            fin = torch.isfinite(g)
            conv = (g.abs() <= tolF) | ~alive | ~fin
            done = done | conv
            if bool(conv.all()) or it == iters - 1:
                break
            pos = g > 0
            lo = torch.where(pos & ~conv, torch.maximum(lo, f1), lo); hi = torch.where(~pos & ~conv, torch.minimum(hi, f1), hi)
            if gprev is not None:
                df = f1 - fprev
                Ss = (g - gprev) / torch.where(df == 0, torch.ones_like(df), df)
                ok = torch.isfinite(Ss) & (df != 0) & (Ss < -1e-3) & ~conv
                S = torch.where(ok, Ss, S)
            fprev, gprev = f1, g
            step = -g / S
            f_new = f1 + step
            both = torch.isfinite(lo) & torch.isfinite(hi)
            f_new = torch.where(both & ((f_new <= lo) | (f_new >= hi)), 0.5 * (lo + hi), f_new)
            only_lo = torch.isfinite(lo) & ~both; only_hi = torch.isfinite(hi) & ~both
            f_new = torch.where(only_lo & (f_new <= lo), lo + step.abs(), f_new)
            f_new = torch.where(only_hi & (f_new >= hi), hi - step.abs(), f_new)
            f1 = torch.where(conv, f1, f_new)
        r = torch.where(alive & fin, g.abs() / us, torch.zeros_like(g))
        bad = alive & (~torch.isfinite(y1) | ~torch.isfinite(x21) | (y1.abs() > ybound) | (x21.abs() > ybound))
        ifl = alive & ~bad & (r > TOL_FAIL)
        stop_step = torch.where((bad | ifl) & (stop_step < 0), torch.full_like(stop_step, kk + 1), stop_step)
        dead |= bad; ifail |= ifl; alive = alive & ~bad & ~ifl
        # 仕事の記録（生きている行だけ）
        E2n = E2f(x21, v21, y1)
        deliv = Wk - (E2n - E2)
        W = torch.where(alive, W + Wk, W)
        Smax = torch.where(alive, torch.maximum(Smax, E20 + W), Smax)
        sexc = torch.where(alive, torch.maximum(sexc, E2n - E20 - W), sexc)
        if sup is not None:
            have_sup = True
            cum = torch.where(alive, cum + sup - deliv, cum); cmax = torch.where(alive, torch.maximum(cmax, cum.abs()), cmax)
            Emn = menergy(s1)
            tot_S = torch.where(alive, torch.maximum(tot_S, E20 + Em0 + W), tot_S)
            texc = torch.where(alive, torch.maximum(texc, E2n + Emn - E20 - Em0 - W), texc)
        E2 = torch.where(alive, E2n, E2)
        s = s1
        f_km1 = torch.where(alive, fk, z0)
        x2 = torch.where(alive, x21, z0); v2 = torch.where(alive, v21, z0); fk = torch.where(alive, f1, z0); y = torch.where(alive, y1, z0)
        Y[:, kk + 1] = torch.where(alive, y1, torch.full_like(y1, nan))[:, 0]
        X2[:, kk + 1] = torch.where(alive, x21, torch.full_like(y1, nan))[:, 0]
        V2[:, kk + 1] = torch.where(alive, v21, torch.full_like(y1, nan))[:, 0]
    npy = lambda t: t.numpy()[:, 0]
    return {"y": Y.numpy(), "x2": X2.numpy(), "v2": V2.numpy(), "y0": npy(y0), "diverged": npy(dead), "iter_fail": npy(ifail),
            "stop_step": npy(stop_step), "evals_per_sample": n_evals / N, "t_couple": time.time() - t1,
            "struct_excess_over_S": npy(sexc / Smax), "total_excess_over_S": npy(texc / tot_S) if have_sup else None,
            "mis_final_J": npy(cum) if have_sup else None, "mis_max_J": npy(cmax) if have_sup else None, "drift_max": None}


# ---------------------------------------------------------------------------------------------------------------- ポート型の接続（P・Py・C・Cy・C8）
def step_port_y(model, b):
    """Py：check_port_memory.step_port_forced と同じ順で，ばねの伸びを e = x2 − y(q)（予測の変位）にした 1 標本."""
    m = model.m
    n = model.substeps; h = model.dt / n; tau = h / 2
    yb = model.y_bias.detach().double()
    yq = lambda q: b * q + yb

    def half(p, p2, x2, q, F, k2, m2t):
        e = x2 - yq(q)
        u = k2 * (e + tau * p2 / (2 * m2t) + tau**2 * F / (4 * m2t)) / (1 + k2 * tau**2 / (4 * m2t))
        pn = p + tau * b * u; Yv = b * (p + pn) / 2
        p2n = p2 + tau * (F - u); vbar = (p2 + p2n) / (2 * m2t); x2n = x2 + tau * vbar
        r = (u - k2 * ((x2 + x2n) / 2 - yq(q))).abs()
        return pn, p2n, x2n, tau * u * Yv, tau * F * vbar, r, tau * Yv

    def st(x, e, p2, x2, F, alive, k2, m2t):
        q, p, z = x[:, :1], x[:, 1:2], x[:, 2:2 + m]
        sup = torch.zeros_like(q); work = torch.zeros_like(q); rr = torch.zeros_like(q); iy = torch.zeros_like(q)
        for i in range(n):
            ud = k2 * (x2 - yq(q))
            p = p / (1 + h / 2 * model.damping_rate(q, p, ud))
            if m and model.relax != "none":
                z = z / (1 + h / 2 * model.relax_rate(q, p, ud))
            p, p2, x2, s_, w_, r_, t_ = half(p, p2, x2, q, F[:, 2 * i:2 * i + 1], k2, m2t)
            sup, work, rr, iy = sup + s_, work + w_, torch.maximum(rr, r_), iy + t_
            q, p, z = model._core(q, p, z, h)
            p, p2, x2, s_, w_, r_, t_ = half(p, p2, x2, q, F[:, 2 * i + 1:2 * i + 2], k2, m2t)
            sup, work, rr, iy = sup + s_, work + w_, torch.maximum(rr, r_), iy + t_
            ud = k2 * (x2 - yq(q))
            if m and model.relax != "none":
                z = z / (1 + h / 2 * model.relax_rate(q, p, ud))
            p = p / (1 + h / 2 * model.damping_rate(q, p, ud))
        x1 = torch.cat([q, p, z, x[:, 2 + m:]], 1)
        return x1, x2 - yq(q), p2, x2, sup, work, rr, iy
    return st


def kick_const_ps(model, b, use_dy):
    """C・Cy：1 標本の入力の半刻みをすべて ū にしたモデルの 1 標本。返り値 x'，Δs（C は ΔQ = Σ τ Y，Cy は Δy = b Δq），ΔQ."""
    m = model.m
    n = model.substeps; h = model.dt / n; tau = h / 2

    def ps(x, u):
        q, p, z = x[:, :1], x[:, 1:2], x[:, 2:2 + m]
        q0 = q; dQ = torch.zeros_like(q)
        for i in range(n):
            p = p / (1 + h / 2 * model.damping_rate(q, p, u))
            if m and model.relax != "none":
                z = z / (1 + h / 2 * model.relax_rate(q, p, u))
            pn = p + tau * b * u; dQ = dQ + tau * b * (p + pn) / 2; p = pn
            q, p, z = model._core(q, p, z, h)
            pn = p + tau * b * u; dQ = dQ + tau * b * (p + pn) / 2; p = pn
            if m and model.relax != "none":
                z = z / (1 + h / 2 * model.relax_rate(q, p, u))
            p = p / (1 + h / 2 * model.damping_rate(q, p, u))
        x1 = torch.cat([q, p, z, x[:, 2 + m:]], 1)
        return x1, (b * (q - q0) if use_dy else dQ), dQ
    return ps


def implicit_const_ps(model, spec):
    """物理モデルの C：1/8 標本の RK4 の 1 段（e58_eval_closed_port.implicit_port_step）を ū 一定で 8 回."""
    one = EP.implicit_port_step(model, spec)

    def ps(x, u):
        ds = torch.zeros(x.shape[0], 1, dtype=x.dtype)
        for _ in range(spec["P"]):
            x, d = one(x, u); ds = ds + d
        return x, ds, ds
    return ps


def truth_const_ps(P, ts, n_fine=EP.N_FINE):
    def ps(s, u):
        a = s.numpy(); uu = u.numpy()[:, 0]
        y, v, z = C.bw_rk4_sample(a[:, 0], a[:, 1], a[:, 2], uu, uu, P, ts, n_fine)
        s1 = torch.from_numpy(np.stack([y, v, z], 1))
        return s1, s1[:, :1] - s[:, :1], s1[:, :1] - s[:, :1]
    return ps


def const_stepper(ps, T, fine, tol):
    """C・Cy・C8：ū を 1 つ解き，モデルを ps で 1 標本，構造を 1 回（fine = False）か 8 回（True）進める."""
    mem = {"u": None, "S": None, "evals": 0, "calls": 0}

    def st(x, e, p2, x2, F, alive, k2, m2t):
        Pn = F.shape[1]; tau = T / Pn; Fbar = F.mean(1, keepdim=True)

        def struct(u):
            if not fine:
                p2n = p2 + T * (Fbar - u)
                dx = T * (p2 + p2n) / (2 * m2t)
                return dx, p2n, Fbar * dx
            pj, dx, W = p2, torch.zeros_like(p2), torch.zeros_like(p2)
            for j in range(Pn):
                pn = pj + tau * (F[:, j:j + 1] - u)
                d = tau * (pj + pn) / (2 * m2t)
                dx, W, pj = dx + d, W + F[:, j:j + 1] * d, pn
            return dx, pj, W

        def g(u):
            x1, ds, dQ = ps(x, u)
            dx, p2n, W = struct(u)
            return k2 * (e + 0.5 * (dx - ds)) - u, (x1, ds, dQ, dx, p2n, W)
        u0 = mem["u"] if mem["u"] is not None else k2 * e
        S0 = mem["S"] if mem["S"] is not None else -(1 + k2 * T**2 / (4 * m2t))
        u, r, S, (x1, ds, dQ, dx, p2n, W), ne = secant(g, u0, S0, alive, tol)
        mem["u"], mem["S"] = u, S
        mem["evals"] += ne; mem["calls"] += 1
        return x1, e + dx - ds, p2n, x2 + dx, u * dQ, W, r.abs(), dQ
    st.stats = mem
    return st


@torch.no_grad()
def couple_port_gen(stepper, out_fn, energy_fn, x, e, p2, x2, k2, m2t, Fsrc, N, phys, ybound, escale, fail_tol):
    """e58_eval_closed_port.couple_port と同じ回し方に，仕事の食い違い・構造の超過を足したもの（モデルの単位，escale で [J] に）."""
    sy, oy, vy = phys
    B = x.shape[0]; nan = float("nan")
    Y, X2, V2 = (torch.full((B, N + 1), nan, dtype=torch.float64) for _ in range(3))
    y = out_fn(x)
    Y[:, 0], X2[:, 0], V2[:, 0] = (y * sy + oy)[:, 0], (x2 * sy + oy)[:, 0], (p2 / m2t * vy)[:, 0]
    alive = torch.ones(B, 1, dtype=torch.bool); ifail = torch.zeros_like(alive)
    stop = torch.full((B, 1), -1, dtype=torch.long)
    z = torch.zeros(B, 1, dtype=torch.float64)
    resid, drift, IY = z.clone(), z.clone(), y.clone()
    E2f = lambda e, p2: p2**2 / (2 * m2t) + 0.5 * k2 * e**2
    E2 = E2f(e, p2); E20 = E2.clone(); W = z.clone(); Smax = E20.clone(); sexc = torch.full_like(z, -float("inf"))
    Em0 = energy_fn(x) if energy_fn else None
    totS = (E20 + Em0) if energy_fn else None; texc = torch.full_like(z, -float("inf"))
    cum, cmax = z.clone(), z.clone()
    t0 = time.time()
    for k in range(N):
        x1, e1, p21, x21, sup, work, rr, iy = stepper(x, e, p2, x2, Fsrc(k), alive, k2, m2t)
        y1 = out_fn(x1)
        yp, xp = y1 * sy + oy, x21 * sy + oy
        bad = alive & (~torch.isfinite(yp) | ~torch.isfinite(xp) | (yp.abs() > ybound) | (xp.abs() > ybound))
        ifl = alive & ~bad & (rr > fail_tol)
        stop = torch.where((bad | ifl) & (stop < 0), torch.full_like(stop, k + 1), stop)
        ok = alive & ~bad & ~ifl
        ifail |= ifl
        E2n = E2f(e1, p21)
        deliv = work - (E2n - E2)
        cum = torch.where(ok, cum + sup - deliv, cum); cmax = torch.where(ok, torch.maximum(cmax, cum.abs()), cmax)
        W = torch.where(ok, W + work, W)
        Smax = torch.where(ok, torch.maximum(Smax, E20 + W), Smax)
        sexc = torch.where(ok, torch.maximum(sexc, E2n - E20 - W), sexc)
        if energy_fn:
            Emn = energy_fn(x1)
            totS = torch.where(ok, torch.maximum(totS, E20 + Em0 + W), totS)
            texc = torch.where(ok, torch.maximum(texc, E2n + Emn - E20 - Em0 - W), texc)
        x = torch.where(ok, x1, x); e = torch.where(ok, e1, e); p2 = torch.where(ok, p21, p2); x2 = torch.where(ok, x21, x2)
        y = torch.where(ok, y1, y); IY = torch.where(ok, IY + iy, IY); E2 = torch.where(ok, E2n, E2)
        resid = torch.where(ok, torch.maximum(resid, rr), resid)
        drift = torch.where(ok, torch.maximum(drift, (IY - y).abs()), drift)
        alive = ok
        Y[:, k + 1] = torch.where(alive, y * sy + oy, torch.full_like(y, nan))[:, 0]
        X2[:, k + 1] = torch.where(alive, x2 * sy + oy, torch.full_like(y, nan))[:, 0]
        V2[:, k + 1] = torch.where(alive, p2 / m2t * vy, torch.full_like(y, nan))[:, 0]
    npy = lambda t: t.numpy()[:, 0]
    dead = (stop > 0) & ~ifail
    return {"y": Y.numpy(), "x2": X2.numpy(), "v2": V2.numpy(), "diverged": npy(dead), "iter_fail": npy(ifail), "stop_step": npy(stop),
            "resid_max": npy(resid), "t_couple": time.time() - t0,
            "struct_excess_over_S": npy(sexc / Smax), "total_excess_over_S": npy(texc / totS) if energy_fn else None,
            "mis_final_J": npy(cum * escale), "mis_max_J": npy(cmax * escale), "drift_max": npy(drift * sy)}


# ---------------------------------------------------------------------------------------------------------------- 1 本の評価
def norm_val(v_grid, v_phys, conv):
    v = v_phys * conv
    return v_grid if abs(v - v_grid) <= 1e-12 * abs(v_grid) else v


def port_model(sim, spec, ctx, conn):
    st, rows, plan = ctx["st"], ctx["rows"], ctx["plan"]
    model, ts = sim.model, st["ts"]
    um, us, ym, ys = (float(v[0]) for v in (sim.um, sim.us, sim.ym, sim.ys))
    Tm = spec["T"]
    B = len(rows)
    k2 = torch.tensor([norm_val(r["k2"], r["k"], ys / us) for r in rows], dtype=torch.float64)[:, None]
    m2 = torch.tensor([norm_val(r["m2"], r["m"], ys / (us * ts**2)) for r in rows], dtype=torch.float64)[:, None]
    m2t = m2 * Tm**2
    Fn = torch.as_tensor(ctx["Fmid"] / us, dtype=torch.float64)
    Fsrc = lambda k: Fn[:, k, :]
    ybound = torch.as_tensor(plan["ybound"], dtype=torch.float64)[:, None]
    with torch.no_grad():
        z0 = torch.zeros(1, 1, dtype=torch.float64)
        s = sim.init(torch.zeros(1, sim.n_lag, 1, dtype=torch.float64), torch.zeros(1, sim.n_lag, 1, dtype=torch.float64))
        for _ in range(EC.SETTLE):
            s = sim.step(s, z0, z0)
        x0 = s.expand(B, -1).contiguous()
        out_fn = lambda x: model.output(x, torch.zeros(x.shape[0], 1, dtype=torch.float64))[:, :1]
        y0 = out_fn(x0)
    e0, p20, x20 = torch.zeros_like(y0), torch.zeros_like(y0), y0.clone()
    kick = spec["kind"] == "kick"
    b = model.B.weight[0, 0].detach().double() if kick else None
    if conn == "P":
        if kick:
            base = EP.kick_model_stepper(model, k2, m2t, b)
            stp = lambda x, e, p2, x2, F, alive, k2_, m2t_: base(x, e, p2, x2, F, alive)[:8]
        else:
            base = EP.implicit_stepper(EP.implicit_port_step(model, spec), k2, m2t, spec["tau"], spec["P"])
            stp = lambda x, e, p2, x2, F, alive, k2_, m2t_: base(x, e, p2, x2, F, alive)[:8]
    elif conn == "Py":
        assert kick
        stp = step_port_y(model, b)
        e0 = x20 - out_fn(x0)
    elif conn in ("C", "Cy", "C8"):
        ps = kick_const_ps(model, b, conn == "Cy") if kick else implicit_const_ps(model, spec)
        stp = const_stepper(ps, Tm, conn == "C8", CTOL)
    else:
        raise ValueError(conn)
    energy_fn = model.energy if kick else None
    tr = couple_port_gen(stp, out_fn, energy_fn, x0, e0, p20, x20, k2, m2t, Fsrc, plan["N"], (ys, ym, ys * Tm / ts), ybound,
                         us * ys, TOL_FAIL)
    if hasattr(stp, "stats"):
        tr["evals_per_sample"] = stp.stats["evals"] / max(stp.stats["calls"], 1)
    return tr


def port_truth(ctx, conn):
    st, rows, plan = ctx["st"], ctx["rows"], ctx["plan"]
    P_, ts = st["params"], st["ts"]
    B = len(rows)
    T = lambda a: torch.as_tensor(np.asarray(a, float), dtype=torch.float64)[:, None]
    k_o, m_o = T(plan["k"]), T(plan["m"])
    Fp = torch.as_tensor(ctx["Fmid"], dtype=torch.float64)
    stp = const_stepper(truth_const_ps(P_, ts), ts, conn == "C8", CTOL * st["us"])
    s0 = torch.zeros(B, 3, dtype=torch.float64); z = torch.zeros(B, 1, dtype=torch.float64)
    tr = couple_port_gen(stp, lambda s: s[:, :1].clone(), None, s0, z.clone(), z.clone(), z.clone(), k_o, m_o, lambda k: Fp[:, k, :],
                         plan["N"], (1.0, 0.0, 1.0), torch.full((B, 1), float("inf"), dtype=torch.float64), 1.0, TOL_FAIL * st["us"])
    tr["evals_per_sample"] = stp.stats["evals"] / max(stp.stats["calls"], 1)
    return tr


def row_eval(ctx, tr):
    rows, cont, Eref = ctx["rows"], ctx["cont"], ctx["Eref"]
    out = []
    for j, r in enumerate(rows):
        d = EC.row_metrics(tr["y"][j], tr["x2"][j], tr["v2"][j], cont["y"][j], cont["x2"][j], cont["v2"][j], r["k"], r["m"], r["n"])
        stop = int(tr["stop_step"][j]) if tr.get("stop_step") is not None else -1
        d.update({kk: r[kk] for kk in ("group", "k2", "m2", "A", "n")})
        d["diverged"] = bool(tr["diverged"][j]) and 0 < stop <= r["n"] if tr.get("diverged") is not None else not d["finite"]
        d["iter_fail"] = bool(tr["iter_fail"][j]) and 0 < stop <= r["n"] if tr.get("iter_fail") is not None else False
        if d["finite"]:
            xm, xt = tr["x2"][j, :r["n"] + 1], cont["x2"][j, :r["n"] + 1]
            d["rest_std_x2"], d["rest_std_x2_true"] = float(xm[-C.STOP_TAIL:].std()), float(xt[-C.STOP_TAIL:].std())
        d["osc"] = (not d["finite"]) or d["diverged"] or d["rest_std_y"] > max(3 * d["rest_std_y_true"], 1e-6)
        for key in ("struct_excess_over_S", "total_excess_over_S"):
            d[key] = float(tr[key][j]) if tr.get(key) is not None else None
        d["Eref_J"] = float(Eref[j])
        for key in ("mis_final_J", "mis_max_J"):
            d[key.replace("_J", "_over_Eref")] = float(tr[key][j] / Eref[j]) if tr.get(key) is not None else None
        d["port_disp_minus_output_max_um"] = float(tr["drift_max"][j]) * 1e6 if tr.get("drift_max") is not None else None
        out.append(d)
    return out


def job(mkey, seed, conn, write=True):
    data, cond = MODELS[mkey]
    dst = PARTS / f"{mkey}__{seed}__{conn}.json"
    if write and dst.exists():
        return dst, "skip"
    C.set_threads()
    t0 = time.time()
    ctx = setup(data)
    info = {"model_key": mkey, "data": data, "seed": seed, "conn": conn, "ref_file": ctx["ref_file"]}
    if cond is None:                                                 # 真の系
        P_, ts = ctx["st"]["params"], ctx["st"]["ts"]
        if conn == "S":
            tr = {**ctx["ref_S"]}
        elif conn == "P":
            tr = {**ctx["ref_P"]}
        elif conn in ("S8a", "S8b"):
            tr = couple_sample(C.BoucWenTruth(P_, ts, EC.N_SUB_REF), ctx["plan"], ctx["Fmid"], {"S8a": "lin8", "S8b": "spring8"}[conn], settle=0)
        else:
            tr = port_truth(ctx, conn)
        info["run"] = "true Bouc–Wen (RK4, 80 substeps/sample)"
    else:
        from oscsysid.simiface import load_sim
        run = ROOT / cond / seed
        ri = C.run_info(run)
        if ri["failed"]:
            out = {**info, "failed": ri["failed"]}
            if write:
                C.dump(dst, out)
            return dst, "failed run"
        sim = load_sim(run)
        spec, why = EP.port_spec(sim, ri["model"])
        if spec is None:
            raise ValueError(why)
        info.update(run=str(run), sim=type(sim.model).__name__, port=spec)
        if conn in ("S", "Sl", "S8a", "S8b"):
            kind = {"S": "trap", "Sl": "trap", "S8a": "lin8", "S8b": "spring8"}[conn]
            tr = couple_sample(sim, ctx["plan"], ctx["Fmid"], kind, linear_after_settle=(conn == "Sl"))
        else:
            tr = port_model(sim, spec, ctx, conn)
    rows = row_eval(ctx, tr)
    out = {**info, "rows": rows, "evals_per_sample": tr.get("evals_per_sample"), "time_s": time.time() - t0}
    if write:
        PARTS.mkdir(parents=True, exist_ok=True)
        C.dump(dst, out)
    return dst, f"{time.time() - t0:.0f} s"


def seeds_of(mkey):
    data, cond = MODELS[mkey]
    if cond is None:
        return ["truth"]
    return sorted([Path(p).name for p in glob.glob(str(ROOT / cond / "s[0-9]")) if (Path(p) / "result.json").exists()], key=lambda s: int(s[1:]))


def all_jobs():
    J = []
    for mkey in MODELS:
        fam = mkey.split("_")[0]
        for seed in seeds_of(mkey):
            for conn in CONNS[fam]:
                if fam == "truth" and conn in ("S", "P"):
                    J.append((mkey, seed, conn)); continue
                J.append((mkey, seed, conn))
    order = {"C": 0, "Cy": 0, "C8": 0, "S8b": 1, "S8a": 1, "S": 2, "Sl": 2, "Py": 3, "P": 3}
    return sorted(J, key=lambda j: (order[j[2]], j[0].startswith("truth")))


def _run_one(j):
    try:
        dst, msg = job(*j)
        return j, msg
    except Exception as ex:
        traceback.print_exc()
        return j, f"FAILED {type(ex).__name__}: {str(ex)[:300]}"


def cmd_run(a):
    import multiprocessing as mp
    J = [j for j in all_jobs() if not (PARTS / f"{j[0]}__{j[1]}__{j[2]}.json").exists()]
    print(time.strftime("%m-%d %H:%M:%S"), f"ジョブ {len(J)} 本，並列 {a.workers}", flush=True)
    ctx = mp.get_context("spawn")
    with ctx.Pool(a.workers, maxtasksperchild=1) as pool:
        for j, msg in pool.imap_unordered(_run_one, J):
            print(time.strftime("%m-%d %H:%M:%S"), *j, msg, flush=True)
    cmd_table(a)


# ---------------------------------------------------------------------------------------------------------------- 表
def mm(v, scale=1.0, nd=3):
    v = [scale * x for x in v if x is not None and np.isfinite(x)]
    if not v:
        return "–"
    f = lambda x: f"{x:.{nd}g}"
    return f"{f(np.median(v))}（{f(min(v))}〜{f(max(v))}）"


def summarize(parts):
    """(model_key, conn) ごとの要約."""
    S = {}
    for p in parts:
        if "failed" in p:
            continue
        key = (p["model_key"], p["conn"])
        e = S.setdefault(key, {"seeds": [], "forced": [], "forced_k3": [], "bad": 0, "mis_forced": [], "mis_k3": [], "mis_pulse": [],
                               "drift_forced": [], "pulse_rows": [], "pulse33": [], "exc_seeds": 0, "texc_seeds": 0, "exc33_seeds": 0,
                               "osc33_seeds": 0, "texc_any": False, "evals": []})
        e["seeds"].append(p["seed"]); e["evals"].append(p.get("evals_per_sample"))
        rows = p["rows"]
        for g, lab in (("forced", "forced"), ("forced_k3", "forced_k3")):
            rr = [r for r in rows if r["group"] == g]
            ok = [r for r in rr if r["finite"] and not r["diverged"] and not r["iter_fail"]]
            e["bad"] += len(rr) - len(ok)
            e[lab].append(float(np.median([abs(r["rel_rms_x2"]) for r in ok])) if ok else float("nan"))
            mis = [r["mis_max_over_Eref"] for r in ok if r.get("mis_max_over_Eref") is not None]
            if mis:
                e["mis_forced" if g == "forced" else "mis_k3"].append(float(np.median(mis)))
            if g == "forced":
                dr = [r["port_disp_minus_output_max_um"] for r in ok if r.get("port_disp_minus_output_max_um") is not None]
                if dr:
                    e["drift_forced"].append(float(np.median(dr)))
        pr = [r for r in rows if r["group"] == "pulse"]
        e["bad"] += sum(1 for r in pr if not r["finite"] or r["diverged"] or r["iter_fail"])
        e["pulse_rows"] += pr
        p33 = [r for r in pr if r["k2"] == 3.0 and r["m2"] == 3.0]
        e["pulse33"] += p33
        mis = [r["mis_max_over_Eref"] for r in pr if r.get("mis_max_over_Eref") is not None]
        if mis:
            e["mis_pulse"].append(float(np.median(mis)))
        if any((r.get("struct_excess_over_S") or -1) > EXC for r in pr):
            e["exc_seeds"] += 1
        if any((r.get("struct_excess_over_S") or -1) > EXC for r in p33):
            e["exc33_seeds"] += 1
        if any(r.get("total_excess_over_S") is not None for r in pr):
            e["texc_any"] = True
            if any((r.get("total_excess_over_S") or -1) > EXC for r in pr):
                e["texc_seeds"] += 1
        if any(r["osc"] for r in p33):
            e["osc33_seeds"] += 1
    return S


def reproduction(parts):
    """S・P を既存の評価（runs_e67/_closed の e58_closed.json・e58_closed_port.json）と行ごとに照らす。記憶の系は _memconn・_memport とも."""
    out = []
    for p in parts:
        if "failed" in p or p["conn"] not in ("S", "P") or p["model_key"].startswith("truth"):
            continue
        run = Path(p["run"])
        d = CLOSED / run.parent.parent.name / run.parent.name / run.name
        f = d / ("e58_closed.json" if p["conn"] == "S" else "e58_closed_port.json")
        if not f.exists():
            out.append({"model_key": p["model_key"], "seed": p["seed"], "conn": p["conn"], "missing": str(f)}); continue
        js = json.loads(f.read_text())
        old = {(r["group"], r["k2"], r["m2"], r["A"]): r for r in js["rows"]}
        diffs = []
        for r in p["rows"]:
            o = old.get((r["group"], r["k2"], r["m2"], r["A"]))
            if o is None:
                continue
            ov = o.get("rel_rms_x2_cont") if p["conn"] == "S" else (o.get("cont") or {}).get("rel_rms_x2")
            if r["finite"] and ov is not None:
                diffs.append(abs(r["rel_rms_x2"] - ov) / max(abs(ov), 1e-12))
            elif (not r["finite"]) != (ov is None):
                diffs.append(float("inf"))
        out.append({"model_key": p["model_key"], "seed": p["seed"], "conn": p["conn"], "file": str(f.relative_to(ROOT)),
                    "n_rows": len(diffs), "max_rel_diff": max(diffs) if diffs else None})
    # 記憶の系：_memconn（check_memory_baselines のサンプルの接続）の (3, 3) の残る振動と並べる
    mem = []
    for p in parts:
        if "failed" in p or p["model_key"] not in ("rema_mem", "phys_mem") or p["conn"] not in ("S", "P"):
            continue
        run = Path(p["run"])
        if p["conn"] == "S":
            f = ROOT / "runs_e67" / "_memconn" / "runs" / run.parent.name / f"{run.name}.json"
            if not f.exists():
                continue
            old = json.loads(f.read_text()).get("coupled", [])
        else:
            f = ROOT / "runs_e67" / "_memport" / f"boucwen_mem_v1__{run.parent.name}" / "results.json"
            if not f.exists():
                continue
            rr = [x for x in json.loads(f.read_text())["runs"] if x["seed"] == run.name]
            if not rr:
                continue
            old = rr[0]["rows"]
        for r in p["rows"]:
            if r["group"] != "pulse":
                continue
            o = [x for x in old if x["k2"] == r["k2"] and x["m2"] == r["m2"] and x["A"] == r["A"]]
            if o and r["finite"]:
                mem.append({"model_key": p["model_key"], "seed": p["seed"], "conn": p["conn"], "k2": r["k2"], "m2": r["m2"], "A": r["A"],
                            "rest_std_y_um_new": r["rest_std_y"] * 1e6, "rest_std_y_um_old": o[0]["rest_std_pred_um"],
                            "residual_ratio_new": r["residual_ratio"], "residual_ratio_old": o[0]["residual_ratio"], "file": str(f.relative_to(ROOT))})
    return out, mem


LABEL = {"rema_1p": "RemaNet（ベンチマーク 1 周期）", "phys_1p": "物理モデル（ベンチマーク 1 周期）", "truth_1p": "真の系（ベンチマーク）",
         "rema_mem": "RemaNet（記憶の系）", "phys_mem": "物理モデル（記憶の系）", "truth_mem": "真の系（記憶の系）"}
CONN_DESC = {
    "S": ("1 回，f_k・f_{k+1}（モデルの中は 2 次の補間）", "1 回（台形則）", "予測の y", "一致しない"),
    "Sl": ("1 回，f_k・f_{k+1}（モデルの中は 1 次の補間）", "1 回（台形則）", "予測の y", "一致しない"),
    "S8a": ("1 回，f_k・f_{k+1}（2 次の補間）", "8 回（ばねの力は f の直線）", "予測の y", "一致しない"),
    "S8b": ("1 回，f_k・f_{k+1}（2 次の補間）", "8 回（ばねの力は x2 − y の直線補間）", "予測の y（直線補間）", "一致しない"),
    "P": ("8 回（入力の半刻みごとに力と速度）", "8 回", "∫Y（交換した速度の積分）", "一致"),
    "Py": ("8 回（入力の半刻みごとに力と速度）", "8 回", "予測の y(q)", "一致しない"),
    "C": ("1 回（1 つの力 ū と ΔQ = ΣτY）", "1 回（中点則）", "∫Y（ΣΔQ）", "一致"),
    "Cy": ("1 回（1 つの力 ū と Δy）", "1 回（中点則）", "予測の y", "一致しない"),
    "C8": ("1 回（1 つの力 ū と ΔQ）", "8 回（力 ū 一定）", "∫Y（ΣΔQ）", "一致"),
}


def cmd_table(a):
    parts = [json.loads(Path(f).read_text()) for f in sorted(glob.glob(str(PARTS / "*.json")))]
    S = summarize(parts)
    rep, mem = reproduction(parts)
    J = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "script": "scripts/e67_check_connection_factors.py", "groups": GROUPS,
         "summary": {}, "reproduction_closed": rep, "reproduction_memory": mem}
    L = ["# 閉ループ接続要因の切り分け：接続の 3 つの違いの切り分け（自動生成：scripts/e67_check_connection_factors.py table）", "",
         f"作成 {J['generated']}。値は seed の中央値（最小〜最大）。強制は構造の変位の RMS 誤差 / 正解の RMS [%]（正解は連続時間でつないだ真の系，"
         "条件の中央値 → seed の中央値，論文の表と同じ）。", "",
         "## 接続の定義", "", "| 接続 | 交換（1 標本あたり） | 構造の刻み | ばねのモデル側の変位 | 定理 1 の仕事との一致 |", "|---|---|---|---|---|"]
    for c, (x, s_, y_, w_) in CONN_DESC.items():
        L.append(f"| {c} | {x} | {s_} | {y_} | {w_} |")
    L.append("")
    L += ["## 強制応答と仕事の食い違い", "",
          "仕事の食い違い = |Σ（定理 1 の仕事 − 構造が渡した仕事）| の最大 / 正解の構造のエネルギーの最大（行の中央値 → seed の中央値）。"
          "ポートの変位 − 予測の変位 = |∫Y − y| の最大 [µm]（強制 24 条件の行の中央値 → seed の中央値）。発散は発散・反復の失敗の行の数（seed × 38 行の合計）。", "",
          "| モデル | 接続 | seed | 強制 24 条件 [%] | 硬い構造 8 条件 [%] | 発散 | 食い違い 強制 | 食い違い 硬い構造 | 食い違い 荷重と除荷 | ∫Y − y [µm] | 評価/標本 |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for (mk, c), e in sorted(S.items(), key=lambda kv: (list(MODELS).index(kv[0][0]), list(CONN_DESC).index(kv[0][1]))):
        J["summary"][f"{mk}|{c}"] = {k: v for k, v in e.items() if k not in ("pulse_rows", "pulse33")}
        ev = [x for x in e["evals"] if x is not None]
        L.append(f"| {LABEL[mk]} | {c} | {len(e['seeds'])} | {mm(e['forced'], 100)} | {mm(e['forced_k3'], 100)} | {e['bad']} | "
                 f"{mm(e['mis_forced'])} | {mm(e['mis_k3'])} | {mm(e['mis_pulse'])} | {mm(e['drift_forced'])} | {np.median(ev):.2f} |" if ev else
                 f"| {LABEL[mk]} | {c} | {len(e['seeds'])} | {mm(e['forced'], 100)} | {mm(e['forced_k3'], 100)} | {e['bad']} | "
                 f"{mm(e['mis_forced'])} | {mm(e['mis_k3'])} | {mm(e['mis_pulse'])} | {mm(e['drift_forced'])} | – |")
    L += ["", "## 荷重と除荷（記憶の試験と同じ荷重。3 つの構造 × 振幅 2）", "",
          "残る振動 = 最後の 2048 標本の標準偏差 [µm]（硬い構造 (3, 3) の行，seed × 振幅 2 の中央値（最小〜最大））。静止 = check_memory_baselines.rested（全 6 行 × seed）。"
          "自励 = (3, 3) で静止の区間の振動が max(真の 3 倍, 1 µm) を超えるか発散した seed。超過 = 構造のエネルギーの超過（> 1e-6）がある seed（全体はモデルの蓄積を足した値）。", "",
          "| モデル | 接続 | seed | (3,3) 残る振動 y [µm] | (3,3) 残る振動 x2 [µm] | 真 y [µm] | 残留変位の比（全行） | 静止 | 自励 (3,3) | 構造の超過 全体/(3,3) | 全体の超過 |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for (mk, c), e in sorted(S.items(), key=lambda kv: (list(MODELS).index(kv[0][0]), list(CONN_DESC).index(kv[0][1]))):
        p33 = [r for r in e["pulse33"] if r["finite"]]
        pr = e["pulse_rows"]
        ratio = [r["residual_ratio"] for r in pr if r["finite"] and not r["diverged"]]
        nrest = sum(bool(r.get("rested")) for r in pr if r["finite"])
        ns = len(e["seeds"])
        J["summary"][f"{mk}|{c}"].update({"pulse33_rest_std_y_um": [r["rest_std_y"] * 1e6 for r in p33],
                                          "pulse33_rest_std_x2_um": [r["rest_std_x2"] * 1e6 for r in p33],
                                          "pulse_residual_ratio": ratio, "pulse_n_rested": nrest, "pulse_n_rows": len(pr)})
        L.append(f"| {LABEL[mk]} | {c} | {ns} | {mm([r['rest_std_y'] for r in p33], 1e6)} | {mm([r['rest_std_x2'] for r in p33], 1e6)} | "
                 f"{mm([r['rest_std_y_true'] for r in p33], 1e6, 2)} | {mm(ratio)} | {nrest}/{len(pr)} | {e['osc33_seeds']}/{ns} | "
                 f"{e['exc_seeds']}/{ns}・{e['exc33_seeds']}/{ns} | {(str(e['texc_seeds']) + '/' + str(ns)) if e['texc_any'] else '–'} |")
    L += ["", "## 再現の確認（S・P を既存の評価と行ごとに）", "",
          "| モデル | 接続 | seed の数 | 照らした行の数 | rel_rms_x2 の相対差の最大 | 既存のファイル（例） |", "|---|---|---|---|---|---|"]
    agg = {}
    for r in rep:
        e = agg.setdefault((r["model_key"], r["conn"]), {"n": 0, "rows": 0, "max": 0.0, "file": r.get("file") or r.get("missing")})
        e["n"] += 1; e["rows"] += r.get("n_rows") or 0
        if r.get("max_rel_diff") is not None:
            e["max"] = max(e["max"], r["max_rel_diff"])
    for (mk, c), e in agg.items():
        L.append(f"| {LABEL[mk]} | {c} | {e['n']} | {e['rows']} | {e['max']:.2e} | {e['file']} |")
    if mem:
        L += ["", "記憶の系の荷重と除荷（既存の check_memory_baselines（_memconn，S）・check_port_memory（_memport，P）との比較。(3, 3) の行）", "",
              "| モデル | 接続 | 行 | 残る振動の中央値 新 / 既存 [µm] | 残留変位の比の中央値 新 / 既存 |", "|---|---|---|---|---|"]
        for mk in ("rema_mem", "phys_mem"):
            for c in ("S", "P"):
                rr = [x for x in mem if x["model_key"] == mk and x["conn"] == c and x["k2"] == 3.0 and x["m2"] == 3.0]
                if rr:
                    L.append(f"| {LABEL[mk]} | {c} | {len(rr)} | {np.median([x['rest_std_y_um_new'] for x in rr]):.4g} / {np.median([x['rest_std_y_um_old'] for x in rr]):.4g} | "
                             f"{np.median([x['residual_ratio_new'] for x in rr]):.4g} / {np.median([x['residual_ratio_old'] for x in rr]):.4g} |")
    failed = [p for p in parts if "failed" in p]
    if failed:
        L += ["", "学習が失敗した run（評価しない）：" + "，".join(f"{p['model_key']} {p['seed']}" for p in failed)]
    FINAL.joinpath("extra_checks_connection_factors.json").write_text(json.dumps(J, ensure_ascii=False, indent=1, default=float))
    md = FINAL / "extra_checks_connection_factors.md"
    notes = FINAL / "extra_checks_connection_factors_notes.md"
    txt = "\n".join(L) + "\n"
    if notes.exists():
        txt += "\n" + notes.read_text()
    md.write_text(txt)
    print(txt)


# ---------------------------------------------------------------------------------------------------------------- 確かめ
def cmd_selftest(a):
    """(1) couple_sample(trap) が e58_eval_closed.couple と一致，(2) P の回し方が e58_eval_closed_port.couple_port と一致，
    (3) C で仕事の食い違いが 0（丸めの範囲）になる，を短い区間（n 標本）で確かめる."""
    C.set_threads()
    from oscsysid.simiface import load_sim
    n = a.n
    for mkey in ("rema_1p", "phys_1p"):
        data, cond = MODELS[mkey]
        ctx = setup(data)
        plan = dict(ctx["plan"]); plan["N"] = n
        run = ROOT / cond / "s0"
        sim = load_sim(run)
        t0 = time.time(); ref = EC.couple(sim, plan); t1 = time.time()
        sim = load_sim(run)
        new = couple_sample(sim, plan, ctx["Fmid"], "trap"); t2 = time.time()
        d = max(float(np.nanmax(np.abs(ref[k][:, :n + 1] - new[k]))) for k in ("y", "x2", "v2"))
        print(f"{mkey} (1) S：既存の couple との差の最大 {d:.2e} m（{t1 - t0:.1f} s / {t2 - t1:.1f} s，{n} 標本）", flush=True)
        spec, _ = EP.port_spec(sim, C.run_info(run)["model"])
        print(f"{mkey} ポートの形 {spec}", flush=True)
        if mkey == "rema_1p":
            sim = load_sim(run)
            ctx2 = dict(ctx); ctx2["plan"] = plan
            t0 = time.time(); trP = port_model(sim, spec, ctx2, "P"); t1 = time.time()
            # 既存の couple_port（同じ部品）で
            model = sim.model; st = ctx["st"]; rows = ctx["rows"]
            us, ys, ym = float(sim.us[0]), float(sim.ys[0]), float(sim.ym[0])
            k2 = torch.tensor([r["k2"] for r in rows], dtype=torch.float64)[:, None]
            m2t = torch.tensor([r["m2"] for r in rows], dtype=torch.float64)[:, None] * spec["T"]**2
            with torch.no_grad():
                z0 = torch.zeros(1, 1, dtype=torch.float64)
                s = sim.init(torch.zeros(1, sim.n_lag, 1, dtype=torch.float64), torch.zeros(1, sim.n_lag, 1, dtype=torch.float64))
                for _ in range(EC.SETTLE):
                    s = sim.step(s, z0, z0)
                x0 = s.expand(len(rows), -1).contiguous()
                out_fn = lambda x: model.output(x, torch.zeros(x.shape[0], 1, dtype=torch.float64))[:, :1]
                y0 = out_fn(x0)
            Fn = torch.as_tensor(ctx["Fmid"] / us, dtype=torch.float64)
            old = EP.couple_port(EP.kick_model_stepper(model, k2, m2t, model.B.weight[0, 0].detach().double()), out_fn, model.energy,
                                 x0, torch.zeros_like(y0), torch.zeros_like(y0), y0.clone(), k2, m2t, lambda k: Fn[:, k, :], n,
                                 (ys, ym, ys * spec["T"] / st["ts"]), torch.full((len(rows), 1), float("inf"), dtype=torch.float64),
                                 torch.zeros(len(rows), 1, dtype=torch.long))
            d = max(float(np.nanmax(np.abs(old[k] - trP[k]))) for k in ("y", "x2", "v2"))
            print(f"{mkey} (2) P：既存の couple_port との差の最大 {d:.2e}，食い違いの最大 {np.nanmax(np.abs(trP['mis_max_J'])):.2e} J（{t1 - t0:.1f} s）", flush=True)
            for conn in ("Py", "C", "Cy", "C8"):
                sim = load_sim(run)
                t0 = time.time(); tr = port_model(sim, spec, ctx2, conn)
                print(f"{mkey} {conn}：食い違いの最大 {np.nanmax(np.abs(tr['mis_max_J'])):.2e} J，∫Y − y の最大 {np.nanmax(tr['drift_max']) * 1e6:.3g} µm，"
                      f"発散 {int(np.sum(tr['diverged']))}，反復の失敗 {int(np.sum(tr['iter_fail']))}，残差の最大 {np.nanmax(tr['resid_max']):.1e}（{time.time() - t0:.1f} s）", flush=True)
        for conn in ("S8a", "S8b", "Sl"):
            sim = load_sim(run)
            t0 = time.time()
            tr = couple_sample(sim, plan, ctx["Fmid"], {"S8a": "lin8", "S8b": "spring8", "Sl": "trap"}[conn], linear_after_settle=(conn == "Sl"))
            mis = "–" if tr["mis_max_J"] is None else f"{np.nanmax(np.abs(tr['mis_max_J'])):.2e} J"
            print(f"{mkey} {conn}：{tr['evals_per_sample']:.2f} 評価/標本，食い違いの最大 {mis}，発散 {int(np.sum(tr['diverged']))}（{time.time() - t0:.1f} s）", flush=True)
    # 真の系の C（短く）
    ctx = setup("boucwen_v1_1p"); ctx2 = dict(ctx); ctx2["plan"] = dict(ctx["plan"]); ctx2["plan"]["N"] = n
    t0 = time.time(); tr = port_truth(ctx2, "C")
    print(f"truth C：食い違いの最大 {np.nanmax(np.abs(tr['mis_max_J'])):.2e} J（{time.time() - t0:.1f} s）", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "table", "job", "selftest"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--workers", type=int, default=40)
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    if a.cmd == "job":
        print(job(*a.args))
    elif a.cmd == "run":
        cmd_run(a)
    elif a.cmd == "table":
        cmd_table(a)
    else:
        cmd_selftest(a)


if __name__ == "__main__":
    main()
