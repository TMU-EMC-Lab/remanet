#!/usr/bin/env python3
"""E58：閉ループの精度を，ポート（力と変位の受動的な組）でつないで測る（11-18。e58_eval_closed.py の標本値の接続と並べる）.

  python scripts/e58_eval_closed_port.py <run> [<run> ...] [--out-dir D] [--ref-dir R] [--save-traj] [--no-port-truth] [--port-truth-kind kick]
  python scripts/e58_eval_closed_port.py --self-test [<run>]       # 結合の部品の確かめ（数秒）
  結果：<run>/e58_closed_port.json（--out-dir なら D/<data>/<条件>/<seed>/e58_closed_port.json）
  ポートでつなげないモデルは計算せず，理由だけを書いた e58_closed_port.json（port_capable: false）を置いて終わる（終了コード 0）

構造・外力・指標は e58_eval_closed.py と同じ（同じ 70 通り：free 24，free_k3 8，forced 24，forced_k3 8，pulse 6。外力の大きさも
  同じ参照解の較正の値 amps_N）。違うのはつなぎ方だけ。モデルは物理の 0 の履歴で init し，入力 0 で 2000 標本落ち着かせ（バッチ 1 で
  落ち着かせて 70 行に広げる。check_port_memory と同じ），その出力 y0 の位置で構造をつなぐ。free は e = A（ばねの伸び A σ_y），
  forced・pulse は e = 0。外力は構造の質量にかける。
つなぎ方（モデルの型ごと。モデルの正規化した単位と時間で書く。1 標本 = 時間 T（PHHyst・PHNN-DG は dt，REN・物理モデルは 1）。
  構造は正規化した (k2, m2) を，ばね k2，質量 m2·T² にする（物理の値は標本値の接続と同じ k = k2 σ_u/σ_y，m = m2 σ_u Ts²/σ_y）。
  外の系のエネルギー E2 = p2²/(2 m2 T²) + ½ k2 e²（e はばねの伸び，p2 は質量の運動量）
  kick（PHHyst とそれを継承する phhyst_mlpz・pi_osc・preisach_osc・pernn_osc。出力 y = Bᵀq + b，力の入力が 1 つ，偏り f0・直達なし）
    論文の定理 1 のポート（入力の半刻み）。check_port_memory.step_port_forced をそのまま import して使う（F = 0 なら
    check_port_coupling.step_port とビット単位で同じ。論文のポートの記憶の試験と同じ式）：1 標本は substeps n_s 個の小刻みで，
    各小刻みの入力の半刻み（長さ τ = h/2）ごとに外の系を中点則で同時に進める
      u = k2·ē，p⁺ = p + τ b u，Y = b(p + p⁺)/2，p2⁺ = p2 + τ(F − u)，v̄2 = (p2 + p2⁺)/(2 m2 T²)，e⁺ = e + τ(v̄2 − Y)，x2⁺ = x2 + τ v̄2
    （u について線形なので閉じた形）。外力 F は各半刻みの中点の時刻 (k + (j + ½)/(2 n_s))·Ts の値
  implicit（PHNN-DG の output=position・ren_passive_vel・boucwen_phys）：モデルの供給が「一定の力 ū × 変位の増分 Δs」の形の刻み
    （PHNN-DG は小刻み h = dt/substeps ごとの ū·Δs，ren_passive_vel は 1 標本ごとの u_k·Δq_k。boucwen_phys は連続時間の式なので刻みを
    選べる：提案の kick と同じやり取りの刻み 1/8 標本（BWPHYS_P）の間 ū を一定にした RK4 の 1 段）。刻み τ ごとに ū を ū = k2·ē（ē = e + ½(Δx2(ū) − Δs(ū))，Δx2 は外の質量の中点則）を満たすよう
    行ごとに割線法（根を挟んだら二分。|残差| ≤ 1e-12，最大 50 回）で解き，外の系を中点則で進める。外力は各刻みの中点の時刻の値。
    PHHyst の入力の半刻みもこの形の特別な場合（Δs = τ b (p + p⁺)/2 が ū の 1 次式で，閉じた形で解ける。--self-test で一致を確かめる）
  どちらも厳密に解けば，外の系の変化は ΔE2 = τ F v̄2 − (モデルへの供給) なので，モデルが供給について受動的なら全体
    E_tot = E(x) + E2 は E_tot(t) ≤ E_tot(0) + W(t)（W = Σ τ F v̄2，外力の仕事）を満たす（check_port_memory の確かめと同じ）。
ポートの形がないモデル（理由は NO_PORT）：phnn（RK4・受動性の組が変位でない），phnn_dg の general・collocated，ren_contract，
  ssnn・blackbox・narx・wh_nn・gru・lstm・dmlp，train.py の外の実装（dynoNet・PNLSS・SUBNET・jax-sysid など）。
正解（2 つ。数ごとにどちらに対する値かを分けて書く）
  cont      ：連続時間でつないだ真の系（e58_eval_closed の参照解 closed_ref_*.npz の y_cont・x2_cont・v2_cont。5 状態の RK4，1 標本 40 小刻み，
              20 小刻みとの差で収束を確かめ済み）。主の正解。論文のポートの記憶の試験（DOP853 の連続時間の解）と同じ意味
  port_truth：真の Bouc–Wen 系を同じポート（同じやり取りの刻み τ・同じ外の系の中点則・ū = k2 ē）でつないだもの。真の系は刻み τ の間
              ポートの力 ū を一定にして RK4 で解き，Δs = Δy として implicit と同じ式で ū を解く（zoh。kick のモデルでは τ = h/2，1 標本 2 n_s 刻み）。
              細かさ（1 標本あたり 80 と 40 の RK4 の段）の差で収束を確かめ，cont との差（つなぎ方そのものの誤差）を
              <ref-dir>/<data>/closed_port_ref_zoh<P>_*.json に残す。
              kick と同じ半刻みの切り方（入力の半刻み → 外力 0 の真の系の流れ h → 入力の半刻み。--port-truth-kind kick）は正解に使わない：
              荷重の間，入力の半刻みが撃力になって速度が小刻みごとに振れ，Bouc–Wen の内部変数が小さな往復を重ねて流れると考えられ，
              静的な荷重の変位が連続時間の解から大きくずれた（boucwen_mem_v1 の pulse の残留変位 1.20 mm 対 0.31 mm，free・forced の中央値は 0.4 %）
指標
  rows[i].cont，rows[i].port_truth：e58_eval_closed.row_metrics と同じ（rel_rms_x2，rel_rms_y，peak_err_x2，residual_ratio，rested，
    energy_tail など。モデルの y0 は引かない）。groups.cont・groups.port_truth：e58_eval_closed.group_summary と同じ組ごとの要約
  rows[i].energy（モデルの単位。S = max_t (E_tot(0) + W(t))。energy() がないモデル（boucwen_phys）は null）：
    max_total_ratio = max_t E_tot/(E_tot(0) + W)，max_excess_over_bound = max_t (E_tot − E_tot(0) − W)/S，n_samples_excess_positive，
    max_step_excess_over_bound = 1 標本の (ΔE_tot − ΔW) の最大/S，max_step_increase_after_unloading_over_bound = 外力が終わった後
    （free は最初から，forced は 4096 標本から，pulse は 1875 標本から）の 1 標本の ΔE_tot の最大/S，final_total_over_bound，
    max_outer_balance_error_over_bound = |ΔE2 − τFv̄2 + 供給| の最大/S，max_model_balance_over_bound = (ΔE(x) − 供給) の最大/S
    （モデル自身の不等式。≤ 0 が受動性），max_port_residual = |ū − k2 ē| の最大，port_disp_minus_output_max_um = ポートの変位
    y0 + ΣΔs（kick は Σ τ Y）とモデルの出力の差の最大 [µm]
    port.guaranteed：モデルの式でこの不等式が保証されるか（PHHyst の dg・energy_fix・hyst が passive か passive_z，PHNN-DG の energy_fix，
    ren_passive_vel）。port.energy："full"（蓄積関数をすべて含む），"oscillator_only"（phhyst_mlpz・pi_osc・preisach_osc・pernn_osc の
    energy() は振動子の部分だけ。境界の確かめに意味はない）
  energy_groups：組ごとの境界の確かめの最大と，max_excess_over_bound > 1e-10 の行の数（bound_violated）
  diverged：有限でないか，|y| か |x2| が 1e3 × max(連続時間の真の系の |y|・|x2| の最大, σ_y) を超えた（その標本で行を止める）。
    iter_fail（implicit だけ）：ū の残差が 1e-3（正規化した力）を超えた
計算量：kick は 1 標本に model の小刻みの計算 1 回（step と同じ），implicit は刻みごとに反復の回数（3〜5 回）。port_truth は
  データと型・刻みの数ごとに 1 回（数分）作って <ref-dir> に置く（flock で 1 つのプロセスだけ）。
check_port_memory を import するので scipy が要る（serverA の venv なら PYTHONPATH に $SCIPY_PYTHONPATH を足す）。
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import e58_common as C  # noqa: E402
import e58_eval_closed as EC  # noqa: E402
try:
    from check_port_memory import port_half_forced, step_port_forced  # noqa: E402
except ModuleNotFoundError as _ex:                                # scipy がないと読めない
    raise SystemExit(f"check_port_memory を読めない（{_ex}）。scipy の入った PYTHONPATH を足す（serverA：$SCIPY_PYTHONPATH）")

KICK_MODELS = ("phhyst", "phhyst_mlpz", "pi_osc", "preisach_osc", "pernn_osc")
IMPLICIT_MODELS = ("phnn_dg", "ren_passive_vel", "boucwen_phys")
NO_PORT = {
    "phnn": "RK4 の離散化（構造は連続時間だけ）で，受動性の組は (u, Gᵀ∇H)（内部の速度に当たる量）。データの変位 y は一般の写像 C·x + MLP(x) で，"
            "その組の積分ではないので，力と変位のポートがない",
    "phnn_dg": "出力が一般の写像（output=general・collocated）。離散の受動性の組 (ū, ȳ) の ȳ は内部の量で，変位 y の増分ではない",
    "ren_contract": "縮小するだけで，受動性の組（蓄積関数と供給）がない",
    "phmodal": "出力が加速度（F-16 用）",
    "subnet_deepsi": "公式の SUBNET（deepSI）：x_{k+1} = f(x_k, u_k)，y_k = h(x_k) の MLP の写像で，力と変位の受動的な組（蓄積関数と供給）"
                     "も刻みの中のポートもない",
}
NO_PORT_DEFAULT = "力と変位の受動的な組（モデルの刻みの中のポート）が定義されていない（構造のない入出力の写像か，train.py の外の実装）"
ITERS, TOL, TOL_FAIL = 50, 1e-12, 1e-3
N_FINE = 80                       # port_truth の 1 標本あたりの RK4 の段の数（確かめは半分の 40）
VIOL = 1e-10                      # 境界の破れと数える max_excess_over_bound
BWPHYS_P = 8                      # boucwen_phys のポートの 1 標本あたりの刻みの数（提案の kick の τ = h/2 = 1/8 標本と同じ）


# ---------------------------------------------------------------------------------------------------------------- ポートの形
def port_spec(sim, name):
    """モデルのポートの形（dict）か，(None, 理由)."""
    from oscsysid.simiface import TrainSim
    from oscsysid.models import PHHyst, PHModal
    if not isinstance(sim, TrainSim):
        return None, NO_PORT_DEFAULT
    model = sim.model
    um, us = float(sim.um[0]), float(sim.us[0])
    if abs(um) > 1e-10 * us:
        return None, f"力の正規化の平均が 0 でない（{um:.3g}。ポートの力の 0 と物理の 0 がずれる）"
    if isinstance(model, PHHyst) and not isinstance(model, PHModal):
        if model.output_kind != "position" or model.n_force != 1 or model.f0 is not None or model.D is not None:
            return None, "出力が変位 Bᵀq + b でないか，力の入力が 1 つでないか，力の偏り f0・直達がある"
        full = type(model) is PHHyst
        guar = full and model.conservative == "dg" and bool(model.energy_fix) and model.hyst in ("passive", "passive_z")
        n_s = int(model.substeps)
        return {"kind": "kick", "n_s": n_s, "P": 2 * n_s, "T": float(model.dt), "tau": float(model.dt) / (2 * n_s),
                "guaranteed": guar, "energy": "full" if full else "oscillator_only",
                "desc": "定理 1 のポート（入力の半刻み，check_port_memory.step_port_forced）"}, None
    from oscsysid.phnn_dg import PHNNDG
    from oscsysid.ren import RENPassiveVel
    from oscsysid.phys import BoucWenPhys
    if isinstance(model, PHNNDG):
        if model.output_kind != "position":
            return None, NO_PORT["phnn_dg"]
        if model.D is not None or model.n_u != 1:
            return None, "直達があるか，力の入力が 1 つでない"
        S = int(model.substeps)
        return {"kind": "implicit", "P": S, "T": float(model.dt), "tau": float(model.dt) / S, "guaranteed": bool(model.energy_fix),
                "energy": "full", "desc": "離散勾配の小刻みごとの ū·Δs（Δs は出力の座標の増分）"}, None
    if isinstance(model, RENPassiveVel):
        return {"kind": "implicit", "P": 1, "T": 1.0, "tau": 1.0, "guaranteed": True, "energy": "full",
                "desc": "1 標本ごとの u_k·Δq_k（Δq_k = g·v_k）"}, None
    if isinstance(model, BoucWenPhys):
        return {"kind": "implicit", "P": BWPHYS_P, "T": 1.0, "tau": 1.0 / BWPHYS_P, "guaranteed": False, "energy": None,
                "desc": f"連続時間の物理の式（力 × 速度）。1/{BWPHYS_P} 標本の間 ū を一定にした RK4 の 1 段"}, None
    return None, NO_PORT.get(name, NO_PORT_DEFAULT)


def implicit_port_step(model, spec):
    """implicit のモデルの 1 刻み：ps(x, ū) → (x', Δs)（正規化した単位）."""
    from oscsysid.phnn_dg import PHNNDG
    from oscsysid.ren import RENPassiveVel
    if isinstance(model, PHNNDG):
        n, h = model.n_i, spec["tau"]

        def ps(x, u):
            x1, _ = model._sub(x, u, h, False)
            return x1, x1[:, n:] - x[:, n:]
        return ps
    if isinstance(model, RENPassiveVel):
        n = model.n_ren

        def ps(x, u):
            xr1, dq = model.velocity(x, u)
            return torch.cat([xr1, x[:, n:] + dq], 1), dq
        return ps
    P_, h = model._params(), spec["tau"]                       # boucwen_phys

    def ps(x, u):
        xp = x[:, :3]
        k1 = model._vf(xp, u, P_); k2 = model._vf(xp + h / 2 * k1, u, P_)
        k3 = model._vf(xp + h / 2 * k2, u, P_); k4 = model._vf(xp + h * k3, u, P_)
        xp1 = xp + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return torch.cat([xp1, x[:, 3:]], 1), xp1[:, :1] - xp[:, :1]
    return ps


# ---------------------------------------------------------------------------------------------------------------- つなぐ
def solve_port(ps, x, e, p2, F, k2, m2t, tau, u0, S0, alive, iters=ITERS, tol=TOL):
    """r(ū) = k2·(e + ½(Δx2(ū) − Δs(ū))) − ū = 0 を行ごとに解く（割線法。根を挟んだら外に出る一歩は二分に）.
    Δx2(ū) = τ(p2 + ½τ(F − ū))/m2t。返り値：x'，Δs，ū，残差 r，傾きの推定，評価の回数（反復を止めた行は ū を動かさないので，
    最後の評価が全行の ū に対応する）."""
    u, S = u0.clone(), S0.clone()
    lo = torch.full_like(u, -float("inf")); hi = torch.full_like(u, float("inf"))
    up = gp = None
    for it in range(iters):
        x1, ds = ps(x, u)
        g = k2 * (e + 0.5 * (tau * (p2 + 0.5 * tau * (F - u)) / m2t - ds)) - u
        conv = (g.abs() <= tol) | ~alive | ~torch.isfinite(g)
        if bool(conv.all()) or it == iters - 1:
            return x1, ds, u, torch.where(alive, g, torch.zeros_like(g)), S, it + 1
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


def implicit_stepper(ps, k2, m2t, tau, P, tol=TOL):
    """implicit の 1 標本（刻み τ を P 回）。st(x, e, p2, x2, F (B, P), alive) → x, e, p2, x2, 供給, 外力の仕事, 残差, ΣΔs, 評価の回数."""
    mem = {"u": None, "S": -(1 + k2 * tau**2 / (4 * m2t))}

    def st(x, e, p2, x2, F, alive):
        z = torch.zeros_like(e)
        sup, work, rr, iy, ne = z.clone(), z.clone(), z.clone(), z.clone(), 0
        for j in range(P):
            Fj = F[:, j:j + 1]
            u0 = mem["u"] if mem["u"] is not None else k2 * e
            x, ds, u, r, S, n = solve_port(ps, x, e, p2, Fj, k2, m2t, tau, u0, mem["S"], alive, tol=tol)
            mem["u"], mem["S"] = u, S
            p2n = p2 + tau * (Fj - u)
            dx2 = tau * (p2 + p2n) / (2 * m2t)
            e, x2, p2 = e + dx2 - ds, x2 + dx2, p2n
            sup, work, rr, iy, ne = sup + u * ds, work + Fj * dx2, torch.maximum(rr, r.abs()), iy + ds, ne + n
        return x, e, p2, x2, sup, work, rr, iy, ne
    return st


def kick_model_stepper(model, k2, m2t, b):
    def st(x, e, p2, x2, F, alive):
        x1, e1, p21, x21, sup, work, rr, iy = step_port_forced(model, x, e, p2, x2, k2, m2t, b, F, with_iy=True)
        return x1, e1, p21, x21, sup, work, rr, iy, 1
    return st


def kick_truth_stepper(P, h, n_s, n_fine, k_o, m_o):
    """真の系（物理の単位）を kick と同じ切り方で：入力の半刻み → 外力 0 の真の系を h の間 RK4（n_fine 段）→ 入力の半刻み.
    半刻みは port_half_forced に p = √m·ẏ，b = 1/√m を渡す（p⁺ = p + τ b u は ẏ⁺ = ẏ + τ u/m，Y = (ẏ + ẏ⁺)/2）."""
    sq = math.sqrt(P["m"]); b = torch.tensor(1 / sq, dtype=torch.float64); tau = h / 2

    def st(s, e, p2, x2, F, alive):
        y, v, z = s[:, :1], s[:, 1:2], s[:, 2:3]
        sup, work, rr, iy = (torch.zeros_like(e) for _ in range(4))
        for i in range(n_s):
            for j in (0, 1):
                p, e, p2, x2, s_, w_, r_, t_ = port_half_forced(sq * v, e, p2, x2, k_o, m_o, b, tau, F[:, 2 * i + j:2 * i + j + 1], ret_y=True)
                v = p / sq
                sup, work, rr, iy = sup + s_, work + w_, torch.maximum(rr, r_), iy + t_
                if j == 0:
                    yy, vv, zz = C.bw_rk4_sample(y.numpy()[:, 0], v.numpy()[:, 0], z.numpy()[:, 0], 0.0, 0.0, P, h, n_fine)
                    y, v, z = (torch.from_numpy(np.asarray(a, float))[:, None] for a in (yy, vv, zz))
        return torch.cat([y, v, z], 1), e, p2, x2, sup, work, rr, iy, 1
    return st


def truth_zoh_ps(P, tau, n_fine):
    """真の系の刻み τ（力 ū を一定）：ps(s, ū) → (s', Δy)。物理の単位."""
    def ps(s, u):
        a = s.numpy(); uu = u.numpy()[:, 0]
        y, v, z = C.bw_rk4_sample(a[:, 0], a[:, 1], a[:, 2], uu, uu, P, tau, n_fine)
        s1 = torch.from_numpy(np.stack([y, v, z], 1))
        return s1, s1[:, :1] - s[:, :1]
    return ps


@torch.no_grad()
def couple_port(stepper, out_fn, energy_fn, x, e, p2, x2, k2, m2t, Fsrc, N, phys, ybound, ends, log=None):
    """ポートでつないで N 標本回す。Fsrc(k)：標本 k の刻みの中点の外力 (B, P)。phys = (sy, oy, vy)：物理の変位 = 値·sy + oy，
    速度 = (p2/m2t)·vy。ybound：物理の |y|・|x2| の上限 (B, 1)。ends：外力が終わる標本 (B, 1)。返り値：物理の y・x2・ẋ2 (B, N + 1)
    （止めた行の以後は NaN）と，エネルギーの確かめ（energy_fn があれば）."""
    sy, oy, vy = phys
    B = x.shape[0]
    nan = float("nan")
    Y, X2, V2 = (torch.full((B, N + 1), nan, dtype=torch.float64) for _ in range(3))
    y = out_fn(x)
    Y[:, 0], X2[:, 0], V2[:, 0] = (y * sy + oy)[:, 0], (x2 * sy + oy)[:, 0], (p2 / m2t * vy)[:, 0]
    alive = torch.ones(B, 1, dtype=torch.bool)
    stop = torch.full((B, 1), -1, dtype=torch.long)
    z = torch.zeros(B, 1, dtype=torch.float64)
    resid, drift, IY = z.clone(), z.clone(), y.clone()
    E2f = lambda e, p2: p2**2 / (2 * m2t) + 0.5 * k2 * e**2
    track = energy_fn is not None
    if track:
        Em = energy_fn(x); E2 = E2f(e, p2); tot0 = Em + E2
        W = z.clone(); tot_prev, W_prev, E2_prev, Em_prev = tot0.clone(), W.clone(), E2.clone(), Em.clone()
        bound_max, ratio_max = tot0.clone(), z.clone()
        neg = torch.full_like(z, -float("inf"))
        excess, step_exc, after, mbal = neg.clone(), neg.clone(), neg.clone(), neg.clone()
        obal, npos = z.clone(), z.clone()
    n_evals = 0
    t0 = time.time()
    for k in range(N):
        x1, e1, p21, x21, sup, work, rr, iy, ne = stepper(x, e, p2, x2, Fsrc(k), alive)
        n_evals += ne
        y1 = out_fn(x1)
        yp, xp = y1 * sy + oy, x21 * sy + oy
        bad = alive & (~torch.isfinite(yp) | ~torch.isfinite(xp) | (yp.abs() > ybound) | (xp.abs() > ybound))
        stop = torch.where(bad & (stop < 0), torch.full_like(stop, k + 1), stop)
        ok = alive & ~bad
        x = torch.where(ok, x1, x); e = torch.where(ok, e1, e); p2 = torch.where(ok, p21, p2); x2 = torch.where(ok, x21, x2)
        y = torch.where(ok, y1, y); IY = torch.where(ok, IY + iy, IY)
        resid = torch.where(ok, torch.maximum(resid, rr), resid)
        drift = torch.where(ok, torch.maximum(drift, (IY - y).abs()), drift)
        if track:
            W = torch.where(ok, W + work, W)
            Em = energy_fn(x); E2 = E2f(e, p2); tot = Em + E2; bound = tot0 + W
            mx = lambda a, b: torch.where(ok, torch.maximum(a, b), a)
            bound_max, ratio_max, excess = mx(bound_max, bound), mx(ratio_max, tot / bound), mx(excess, tot - bound)
            npos = npos + (ok & (tot > bound)).double()
            step_exc = mx(step_exc, (tot - tot_prev) - (W - W_prev))
            after = torch.where(ok & (k >= ends), torch.maximum(after, tot - tot_prev), after)
            obal = mx(obal, ((E2 - E2_prev) - work + sup).abs())
            mbal = mx(mbal, (Em - Em_prev) - sup)
            tot_prev, W_prev, E2_prev, Em_prev = tot, W.clone(), E2, Em
        alive = ok
        Y[:, k + 1] = torch.where(alive, y * sy + oy, torch.full_like(y, nan))[:, 0]
        X2[:, k + 1] = torch.where(alive, x2 * sy + oy, torch.full_like(y, nan))[:, 0]
        V2[:, k + 1] = torch.where(alive, p2 / m2t * vy, torch.full_like(y, nan))[:, 0]
        if log and (k + 1) % 2000 == 0:
            log(f"  {k + 1}/{N} 標本，{time.time() - t0:.0f} s，評価 {n_evals / (k + 1):.2f}/標本，生きている行 {int(alive.sum())}/{B}")
    npy = lambda t: t.numpy()[:, 0]
    out = {"y": Y.numpy(), "x2": X2.numpy(), "v2": V2.numpy(), "stop_step": npy(stop), "resid_max": npy(resid),
           "drift_max": npy(drift), "n_evals": n_evals, "evals_per_sample": n_evals / N, "t_couple": time.time() - t0}
    if track:
        S = bound_max
        out["energy"] = {"E_tot0": npy(tot0), "max_bound": npy(S), "max_total_ratio": npy(ratio_max),
                         "max_excess_over_bound": npy(excess / S), "n_samples_excess_positive": npy(npos),
                         "max_step_excess_over_bound": npy(step_exc / S), "max_step_increase_after_unloading_over_bound": npy(after / S),
                         "final_total_over_bound": npy(tot_prev / S), "max_outer_balance_error_over_bound": npy(obal / S),
                         "max_model_balance_over_bound": npy(mbal / S)}
    return out


def forcing(st, rows, amps, P, N):
    """各刻みの中点の外力の形 (3, N, P)（e58_eval_closed.base_grid を 2P 倍の格子で）と行の種類・終わりの標本."""
    base = EC.base_grid(st["ts"], 2 * P, N)[:, 1:2 * P * N:2].reshape(3, N, P)
    kind = np.array([EC.KIND[r["group"]] for r in rows])
    ends = np.array([{0: 0, 1: EC.N_MS, 2: 2 * EC.RAMP + EC.HOLD}[int(kd)] for kd in kind])
    return base, kind, ends


# ---------------------------------------------------------------------------------------------------------------- 正解（ポートでつないだ真の系）
def port_truth_paths(root: Path, data: str, ref_key: str, kind: str, P: int):
    key = C.design_key({"closed_ref": ref_key, "kind": kind, "P": P, "n_fine": N_FINE, "version": 1})
    d = root / data
    return d / f"closed_port_ref_{kind}{P}_{key}.npz", d / f"closed_port_ref_{kind}{P}_{key}.json"


def run_truth(st, meta, kind, P, n_fine, log=C.say):
    Pp, ts = st["params"], st["ts"]
    rows = meta["rows"]
    plan = EC.make_plan(st, rows, np.asarray(meta["amps_N"]))
    N, B = plan["N"], len(rows)
    T = lambda a: torch.as_tensor(np.asarray(a, float), dtype=torch.float64)[:, None]
    k_o, m_o, off, amps = T(plan["k"]), T(plan["m"]), T(plan["x2_off"]), T(plan["amps"])
    base, kd, ends = forcing(st, rows, plan["amps"], P, N)
    Fsrc = lambda k: amps * torch.from_numpy(base[kd, k, :])
    if kind == "kick":
        n_s = P // 2; h = ts / n_s
        stp = kick_truth_stepper(Pp, h, n_s, max(1, round(n_fine / n_s)), k_o, m_o)
    else:
        tau = ts / P
        stp = implicit_stepper(truth_zoh_ps(Pp, tau, max(1, round(n_fine / P))), k_o, m_o, tau, P, tol=TOL * st["us"])
    s0 = torch.zeros(B, 3, dtype=torch.float64)
    return couple_port(stp, lambda s: s[:, :1].clone(), None, s0, off.clone(), torch.zeros_like(off), off.clone(), k_o, m_o, Fsrc, N,
                       (1.0, 0.0, 1.0), torch.full((B, 1), float("inf"), dtype=torch.float64), T(ends), log=log)


def build_port_truth(st, meta, ref, kind, P, npz: Path, log=C.say):
    t0 = time.time()
    rows = meta["rows"]
    R = run_truth(st, meta, kind, P, N_FINE, log)
    log(f"ポートでつないだ真の系（{kind}，P = {P}，細かさ {N_FINE}）：{R['t_couple']:.0f} s，評価 {R['evals_per_sample']:.2f}/標本")
    Rc = run_truth(st, meta, kind, P, N_FINE // 2, log)
    checks = []
    for i, r in enumerate(rows):
        a = EC.row_metrics(Rc["y"][i], Rc["x2"][i], Rc["v2"][i], R["y"][i], R["x2"][i], R["v2"][i], r["k"], r["m"], r["n"])
        c = EC.row_metrics(R["y"][i], R["x2"][i], R["v2"][i], ref["y_cont"][i], ref["x2_cont"][i], ref["v2_cont"][i], r["k"], r["m"], r["n"])
        checks.append({**{kk: r[kk] for kk in ("group", "k2", "m2", "A", "n")},
                       "fine_half_vs_fine": {kk: a[kk] for kk in ("rel_rms_x2", "rel_rms_y", "peak_err_x2", "final_err_y_rel")},
                       "port_truth_vs_cont": {kk: c[kk] for kk in ("rel_rms_x2", "rel_rms_y", "peak_err_x2", "final_err_y_rel", "residual_ratio")},
                       "resid_max": float(R["resid_max"][i])})
    summary = {}
    for g in EC.GROUPS:
        cs = [c for c in checks if c["group"] == g]
        summary[g] = {"fine_half_vs_fine_rel_rms_x2_max": max(abs(c["fine_half_vs_fine"]["rel_rms_x2"]) for c in cs),
                      "port_truth_vs_cont_rel_rms_x2_median": float(np.median([abs(c["port_truth_vs_cont"]["rel_rms_x2"]) for c in cs])),
                      "port_truth_vs_cont_rel_rms_x2_max": max(abs(c["port_truth_vs_cont"]["rel_rms_x2"]) for c in cs)}
        log(f"  {g}：細かさ 40 対 80 の rel_rms_x2 の最大 {summary[g]['fine_half_vs_fine_rel_rms_x2_max']:.2e}，連続時間との差 "
            f"中央値 {summary[g]['port_truth_vs_cont_rel_rms_x2_median']:.2e}・最大 {summary[g]['port_truth_vs_cont_rel_rms_x2_max']:.2e}")
    tmp = npz.with_suffix(".tmp.npz")
    np.savez(tmp, y=R["y"], x2=R["x2"], v2=R["v2"])
    C.dump(npz.with_suffix(".json"), {"data": st["data"], "kind": kind, "P": P, "n_fine": N_FINE, "checks": checks, "summary": summary,
                                      "evals_per_sample": R["evals_per_sample"], "time_s": time.time() - t0,
                                      "reference": (f"真の系を同じポート（1 標本 {P} 刻みのやり取り，外の系は中点則）でつないだ応答。"
                                                    + ("刻みの間ポートの力を一定にした真の系を RK4" if kind == "zoh" else
                                                       "入力の半刻み → 外力 0 の真の系の流れ（RK4）→ 入力の半刻み（診断用）")
                                                    + f"（1 標本 {N_FINE} 段）")})
    tmp.replace(npz)


def load_port_truth(root: Path, st, meta, ref, ref_key, kind, P, log=C.say):
    npz, js = port_truth_paths(root, st["data"], ref_key, kind, P)
    C.cached(npz, lambda p: build_port_truth(st, meta, ref, kind, P, p, log))
    z = np.load(npz)
    return {k: z[k] for k in z.files}, json.loads(js.read_text()), npz


# ---------------------------------------------------------------------------------------------------------------- 評価
def evaluate(run: Path, out_dir=None, ref_dir=None, force=False, groups=EC.GROUPS, settle=EC.SETTLE, save_traj=False,
             port_truth=True, truth_kind="zoh", log=C.say):
    run = Path(run)
    dst = C.out_file(run, out_dir, "e58_closed_port.json")
    if dst.exists() and not force:
        return dst, "skip"
    info = C.run_info(run)
    base_out = {"run": str(run), "data": info["data"], "model": info["model"]}
    if info["failed"]:
        C.dump(dst, {**base_out, "failed": info["failed"]}); return dst, "failed run"
    if info["model"] not in KICK_MODELS + IMPLICIT_MODELS:
        reason = NO_PORT.get(info["model"], NO_PORT_DEFAULT)
        C.dump(dst, {**base_out, "port_capable": False, "reason": reason}); return dst, f"ポートなし（{reason}）"
    from oscsysid.simiface import load_sim
    sim = load_sim(run)
    spec, reason = port_spec(sim, info["model"])
    if spec is None:
        C.dump(dst, {**base_out, "sim": type(sim).__name__, "port_capable": False, "reason": reason}); return dst, f"ポートなし（{reason}）"
    t0 = time.time()
    st, meta, ref, key, npz = EC.load_ref(C.ref_root(run, out_dir, ref_dir), info["data"], log)
    pref = pmeta = pnpz = None
    if port_truth:
        tk = truth_kind if spec["kind"] == "kick" else "zoh"
        pref, pmeta, pnpz = load_port_truth(C.ref_root(run, out_dir, ref_dir), st, meta, ref, key, tk, spec["P"], log)
    t_ref = time.time() - t0
    rows_all = meta["rows"]
    sel = [i for i, r in enumerate(rows_all) if r["group"] in groups]
    rows = [rows_all[i] for i in sel]
    B = len(rows)
    model, ts = sim.model, st["ts"]
    um, us, ym, ys = (float(v[0]) for v in (sim.um, sim.us, sim.ym, sim.ys))
    T = spec["T"]
    # 構造（モデルの正規化した単位）。モデルの正規化がデータの統計と同じなら格子の値をそのまま使う（論文の試験と同じ数）
    def norm_val(v_grid, v_phys, conv):
        v = v_phys * conv
        return v_grid if abs(v - v_grid) <= 1e-12 * abs(v_grid) else v
    k2 = torch.tensor([norm_val(r["k2"], r["k"], ys / us) for r in rows], dtype=torch.float64)[:, None]
    m2 = torch.tensor([norm_val(r["m2"], r["m"], ys / (us * ts**2)) for r in rows], dtype=torch.float64)[:, None]
    m2t = m2 * T**2
    plan = EC.make_plan(st, rows, np.asarray(meta["amps_N"])[sel])
    N = plan["N"]
    base, kd, ends = forcing(st, rows, plan["amps"], spec["P"], N)
    amps_n = torch.as_tensor(plan["amps"] / us, dtype=torch.float64)[:, None]
    Fsrc = lambda k: amps_n * torch.from_numpy(base[kd, k, :])
    peak = np.array([max(np.nanmax(np.abs(ref["y_cont"][i, :r["n"] + 1])), np.nanmax(np.abs(ref["x2_cont"][i, :r["n"] + 1])), st["ys"])
                     for i, r in zip(sel, rows)])
    ybound = torch.as_tensor(EC.DEAD * peak, dtype=torch.float64)[:, None]
    # 落ち着かせる（物理の 0 の履歴，入力 0。バッチ 1 で）
    t1 = time.time()
    n_lag = int(sim.n_lag)
    with torch.no_grad():
        z0 = torch.zeros(1, 1, dtype=torch.float64)
        s = sim.init(torch.zeros(1, n_lag, 1, dtype=torch.float64), torch.zeros(1, n_lag, 1, dtype=torch.float64))
        for _ in range(settle):
            s = sim.step(s, z0, z0)
        x0 = s.expand(B, -1).contiguous()
        out_fn = lambda x: model.output(x, torch.zeros(x.shape[0], 1, dtype=torch.float64))[:, :1]
        y0 = out_fn(x0)
    t_settle = time.time() - t1
    A = torch.as_tensor([r["A"] if EC.KIND[r["group"]] == 0 else 0.0 for r in rows], dtype=torch.float64)[:, None]
    e0, p20, x20 = A.clone(), torch.zeros_like(A), y0 + A
    if spec["kind"] == "kick":
        stepper = kick_model_stepper(model, k2, m2t, model.B.weight[0, 0].detach().double())
    else:
        stepper = implicit_stepper(implicit_port_step(model, spec), k2, m2t, spec["tau"], spec["P"])
    energy_fn = model.energy if spec["energy"] is not None else None
    tr = couple_port(stepper, out_fn, energy_fn, x0, e0, p20, x20, k2, m2t, Fsrc, N, (ys, ym, ys * T / ts), ybound,
                     torch.as_tensor(ends, dtype=torch.long)[:, None], log=log)
    t_model = time.time() - t1
    mets_c, mets_p, rws = [], [], []
    for j, (i, r) in enumerate(zip(sel, rows)):
        args_m = (tr["y"][j], tr["x2"][j], tr["v2"][j])
        dc = EC.row_metrics(*args_m, ref["y_cont"][i], ref["x2_cont"][i], ref["v2_cont"][i], r["k"], r["m"], r["n"])
        dp = EC.row_metrics(*args_m, pref["y"][i], pref["x2"][i], pref["v2"][i], r["k"], r["m"], r["n"]) if pref is not None else None
        stop = int(tr["stop_step"][j])
        rf = float(tr["resid_max"][j])
        d = {**{kk: r[kk] for kk in ("group", "k2", "m2", "A", "n")}, "amp_N": float(plan["amps"][j]),
             "k2_model": float(k2[j, 0]), "m2_model": float(m2[j, 0]),
             "diverged": 0 < stop <= r["n"], "iter_fail": spec["kind"] == "implicit" and rf > TOL_FAIL, "stop_step": stop,
             "cont": dc, "port_truth": dp,
             "energy": ({kk: C.fnum(v[j]) for kk, v in tr["energy"].items()} if "energy" in tr else None),
             "max_port_residual": rf, "port_disp_minus_output_max_um": float(tr["drift_max"][j]) * ys * 1e6}
        if d["energy"] is not None:
            d["energy"]["n_samples_excess_positive"] = int(d["energy"]["n_samples_excess_positive"])
        rws.append(d); mets_c.append(dc); mets_p.append(dp)
    extra = {"diverged": [d["diverged"] for d in rws], "iter_fail": [d["iter_fail"] for d in rws]}
    groups_out = {"cont": EC.group_summary(rows, mets_c, extra)}
    if pref is not None:
        groups_out["port_truth"] = EC.group_summary(rows, mets_p, extra)
    egr = {}
    if "energy" in tr:
        for g in groups:
            ix = [j for j, d in enumerate(rws) if d["group"] == g]
            if not ix:
                continue
            E = [rws[j]["energy"] for j in ix]
            egr[g] = {"max_total_ratio": max(e_["max_total_ratio"] for e_ in E),
                      "max_excess_over_bound": max(e_["max_excess_over_bound"] for e_ in E),
                      "bound_violated": sum(e_["max_excess_over_bound"] > VIOL for e_ in E),
                      "max_step_excess_over_bound": max(e_["max_step_excess_over_bound"] for e_ in E),
                      "max_step_increase_after_unloading_over_bound": max(e_["max_step_increase_after_unloading_over_bound"] for e_ in E),
                      "max_model_balance_over_bound": max(e_["max_model_balance_over_bound"] for e_ in E),
                      "max_outer_balance_error_over_bound": max(e_["max_outer_balance_error_over_bound"] for e_ in E),
                      "max_port_residual": max(rws[j]["max_port_residual"] for j in ix)}
    out = {**base_out, "sim": type(sim).__name__, "port_capable": True, "port": spec,
           "references": {"cont": "連続時間でつないだ真の系（e58_eval_closed の参照解の y_cont・x2_cont・v2_cont。RK4，1 標本 40 小刻み）",
                          "port_truth": (pmeta["reference"] if pmeta else None)},
           "ref_key": key, "ref_file": str(npz), "port_truth_file": str(pnpz) if pnpz else None,
           "port_truth_summary": pmeta["summary"] if pmeta else None,
           "settle": settle, "y0_m": float(y0[0, 0]) * ys + ym, "tol_port": TOL,
           "coupling": {"n_evals": tr["n_evals"], "evals_per_sample": tr["evals_per_sample"]},
           "groups": groups_out, "energy_groups": egr, "rows": rws,
           "time_s": {"ref": t_ref, "settle": t_settle, "couple": tr["t_couple"], "model_total": t_model, "total": time.time() - t0}}
    C.dump(dst, out)
    if save_traj:
        np.savez_compressed(dst.with_name("e58_closed_port_traj.npz"), y=tr["y"].astype(np.float32), x2=tr["x2"].astype(np.float32),
                            groups=np.array([r["group"] for r in rows]))
    g = groups_out["cont"]
    msg = "，".join(f"{k}: {v.get('rel_rms_x2_median', float('nan')):.3g}（発散 {v['n_diverged']}）" for k, v in g.items())
    eb = max((v["max_total_ratio"] for v in egr.values()), default=float("nan"))
    return dst, f"{out['time_s']['total']:.0f} s（{spec['kind']}，評価 {tr['evals_per_sample']:.2f}/標本），連続に対する rel_rms_x2 の中央値 {msg}，全体の比の最大 {eb:.10g}"


# ---------------------------------------------------------------------------------------------------------------- 確かめ
@torch.no_grad()
def self_test(run=None):
    """(1) 割線法の implicit の解き方を PHHyst の入力の半刻み（閉じた形）に当てて一致を見る，(2) F = 0 で step_port_forced が
    check_port_coupling.step_port とビット単位で同じ，(3) kick の型のクラス（初期値のまま）が step_port_forced で回ること，
    (4) run を与えればそのモデルの 1 標本の kick を (1) の解き方でも解いて比べる."""
    from check_port_coupling import step_port
    from oscsysid.models import PHHyst
    from oscsysid.greybox import PHHystMLPz
    from oscsysid.opnn import PIOsc, PreisachOsc
    torch.manual_seed(0)
    B = 6
    k2 = torch.tensor([0.1, 0.3, 1.0, 3.0, 3.0, 1.0], dtype=torch.float64)[:, None]
    m2t = torch.tensor([3.0, 10.0, 30.0, 3.0, 100.0, 10.0], dtype=torch.float64)[:, None] * 0.3**2
    b, tau = torch.tensor(0.83, dtype=torch.float64), 0.0375
    p, e, p2, x2, F = (torch.randn(B, 1, dtype=torch.float64) for _ in range(5))
    a = port_half_forced(p, e, p2, x2, k2, m2t, b, tau, F)
    ps = lambda x, u: (x + tau * b * u, tau * b * (2 * x + tau * b * u) / 2)   # 状態 = p，Δs = τ b (p + p⁺)/2
    stp = implicit_stepper(ps, k2, m2t, tau, 1)
    xb, eb, p2b, x2b, sup, work, rr, iy, ne = stp(p, e, p2, x2, F, torch.ones(B, 1, dtype=torch.bool))
    err = max(float((u - v).abs().max()) for u, v in ((a[0], xb), (a[1], eb), (a[2], p2b), (a[3], x2b), (a[4], sup), (a[5], work)))
    print(f"(1) 割線法で解いた半刻み − 閉じた形：最大の差 {err:.2e}（評価 {ne} 回，残差 {float(rr.max()):.1e}）")
    assert err < 1e-12
    for cls, kw in ((PHHyst, {"input_interp": "quadratic", "relax": "path", "g_max": 10.0, "energy_fix": True, "sym": True}),
                    (PHHystMLPz, {"conservative": "verlet", "sym": True}), (PIOsc, {}), (PreisachOsc, {})):
        mdl = cls(1, 1, **kw).double().eval()
        x = torch.randn(B, mdl.n_x, dtype=torch.float64) * 0.3
        bb = mdl.B.weight[0, 0].double()
        sa = (x.clone(), e.clone(), torch.zeros_like(e), e.clone()); sb = (x.clone(), e.clone(), torch.zeros_like(e), e.clone())
        for _ in range(5):
            r1 = step_port(mdl, *sa, k2, m2t, bb); sa = r1[:4]
            r2 = step_port_forced(mdl, *sb, k2, m2t, bb, torch.zeros(B, 2 * mdl.substeps, dtype=torch.float64)); sb = r2[:4]
        same = all(torch.equal(u, v) for u, v in zip(sa, sb))
        print(f"(2)(3) {cls.__name__}：F = 0 で step_port とビット単位で同じ {same}，有限 {bool(torch.isfinite(sb[0]).all())}")
        assert same
    if run is not None:
        from oscsysid.simiface import load_sim
        sim = load_sim(run)
        spec, why = port_spec(sim, C.run_info(Path(run))["model"])
        print("ポートの形：", spec or why)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*", help="run のフォルダ（glob 可）")
    ap.add_argument("--out-dir", default=None, help="結果の置き場の根（<data>/<条件>/<seed>/ をまねる）。省けば run のフォルダ")
    ap.add_argument("--ref-dir", default=None, help="参照解の置き場（省けば <out-dir>/_e58_ref か runs/_e58_ref）")
    ap.add_argument("--groups", nargs="+", default=list(EC.GROUPS), choices=EC.GROUPS)
    ap.add_argument("--settle", type=int, default=EC.SETTLE)
    ap.add_argument("--no-port-truth", action="store_true", help="同じポートでつないだ真の系（port_truth）を作らない・比べない")
    ap.add_argument("--port-truth-kind", default="zoh", choices=["zoh", "kick"], help="kick のモデルの port_truth の作り方（kick は診断用）")
    ap.add_argument("--save-traj", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    C.set_threads()
    if a.self_test:
        self_test(a.runs[0] if a.runs else None); return
    runs = []
    for p in a.runs:
        runs += [Path(h) for h in (sorted(glob.glob(p)) or [p]) if (Path(h) / "result.json").exists()]
    for r in runs:
        try:
            dst, msg = evaluate(r, a.out_dir, a.ref_dir, a.force, tuple(a.groups), a.settle, a.save_traj, not a.no_port_truth,
                                a.port_truth_kind)
            print(r, "->", dst, msg, flush=True)
        except Exception as e:                                  # 1 本の失敗で残りを止めない
            import traceback
            traceback.print_exc()
            print(r, "FAILED", type(e).__name__, str(e)[:300], flush=True)


if __name__ == "__main__":
    main()
