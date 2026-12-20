#!/usr/bin/env python3
"""E58：閉ループの精度。同定したモデル（ポートの力 u [N] → 変位 y [m]）を外の構造につなぎ，同じつなぎ方で真の Bouc–Wen 系を
つないだ応答と比べる（11-17。Bouc–Wen 系のデータだけ。モデルは oscsysid.simiface の Sim だけを通して回す）.

  python scripts/e58_eval_closed.py <run> [<run> ...] [--out-dir D] [--ref-dir R] [--save-traj]
  python scripts/e58_eval_closed.py --prepare <data> [...] [--ref-dir R]      # 真の系の参照解だけ作る（データごとに 1 回，数分）
  結果：<run>/e58_closed.json（--out-dir なら D/<data>/<条件>/<seed>/e58_closed.json），--save-traj で e58_closed_traj.npz

構造（既存の結合の試験と同じ族・同じ格子。物理の値はデータの学習の統計 σ_u, σ_y と Ts で決める）
  モデル ─ ばね k ─ 減衰のない質量 m（構造）。外力 F は質量にかける。ポートの力 u = k (x2 − y)（モデルを +y に押す向き）。
  正規化した値 (k2, m2) から k = k2 σ_u/σ_y [N/m]，m = m2 σ_u Ts²/σ_y [kg]（train.py のモデルでは eval_hyst.reconnect・
  check_coupling・check_memory_baselines の正規化した単位の試験と同じ物理の系）。
  free     ：自由振動（reconnect・check_coupling の表の 24 通り）k2 ∈ {0.1, 0.3, 1}，m2 ∈ {3, 10, 30, 100}，A ∈ {1, 4}。
             質量を x2(0) = y0 + A σ_y（ばねの伸び A σ_y），ẋ2(0) = 0 から放す。12000 標本
  free_k3  ：同じで k2 = 3（8 通り。check_coupling の CFG_K3。2 次の補間の提案が自励した硬い構造）
  forced   ：帯域制限の不規則な外力（5〜150 Hz，振幅が平らで位相がランダムなマルチサイン，周期 4096 標本，seed 58）を
             0.25 s の sin² で立ち上げ・cos² で下ろして 4096 標本かけ，そのあと 4096 標本 0（計 8192 標本）。k2 ∈ {0.1, 0.3, 1}，
             m2 ∈ {3, 10, 30, 100}，水準 ∈ {0.5, 1}。外力の大きさは，真の系のポートの力の RMS（加振の区間）が 水準 × σ_u になるよう
             真の系だけで決める（割線の反復，2 % 以内。モデルを見る前に決まる。学習の力の RMS は約 1 σ_u）
  forced_k3：同じで k2 = 3（8 通り）
  pulse    ：荷重 → 除荷 → 静止（check_memory_baselines の構造つき・標本値の接続と同じ）(k2, m2) ∈ {(0.1, 30), (1, 10), (3, 3)}，
             A ∈ {2, 4}，F(t) = A σ_u s(t)（sin² で 750 標本 → 375 標本保持 → cos² で 750 標本 → 6144 標本 0，計 8019 標本）
  計 70 通りを 1 つのバッチで回す（長さは最長の 12000。短い組はその窓だけを評価する）。
つなぎ方（標本値の接続，eval_hyst.reconnect・check_memory_baselines (2) と同じ式。物理の単位）
  標本 k で：モデル s_{k+1} = step(s_k, f_k, f_{k+1})，y_{k+1} = output(s_{k+1}, f_{k+1})，
  質量は力の台形則 ẋ2' = ẋ2 + Ts/m [½(F_k + F_{k+1}) − ½(f_k + f_{k+1})]，x2' = x2 + Ts(ẋ2 + ẋ2')/2，
  f_{k+1} は f_{k+1} = k (x2' − y_{k+1}) を満たすまで反復する（|残差| ≤ 1e-10 σ_u，最大 50 回）。反復は割線法（前の標本の傾きから始める
  ニュートン法 → 割線。根を挟んだら，挟んだ区間の外に出る一歩は二分に替える。残差 g は y が力について減らなければ f について単調に
  減るので，そのときは 50 回のうちに収束する）で，解く式と許容は reconnect と同じ（--solver fixed で reconnect と同じ単純な反復）。次の標本の f_k には，状態の計算に使った f_{k+1} を渡す。反復は全行の残差が許容に入るまで続け，入った行は f_{k+1} を
  動かさない（step は行ごとに独立で決定的なので，最後の評価が全行の f_{k+1} に対応する）。反復のたびに sim.clone(s) から step する
  （状態は辞書でもよく，行を選ばないので，テンソルでない状態のモデルもそのまま回せる）。
  モデルは物理の 0 の履歴（u = 0 N，y = 0 m）で init し，入力 0 で 2000 標本落ち着かせ，その出力 y0 の位置で構造をつなぐ（既存の試験と同じ）。
真の系（正解）：同じつなぎ方・同じ式で BoucWenTruth（scripts/boucwen_sim.py の式とデータのパラメータ，1 標本を 80 個の小刻みの RK4，
  標本の間の力は f_k から f_{k+1} への直線＝質量の台形則と同じ仮定）をつないだ応答。静止（0）から（y0 = 0）。
  参照解の確かめ（<ref-dir>/<data>/closed_ref_<鍵>.json に記録）：
   (1) 真の系どうし：小刻み 20 と 80 で同じつなぎ方の応答の差（下の指標で）。正解が収束している（完全なモデルの誤差は ≈ 0）ことを示す
   (2) 連続時間でつないだ真の系（5 状態を RK4，小刻み 20 と 40）との差：標本でつなぐこと自体の誤差（全モデルに共通の下駄）
  論文の既存の値（check_memory_baselines の構造つき）は連続時間の真の系に対する比なので，それと並べる値も出す（*_cont）。
  (2) の差は構造の固有振動数で大きく変わる（boucwen_mem_v1 で確かめた値：約 22 Hz 以下の構造で rel_rms_x2 0.004〜0.28，約 35 Hz 以上で
  0.23〜1.7。台形則の周波数のずれで自由振動の位相が積もる。pulse は 4e-4 以下）。標本でつなぐモデルの誤差を測る主の指標は，
  同じく標本でつないだ真の系に対する値にする（*_cont は硬い構造ではつなぎ方の誤差が主になる）。
指標（条件ごと。窓は 0〜n 標本，y・x2 は物理の単位の位置で，モデルの静止の出力 y0 は引かない（入力 0 で 0 に戻らないことも誤差に入る。
  論文の記憶の試験と同じ）。誤差はモデル − 正解）
  rel_rms_x2, rel_rms_y：構造の変位・ポートの変位の RMS 誤差 / 正解の RMS（0 まわり，同じ窓）
  peak_err_x2, peak_err_y：誤差の絶対値の最大 / 正解の絶対値の最大。peak_ratio_x2：|x2| の最大の比（モデル / 正解）
  final_y, final_y_true, final_err_y_rel：最後の 2048 標本の y の平均（残留変位）とその差 / 正解の y の RMS。residual_ratio = 比。x2 も同じ
  rest_std_y(_true)，drift_y(_true)：最後の 2048 標本の y の標準偏差，最後の 1024 と前の 1024 の平均の差。rested：check_memory_baselines.rested と同じ判定
  energy_rel_rms：構造のエネルギー E2 = ½ m ẋ2² + ½ k (x2 − y)² の RMS 誤差 / 正解の E2 の RMS。energy_max_ratio：E2 の最大の比。
    energy_tail(_true)：最後の 1/4 の窓の E2 の平均 / 正解の E2 の最大（自励すると大きくなる）
  diverged：有限でないか，|y| か |x2| が 1e3 × max(正解の |y|・|x2| の最大, σ_y) を超えた（その標本で行を止める。diverge_step）
  iter_fail：反復のあとの残差が 1e-3 σ_u を超えた（check_coupling と同じ。行を止める）。iter_mean・iter_max：標本あたりの反復の回数（行ごと），
    resid_max：受け入れた f_{k+1} の残差の最大 / σ_u，n_loose：残差 > 1e-6 σ_u の標本の数
  *_cont：連続時間でつないだ真の系に対する値（rel_rms_x2_cont，x2_rmse_over_peak_cont = check_memory_baselines の outer_rmse_over_peak_true，
    residual_ratio_cont = その residual_ratio）
  groups：組ごとに，行の値の中央値・最大，発散・反復の失敗の数（pulse は残留変位の比と静止の数も）
計算量：1 標本あたり sim.step を（反復の回数）回。割線法では非線形が弱いモデルで 2〜3 回。--save-traj でモデルの y・x2（float32）を残す。
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import e58_common as C  # noqa: E402
from oscsysid.simiface import load_sim  # noqa: E402

K2_MAIN, K2_STIFF, M2S = (0.1, 0.3, 1.0), 3.0, (3.0, 10.0, 30.0, 100.0)
FREE_A, N_FREE = (1.0, 4.0), 12000
FORCED_LEVELS, N_MS, N_FORCED, FADE_S, BAND, MS_SEED = (0.5, 1.0), 4096, 8192, 0.25, (5.0, 150.0), 58
PULSE_PAIRS, PULSE_A, RAMP, HOLD, REST = ((0.1, 30.0), (1.0, 10.0), (3.0, 3.0)), (2.0, 4.0), 750, 375, 6144
GROUPS = ("free", "free_k3", "forced", "forced_k3", "pulse")
KIND = {"free": 0, "free_k3": 0, "forced": 1, "forced_k3": 1, "pulse": 2}
SETTLE, ITERS, TOL, TOL_KEEP, TOL_FAIL, DEAD = 2000, 50, 1e-10, 1e-6, 1e-3, 1e3
N_SUB_REF, N_SUB_CHECK, N_SUB_CONT = 80, 20, (20, 40)
CAL_TOL, CAL_MAX = 0.02, 5


def design():
    return {"K2_MAIN": K2_MAIN, "K2_STIFF": K2_STIFF, "M2S": M2S, "FREE_A": FREE_A, "N_FREE": N_FREE, "FORCED_LEVELS": FORCED_LEVELS,
            "N_MS": N_MS, "N_FORCED": N_FORCED, "FADE_S": FADE_S, "BAND": BAND, "MS_SEED": MS_SEED, "PULSE_PAIRS": PULSE_PAIRS,
            "PULSE_A": PULSE_A, "RAMP": RAMP, "HOLD": HOLD, "REST": REST, "ITERS": ITERS, "TOL": TOL, "N_SUB_REF": N_SUB_REF,
            "N_SUB_CONT": N_SUB_CONT, "CAL_TOL": CAL_TOL, "version": 1}


# ---------------------------------------------------------------------------------------------------------------- 条件
def build_rows(st):
    us, ys, ts = st["us"], st["ys"], st["ts"]
    rows = []
    add = lambda g, k2, m2, a, n: rows.append({"group": g, "k2": k2, "m2": m2, "A": a, "n": n, "k": k2 * us / ys, "m": m2 * us * ts**2 / ys})
    for k2 in K2_MAIN:
        for m2 in M2S:
            for a in FREE_A:
                add("free", k2, m2, a, N_FREE)
    for m2 in M2S:
        for a in FREE_A:
            add("free_k3", K2_STIFF, m2, a, N_FREE)
    for k2 in K2_MAIN:
        for m2 in M2S:
            for lv in FORCED_LEVELS:
                add("forced", k2, m2, lv, N_FORCED)
    for m2 in M2S:
        for lv in FORCED_LEVELS:
            add("forced_k3", K2_STIFF, m2, lv, N_FORCED)
    for k2, m2 in PULSE_PAIRS:
        for a in PULSE_A:
            add("pulse", k2, m2, a, 2 * RAMP + HOLD + REST)
    return rows


def ms_spectrum(ts):
    """マルチサインの rfft の係数（周期 N_MS 標本，帯域 BAND，振幅が平ら，位相は seed MS_SEED）。RMS が 1 になるよう割る."""
    rng = np.random.default_rng(MS_SEED)
    f = np.fft.rfftfreq(N_MS, ts)
    band = (f >= BAND[0]) & (f <= BAND[1])
    X = np.zeros(len(f), complex); X[band] = np.exp(2j * np.pi * rng.random(band.sum()))
    return X / np.fft.irfft(X, N_MS).std()


def base_grid(ts, M, n):
    """時刻 i·ts/M（i = 0..n·M）の外力の形：0 行目 自由振動（0），1 行目 窓 × マルチサイン（RMS 1），2 行目 荷重の形 s(t)。
    マルチサインは帯域が 150 Hz までの三角多項式なので，rfft の係数を 0 で埋めて逆変換すれば任意の細かい格子の値が厳密に出る."""
    L = n * M + 1
    t = np.arange(L) * ts / M
    out = np.zeros((3, L))
    X = ms_spectrum(ts)
    Xi = np.zeros(N_MS * M // 2 + 1, complex); Xi[:len(X)] = X * M
    g = np.fft.irfft(Xi, N_MS * M)
    Te, Tf = N_MS * ts, FADE_S
    w = np.where(t < Tf, np.sin(0.5 * np.pi * t / Tf)**2, np.where(t < Te - Tf, 1.0, np.cos(0.5 * np.pi * (t - (Te - Tf)) / Tf)**2))
    w = np.where(t >= Te, 0.0, w)
    m = min(L, N_MS * M)
    out[1, :m] = w[:m] * g[:m]
    out[2] = C.pulse_shape(t, ts, RAMP, HOLD)
    return out


def make_plan(st, rows, amps):
    """amps：行ごとの外力の大きさ [N]（free は 0）。F は標本の時刻の外力 (B, N + 1) [N]."""
    N = max(r["n"] for r in rows)
    base = base_grid(st["ts"], 1, N)
    kind = np.array([KIND[r["group"]] for r in rows])
    return {"B": len(rows), "N": N, "ts": st["ts"], "us": st["us"],
            "k": np.array([r["k"] for r in rows]), "m": np.array([r["m"] for r in rows]),
            "x2_off": np.array([r["A"] * st["ys"] if KIND[r["group"]] == 0 else 0.0 for r in rows]),
            "F": np.asarray(amps)[:, None] * base[kind], "kind": kind, "amps": np.asarray(amps, float),
            "n": np.array([r["n"] for r in rows]), "ybound": np.full(len(rows), np.inf)}


def initial_amps(st, rows):
    return np.array([(r["A"] * st["us"] if r["group"] in ("forced", "forced_k3", "pulse") else 0.0) for r in rows])


# ---------------------------------------------------------------------------------------------------------------- つなぐ
@torch.no_grad()
def couple(sim, plan, *, settle=SETTLE, n_steps=None, solver="secant", iters=ITERS, tol=TOL, log=None):
    """標本値の接続（冒頭の説明）。返り値：y・x2・ẋ2・ポートの力 f（(B, N + 1)，止めた行の以後は NaN）と反復・発散の記録."""
    B, ts, us = plan["B"], plan["ts"], plan["us"]
    N = int(n_steps or plan["N"])
    T = lambda a: torch.as_tensor(np.asarray(a, float), dtype=torch.float64)
    k, m, x2_off, ybound = T(plan["k"])[:, None], T(plan["m"])[:, None], T(plan["x2_off"])[:, None], T(plan["ybound"])[:, None]
    F = T(plan["F"])
    n_lag = int(getattr(sim, "n_lag", 0))
    z0 = torch.zeros(B, 1, dtype=torch.float64)
    t0 = time.time()
    s = sim.init(torch.zeros(B, n_lag, 1, dtype=torch.float64), torch.zeros(B, n_lag, 1, dtype=torch.float64))
    for _ in range(settle):
        s = sim.step(s, z0, z0)
    y = sim.output(s, z0)[:, :1].clone()
    t_settle = time.time() - t0
    y0 = y.clone()
    x2 = y + x2_off; v2 = torch.zeros_like(y); fk = k * (x2 - y); f_km1 = fk.clone()
    S = -(1 + k * ts**2 / (4 * m))                               # ∂(残差)/∂f_{k+1}（モデルの直達を除いた値）。割線で更新して持ち回る
    alive = torch.ones(B, 1, dtype=torch.bool); dead = torch.zeros_like(alive); ifail = torch.zeros_like(alive)
    stop_step = torch.full((B, 1), -1, dtype=torch.long)
    nan = float("nan")
    Y, X2, V2, FP = (torch.full((B, N + 1), nan, dtype=torch.float64) for _ in range(4))
    Y[:, 0], X2[:, 0], V2[:, 0], FP[:, 0] = y[:, 0], x2[:, 0], v2[:, 0], fk[:, 0]
    it_sum = torch.zeros(B, 1, dtype=torch.float64); it_max = torch.zeros_like(it_sum)
    res_max = torch.zeros_like(it_sum); n_loose = torch.zeros_like(it_sum)
    n_evals = 0; tolF = tol * us
    t1 = time.time()
    for kk in range(N):
        Fbar = 0.5 * (F[:, kk:kk + 1] + F[:, kk + 1:kk + 2])
        f1 = (2 * fk - f_km1) if solver == "secant" else fk.clone()   # 予測子：直線の外挿（reconnect は f_k）
        f1 = torch.where(alive, f1, z0); fin_k = torch.where(alive, fk, z0)
        done = ~alive; cnt = torch.zeros_like(it_sum)
        fprev = gprev = None
        lo = torch.full_like(f1, -float("inf")); hi = torch.full_like(f1, float("inf"))   # g(lo) > 0 > g(hi)（g は f について減る）
        for it in range(iters):
            s1 = sim.step(sim.clone(s), fin_k, f1)              # 同じ s からやり直すので写しを渡す（Sim の決まり。状態を書き換える step でも安全）
            y1 = sim.output(s1, f1)[:, :1]
            v21 = v2 + ts / m * (Fbar - 0.5 * (fin_k + f1)); x21 = x2 + 0.5 * ts * (v2 + v21)
            g = k * (x21 - y1) - f1                              # f_{k+1} の自己無撞着の残差 [N]
            n_evals += 1
            cnt = cnt + (~done).double()
            fin = torch.isfinite(g)
            conv = (g.abs() <= tolF) | ~alive | ~fin
            done = done | conv
            if bool(conv.all()) or it == iters - 1:
                break
            if solver == "secant":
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
                both = torch.isfinite(lo) & torch.isfinite(hi)       # 根を挟んだら，外に出る一歩は二分に替える
                f_new = torch.where(both & ((f_new <= lo) | (f_new >= hi)), 0.5 * (lo + hi), f_new)
                only_lo = torch.isfinite(lo) & ~both; only_hi = torch.isfinite(hi) & ~both
                f_new = torch.where(only_lo & (f_new <= lo), lo + step.abs(), f_new)
                f_new = torch.where(only_hi & (f_new >= hi), hi - step.abs(), f_new)
            else:                                                # reconnect と同じ不動点の一歩
                f_new = f1 + g
            f1 = torch.where(conv, f1, f_new)
        r = torch.where(alive & fin, g.abs() / us, torch.zeros_like(g))
        res_max = torch.maximum(res_max, r); n_loose = n_loose + (alive & (r > TOL_KEEP)).double()
        it_sum = it_sum + cnt; it_max = torch.maximum(it_max, cnt)
        bad = alive & (~torch.isfinite(y1) | ~torch.isfinite(x21) | (y1.abs() > ybound) | (x21.abs() > ybound))
        ifl = alive & ~bad & (r > TOL_FAIL)
        stop_step = torch.where((bad | ifl) & (stop_step < 0), torch.full_like(stop_step, kk + 1), stop_step)
        dead |= bad; ifail |= ifl; alive = alive & ~bad & ~ifl
        s = s1
        f_km1 = torch.where(alive, fk, z0)
        x2 = torch.where(alive, x21, z0); v2 = torch.where(alive, v21, z0); fk = torch.where(alive, f1, z0)
        Y[:, kk + 1] = torch.where(alive, y1, torch.full_like(y1, nan))[:, 0]
        X2[:, kk + 1] = torch.where(alive, x21, torch.full_like(y1, nan))[:, 0]
        V2[:, kk + 1] = torch.where(alive, v21, torch.full_like(y1, nan))[:, 0]
        FP[:, kk + 1] = torch.where(alive, f1, torch.full_like(y1, nan))[:, 0]
        if log and (kk + 1) % 2000 == 0:
            log(f"  {kk + 1}/{N} 標本，{time.time() - t1:.0f} s，step の回数 {n_evals}（標本あたり {n_evals / (kk + 1):.2f}），生きている行 {int(alive.sum())}/{B}")
    npy = lambda t: t.numpy()[:, 0]
    return {"y": Y.numpy(), "x2": X2.numpy(), "v2": V2.numpy(), "f": FP.numpy(), "y0": npy(y0),
            "diverged": npy(dead), "iter_fail": npy(ifail), "stop_step": npy(stop_step),
            "iter_mean": npy(it_sum) / N, "iter_max": npy(it_max), "resid_max": npy(res_max), "n_loose": npy(n_loose),
            "n_evals": n_evals, "evals_per_sample": n_evals / N, "t_settle": t_settle, "t_couple": time.time() - t1}


# ---------------------------------------------------------------------------------------------------------------- 指標
def rested(d):
    """check_memory_baselines.rested と同じ（残る振動が max(真の 3 倍, 1 µm) 以下，漂いの大きさが max(真の漂いの 3 倍, 1 µm) 以下）."""
    return bool(d["finite"] and d["rest_std_y"] <= max(3 * d["rest_std_y_true"], 1e-6) and abs(d["drift_y"]) <= max(3 * abs(d["drift_y_true"]), 1e-6))


def row_metrics(Ym, Xm, Vm, Yt, Xt, Vt, k, m, n, tail=C.STOP_TAIL, cont=None):
    """1 行の指標（冒頭の説明）。cont = (y, x2) 連続時間でつないだ真の系（あれば *_cont も）."""
    sl = slice(0, n + 1)
    ym, xm, vm, yt, xt, vt = Ym[sl], Xm[sl], Vm[sl], Yt[sl], Xt[sl], Vt[sl]
    fin = bool(np.isfinite(ym).all() and np.isfinite(xm).all())
    d = {"finite": fin}
    if not fin:
        return d
    ex, ey = xm - xt, ym - yt
    amax = lambda a: float(np.max(np.abs(a)))
    d.update(rel_rms_x2=C.rms(ex) / C.rms(xt), rel_rms_y=C.rms(ey) / C.rms(yt), peak_err_x2=amax(ex) / amax(xt),
             peak_err_y=amax(ey) / amax(yt), peak_ratio_x2=amax(xm) / amax(xt), rms_x2_true=C.rms(xt), rms_y_true=C.rms(yt))
    T = lambda a: a[-tail:]
    d["final_y"], d["final_y_true"] = float(T(ym).mean()), float(T(yt).mean())
    d["final_x2"], d["final_x2_true"] = float(T(xm).mean()), float(T(xt).mean())
    d["final_err_y_rel"] = (d["final_y"] - d["final_y_true"]) / d["rms_y_true"]
    d["final_err_x2_rel"] = (d["final_x2"] - d["final_x2_true"]) / d["rms_x2_true"]
    d["residual_ratio"] = d["final_y"] / d["final_y_true"] if d["final_y_true"] != 0 else float("nan")
    d["rest_std_y"], d["rest_std_y_true"] = float(T(ym).std()), float(T(yt).std())
    h = tail // 2
    d["drift_y"] = float(ym[-h:].mean() - ym[-tail:-h].mean()); d["drift_y_true"] = float(yt[-h:].mean() - yt[-tail:-h].mean())
    d["rested"] = rested(d)
    Em, Et = 0.5 * m * vm**2 + 0.5 * k * (xm - ym)**2, 0.5 * m * vt**2 + 0.5 * k * (xt - yt)**2
    q = max(len(Et) // 4, 1)
    d.update(energy_rel_rms=C.rms(Em - Et) / C.rms(Et), energy_max_ratio=float(Em.max() / Et.max()),
             energy_tail=float(Em[-q:].mean() / Et.max()), energy_tail_true=float(Et[-q:].mean() / Et.max()))
    if cont is not None:
        yc, xc = cont[0][sl], cont[1][sl]
        d["rel_rms_x2_cont"] = C.rms(xm - xc) / C.rms(xc)
        d["x2_rmse_over_peak_cont"] = C.rms(xm - xc) / amax(xc)
        fc = float(T(yc).mean())
        d["residual_ratio_cont"] = d["final_y"] / fc if fc != 0 else float("nan")
    return d


def group_summary(rows, mets, extra):
    """組ごとの要約：行の値の中央値・最大，発散・反復の失敗の数（pulse は残留変位の比と静止の数も）."""
    out = {}
    for g in GROUPS:
        idx = [i for i, r in enumerate(rows) if r["group"] == g]
        if not idx:
            continue
        ok = [i for i in idx if mets[i]["finite"] and not extra["diverged"][i] and not extra["iter_fail"][i]]
        e = {"n_rows": len(idx), "n_ok": len(ok), "n_diverged": int(sum(bool(extra["diverged"][i]) for i in idx)),
             "n_iter_fail": int(sum(bool(extra["iter_fail"][i]) for i in idx))}
        for key in ("rel_rms_x2", "rel_rms_y", "peak_err_x2", "energy_rel_rms", "final_err_y_rel", "rel_rms_x2_cont"):
            v = [abs(mets[i][key]) for i in ok if key in mets[i]]
            if v:
                e[f"{key}_median"], e[f"{key}_max"] = float(np.median(v)), float(np.max(v))
        e["energy_tail_max"] = max((mets[i]["energy_tail"] for i in ok), default=None)
        if g == "pulse":
            rr = [mets[i]["residual_ratio"] for i in ok]
            e["residual_ratio_median"] = float(np.median(rr)) if rr else None
            e["residual_ratio_range"] = [float(np.min(rr)), float(np.max(rr))] if rr else None
            e["n_rested"] = int(sum(mets[i]["rested"] for i in ok))
        out[g] = e
    return out


# ---------------------------------------------------------------------------------------------------------------- 参照解
def ref_paths(root: Path, data: str, st):
    key = C.design_key({"design": design(), "stats": {k: st[k] for k in ("us", "ys", "ts")}, "params": st.get("params")})
    d = root / data
    return d / f"closed_ref_{key}.npz", d / f"closed_ref_{key}.json", key


def build_ref(data: str, npz: Path, log=C.say):
    """真の系の参照解：外力の大きさの較正 → 標本でつないだ真の系（小刻み 80 と 20）→ 連続時間でつないだ真の系（20 と 40）."""
    st = C.data_stats(data)
    if "params" not in st:
        raise ValueError(f"{data} は Bouc–Wen 系のデータではない")
    P, ts = st["params"], st["ts"]
    rows = build_rows(st)
    amps = initial_amps(st, rows)
    t0 = time.time()
    # 外力の大きさの較正（forced。加振の区間のポートの力の RMS = 水準 × σ_u）
    fi = [i for i, r in enumerate(rows) if r["group"] in ("forced", "forced_k3")]
    sub = [rows[i] for i in fi]
    target = np.array([r["A"] for r in sub])
    cal = []
    for it in range(CAL_MAX):
        p = make_plan(st, sub, amps[fi])
        tr = couple(C.BoucWenTruth(P, ts, N_SUB_CHECK), p, settle=0, n_steps=N_MS)
        ratio = np.sqrt(np.mean(tr["f"][:, :N_MS + 1]**2, 1)) / st["us"] / target
        cal.append({"iter": it, "amps_N": amps[fi].tolist(), "port_rms_over_target": ratio.tolist()})
        log(f"較正 {it}：ポートの力の RMS / 目標 = {ratio.min():.4f}〜{ratio.max():.4f}（{time.time() - t0:.0f} s）")
        if np.all(np.abs(ratio - 1) < CAL_TOL):
            break
        amps[fi] = amps[fi] / ratio
    plan = make_plan(st, rows, amps)
    refs = {}
    for ns in (N_SUB_REF, N_SUB_CHECK):
        refs[ns] = couple(C.BoucWenTruth(P, ts, ns), plan, settle=0)
        log(f"標本でつないだ真の系（小刻み {ns}）：{refs[ns]['t_couple']:.0f} s，step の回数 {refs[ns]['evals_per_sample']:.2f}/標本，"
            f"反復の残差の最大 {refs[ns]['resid_max'].max():.1e} σ_u")
    cont = {}
    for ns in N_SUB_CONT:
        base = base_grid(ts, 2 * ns, plan["N"])
        kind, A = plan["kind"], plan["amps"]
        t1 = time.time()
        cont[ns] = C.rk4_coupled(P, ts, ns, plan["N"], plan["k"], plan["m"], plan["x2_off"], lambda i: A * base[kind, i])
        log(f"連続時間でつないだ真の系（小刻み {ns}）：{time.time() - t1:.0f} s")
    R, Rc, Rc2, R20 = refs[N_SUB_REF], cont[N_SUB_CONT[-1]], cont[N_SUB_CONT[0]], refs[N_SUB_CHECK]
    checks = []
    for i, r in enumerate(rows):
        a = row_metrics(R20["y"][i], R20["x2"][i], R20["v2"][i], R["y"][i], R["x2"][i], R["v2"][i], r["k"], r["m"], r["n"])
        b = row_metrics(Rc2[0][i], Rc2[1][i], Rc2[2][i], Rc[0][i], Rc[1][i], Rc[2][i], r["k"], r["m"], r["n"])
        c = row_metrics(R["y"][i], R["x2"][i], R["v2"][i], Rc[0][i], Rc[1][i], Rc[2][i], r["k"], r["m"], r["n"])
        fr = R["f"][i, :r["n"] + 1]
        checks.append({**{kk: r[kk] for kk in ("group", "k2", "m2", "A", "n", "k", "m")}, "amp_N": float(amps[i]),
                       "truth_sub20_vs_sub80": {kk: a[kk] for kk in ("rel_rms_x2", "rel_rms_y", "peak_err_x2", "energy_rel_rms", "final_err_y_rel")},
                       "cont_sub20_vs_sub40": {kk: b[kk] for kk in ("rel_rms_x2", "rel_rms_y", "peak_err_x2")},
                       "sample_coupled_vs_cont": {kk: c[kk] for kk in ("rel_rms_x2", "rel_rms_y", "peak_err_x2", "energy_rel_rms", "final_err_y_rel", "residual_ratio")},
                       "true_port_force_rms_over_us": float(np.sqrt(np.mean(fr**2)) / st["us"]),
                       "true_port_force_peak_over_train_max": float(np.abs(fr).max() / st["u_absmax"]),
                       "true_y_peak_over_train_max": float(np.abs(R["y"][i, :r["n"] + 1]).max() / st.get("y_true_absmax", np.nan)),
                       "true_residual_m": a["final_y_true"], "true_rest_std_m": a["rest_std_y_true"]})
    worst = lambda grp, part, key: max(abs(c[part][key]) for c in checks if c["group"] in grp)
    summary = {}
    for grp in GROUPS:
        summary[grp] = {"truth_sub20_vs_sub80_rel_rms_x2_max": worst((grp,), "truth_sub20_vs_sub80", "rel_rms_x2"),
                        "truth_sub20_vs_sub80_peak_err_x2_max": worst((grp,), "truth_sub20_vs_sub80", "peak_err_x2"),
                        "cont_sub20_vs_sub40_rel_rms_x2_max": worst((grp,), "cont_sub20_vs_sub40", "rel_rms_x2"),
                        "sample_coupled_vs_cont_rel_rms_x2_max": worst((grp,), "sample_coupled_vs_cont", "rel_rms_x2"),
                        "sample_coupled_vs_cont_rel_rms_x2_median": float(np.median([abs(c["sample_coupled_vs_cont"]["rel_rms_x2"]) for c in checks if c["group"] == grp]))}
    meta = {"data": data, "design": design(), "stats": st, "rows": rows, "amps_N": amps.tolist(), "calibration": cal, "checks": checks,
            "summary": summary, "iterations": {str(ns): {"evals_per_sample": refs[ns]["evals_per_sample"], "resid_max": float(refs[ns]["resid_max"].max())} for ns in refs},
            "reference": f"標本でつないだ真の系（BoucWenTruth，小刻み {N_SUB_REF}）", "time_s": time.time() - t0}
    np.savez(npz.with_suffix(".tmp.npz"), y=R["y"], x2=R["x2"], v2=R["v2"], f=R["f"], y_cont=Rc[0], x2_cont=Rc[1], v2_cont=Rc[2],
             F=plan["F"], amps=amps)
    C.dump(npz.with_suffix(".json"), meta)
    npz.with_suffix(".tmp.npz").replace(npz)
    for grp, s in summary.items():
        log(f"{grp}：真の系どうし（小刻み 20 対 80）の rel_rms_x2 の最大 {s['truth_sub20_vs_sub80_rel_rms_x2_max']:.2e}，"
            f"連続どうし（20 対 40）{s['cont_sub20_vs_sub40_rel_rms_x2_max']:.2e}，標本でつなぐ − 連続の rel_rms_x2 中央値 "
            f"{s['sample_coupled_vs_cont_rel_rms_x2_median']:.2e}・最大 {s['sample_coupled_vs_cont_rel_rms_x2_max']:.2e}")


def load_ref(root: Path, data: str, log=C.say):
    st = C.data_stats(data)
    npz, js, key = ref_paths(root, data, st)
    C.cached(npz, lambda p: build_ref(data, p, log))
    z = np.load(npz)
    return st, json.loads(js.read_text()), {k: z[k] for k in z.files}, key, npz


# ---------------------------------------------------------------------------------------------------------------- 評価
def evaluate(run: Path, out_dir=None, ref_dir=None, force=False, groups=GROUPS, solver="secant", settle=SETTLE, save_traj=False, log=C.say):
    run = Path(run)
    dst = C.out_file(run, out_dir, "e58_closed.json")
    if dst.exists() and not force:
        return dst, "skip"
    info = C.run_info(run)
    if info["failed"]:
        C.dump(dst, {"run": str(run), "failed": info["failed"]}); return dst, "failed run"
    t0 = time.time()
    st, meta, ref, key, npz = load_ref(C.ref_root(run, out_dir, ref_dir), info["data"], log)
    t_ref = time.time() - t0
    rows_all = meta["rows"]
    sel = [i for i, r in enumerate(rows_all) if r["group"] in groups]
    rows = [rows_all[i] for i in sel]
    sim = load_sim(run)
    if int(getattr(sim, "n_u", 1)) != 1:
        raise ValueError("力の入力が 1 つのモデルだけに対応")
    plan = make_plan(st, rows, np.asarray(meta["amps_N"])[sel])
    peak = np.array([max(np.nanmax(np.abs(ref["y"][i, :r["n"] + 1])), np.nanmax(np.abs(ref["x2"][i, :r["n"] + 1])), st["ys"])
                     for i, r in zip(sel, rows)])
    plan["ybound"] = DEAD * peak
    t1 = time.time()
    tr = couple(sim, plan, settle=settle, solver=solver, log=log)
    t_model = time.time() - t1
    mets = []
    for j, (i, r) in enumerate(zip(sel, rows)):
        d = row_metrics(tr["y"][j], tr["x2"][j], tr["v2"][j], ref["y"][i], ref["x2"][i], ref["v2"][i], r["k"], r["m"], r["n"],
                        cont=(ref["y_cont"][i], ref["x2_cont"][i]))
        stop = int(tr["stop_step"][j])
        d.update({kk: r[kk] for kk in ("group", "k2", "m2", "A", "n")}, amp_N=float(plan["amps"][j]),
                 diverged=bool(tr["diverged"][j]) and 0 < stop <= r["n"], iter_fail=bool(tr["iter_fail"][j]) and 0 < stop <= r["n"],
                 stop_step=stop, iter_mean=float(tr["iter_mean"][j]), iter_max=int(tr["iter_max"][j]),
                 resid_max=float(tr["resid_max"][j]), n_loose=int(tr["n_loose"][j]))
        mets.append(d)
    extra = {"diverged": [m_["diverged"] for m_ in mets], "iter_fail": [m_["iter_fail"] for m_ in mets]}
    out = {"run": str(run), "data": info["data"], "model": info["model"], "sim": type(sim).__name__, "ref_key": key, "ref_file": str(npz),
           "settle": settle, "solver": solver, "tol_over_us": TOL, "y0_m": float(tr["y0"][0]),
           "coupling": {"n_evals": tr["n_evals"], "evals_per_sample": tr["evals_per_sample"]},
           "groups": group_summary(rows, mets, extra), "rows": mets,
           "time_s": {"ref": t_ref, "settle": tr["t_settle"], "couple": tr["t_couple"], "model_total": t_model, "total": time.time() - t0}}
    C.dump(dst, out)
    if save_traj:
        np.savez_compressed(dst.with_name("e58_closed_traj.npz"), y=tr["y"].astype(np.float32), x2=tr["x2"].astype(np.float32),
                            groups=np.array([r["group"] for r in rows]))
    g = out["groups"]
    msg = "，".join(f"{k}: {v.get('rel_rms_x2_median', float('nan')):.3g}（発散 {v['n_diverged']}）" for k, v in g.items())
    return dst, f"{out['time_s']['total']:.0f} s（step {tr['evals_per_sample']:.2f}/標本），rel_rms_x2 の中央値 {msg}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*", help="run のフォルダ（glob 可）")
    ap.add_argument("--prepare", nargs="*", default=None, help="参照解だけ作るデータの名前")
    ap.add_argument("--out-dir", default=None, help="結果の置き場の根（<data>/<条件>/<seed>/ をまねる）。省けば run のフォルダ")
    ap.add_argument("--ref-dir", default=None, help="参照解の置き場（省けば <out-dir>/_e58_ref か runs/_e58_ref）")
    ap.add_argument("--groups", nargs="+", default=list(GROUPS), choices=GROUPS)
    ap.add_argument("--solver", default="secant", choices=["secant", "fixed"])
    ap.add_argument("--settle", type=int, default=SETTLE)
    ap.add_argument("--save-traj", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    C.set_threads()
    if a.prepare:
        root = Path(a.ref_dir or a.out_dir and Path(a.out_dir) / "_e58_ref" or ROOT / "runs" / "_e58_ref")
        for d in a.prepare:
            st, meta, _, key, npz = load_ref(root, d)
            print(d, "->", npz, f"{meta['time_s']:.0f} s", flush=True)
        return
    runs = []
    for p in a.runs:
        runs += [Path(h) for h in (sorted(glob.glob(p)) or [p]) if (Path(h) / "result.json").exists()]
    for r in runs:
        try:
            dst, msg = evaluate(r, a.out_dir, a.ref_dir, a.force, tuple(a.groups), a.solver, a.settle, a.save_traj)
            print(r, "->", dst, msg, flush=True)
        except Exception as e:                                  # 1 本の失敗で残りを止めない
            import traceback
            traceback.print_exc()
            print(r, "FAILED", type(e).__name__, str(e)[:300], flush=True)


if __name__ == "__main__":
    main()
