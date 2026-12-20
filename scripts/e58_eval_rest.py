#!/usr/bin/env python3
"""E58：荷重 → 除荷 → 静止の試験（モデル単体，構造なし）を，モデルによらない入口（oscsysid.simiface の Sim）だけを通して回す（11-17）.

  python scripts/e58_eval_rest.py <run> [<run> ...] [--out-dir D] [--ref-dir R] [--holds 8192 65536]
  python scripts/e58_eval_rest.py --prepare <data> [...] [--ref-dir R]          # 真の系の参照解だけ作る
  結果：<run>/e58_rest.json（--out-dir なら D/<data>/<条件>/<seed>/e58_rest.json）

手順（論文の記憶の試験＝scripts/check_memory_baselines.py の「単体」と同じ。boucwen_mem_v1 のほか Bouc–Wen 系のどのデータでも回せる）
  始め方：物理の 0 の履歴（u = 0 N，y = 0 m）で sim.init，入力 0 で 2000 標本落ち着かせる（その出力が y_rest）。
  荷重：F(t) = A σ_u s(t)，A ∈ {2, 4}（σ_u は学習データの力の標準偏差）。s は sin² で 750 標本かけて 0 → 1，375 標本 1，cos² で 750 標本かけて
    1 → 0，そのあと 6144 標本 0（計 8019 標本）。モデルには標本の値 F_k を入れ（step(s, F_k, F_{k+1})，出力 y_{k+1} = output(s, F_{k+1})），
    y_0 は荷重の前の出力。
  保持（--holds）：そのあと入力 0 をさらに h 標本続け，その時刻までの 2048 標本で残留変位を測る（e55_bw_hold.py と同じ窓）。既定は
    8192 標本（学習の 1 記録の長さ）だけ（計算の大半は標本の数で決まるので軽くしてある。--holds 8192 65536 などで延ばせる）。
真の系（正解）：データのパラメータの Bouc–Wen（scripts/boucwen_sim.py の式）に連続の F(t) を直接かけ，静止（0）から RK4（1 標本 40 個の
  小刻み）で解いた標本の時刻の値（間引きのフィルタなし）。確かめ（<ref-dir>/<data>/rest_ref_<鍵>.json）：小刻み 20 との差，
  DOP853（rtol 1e-10，最大の刻み Ts/16。check_memory_baselines.reference_alone と同じ設定。scipy がなければ飛ばす。serverA の venv には
  ないので，boucwen_mem_v1 では既存の memory_test_M/reference_baselines.npz の alone_y と比べ，ピークの 2e-8 以内で一致した（11-17）），
  入力 0 をさらに 8192 標本続けたときの
  真の残留変位の動き（真の系は静止すれば残留変位が動かないので，保持の正解は REST の終わりの値）。
測る値（振幅ごと。長さは m）
  residual, residual_true, residual_ratio：最後の 2048 標本の y の平均（残留変位）と，その比（予測 / 真）。論文の Residual ratio
  rest_std, rest_std_true：その標準偏差（残る振動）。drift, drift_true：最後の 1024 標本の平均 − その前の 1024 標本の平均
  rested：check_memory_baselines.rested と同じ（有限で，残る振動 ≤ max(真の 3 倍, 1 µm)，|漂い| ≤ max(|真の漂い| の 3 倍, 1 µm)）
  rmse, rel_rmse：荷重の全区間の y の RMS 誤差，それ / 真の y の RMS。peak, peak_true：|y| の最大。y_rest：荷重の前の出力
  hold[h]：residual（その時刻までの 2048 標本の平均），std，ratio_true = residual / residual_true，change_rel = (residual − R₀) / residual_true
    （R₀ は REST の終わりの残留変位。保持の間の漂い），frac = (residual − y_rest)/(R₀ − y_rest)（e55_bw_hold の「残り」）
  hold_change_rel_max：保持のすべての時刻での |change_rel| の最大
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
from oscsysid.simiface import load_sim  # noqa: E402

AMPS, RAMP, HOLD, REST, SETTLE = (2.0, 4.0), 750, 375, 6144, 2000
N_STEPS = 2 * RAMP + HOLD + REST
HOLDS = (8192,)
N_SUB_REF, N_SUB_CHECK, TRUE_HOLD = 40, 20, 8192
TAIL = C.STOP_TAIL


def design():
    return {"AMPS": AMPS, "RAMP": RAMP, "HOLD": HOLD, "REST": REST, "N_SUB_REF": N_SUB_REF, "version": 1}


def dop853_alone(P, F, ts, n_steps):
    """check_memory_baselines.reference_alone と同じ設定（DOP853，rtol 1e-10，最大の刻み ts/16）を，データのパラメータで."""
    from scipy.integrate import solve_ivp

    def rhs(t, s):
        y, v, z = s
        return (v, (F(t) - P["c"] * v - P["k"] * y - z) / P["m"],
                P["alpha"] * v - P["beta"] * (P["gamma"] * abs(v) * z + P["delta"] * v * abs(z)))
    r = solve_ivp(rhs, (0.0, n_steps * ts), [0.0, 0.0, 0.0], method="DOP853", t_eval=np.arange(n_steps + 1) * ts, rtol=1e-10,
                  atol=[1e-11, 1e-9, 1e-8], max_step=ts / 16)
    if not r.success:
        raise RuntimeError(r.message)
    return r.y[0]


def build_ref(data, npz: Path, log=C.say):
    st = C.data_stats(data)
    if "params" not in st:
        raise ValueError(f"{data} は Bouc–Wen 系のデータではない")
    P, ts, us = st["params"], st["ts"], st["us"]
    A = np.array(AMPS) * us
    t0 = time.time()

    def fine(ns, n):
        shp = C.pulse_shape(np.arange(n * 2 * ns + 1) * ts / (2 * ns), ts, RAMP, HOLD)
        return lambda i: A * shp[i]
    y = C.rk4_alone(P, ts, N_SUB_REF, N_STEPS, fine(N_SUB_REF, N_STEPS), len(A))
    yc = C.rk4_alone(P, ts, N_SUB_CHECK, N_STEPS + TRUE_HOLD, fine(N_SUB_CHECK, N_STEPS + TRUE_HOLD), len(A))
    log(f"真の系（RK4）：{time.time() - t0:.0f} s")
    checks = []
    tr, th = RAMP * ts, HOLD * ts

    def shape1(t):                                              # C.pulse_shape のスカラー版（常微分方程式の右辺用）
        if t < 0 or t >= 2 * tr + th:
            return 0.0
        if t < tr:
            return math.sin(0.5 * math.pi * t / tr)**2
        return 1.0 if t < tr + th else math.cos(0.5 * math.pi * (t - tr - th) / tr)**2
    try:                                                        # scipy の無い環境（serverA の venv）では DOP853 との照合を飛ばす
        import scipy  # noqa: F401
        has_scipy = True
    except ImportError:
        has_scipy = False
    for i, a in enumerate(AMPS):
        pk = float(np.abs(y[i]).max())
        R0 = float(y[i, -TAIL:].mean())
        c = {"A": a, "residual_true_m": R0, "rest_std_true_m": float(y[i, -TAIL:].std()), "peak_true_m": pk,
             "rk4_sub20_vs_sub40_max_over_peak": float(np.abs(yc[i, :N_STEPS + 1] - y[i]).max() / pk),
             "rk4_vs_dop853_max_over_peak": None, "rk4_vs_dop853_residual_rel": None,
             "true_hold_change_rel_8192": float((yc[i, -TAIL:].mean() - yc[i, N_STEPS + 1 - TAIL:N_STEPS + 1].mean()) / R0)}
        if has_scipy:
            yd = dop853_alone(P, lambda t, a=a: a * us * shape1(t), ts, N_STEPS)
            c["rk4_vs_dop853_max_over_peak"] = float(np.abs(yd - y[i]).max() / pk)
            c["rk4_vs_dop853_residual_rel"] = float(abs(yd[-TAIL:].mean() - R0) / abs(R0))
        checks.append(c)
        log(f"A = {a}：残留変位 {R0 * 1e6:+.3f} µm，残る振動 {c['rest_std_true_m'] * 1e6:.2g} µm，小刻み 20 対 40 "
            f"{c['rk4_sub20_vs_sub40_max_over_peak']:.1e}，RK4 対 DOP853 {c['rk4_vs_dop853_max_over_peak']}，"
            f"入力 0 で 8192 標本保ったときの真の残留変位の変化 {c['true_hold_change_rel_8192']:.1e}")
    meta = {"data": data, "design": design(), "stats": st, "checks": checks, "time_s": time.time() - t0,
            "reference": f"真の系に連続の F(t) を直接かけた RK4（1 標本 {N_SUB_REF} 個の小刻み），標本の時刻の値"}
    np.savez(npz.with_suffix(".tmp.npz"), y=y, amps_N=A)
    C.dump(npz.with_suffix(".json"), meta)
    npz.with_suffix(".tmp.npz").replace(npz)


def load_ref(root: Path, data: str, log=C.say):
    st = C.data_stats(data)
    key = C.design_key({"design": design(), "stats": {k: st[k] for k in ("us", "ts")}, "params": st.get("params")})
    npz = root / data / f"rest_ref_{key}.npz"
    C.cached(npz, lambda p: build_ref(data, p, log))
    return st, json.loads(npz.with_suffix(".json").read_text()), np.load(npz)["y"], key, npz


@torch.no_grad()
def evaluate(run: Path, out_dir=None, ref_dir=None, force=False, holds=HOLDS, settle=SETTLE, log=C.say):
    run = Path(run)
    dst = C.out_file(run, out_dir, "e58_rest.json")
    if dst.exists() and not force:
        return dst, "skip"
    info = C.run_info(run)
    if info["failed"]:
        C.dump(dst, {"run": str(run), "failed": info["failed"]}); return dst, "failed run"
    t0 = time.time()
    st, meta, ytrue, key, npz = load_ref(C.ref_root(run, out_dir, ref_dir), info["data"], log)
    t_ref = time.time() - t0
    sim = load_sim(run)
    B, ts, us, n_lag = len(AMPS), st["ts"], st["us"], int(getattr(sim, "n_lag", 0))
    f64 = torch.float64
    z0 = torch.zeros(B, 1, dtype=f64)
    t1 = time.time()
    s = sim.init(torch.zeros(B, n_lag, 1, dtype=f64), torch.zeros(B, n_lag, 1, dtype=f64))
    for _ in range(settle):
        s = sim.step(s, z0, z0)
    y_rest = sim.output(s, z0)[:, 0].numpy().copy()
    F = torch.as_tensor(np.array(AMPS)[:, None] * us * C.pulse_shape(np.arange(N_STEPS + 1) * ts, ts, RAMP, HOLD), dtype=f64)
    Y = torch.empty(B, N_STEPS + 1, dtype=f64)
    Y[:, 0] = sim.output(s, F[:, :1])[:, 0]
    for k in range(N_STEPS):
        s = sim.step(s, F[:, k:k + 1], F[:, k + 1:k + 2])
        Y[:, k + 1] = sim.output(s, F[:, k + 1:k + 2])[:, 0]
    Y = Y.numpy()
    t_load = time.time() - t1
    # 保持：入力 0 を続け，各時刻までの 2048 標本の平均と標準偏差
    hold_res = {}
    hs = sorted(set(int(h) for h in holds if h > 0))
    t2 = time.time()
    if hs:
        buf = np.empty((TAIL, B)); buf[:] = Y[:, -TAIL:].T; pos = 0
        k = 0
        for h in hs:
            while k < h:
                s = sim.step(s, z0, z0)
                buf[pos] = sim.output(s, z0)[:, 0].numpy(); pos = (pos + 1) % TAIL; k += 1
            hold_res[h] = (buf.mean(0).copy(), buf.std(0).copy())
    t_hold = time.time() - t2
    rows = []
    for i, a in enumerate(AMPS):
        y, yt = Y[i], ytrue[i]
        fin = bool(np.isfinite(y).all())
        R0, Rt = float(y[-TAIL:].mean()), float(yt[-TAIL:].mean())
        h2 = TAIL // 2
        d = {"A": a, "amp_N": a * us, "finite": fin, "y_rest": float(y_rest[i]), "residual": R0, "residual_true": Rt,
             "residual_ratio": R0 / Rt, "rest_std": float(y[-TAIL:].std()), "rest_std_true": float(yt[-TAIL:].std()),
             "drift": float(y[-h2:].mean() - y[-TAIL:-h2].mean()), "drift_true": float(yt[-h2:].mean() - yt[-TAIL:-h2].mean()),
             "rmse": C.rms(y - yt), "peak": float(np.abs(y).max()) if fin else float("inf"), "peak_true": float(np.abs(yt).max())}
        d["rel_rmse"] = d["rmse"] / C.rms(yt)
        d["rested"] = bool(fin and d["rest_std"] <= max(3 * d["rest_std_true"], 1e-6) and abs(d["drift"]) <= max(3 * abs(d["drift_true"]), 1e-6))
        d["hold"] = {}
        for h, (mu, sd) in hold_res.items():
            R = float(mu[i])
            d["hold"][str(h)] = {"residual": R, "std": float(sd[i]), "ratio_true": R / Rt, "change_rel": (R - R0) / Rt,
                                 "frac": (R - d["y_rest"]) / (R0 - d["y_rest"]) if R0 != d["y_rest"] else float("nan")}
        d["hold_change_rel_max"] = max((abs(v["change_rel"]) for v in d["hold"].values()), default=None)
        rows.append(d)
    out = {"run": str(run), "data": info["data"], "model": info["model"], "sim": type(sim).__name__, "ref_key": key, "ref_file": str(npz),
           "settle": settle, "holds": hs, "rows": rows,
           "summary": {"residual_ratio": [r["residual_ratio"] for r in rows], "n_rested": sum(r["rested"] for r in rows),
                       "hold_change_rel_max": max((r["hold_change_rel_max"] or 0.0) for r in rows) if hs else None},
           "time_s": {"ref": t_ref, "load": t_load, "hold": t_hold, "total": time.time() - t0}}
    C.dump(dst, out)
    return dst, (f"{out['time_s']['total']:.0f} s，残留変位の比 {[round(r['residual_ratio'], 3) for r in rows]}，静止 {out['summary']['n_rested']}/{B}，"
                 f"保持の変化の最大 {out['summary']['hold_change_rel_max']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*", help="run のフォルダ（glob 可）")
    ap.add_argument("--prepare", nargs="*", default=None, help="参照解だけ作るデータの名前")
    ap.add_argument("--out-dir", default=None, help="結果の置き場の根（<data>/<条件>/<seed>/ をまねる）。省けば run のフォルダ")
    ap.add_argument("--ref-dir", default=None, help="参照解の置き場（省けば <out-dir>/_e58_ref か runs/_e58_ref）")
    ap.add_argument("--holds", type=int, nargs="*", default=list(HOLDS), help="除荷のあと入力 0 を続ける標本の数（測る時刻）。0 個なら保持しない")
    ap.add_argument("--settle", type=int, default=SETTLE)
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
            dst, msg = evaluate(r, a.out_dir, a.ref_dir, a.force, a.holds, a.settle)
            print(r, "->", dst, msg, flush=True)
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(r, "FAILED", type(e).__name__, str(e)[:300], flush=True)


if __name__ == "__main__":
    main()
