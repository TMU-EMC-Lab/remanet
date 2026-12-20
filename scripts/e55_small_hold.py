#!/usr/bin/env python3
"""E55 課題 M の追加（11-06）：止めたあと，小さな揺れを入れ続けたときに力（変位）の残りがどうなるかを測る（評価だけ）.

「厳密に入力 0 でしか保持しないのか」を確かめる。入力 0 の行も同じ計算の中で比べる。

  python scripts/e55_small_hold.py mr --key 緩和なし --cond <条件> --seed 0 --roots <runs の根 ...> --out <dir> [--compile]
  python scripts/e55_small_hold.py bw --run <run のフォルダ> --ref <memory_test/reference_baselines.npz> --out <dir> [--compile]
  python scripts/e55_small_hold.py summarize --out <dir>

揺れ：入力の標準偏差（学習データ）の 0.1%，1%，5%（RMS がこの値）。周期入力とランダムの両方。入力 0 の行も置く。
  周期：正弦波。周波数は MR で 3 Hz（学習の記録の速度の符号が変わる間隔の中央値 0.155 s に近い），Bouc–Wen で 5 Hz（学習の入力の帯域の下端）。
  ランダム：標本ごとに独立の正規乱数（乱数の種は固定。同じ条件の行は同じ入力）。
MR：止める状態は e55_relax_time.py と同じ 12 通り（試験の区間の記録の 7 点，力が最大の 1 点，速度パルス ±1，±2）＋ 荷重を受けていない参照 1 行。
  時刻は学習データの長さ（2000 標本 = 10 s）の 1，10，100 倍。測る値は，その時刻までの 1 s（200 標本。3 Hz の 3 周期）の力の平均。
    frac_F0  = |平均の力 − F₀| / |F(止めた直後) − F₀|（F₀ は学習した偏り）
    frac_ref = |平均(力 − 参照の力)| / |F(止めた直後) − F_ref(止めた直後)|（履歴の違いがどれだけ残るか。揺れそのものへの応答は引かれる）
    L = Σ|u_k|（経路の長さ。relax="path" の縮みの下限は exp(−g_max L)）。|F(止めた直後) − F₀| < 1 N の止め方は比の集計から除く。
Bouc–Wen：荷重 → 除荷 → 入力 0 は e55_bw_hold.py と同じ（A = 2, 4）＋ 参照 1 行。時刻は学習データの長さ（8 × 8192 = 65 536 標本）の 1，10，100 倍。
  窓は 2048 標本（論文の停止の試験と同じ）。残り = |平均の変位 − y_静止| / |R₀ − y_静止|，R₀ は除荷のあと REST の終わりの残留変位。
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

LEVELS = (0.001, 0.01, 0.05)
CONDS = [("zero", 0.0)] + [("sine", a) for a in LEVELS] + [("random", a) for a in LEVELS]
TIMES_MR = (10.0, 100.0, 1000.0)
DT = 0.005


def forcing_table(n, ts, f, seed=1234):
    """入力の揺れの列 (n, C)（条件の順は CONDS）。模型と真の系で同じ列を使う."""
    gen = np.random.default_rng(seed)
    T = np.zeros((n, len(CONDS)))
    k = np.arange(n)
    R = gen.normal(size=(n, sum(1 for kind, _ in CONDS if kind == "random")))
    j = 0
    for c, (kind, amp) in enumerate(CONDS):
        if kind == "sine":
            T[:, c] = math.sqrt(2) * amp * np.sin(2 * np.pi * f * k * ts)
        elif kind == "random":
            T[:, c] = amp * R[:, j]; j += 1
    return T


def curve_points(first, last, n=40):
    return sorted(set(int(round(v)) for v in np.logspace(np.log10(first), np.log10(last), n)))


def forcing(n_rows_each, k, ts, f, gen, base):
    """1 標本の入力（条件ごとの行をまとめた (B, 1)）。条件の順は CONDS，各条件 n_rows_each 行."""
    vals = []
    for kind, a in CONDS:
        if kind == "zero":
            vals.append(0.0)
        elif kind == "sine":
            vals.append(math.sqrt(2) * a * math.sin(2 * math.pi * f * k * ts))
        else:
            vals.append(a * float(gen.normal()))
    return base + torch.tensor(vals, dtype=torch.float64).repeat_interleave(n_rows_each)[:, None]


@torch.no_grad()
def run_mr(a):
    import mr_closed_loop as CL
    import mrdamper as MD
    run = CL.find_run(a.roots, a.cond, a.seed)
    if run is None:
        raise SystemExit(f"run がない: {a.cond} s{a.seed}")
    if MD.run_vel_center(run) != "zero":
        raise SystemExit("物理の 0 の run だけを対象にする")
    st = CL.mr_stats(); st = {**st, "um_data": st["um"], "um": 0.0}
    W = CL.TorchWrap(run, st); m = W.m
    if a.compile:
        m._parts = torch.compile(m._parts, dynamic=False)
    V = np.load(ROOT / "data" / "mrdamper" / "data.npz")["V"].astype(float)
    un = torch.tensor(V / st["us"])
    N = lambda y: y * st["ys"] + st["ym"]
    F0 = N(float(W.y0))
    uz1 = torch.zeros(1, 1)
    x = torch.zeros(1, m.n_x); Xs, Fz = [], []
    for k in range(len(un)):
        Xs.append(x); Fz.append(float(m._parts(x, uz1)[0]))
        x = m._parts(x, un[k].reshape(1, 1))[1]
    Xs = torch.cat(Xs); Fz = N(np.array(Fz))
    stops, names = [], []
    for k in np.linspace(2000, len(un) - 1, 9).astype(int)[1:-1]:
        stops.append(Xs[k:k + 1]); names.append(f"record_{k}")
    k = 2000 + int(np.argmax(np.abs(Fz[2000:] - F0)))
    stops.append(Xs[k:k + 1]); names.append(f"record_max_{k}")
    x = torch.zeros(1, m.n_x)
    for _ in range(2000):
        x = m._parts(x, uz1)[1]
    x_rest = x.clone()
    for A in (1.0, 2.0):
        for sg in (1, -1):
            x = x_rest.clone()
            for i in range(200):
                x = m._parts(x, uz1 + sg * A * np.sin(np.pi * (i + 0.5) / 200))[1]
            stops.append(x); names.append(f"load_{'+' if sg > 0 else '-'}{A:g}")
    X0 = torch.cat(stops + [x_rest])
    S = X0.shape[0]; C = len(CONDS); B = S * C
    x = X0.repeat(C, 1)
    y0 = N(m._parts(x, torch.zeros(B, 1))[0][:, 0].numpy()).reshape(C, S)
    W_ = 200
    buf = np.empty((W_, C, S)); L = np.zeros(C)
    ckpt = {int(round(t / DT)): t for t in TIMES_MR}
    last = max(ckpt)
    Tab = torch.as_tensor(forcing_table(last, DT, 3.0)).repeat_interleave(S, dim=1)   # (last, B)
    cpts = set(curve_points(W_, last)); curve = []
    z0 = x[:, 1:].clone()
    rows = {}
    t0 = time.time()
    for k in range(1, last + 1):
        u = Tab[k - 1][:, None]
        y, x = m._parts(x, u)
        buf[(k - 1) % W_] = N(y[:, 0].numpy()).reshape(C, S)
        L += u[::S, 0].abs().numpy()
        if k in cpts:
            zr = (x[:, 1:] / z0).numpy().reshape(C, S, -1)
            curve.append({"k": k, "t_s": k * DT, "L": L.tolist(), "mean_F_N": buf.mean(0).tolist(), "diff_ref_N": (buf - buf[:, :, -1:]).mean(0).tolist(),
                          "z_ratio_median": np.median(np.abs(zr), axis=2).tolist()})
        if k in ckpt:
            mean = buf.mean(0); sd = buf.std(0)
            ref = (buf - buf[:, :, -1:]).mean(0)                   # 履歴の違い（参照の行を引く）
            zr = (x[:, 1:] / z0).numpy().reshape(C, S, -1)
            rows[f"{ckpt[k]:g}"] = {"mean_F_N": mean.tolist(), "std_F_N": sd.tolist(), "diff_ref_N": ref.tolist(), "L": L.tolist(), "z_ratio_median": np.median(np.abs(zr), axis=2).tolist()}
            print(f"{ckpt[k]:g} s {time.time() - t0:.0f} s", flush=True)
    res = {"kind": "mr", "key": a.key, "cond": a.cond, "seed": a.seed, "run": str(run), "conds": CONDS, "names": names + ["reference"], "F0_N": F0, "F_stop_N": y0.tolist(),
           "g_max": getattr(m, "g_max", None), "val_rmse": json.loads((run / "result.json").read_text()).get("val_rmse"), "times": rows, "curve": curve,
           "L_train": float(np.abs(V[:2000] / st["us"]).sum()), "time_s": time.time() - t0, "compile": a.compile}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / f"small_mr_{a.cond}_s{a.seed}.json").write_text(json.dumps(res, ensure_ascii=False))


@torch.no_grad()
def run_bw(a):
    import check_port_memory as CPM
    from eval_hyst import load_run
    torch.set_num_threads(1)
    run = Path(a.run)
    args, cfg, ds, norm, model, enc = load_run(run)
    if a.relax_off:                                            # 同じ重みで緩和だけ外す
        model.relax = "none"
    if a.compile:
        model.step = torch.compile(model.step, dynamic=False)
    ref = np.load(a.ref)
    u_mean, u_std, y_mean, y_std = float(norm.um[0]), float(norm.us[0]), float(norm.ym[0]), float(norm.ys[0])
    ts = float(cfg["Ts"]); n_lag = args["n_lag"]
    f64 = torch.float64
    u0 = torch.full((1, 1), -u_mean / u_std, dtype=f64)
    x0 = enc(u0[:, None, :].expand(1, n_lag, 1), torch.full((1, n_lag, 1), -y_mean / y_std, dtype=f64))
    for _ in range(CPM.SETTLE):
        x0 = model.step(x0, u0, u0)
    y_rest = float(model.output(x0, u0)[0, 0]) * y_std + y_mean
    n = 2 * CPM.RAMP + CPM.HOLD + CPM.REST
    shape = torch.as_tensor(CPM.load_shape(np.arange(n + 1) * ts, ts, CPM.RAMP, CPM.HOLD), dtype=f64)
    A = torch.tensor(list(CPM.AMPS) + [0.0], dtype=f64)[:, None]             # 最後の行は荷重なしの参照
    F = A * shape[None, :] + u0
    S = len(A); x = x0.expand(S, -1).contiguous()
    TAIL = CPM.STOP_TAIL
    buf = np.empty((TAIL, S)); t0 = time.time()
    for k in range(n):
        x = model.step(x, F[:, k:k + 1], F[:, k + 1:k + 2])
        buf[k % TAIL] = model.output(x, F[:, k + 1:k + 2])[:, 0].numpy()
    R0 = (buf * y_std + y_mean).mean(0)
    C = len(CONDS); B = S * C
    x = x.repeat(C, 1)
    buf = np.empty((TAIL, C, S))
    ckpt = {65536: "1", 655360: "10", 6553600: "100"}
    last = min(max(ckpt), a.max_steps) if a.max_steps else max(ckpt)
    Tab = forcing_table(last + 1, ts, 5.0)                                  # 正規化した入力の揺れ (last + 1, C)
    TabT = lambda k: (torch.as_tensor(Tab[k]).repeat_interleave(S) + u0[0, 0])[:, None]
    cpts = set(curve_points(TAIL, last)); curve = []
    rows = {}
    dtm = float(model.dt)
    Lp = np.zeros(B); p_prev = x[:, 1].abs().numpy().copy()
    u = TabT(0)
    z0 = x[:, 2:2 + model.m].clone() if model.m else None
    for k in range(1, last + 1):
        un = TabT(k)
        x = model.step(x, u, un)
        buf[(k - 1) % TAIL] = (model.output(x, un)[:, 0].numpy() * y_std + y_mean).reshape(C, S)
        pa = x[:, 1].abs().numpy(); Lp += dtm / 2 * (p_prev + pa); p_prev = pa
        u = un
        if k in cpts:
            curve.append({"k": k, "L_approx": Lp.reshape(C, S).tolist(), "mean_um": (buf.mean(0) * 1e6).tolist(), "diff_ref_um": ((buf - buf[:, :, -1:]).mean(0) * 1e6).tolist(),
                          "p_abs_max": float(x[:, 1].abs().max()),
                          "z_ratio": (x[:, 2:2 + model.m] / z0).reshape(C, S, -1).tolist() if z0 is not None else None})
        if k in ckpt or k == last:
            mean = buf.mean(0); sd = buf.std(0); diff = (buf - buf[:, :, -1:]).mean(0)
            rows[ckpt.get(k, f"{k}smp")] = {"k": k, "p_abs_max": float(x[:, 1].abs().max()), "mean_um": (mean * 1e6).tolist(), "std_um": (sd * 1e6).tolist(), "diff_ref_um": (diff * 1e6).tolist(),
                                            "L_approx": Lp.reshape(C, S).tolist(),
                                            "z_ratio": (x[:, 2:2 + model.m] / z0).reshape(C, S, -1).tolist() if z0 is not None else None}
            print(k, f"{time.time() - t0:.0f} s", flush=True)
    tag = "_relaxoff" if a.relax_off else ""
    true_curve = true_bw(Tab, sorted(cpts), u_std, ts, a) if a.true else None
    res = {"kind": "bw", "curve": curve, "true_curve": true_curve, "L_note": "L_approx = Σ (dt/2)(|p_k| + |p_{k+1}|)（標本の値の台形。小刻みの中の |p| は見ていない）", "dt_model": dtm, "cond": run.parent.name + tag, "seed": int(run.name[1:]), "run": str(run), "conds": CONDS, "amps": list(CPM.AMPS), "y_rest_um": y_rest * 1e6, "R0_um": (R0 * 1e6).tolist(),
           "true_um": (np.array(ref["alone_y"])[:, -TAIL:].mean(1) * 1e6).tolist(), "g_max": getattr(model, "g_max", None), "times": rows, "time_s": time.time() - t0, "compile": a.compile}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / f"small_bw_{run.parent.name}{tag}_s{run.name[1:]}.json").write_text(json.dumps(res, ensure_ascii=False))


C_SRC = r"""
#include <math.h>
/* 真の Bouc–Wen を n 標本進める。s: (R, 3) の状態，f: (R, n + 1) の力 [N]（標本の間は直線で補間），y: (R, n) の出力 */
static void rhs(const double *p, double f, const double *s, double *d) {
  double y = s[0], v = s[1], z = s[2];
  d[0] = v; d[1] = (f - p[1] * v - p[2] * y - z) / p[0];
  d[2] = p[3] * v - p[4] * (p[5] * fabs(v) * z + p[6] * v * fabs(z));
}
void advance(int R, int n, int nsub, double ts, const double *p, double *s, const double *f, double *y) {
  double h = ts / nsub, k1[3], k2[3], k3[3], k4[3], t[3];
  for (int r = 0; r < R; r++) {
    double *x = s + 3 * r; const double *fr = f + (long)r * (n + 1);
    for (int k = 0; k < n; k++) {
      for (int i = 0; i < nsub; i++) {
        double a = (double)i / nsub, b = (double)(i + 1) / nsub, m = (a + b) / 2;
        double fa = fr[k] + (fr[k + 1] - fr[k]) * a, fm = fr[k] + (fr[k + 1] - fr[k]) * m, fb = fr[k] + (fr[k + 1] - fr[k]) * b;
        rhs(p, fa, x, k1); for (int j = 0; j < 3; j++) t[j] = x[j] + h / 2 * k1[j];
        rhs(p, fm, t, k2); for (int j = 0; j < 3; j++) t[j] = x[j] + h / 2 * k2[j];
        rhs(p, fm, t, k3); for (int j = 0; j < 3; j++) t[j] = x[j] + h * k3[j];
        rhs(p, fb, t, k4); for (int j = 0; j < 3; j++) x[j] += h / 6 * (k1[j] + 2 * k2[j] + 2 * k3[j] + k4[j]);
      }
      y[(long)r * n + k] = x[0];
    }
  }
}
"""


def _c_lib():
    import ctypes, hashlib, os, subprocess, tempfile
    h = hashlib.sha1(C_SRC.encode()).hexdigest()[:10]
    d = Path(tempfile.gettempdir()) / f"e55_true_bw_{os.getuid()}"; d.mkdir(exist_ok=True)
    so = d / f"bw_{h}.so"
    if not so.exists():
        c = d / f"bw_{h}_{os.getpid()}.c"; c.write_text(C_SRC)
        tmp = d / f"bw_{h}_{os.getpid()}.so"
        subprocess.run(["gcc", "-O2", "-shared", "-fPIC", "-o", str(tmp), str(c), "-lm"], check=True)
        os.replace(tmp, so)
    lib = ctypes.CDLL(str(so))
    P = ctypes.POINTER(ctypes.c_double)
    lib.advance.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, P, P, P, P]
    return lib, P


def true_bw(Tab, pts, u_std, ts, a, nsub=20):
    """真の系：荷重 → 除荷 → 入力 0（記憶の試験と同じ，solve_ivp）のあと，模型と同じ揺れの列（力 = 揺れ × u_std [N]）をかける.
    出力は曲線の点ごとの窓（2048 標本）の平均の変位 [µm]（行は (条件, 振幅)）と，静止の参照（荷重なし = 0）."""
    import check_port_memory as CPM
    from check_memory_baselines import reference_alone
    n0 = 2 * CPM.RAMP + CPM.HOLD + CPM.REST
    states, R0 = [], []
    for A in CPM.AMPS:
        f = lambda t, A=A: A * u_std * CPM.load_shape_scalar(t, ts, CPM.RAMP, CPM.HOLD)
        Y = reference_alone(f, ts, n0, 16, rtol=1e-10)
        states.append(Y[:, -1]); R0.append(float(Y[0, -CPM.STOP_TAIL:].mean()))
    lib, P = _c_lib()
    p = CPM.PARAMS_MEM
    par = np.array([p["m"], p["c"], p["k"], p["alpha"], p["beta"], p["gamma"], p["delta"]], dtype=np.float64)
    C = Tab.shape[1]; S = len(CPM.AMPS); R = C * S
    s = np.ascontiguousarray(np.tile(np.array(states), (C, 1)))            # 行 = c * S + i
    last = Tab.shape[0] - 1; TAIL = CPM.STOP_TAIL
    buf = np.empty((TAIL, R)); out = []; ptset = set(pts); chunk = 65536; k = 0
    t0 = time.time()
    while k < last:
        n = min(chunk, last - k)
        fr = np.ascontiguousarray(np.repeat((Tab[k:k + n + 1] * u_std).T, S, axis=0))   # (R, n + 1)
        y = np.empty((R, n))
        lib.advance(R, n, nsub, ts, par.ctypes.data_as(P), s.ctypes.data_as(P), fr.ctypes.data_as(P), y.ctypes.data_as(P))
        for j in range(n):
            kk = k + j + 1
            buf[(kk - 1) % TAIL] = y[:, j]
            if kk in ptset:
                out.append({"k": kk, "mean_um": (buf.mean(0).reshape(C, S) * 1e6).tolist()})
        k += n
    return {"R0_um": [v * 1e6 for v in R0], "curve": out, "nsub": nsub, "time_s": time.time() - t0,
            "note": "RK4，1 標本 20 小刻み，力は標本の間を直線で補間。荷重なしの静止の変位は 0"}


def rng(v, f="{:.3f}"):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return f"{f.format(np.median(v))}（{f.format(min(v))}〜{f.format(max(v))}）" if v else "–"


def summarize(a):
    out = Path(a.out)
    groups = {}
    for fn in sorted(glob.glob(str(out / "small_*.json"))):
        r = json.loads(Path(fn).read_text())
        groups.setdefault((r["kind"], r.get("key", r["cond"]), r["cond"]), []).append(r)
    L = ["# 小さな揺れのもとでの保持（scripts/e55_small_hold.py）", "",
         "数は，seed ごとの止め方の中央値を，seed にわたって中央値（最小〜最大）にしたもの。1 が止めた直後のまま，0 が消えた状態。", ""]
    for (kind, key, cond), rs in sorted(groups.items()):
        L += [f"## {key}（{cond}，{len(rs)} 本）", ""]
        times = list(rs[0]["times"].keys())
        L += ["| 揺れ（RMS / 標準偏差） | " + " | ".join(f"{t} の残り F₀ 基準" if kind == "mr" else f"{t} 倍の残り" for t in times) + " | " + " | ".join(f"{t} の残り 参照との差" for t in times) + " |",
              "|---|" + "---|" * (2 * len(times))]
        for ci, (ck, ca) in enumerate(rs[0]["conds"]):
            cells, cells2 = [], []
            for t in times:
                a1, a2 = [], []
                for r in rs:
                    tt = r["times"][t]
                    if kind == "mr":
                        fs = np.array(r["F_stop_N"][ci][:-1]); fr = r["F_stop_N"][ci][-1]; f0 = r["F0_N"]
                        mean = np.array(tt["mean_F_N"][ci][:-1]); diff = np.array(tt["diff_ref_N"][ci][:-1])
                        d0 = np.abs(fs - f0); keep = d0 >= 1.0
                        d1 = np.abs(fs - fr); keep2 = d1 >= 1.0
                        a1.append(float(np.median(np.abs(mean[keep] - f0) / d0[keep])) if keep.any() else None)
                        a2.append(float(np.median(np.abs(diff[keep2]) / d1[keep2])) if keep2.any() else None)
                    else:
                        r0 = np.array(r["R0_um"][:-1]); yr = r["y_rest_um"]
                        mean = np.array(tt["mean_um"][ci][:-1]); diff = np.array(tt["diff_ref_um"][ci][:-1])
                        a1.append(float(np.median(np.abs(mean - yr) / np.abs(r0 - yr))))
                        a2.append(float(np.median(np.abs(diff) / np.abs(r0 - r["R0_um"][-1]))))
                cells.append(rng(a1)); cells2.append(rng(a2))
            L.append(f"| {ck} {ca:g} | " + " | ".join(cells) + " | " + " | ".join(cells2) + " |")
        L.append("")
    (out / "small_hold.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


LABEL = {"hystport_n_hyst-4_relax-none_vzero": "緩和なし", "hystport_n_hyst-4_vzero": "今の緩和", "hystport_n_hyst-4_vzero_E55fast": "今の緩和（速い実装）"}


def _elabel(cond):
    if "relax-none" in cond or "E39" in cond:
        return "no relaxation"
    if "relax-path" in cond:
        g = cond.split("g_max-")[1].split("_")[0]
        return f"vanishing-at-rest (g_max {g})" + (", same weights w/o relaxation" if cond.endswith("_relaxoff") else "")
    if cond.endswith("_relaxoff"):
        return "current relaxation, same weights w/o relaxation"
    return "current relaxation" + (" (fast impl.)" if "fast" in cond else "")


def _label(cond):
    if cond in LABEL:
        return LABEL[cond]
    if "relax-path" in cond:
        g = cond.split("g_max-")[1].split("_")[0]
        return f"静止で 0（g_max {g}）" + ("・同じ重みで緩和を外す" if cond.endswith("_relaxoff") else "")
    if "relax-input" in cond:
        return "今の緩和" + ("・同じ重みで緩和を外す" if cond.endswith("_relaxoff") else "")
    return "緩和なし" if "E39" in cond else cond


def plot(a):
    """残りを経路の長さ L（と時間）の関数として描く。seed ごとに止め方の中央値，線は seed の中央値."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for f in ("Noto Sans CJK JP", "IPAexGothic", "IPAGothic", "TakaoGothic"):
        if any(f in x.name for x in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = f; break
    out = Path(a.out)
    groups = {}
    for fn in sorted(glob.glob(str(out / "small_*.json"))):
        r = json.loads(Path(fn).read_text())
        if r.get("curve"):
            groups.setdefault((r["kind"], r["cond"]), []).append(r)
    conds = CONDS
    for kind in ("mr", "bw"):
        gs = {c: rs for (k, c), rs in groups.items() if k == kind}
        if not gs:
            continue
        xs_kinds = ["L"] + (["t"] if kind == "bw" else ["t"])
        for xk in xs_kinds:
            fig, axs = plt.subplots(2, 3, figsize=(15, 8), sharey=True)
            for ci, (ck, ca) in enumerate(conds):
                if ck == "zero":
                    continue
                ax = axs[0 if ck == "sine" else 1, LEVELS.index(ca)]
                gmax_seen = set()
                for cond, rs in sorted(gs.items()):
                    Xs, Ys = [], []
                    for r in rs:
                        xv, yv = [], []
                        for pt in r["curve"]:
                            if kind == "mr":
                                fs = np.array(r["F_stop_N"][ci][:-1]); f0 = r["F0_N"]; d0 = np.abs(fs - f0); keep = d0 >= 1.0
                                if not keep.any():
                                    continue
                                fr = np.median(np.abs(np.array(pt["mean_F_N"][ci][:-1])[keep] - f0) / d0[keep])
                                xv.append(pt["L"][ci] if xk == "L" else pt["t_s"] / 10.0)
                            else:
                                r0 = np.array(r["R0_um"][:-1]); yr = r["y_rest_um"]
                                fr = np.median(np.abs(np.array(pt["mean_um"][ci][:-1]) - yr) / np.abs(r0 - yr))
                                xv.append(float(np.median(pt["L_approx"][ci][:-1])) if xk == "L" else pt["k"] / 65536)
                            yv.append(fr)
                        Xs.append(xv); Ys.append(yv)
                    n = min(len(v) for v in Xs)
                    if n == 0:
                        continue
                    X = np.median([v[:n] for v in Xs], 0); Y = np.median([v[:n] for v in Ys], 0)
                    ax.plot(X, Y, label=f"{_elabel(cond)} (n={len(rs)})")
                    if rs[0].get("g_max"):
                        gmax_seen.add(rs[0]["g_max"])
                if xk == "L":
                    xl = ax.get_xlim(); Lg = np.logspace(np.log10(max(xl[0], 1e-6)), np.log10(xl[1]), 200)
                    for g in sorted(gmax_seen):
                        ax.plot(Lg, np.exp(-g * Lg), "k--", lw=0.8, label=f"bound exp(-{g:g} L)")
                if kind == "bw" and xk == "t":
                    tc = next((r["true_curve"] for rs in gs.values() for r in rs if r.get("true_curve")), None)
                    if tc:
                        R0 = np.array(tc["R0_um"])
                        X = [pt["k"] / 65536 for pt in tc["curve"]]
                        Y = [float(np.median(np.abs(np.array(pt["mean_um"][ci])) / np.abs(R0))) for pt in tc["curve"]]
                        ax.plot(X, Y, "k-", lw=2, label="true system")
                ax.set_xscale("log"); ax.set_ylim(-0.05, 1.3)
                ax.set_title(f"{ck}, RMS = {100 * ca:g} % of training std")
                ax.set_xlabel("path length L" + (" (sum |u_k|, normalized)" if kind == "mr" else " (sum dt(|p_k|+|p_k+1|)/2, approx.)") if xk == "L" else "time / training-data length")
                ax.grid(alpha=0.3)
            axs[0, 0].set_ylabel("remaining fraction (1 = at stop)"); axs[1, 0].set_ylabel("remaining fraction (1 = at stop)")
            axs[0, 2].legend(fontsize=7)
            fig.suptitle(("MR damper: remaining force under small excitation after stop" if kind == "mr" else "Bouc-Wen (memory): remaining residual displacement under small excitation after unloading") + f" (x: {'L' if xk == 'L' else 'time'})")
            fig.tight_layout(); fig.savefig(out / f"small_hold_{kind}_{xk}.png", dpi=120); plt.close(fig)
            print("書いた", out / f"small_hold_{kind}_{xk}.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["mr", "bw", "summarize", "plot"])
    ap.add_argument("--key"); ap.add_argument("--cond"); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--roots", nargs="*", default=[])
    ap.add_argument("--run"); ap.add_argument("--ref"); ap.add_argument("--out", required=True)
    ap.add_argument("--relax-off", action="store_true", help="bw：同じ重みで relax を none にして比べる")
    ap.add_argument("--true", action="store_true", help="bw：同じ揺れで真の Bouc–Wen も回す")
    ap.add_argument("--compile", action="store_true"); ap.add_argument("--max-steps", type=int, default=0, help="試験用")
    a = ap.parse_args()
    torch.set_num_threads(1); torch.set_default_dtype(torch.float64)
    {"mr": run_mr, "bw": run_bw, "summarize": summarize, "plot": plot}[a.part](a)


if __name__ == "__main__":
    main()
