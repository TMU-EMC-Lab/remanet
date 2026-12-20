#!/usr/bin/env python3
"""E55 課題 G（11-06）：記憶のデータ（boucwen_mem_v1）で学習したモデルを，荷重 → 除荷 → 静止の試験にかける（推論だけ）.
提案の試験（scripts/check_port_memory.py，結果は runs/_memory_port_20261105/port_memory）と同じ構造・同じ荷重履歴・同じ真の系で，
比較相手（受動 REN・縮小 REN・pH NN（RK4）・pH NN（離散勾配））と提案を回す。

  python scripts/check_memory_baselines.py prepare --out <dir>                 # 真の系の参照解（単体 2 通り・構造つき 6 通り）
  python scripts/check_memory_baselines.py run --run <run のフォルダ> --out <dir>
  python scripts/check_memory_baselines.py summarize --out <dir> [--prop-port <提案のポート結合の results.json>]

荷重（check_port_memory と同じ）：F(t) = A σ_f s(t)，s は sin² で 750 標本かけて 0 → 1，375 標本保持，cos² で 750 標本かけて 0 へ，
  そのあと 6144 標本 0。A ∈ {2, 4}。残留変位は最後の 2048 標本の平均，残る振動はその標準偏差。
始め方（同じ）：物理の 0 の履歴をエンコーダに入れ，入力 0 で 2000 標本落ち着かせる。
(1) 単体：F(t) をモデルの入力（力）にそのまま入れる。真の系は低剛性の Bouc–Wen に同じ力を直接かけた解（DOP853）。
(2) 構造つき：モデル ─ ばね k2 ─ 減衰のない質量 m2，外力 F を質量にかける。(k2, m2) ∈ {(0.1, 30), (1, 10), (3, 3)}（正規化）。
    真の系は check_port_memory.reference（同じ参照解）。
    **つなぎ方は標本値の接続**（scripts/eval_hyst.reconnect と同じ）：モデルの入力はばねの力 f_k = k2(x2_k − y_k) の標本値，
    質量は力の台形則 v2' = v2 + [½(F_k + F_{k+1}) − ½(f_k + f_{k+1})]/m2，x2' = x2 + (v2 + v2')/2，f_{k+1} は不動点反復（最大 50 回）で
    自己無撞着に決める。提案のポート結合（入力の半刻みごとに中点則で同時に解く。定理 1 の変数をやりとりする）は PHHyst の
    分割の内側に入る形なので，比較相手には定義できない。比較相手はすべて標本値の接続で回し，提案も同じ標本値の接続で回して並べる
    （提案のポート結合の結果は既存の runs/_memory_port_20261105 を別の行に）。
(3) 構造つき・陰的でエネルギーの整合した接続（11-06 に足した。受動 REN だけ）：
    受動 REN（ren_passive_vel）の不等式は Σ u_k Δq_k ≥ ΔV（1 標本に力の値が 1 つ，Δq_k = q_{k+1} − q_k）。これと整合する接続は
    標本 k の力 u_k を 1 つの値とし，質量 m2 Δv2 = F̄_k − u_k，Δx2 = (v2 + v2')/2，ばねの伸び e' = e + Δx2 − Δq_k(u_k)，
    u_k = k2 (e + e')/2（中点）を同時に満たす u_k を解く（代数ループ。Δq_k は u_k に直達で依存する）。
    このとき ΔE2 = F̄ Δx2 − u_k Δq_k が厳密に成り立ち，REN の不等式と合わせて E2 + V ≤ E2(0) + V(0) + W。
    解き方：h(u) = u − k2[e + ½(Δx2(u) − Δq(u))] は u について単調増加（h' ≥ 1。受動 REN の増分受動性から Δq は u の非減少関数）なので，
    u₀ = k2 e のまわりの区間 u₀ ± |h(u₀)| を二分法（60 回）で解く。
    pH NN（離散勾配）の position 出力は，(2) の標本値の接続（力の台形則）がそのまま自分の不等式 ΔH ≤ ½(u_k + u_{k+1})Δy と整合する接続になっている
    （ΔE2 = F̄ Δx2 − ½(f_k + f_{k+1})Δy。(2) は f_{k+1} を不動点反復で解く陰的な接続）。
記録（設定ごと・seed ごと）
  残留変位の比（予測 ÷ 真），残る振動（最後の 2048 標本の標準偏差）の予測と真，漂い（最後の 1024 標本の平均 − その前の 1024 標本の平均），
  モデルの変位と構造の変位の RMS 誤差（構造は真の最大に対する比も），発散・反復の未収束。
  構造のエネルギー：E2 = ½m2 v2² + ½k2(x2 − y)²，外力の仕事 W = Σ ½(F_k + F_{k+1})Δx2。超過 = max_t [E2 − E2(0) − W]／max_t [E2(0) + W]
    （蓄積が最小の状態から始めた受動的なモデルなら ≤ 0）。
  モデル自身の不等式：端子で定義できるモデル（提案：step の供給，受動 REN：u_k Δy_k，pH NN（離散勾配）の position 出力：ū Δs）は
    v_k = ΔE − 供給_k（> 0 が破れ）。pH NN（離散勾配）の general 出力は内部の組 (ū, ȳ) の不等式（端子の不等式ではない）。
    縮小 REN と pH NN（RK4）は離散時間の蓄積関数の不等式を持たないので「なし」。
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import check_port_memory as CPM  # noqa: E402

DESIGN = {"ramp": CPM.RAMP, "hold": CPM.HOLD, "rest": CPM.REST}
N_STEPS = 2 * CPM.RAMP + CPM.HOLD + CPM.REST
TAIL = CPM.STOP_TAIL


def reference_alone(force, ts, n_steps, max_subdivisions, rtol=1e-9):
    """真の系（低剛性の Bouc–Wen）に力 force(t) [N] を直接かける。状態 (y, v, z)，0 から."""
    from scipy.integrate import solve_ivp
    p = CPM.PARAMS_MEM

    def rhs(t, s):
        y, v, z = s
        return (v, (force(t) - p["c"] * v - p["k"] * y - z) / p["m"],
                p["alpha"] * v - p["beta"] * (p["gamma"] * abs(v) * z + p["delta"] * v * abs(z)))
    r = solve_ivp(rhs, (0.0, n_steps * ts), [0.0, 0.0, 0.0], method="DOP853", t_eval=np.arange(n_steps + 1) * ts, rtol=rtol,
                  atol=[1e-11, 1e-9, 1e-8], max_step=ts / max_subdivisions)
    if not r.success or not np.isfinite(r.y).all():
        raise RuntimeError(r.message)
    return r.y


def prepare(a):
    from eval_hyst import load_run
    run0 = sorted(glob.glob(str(ROOT / "runs" / CPM.DATASET / "*" / "s0")))[0]
    _, cfg, _, norm, _, _ = load_run(Path(run0))
    u_std, y_std, ts = float(norm.us[0]), float(norm.ys[0]), float(cfg["Ts"])
    refs, checks = CPM.build_references(u_std, y_std, ts, N_STEPS, DESIGN)
    alone, deltas = [], []
    for A in CPM.AMPS:
        f = lambda t, A=A: A * u_std * CPM.load_shape_scalar(t, ts, DESIGN["ramp"], DESIGN["hold"])
        c = reference_alone(f, ts, N_STEPS, 8); fn = reference_alone(f, ts, N_STEPS, 16, rtol=1e-10)
        deltas.append(float(np.max(np.abs(c[0] - fn[0])) / np.max(np.abs(fn[0]))))
        alone.append(fn[0])
        print(f"単体の参照 A = {A}：残留変位 {fn[0][-TAIL:].mean() * 1e6:+.2f} µm，残る振動 {fn[0][-TAIL:].std() * 1e6:.3g} µm，最大 {np.max(np.abs(fn[0])) * 1e6:.0f} µm，"
              f"粗い解との差 {deltas[-1]:.1e}", flush=True)
    if max(deltas) > 1e-4:
        raise ValueError("単体の参照解が収束していない")
    np.savez(Path(a.out) / "reference_baselines.npz", coupled_y=refs[:, 0], coupled_x2=refs[:, 3], alone_y=np.stack(alone),
             u_std=u_std, y_std=y_std, ts=ts)
    (Path(a.out) / "reference_checks.json").write_text(json.dumps({"coupled": checks, "alone_coarse_fine": deltas}, indent=1))


class SUBNET:
    """deepSI の SUBNET（y_k = h(x_k)，x_{k+1} = f(x_k, u_k)，直達なし，float32）を run_one の形にする.
    入出力の正規化は SUBNET の result.json の norm（学習データの統計。提案と同じ値）。状態は float32 のまま，出力だけ float64 にする."""
    uses_next_input = False

    def __init__(self, m):
        self.m = m

    def step(self, x, u, un=None):
        return self.m.f(x, u[:, 0].float())

    def output(self, x, u=None):
        return self.m.h(x).double().reshape(-1, 1)


def load_subnet(run):
    """load_run と同じ並び (args, cfg, ds, norm, model, enc) を返す。enc は (u の履歴, y の履歴)（(1, n_lag, 1)，正規化）の
    最後の nb・na 点をエンコーダに渡す（mr_closed_loop.SubnetWrap と同じく物理の 0 の一定値の履歴で使う）."""
    import types
    import torch
    import deepsi_subnet as D
    r = json.loads((run / "result.json").read_text())
    a = argparse.Namespace(**{**{"lookahead": False, "feedthrough": False, "layers": 2, "hidden": 64}, **r["args"]})
    assert not a.lookahead and not a.feedthrough
    D.LOOKAHEAD = False
    m = D.build(a)
    m.load_state_dict(torch.load(run / "best_state.pt", map_location="cpu"))
    m.eval()
    for prm in m.parameters():
        prm.requires_grad_(False)
    cfg = json.loads((ROOT / "data" / r["args"]["data"] / "config.json").read_text())
    n = r["norm"]
    norm = types.SimpleNamespace(um=[n["umean"]], us=[n["ustd"]], ym=[n["ymean"]], ys=[n["ystd"]])
    enc = lambda up, yp: m.encoder(up[:, -m.nb:, 0].float(), yp[:, -m.na:, 0].float())
    return {"n_lag": max(m.na, m.nb)}, cfg, None, norm, SUBNET(m), enc


def own_kind(model):
    name = model.__class__.__name__
    if name == "PHHyst":
        return "port"
    if name == "RENPassiveVel":
        return "port"
    if name == "PHNNDG":
        return "port" if model.output_kind == "position" else "internal"
    return "none"


def run_one(a):
    import torch
    torch.set_num_threads(1)
    run = Path(a.run)
    if not (run / "best_state.pt").exists():
        from eval_hyst import load_run
    res_f = run / "result.json"
    out = Path(a.out) / "runs" / run.parent.name
    out.mkdir(parents=True, exist_ok=True)
    subnet = (run / "best_state.pt").exists()
    if not res_f.exists() or "failed" in json.loads(res_f.read_text()) or not ((run / "best.pt").exists() or subnet):
        (out / f"{run.name}.json").write_text(json.dumps({"cond": run.parent.name, "seed": run.name, "failed": "学習が失敗（重みなし）"}))
        return
    args, cfg, ds, norm, model, enc = load_subnet(run) if subnet else load_run(run)
    ref = np.load(Path(a.out) / "reference_baselines.npz")
    u_mean, u_std, y_mean, y_std = float(norm.um[0]), float(norm.us[0]), float(norm.ym[0]), float(norm.ys[0])
    ts = float(cfg["Ts"]); n_lag = args["n_lag"]
    nxt = getattr(model, "uses_next_input", False)
    kind = own_kind(model); name = model.__class__.__name__
    f64 = torch.float64
    t_all = time.time()

    def step(x, u, un):
        return model.step(x, u, un) if nxt else model.step(x, u)

    def own_step(x, u, un, y, y1fn):
        """(x1, y1, 自分の不等式の破れ v（なければ None）, エネルギー（なければ None）)."""
        if kind == "none":
            x1 = step(x, u, un); return x1, y1fn(x1), None, None
        e0 = model.energy(x)
        if name in ("PHHyst", "PHNNDG"):
            x1, sup = model.step(x, u, un, return_supply=True)
            y1 = y1fn(x1)
        else:                                                    # RENPassiveVel：Σ u_k Δq_k ≥ ΔV
            x1 = step(x, u, un); y1 = y1fn(x1); sup = u[:, :1] * (y1 - y)
        return x1, y1, (model.energy(x1) - e0 - sup), e0

    with torch.no_grad():
        u0 = torch.full((1, 1), -u_mean / u_std, dtype=f64)
        x0 = enc(u0[:, None, :].expand(1, n_lag, 1), torch.full((1, n_lag, 1), -y_mean / y_std, dtype=f64))
        for _ in range(CPM.SETTLE):
            x0 = step(x0, u0, u0)
        shape = torch.as_tensor(CPM.load_shape(np.arange(N_STEPS + 1) * ts, ts, DESIGN["ramp"], DESIGN["hold"]), dtype=f64)
        rows = {"alone": [], "coupled": []}
        # ---------------- (1) 単体
        B = len(CPM.AMPS)
        amps = torch.tensor(CPM.AMPS, dtype=f64)[:, None]
        F = amps * shape[None, :] + u0                           # (B, N + 1)
        x = x0.expand(B, -1).contiguous()
        y = model.output(x, F[:, :1])[:, :1]
        ys = [y[:, 0].clone()]; vmax = torch.full((B, 1), -float("inf"), dtype=f64); Es = []
        vs = []
        for k in range(N_STEPS):
            u, un = F[:, k:k + 1], F[:, k + 1:k + 2]
            x, y, v, e0 = own_step(x, u, un, y, lambda x1, un=un: model.output(x1, un)[:, :1])
            if v is not None:
                vs.append(v[:, 0].clone()); Es.append(e0[:, 0].clone())
            ys.append(y[:, 0].clone())
        Y = torch.stack(ys, 1).numpy() * y_std + y_mean
        Vs = torch.stack(vs, 1).numpy() if vs else None; EE = torch.stack(Es, 1).numpy() if Es else None
        for i, A in enumerate(CPM.AMPS):
            rows["alone"].append(metrics(Y[i], ref["alone_y"][i], None, None, {"A": A},
                                         Vs[i] if Vs is not None else None, EE[i] if EE is not None else None))
        np.savez_compressed(out / f"{run.name}_alone.npz", y=Y.astype(np.float32))
        # ---------------- (2) 構造つき（標本値の接続）
        B = len(CPM.CONFIGS)
        k2 = torch.tensor([c[0] for c in CPM.CONFIGS], dtype=f64)[:, None]
        m2 = torch.tensor([c[1] for c in CPM.CONFIGS], dtype=f64)[:, None]
        amps = torch.tensor([c[2] for c in CPM.CONFIGS], dtype=f64)[:, None]
        Fe = amps * shape[None, :]                                # 外力（正規化）
        x = x0.expand(B, -1).contiguous()
        y = model.output(x, u0.expand(B, -1))[:, :1]
        x2, v2 = y.clone(), torch.zeros_like(y)
        fk = k2 * (x2 - y)
        E2f = lambda x2, v2, y: 0.5 * m2 * v2**2 + 0.5 * k2 * (x2 - y)**2
        E20 = E2f(x2, v2, y); W = torch.zeros_like(y)
        Smax = E20.clone(); exc = torch.full_like(y, -float("inf")); n_exc = torch.zeros_like(y)
        exc_series = []
        dead = torch.zeros(B, 1, dtype=torch.bool); res_max = torch.zeros_like(y); n_notconv = torch.zeros_like(y)
        ys, xs, vs, Es = [y[:, 0].clone()], [x2[:, 0].clone()], [], []
        Em0 = model.energy(x) if kind == "port" else None
        tot_exc = torch.full_like(y, -float("inf"))
        for k in range(N_STEPS):
            Fa = 0.5 * (Fe[:, k:k + 1] + Fe[:, k + 1:k + 2])
            f1 = fk
            for it in range(50):
                x1, y1, v, e0 = own_step(x, fk + u0, f1 + u0, y, lambda xx, f1=f1: model.output(xx, f1 + u0)[:, :1])
                v21 = v2 + (Fa - 0.5 * (fk + f1)) / m2; x21 = x2 + 0.5 * (v2 + v21)
                f_new = k2 * (x21 - y1)
                r = torch.where(dead | ~torch.isfinite(f_new), torch.zeros_like(f_new), (f_new - f1).abs()) / amps
                if bool((r <= 1e-9).all()):
                    break
                if it == 49:
                    n_notconv = n_notconv + (r > 1e-9).double()
                    break
                f1 = f_new
            res_max = torch.maximum(res_max, r)
            bad = ~torch.isfinite(y1) | (y1.abs() > 1e6) | ~torch.isfinite(x21)
            dead = dead | bad
            W = W + torch.where(dead, torch.zeros_like(W), Fa * (x21 - x2))
            x = torch.where(dead, torch.zeros_like(x1), x1); y = torch.where(dead, torch.zeros_like(y1), y1)
            x2 = torch.where(dead, torch.zeros_like(x21), x21); v2 = torch.where(dead, torch.zeros_like(v21), v21)
            fk = torch.where(dead, torch.zeros_like(f1), f1)
            E2 = E2f(x2, v2, y)
            Smax = torch.maximum(Smax, E20 + W)
            d = E2 - E20 - W
            exc = torch.maximum(exc, d); exc_series.append(d[:, 0].clone())
            if kind == "port":
                tot_exc = torch.maximum(tot_exc, d + model.energy(x) - Em0)
            if v is not None:
                vs.append(torch.where(dead, torch.zeros_like(v), v)[:, 0].clone()); Es.append(e0[:, 0].clone())
            ys.append(y[:, 0].clone()); xs.append(x2[:, 0].clone())
        Y = torch.stack(ys, 1).numpy() * y_std + y_mean; X2 = torch.stack(xs, 1).numpy() * y_std + y_mean
        Vs = torch.stack(vs, 1).numpy() if vs else None; EE = torch.stack(Es, 1).numpy() if Es else None
        D = torch.stack(exc_series, 1).numpy()
        for i, (kk, mm, aa) in enumerate(CPM.CONFIGS):
            S = float(Smax[i, 0])
            extra = {"k2": kk, "m2": mm, "A": aa, "diverged": bool(dead[i, 0]), "iter_resid_max": float(res_max[i, 0]),
                     "n_iter_not_converged": int(n_notconv[i, 0]), "struct_excess_over_S": float(exc[i, 0]) / S,
                     "n_samples_struct_excess": int((D[i] > 1e-9 * S).sum()),
                     "total_excess_over_S": (float(tot_exc[i, 0]) / S) if kind == "port" else None, "S": S}
            rows["coupled"].append(metrics(Y[i], ref["coupled_y"][i], X2[i], ref["coupled_x2"][i], extra,
                                           Vs[i] if Vs is not None else None, EE[i] if EE is not None else None))
        np.savez_compressed(out / f"{run.name}_coupled.npz", y=Y.astype(np.float32), x2=X2.astype(np.float32))
        # ---------------- (3) 構造つき（陰的でエネルギーの整合した接続。受動 REN だけ）
        if name == "RENPassiveVel":
            rows["coupled_mid"] = []
            x = x0.expand(B, -1).contiguous()
            y = model.output(x, u0.expand(B, -1))[:, :1]
            x2, v2, e = y.clone(), torch.zeros_like(y), torch.zeros_like(y)
            E2m = lambda v2, e: 0.5 * m2 * v2**2 + 0.5 * k2 * e**2
            W = torch.zeros_like(y); Smax = torch.zeros_like(y); exc = torch.full_like(y, -float("inf")); tot_exc = exc.clone()
            Em0 = model.energy(x); res_max = torch.zeros_like(y); drift = torch.zeros_like(y)
            ys, xs, vs, Es, D = [y[:, 0].clone()], [x2[:, 0].clone()], [], [], []
            for k in range(N_STEPS):
                Fa = 0.5 * (Fe[:, k:k + 1] + Fe[:, k + 1:k + 2])

                def hfun(u):
                    xr1, dq = model.velocity(x, u + u0)
                    dx2 = v2 + (Fa - u) / (2 * m2)
                    return u - k2 * (e + 0.5 * (dx2 - dq)), xr1, dq, dx2
                uc = k2 * e
                h0 = hfun(uc)[0]
                lo, hi = uc - h0.abs() - 1e-300, uc + h0.abs() + 1e-300
                for _ in range(60):
                    mid = 0.5 * (lo + hi)
                    hm = hfun(mid)[0]
                    hi = torch.where(hm > 0, mid, hi); lo = torch.where(hm > 0, lo, mid)
                u = 0.5 * (lo + hi)
                hres, xr1, dq, dx2 = hfun(u)
                res_max = torch.maximum(res_max, hres.abs() / amps)
                e0 = model.energy(x)
                x1 = torch.cat([xr1, x[:, model.n_ren:] + dq], 1)
                vs.append((model.energy(x1) - e0 - (u + u0) * dq)[:, 0].clone()); Es.append(e0[:, 0].clone())
                v2 = v2 + (Fa - u) / m2; x2 = x2 + dx2; e = e + dx2 - dq; x = x1
                y = model.output(x, u + u0)[:, :1]
                drift = torch.maximum(drift, (e - (x2 - y)).abs())
                W = W + Fa * dx2
                Smax = torch.maximum(Smax, W)
                d = E2m(v2, e) - W
                exc = torch.maximum(exc, d); D.append(d[:, 0].clone())
                tot_exc = torch.maximum(tot_exc, d + model.energy(x) - Em0)
                ys.append(y[:, 0].clone()); xs.append(x2[:, 0].clone())
            Y = torch.stack(ys, 1).numpy() * y_std + y_mean; X2 = torch.stack(xs, 1).numpy() * y_std + y_mean
            Vs = torch.stack(vs, 1).numpy(); EE = torch.stack(Es, 1).numpy(); Dn = torch.stack(D, 1).numpy()
            for i, (kk, mm, aa) in enumerate(CPM.CONFIGS):
                Sx = float(Smax[i, 0])
                extra = {"k2": kk, "m2": mm, "A": aa, "diverged": not bool(np.isfinite(Y[i]).all()), "iter_resid_max": float(res_max[i, 0]),
                         "n_iter_not_converged": 0, "struct_excess_over_S": float(exc[i, 0]) / Sx, "n_samples_struct_excess": int((Dn[i] > 1e-9 * Sx).sum()),
                         "total_excess_over_S": float(tot_exc[i, 0]) / Sx, "S": Sx, "extension_drift_max": float(drift[i, 0])}
                rows["coupled_mid"].append(metrics(Y[i], ref["coupled_y"][i], X2[i], ref["coupled_x2"][i], extra, Vs[i], EE[i]))
            np.savez_compressed(out / f"{run.name}_coupled_mid.npz", y=Y.astype(np.float32), x2=X2.astype(np.float32))
    r0 = json.loads(res_f.read_text())
    (out / f"{run.name}.json").write_text(json.dumps({"cond": run.parent.name, "seed": run.name, "run": str(run), "cls": name, "own_kind": kind,
                                                       "best_val_rmse": r0.get("best_val_rmse"), "test_stop_rmse": r0.get("test_stop_rmse"),
                                                       "n_params_model": r0.get("n_params_model"), "energy_fix": getattr(model, "energy_fix", None),
                                                       "dg_iters": getattr(model, "dg_iters", None), "time_s": time.time() - t_all, **rows}, indent=1))
    print(run, f"{time.time() - t_all:.0f} s", flush=True)


def metrics(y, ry, x2, rx, extra, v, E):
    fin = bool(np.isfinite(y).all())
    res_pred, res_true = float(y[-TAIL:].mean()), float(ry[-TAIL:].mean())
    d = {**extra, "finite": fin, "residual_pred_um": res_pred * 1e6, "residual_true_um": res_true * 1e6, "residual_ratio": res_pred / res_true,
         "rest_std_pred_um": float(y[-TAIL:].std()) * 1e6, "rest_std_true_um": float(ry[-TAIL:].std()) * 1e6,
         "drift_pred_um": float(y[-TAIL // 2:].mean() - y[-TAIL:-TAIL // 2].mean()) * 1e6,
         "drift_true_um": float(ry[-TAIL // 2:].mean() - ry[-TAIL:-TAIL // 2].mean()) * 1e6,
         "model_rmse_um": float(np.sqrt(np.mean((y - ry)**2))) * 1e6, "peak_y_true_um": float(np.max(np.abs(ry))) * 1e6}
    if x2 is not None:
        d["outer_rmse_um"] = float(np.sqrt(np.mean((x2 - rx)**2))) * 1e6
        d["outer_rmse_over_peak_true"] = float(np.sqrt(np.mean((x2 - rx)**2)) / np.max(np.abs(rx)))
    if v is not None:
        rng = float(E.max() - E.min()) or 1.0
        d["own_viol_max_rel"] = float(v.max() / rng); d["own_n_viol"] = int((v > 1e-9 * rng).sum())
    return d


def rested(r):
    """静止した：残る振動が max(真の 3 倍, 1 µm) 以下で，漂いの大きさが max(真の漂いの 3 倍, 1 µm) 以下，かつ有限.
    （柔らかい構造の組 (0.1, 30) では真の系も減衰のない質量がゆっくり揺れ続けるので，漂いも真の値と比べる。11-06 に直した）"""
    return bool(r["finite"] and not r.get("diverged", False) and r["rest_std_pred_um"] <= max(3 * r["rest_std_true_um"], 1.0)
                and abs(r["drift_pred_um"]) <= max(3 * abs(r["drift_true_um"]), 1.0))


def summarize(a):
    out = Path(a.out)
    conds = {}
    for d in [out] + [Path(x) for x in (a.also or [])]:                # --also：ほかの出力のフォルダの run も同じ表に（11-06 夜：型 3 の行を提案の隣に）
        for f in sorted(glob.glob(str(d / "runs" / "*" / "s*.json"))):
            r = json.loads(Path(f).read_text())
            if not any(q["seed"] == r["seed"] for q in conds.get(r["cond"], [])):
                conds.setdefault(r["cond"], []).append(r)
    # 並べ方：緩和なしの主の提案（E39cont）のすぐ後ろに，同じ形の緩和の型（relax-path・relax-input）を置く
    def _order(c):
        base = c.split("_relax-")[0].replace("_E39cont", "")
        prop = c.startswith("phhyst_") and ("E39cont" in c or "_relax-" in c)
        return (0 if prop else 1, base if prop else c, 0 if "E39cont" in c else 1 if "relax-path" in c else 2, c)
    conds = dict(sorted(conds.items(), key=lambda kv: _order(kv[0])))
    med = lambda v: float(np.median(v)) if len(v) else float("nan")
    L = ["# E55 課題 G：荷重 → 除荷 → 静止（記憶のデータで学習したモデル。自動生成：scripts/check_memory_baselines.py）", "",
         "静止 = 残る振動（最後の 2048 標本の標準偏差）が max(真の 3 倍, 1 µm) 以下，かつ漂い（最後の 1024 標本の平均 − その前の 1024 標本の平均）の大きさが max(真の漂いの 3 倍, 1 µm) 以下。",
         "構造の超過 = max_t [E2 − E2(0) − W]／max_t [E2(0) + W] > 1e-6 の設定がある seed。分母は seed × 設定（学習に失敗した seed は「失敗」に数える）。", ""]
    for part, title, ncfg in (("alone", "単体（力を直接入れる。A = 2, 4）", len(CPM.AMPS)), ("coupled", "構造つき（標本値の接続。(k2, m2) 3 通り × A 2 通り）", len(CPM.CONFIGS)),
                              ("coupled_mid", "構造つき（陰的でエネルギーの整合した接続：受動 REN だけ。同じ 6 通り）", len(CPM.CONFIGS))):
        L += [f"## {title}", "",
              "| 条件 | seed（失敗） | 検証 [µm] | 残留変位の比 中央値（最小〜最大） | 静止した数／全 | 残る振動 中央値 [µm]（真） | 漂いの大きさの最大 [µm] | 変位の RMS 誤差 中央値 [µm] | "
              + ("構造の変位の誤差／最大 中央値 | 発散・未収束 | 構造の超過の seed | 蓄積込みの超過の seed | " if part != "alone" else "")
              + "自分の不等式（種類）：破れた seed，最大／幅 |", "|---|---|---|---|---|---|---|---|---|" + ("---|---|---|---|" if part != "alone" else "")]
        for cond, rs in conds.items():
            ok = [r for r in rs if "failed" not in r]
            rows = [x for r in ok for x in r.get(part, [])]
            if part == "coupled_mid" and not rows:
                continue
            if not rows:
                L.append(f"| {cond} | 0（{len(rs)}） |" + " |" * 8); continue
            fin = [x for x in rows if x["finite"] and not x.get("diverged", False)]
            if not fin:
                L.append(f"| {cond} | {len(ok)}（{len(rs) - len(ok)}） | {med([r['best_val_rmse'] * 1e6 for r in ok]):.3g} | 全部が発散か非有限（{len(rows)} 設定） |" + " |" * 6); continue
            ratio = [x["residual_ratio"] for x in fin]
            ownk = ok[0]["own_kind"]
            if ownk == "none":
                own = "なし"
            else:
                nv = sum(1 for r in ok if any(x.get("own_n_viol", 0) > 0 for x in r.get(part, [])))
                own = f"{'端子' if ownk == 'port' else '内部'}：{nv}／{len(ok)}，{max(x.get('own_viol_max_rel', float('-inf')) for x in rows):.1e}"
            line = (f"| {cond} | {len(ok)}（{len(rs) - len(ok)}） | {med([r['best_val_rmse'] * 1e6 for r in ok]):.3g} | {med(ratio):.2f}（{min(ratio):.2f}〜{max(ratio):.2f}） | "
                    f"{sum(rested(x) for x in rows)}／{len(rows)} | {med([x['rest_std_pred_um'] for x in fin]):.3g}（{med([x['rest_std_true_um'] for x in fin]):.3g}） | "
                    f"{max(abs(x['drift_pred_um']) for x in fin):.3g} | {med([x['model_rmse_um'] for x in fin]):.3g} | ")
            if part != "alone":
                nex = sum(1 for r in ok if any(x["struct_excess_over_S"] > 1e-6 for x in r.get(part, [])))
                ntot = ("–" if ownk != "port" else str(sum(1 for r in ok if any((x["total_excess_over_S"] or 0) > 1e-6 for x in r.get(part, [])))))
                line += (f"{med([x['outer_rmse_over_peak_true'] for x in fin]):.3g} | {sum(x['diverged'] for x in rows)}・{sum(x['n_iter_not_converged'] > 0 for x in rows)} | "
                         f"{nex}／{len(ok)}（最大 {max(x['struct_excess_over_S'] for x in rows):.2e}） | {ntot} | ")
            L.append(line + f"{own} |")
        L.append("")
    L += ["## 構造つき：構造の組ごと（静止した数／seed × 振幅 2 通り，残留変位の比の範囲，構造の超過が出た seed）", "",
          "| 条件 | (k2, m2) = (0.1, 30) | (1, 10) | (3, 3) |", "|---|---|---|---|"]
    for cond, rs in conds.items():
        ok = [r for r in rs if "failed" not in r]
        cells = []
        for k2v, m2v in CPM.PAIRS:
            rows = [x for r in ok for x in r["coupled"] if x["k2"] == k2v and x["m2"] == m2v]
            fin = [x["residual_ratio"] for x in rows if x["finite"] and not x["diverged"]]
            nex = sum(1 for r in ok if any(x["struct_excess_over_S"] > 1e-6 for x in r["coupled"] if x["k2"] == k2v and x["m2"] == m2v))
            cells.append(f"{sum(rested(x) for x in rows)}／{len(rows)}，{(f'{min(fin):.2f}〜{max(fin):.2f}') if fin else '–'}，超過 {nex}／{len(ok)}")
        L.append(f"| {cond} | " + " | ".join(cells) + " |")
    L.append("")
    # 硬い組 (3, 3) を標本値の接続でつないだときの自励：静止の後半に真の 3 倍（かつ 1 µm）を超える振動が残るか，発散した設定のある seed
    L += ["## 硬い組 (k2, m2) = (3, 3)，標本値の接続：自励の seed（静止の区間の振動が max(真の 3 倍, 1 µm) を超えるか発散）", "",
          "| 条件 | 自励の seed／全 | 残る振動 中央値 [µm]（真） | 発散した設定 |", "|---|---|---|---|"]
    for cond, rs in conds.items():
        ok = [r for r in rs if "failed" not in r]
        rows = [(r["seed"], x) for r in ok for x in r.get("coupled", []) if x["k2"] == 3.0 and x["m2"] == 3.0]
        if not rows:
            continue
        osc = lambda x: (not x["finite"]) or x.get("diverged", False) or x["rest_std_pred_um"] > max(3 * x["rest_std_true_um"], 1.0)
        nse = len({sd for sd, x in rows if osc(x)})
        fin = [x for _, x in rows if x["finite"] and not x.get("diverged", False)]
        L.append(f"| {cond} | {nse}／{len(ok)} | {med([x['rest_std_pred_um'] for x in fin]):.3g}（{med([x['rest_std_true_um'] for x in fin]):.3g}） | "
                 f"{sum(1 for _, x in rows if x.get('diverged', False) or not x['finite'])}／{len(rows)} |")
    L.append("")
    for spec in (a.port_extra or []):                                    # 型 3 などのポート結合（check_port_memory.py --condition の results.json）
        lab, pth = spec.split("=", 1)
        if not Path(pth).exists():
            L += [f"## {lab} のポート結合：まだない（{pth}）", ""]; continue
        d = json.loads(Path(pth).read_text())
        rows = [x for r in d["runs"] for x in r["rows"]]
        ratio = [x["residual_ratio"] for x in rows]
        nst = sum(1 for x in rows if x["rest_std_pred_um"] <= max(3 * x["rest_std_true_um"], 1.0))
        nex = sum(1 for r in d["runs"] if any(x["max_excess_over_bound"] > 1e-6 for x in r["rows"]))
        L += [f"## {lab} のポート結合（入力の半刻みごとの中点則。同じ構造・同じ荷重・同じ参照解。{pth}）", "",
              "| seed | 残留変位の比 中央値（最小〜最大） | 静止した数（振動の基準）／全 | 残る振動 中央値 [µm]（真） | 構造の変位の誤差／最大 中央値 | 全体のエネルギー／上界 の最大 | 超過の seed |",
              "|---|---|---|---|---|---|---|",
              f"| {len(d['runs'])} | {med(ratio):.2f}（{min(ratio):.2f}〜{max(ratio):.2f}） | {nst}／{len(rows)} | {med([x['rest_std_pred_um'] for x in rows]):.3g}（{med([x['rest_std_true_um'] for x in rows]):.3g}） | "
              f"{med([x['outer_rmse_over_peak_true'] for x in rows]):.3g} | {max(x['max_total_ratio'] for x in rows):.12g} | {nex}／{len(d['runs'])} |", ""]
    if a.prop_port and Path(a.prop_port).exists():
        d = json.loads(Path(a.prop_port).read_text())
        rows = [x for r in d["runs"] for x in r["rows"]]
        ratio = [x["residual_ratio"] for x in rows]
        L += ["## 提案のポート結合（既存の結果：runs/_memory_port_20261105/port_memory。入力の半刻みごとの中点則。同じ構造・同じ荷重・同じ参照解）", "",
              "| seed | 残留変位の比 中央値（最小〜最大） | 残る振動 中央値 [µm]（真） | 構造の変位の誤差／最大 中央値 | 全体のエネルギー／上界 の最大 |", "|---|---|---|---|---|",
              f"| {len(d['runs'])} | {med(ratio):.2f}（{min(ratio):.2f}〜{max(ratio):.2f}） | {med([x['rest_std_pred_um'] for x in rows]):.3g}（{med([x['rest_std_true_um'] for x in rows]):.3g}） | "
              f"{med([x['outer_rmse_over_peak_true'] for x in rows]):.3g} | {max(x['max_total_ratio'] for x in rows):.12g} |", ""]
    txt = "\n".join(L)
    (out / "memory_baselines.md").write_text(txt); print(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["prepare", "run", "summarize"])
    ap.add_argument("--run"); ap.add_argument("--out", required=True); ap.add_argument("--prop-port", default=None)
    ap.add_argument("--also", nargs="*", default=None, help="summarize：ほかの出力のフォルダ（runs/ の下の run も同じ表に）")
    ap.add_argument("--port-extra", nargs="*", default=None, help="summarize：札=ポート結合の results.json（型 3 など）")
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    {"prepare": prepare, "run": run_one, "summarize": summarize}[a.part](a)


if __name__ == "__main__":
    main()
