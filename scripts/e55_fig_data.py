#!/usr/bin/env python3
"""図のデータ（推論だけ。記憶のデータ boucwen_mem_v1 で学習した主のモデル，緩和は静止で消える形）.

  python scripts/e55_fig_data.py pick                         # 残留変位の比（A = 4）が中央の seed を選ぶ
  python scripts/e55_fig_data.py model   --seed sN --out DIR  # (q, z) の軌道，静止の曲線，傾き，蓄積関数，内部要素だけの 1 周
  python scripts/e55_fig_data.py stages  --seed sN --out DIR  # 1 小刻みの 7 段のエネルギー（model.step とビット単位で一致を確かめる）
  python scripts/e55_fig_data.py connect --seed sN --out DIR  # 構造 (k2, m2) = (3, 3)，A = 4：ポートの接続と標本値の接続の時系列（エネルギーつき）
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import check_port_memory as CPM  # noqa: E402
from eval_hyst import load_run  # noqa: E402

COND = "phhyst_n_path-2_dg_iters-2_energy_fix-True_sym-True_input_interp-quadratic_relax-path_g_max-10_E55cont"
RUNS = Path("runs/boucwen_mem_v1") / COND
MEM_M = ROOT / "runs/_E55_20261105/memory_test_M"
RAMP, HOLD, REST = CPM.RAMP, CPM.HOLD, CPM.REST
N = 2 * RAMP + HOLD + REST
F64 = torch.float64


def pick(_):
    ref = np.load(MEM_M / "reference_baselines.npz")
    true = float(ref["alone_y"][1][-CPM.STOP_TAIL:].mean())
    rows = []
    for s in range(10):
        y = np.load(MEM_M / "runs" / COND / f"s{s}_alone.npz")["y"][1]
        rows.append((float(y[-CPM.STOP_TAIL:].mean()) / true, s))
    rows.sort()
    print(rows)
    print("中央の seed（下側）: s%d" % rows[4][1])


def setup(seed):
    a, cfg, ds, norm, model, enc = load_run(RUNS / seed)
    torch.set_num_threads(1)
    return a, cfg, ds, norm, model, enc


def settled(model, enc, norm, n_lag):
    um, us, ym, ys = float(norm.um[0]), float(norm.us[0]), float(norm.ym[0]), float(norm.ys[0])
    u0 = torch.full((1, 1), -um / us, dtype=F64)
    x = enc(u0[:, None, :].expand(1, n_lag, 1), torch.full((1, n_lag, 1), -ym / ys, dtype=F64))
    for _ in range(CPM.SETTLE):
        x = model.step(x, u0, u0)
    return x, u0, um, us, ym, ys


@torch.no_grad()
def cmd_model(a):
    args, cfg, ds, norm, model, enc = setup(a.seed)
    ts = float(cfg["Ts"])
    x0, u0, um, us, ym, ys = settled(model, enc, norm, args["n_lag"])
    shape = torch.as_tensor(CPM.load_shape(np.arange(N + 1) * ts, ts, RAMP, HOLD), dtype=F64)
    out = {}
    for A in CPM.AMPS:
        F = A * shape + u0[0, 0]
        x = x0.clone(); rec = []
        for k in range(N):
            rec.append(x[0, :3].numpy().copy())
            x = model.step(x, F[k:k + 1][None], F[k + 1:k + 2][None])
        rec.append(x[0, :3].numpy().copy()); rec = np.array(rec)
        q = torch.as_tensor(rec[:, 0], dtype=F64)[:, None]
        xq = torch.cat([q, torch.zeros_like(q), torch.zeros_like(q), torch.zeros_like(q)], 1)
        y = model.output(xq, None)[:, 0].numpy() * ys + ym
        out[f"A{int(A)}_y_um"] = y * 1e6; out[f"A{int(A)}_q"] = rec[:, 0]; out[f"A{int(A)}_p"] = rec[:, 1]; out[f"A{int(A)}_z"] = rec[:, 2]
    qmax = float(np.abs(out["A4_q"]).max()); zmax = float(np.abs(out["A4_z"]).max())
    # 静止の曲線 z = −V'(q)
    qg = torch.linspace(-1.3 * qmax, 1.3 * qmax, 241, dtype=F64)[:, None]
    gv = model._jet(qg)[1][:, 0]
    xq = torch.cat([qg, torch.zeros_like(qg), torch.zeros_like(qg), torch.zeros_like(qg)], 1)
    out["rest_q"] = qg[:, 0].numpy(); out["rest_z"] = (-gv).numpy(); out["rest_y_um"] = model.output(xq, None)[:, 0].numpy() * ys * 1e6 + ym * 1e6
    # 傾きと蓄積関数
    zg = torch.linspace(-1.3 * zmax, 1.3 * zmax, 241, dtype=F64)[:, None]
    aL, aU = model._a(zg)
    phi = model.phi_ref(zg); S = model.storage_fn(zg)
    out["el_z"] = zg[:, 0].numpy(); out["el_phi"] = phi[:, 0].numpy(); out["el_aL"] = aL[:, 0].numpy(); out["el_aU"] = aU[:, 0].numpy(); out["el_S"] = S[:, 0].numpy()
    # 内部要素だけ：q を三角波で動かす（緩和なし）
    Q = qmax; n_leg = 1200; dq = Q / n_leg
    z = torch.zeros(1, 1, dtype=F64); qs, zs, Ds, q = [], [], [], 0.0
    Dacc = 0.0
    legs = [(+1, n_leg)] + [(-1, 2 * n_leg), (+1, 2 * n_leg)] * 3
    for sgn, n in legs:
        d = torch.full((1, 1), sgn * dq, dtype=F64)
        for _ in range(n):
            z1, sl, dD = model.hyst_path(z, d)
            Dacc += float(dD[0, 0] * d[0, 0]); z = z1; q += sgn * dq
            qs.append(q); zs.append(float(z[0, 0])); Ds.append(Dacc)
    out["loop_q"] = np.array(qs); out["loop_z"] = np.array(zs); out["loop_D"] = np.array(Ds)
    b = float(model.B.weight[0, 0]); out["b"] = b; out["y_bias"] = float(model.y_bias[0]); out["y_std"] = ys; out["y_mean"] = ym; out["u_std"] = us
    out["dt"] = float(model.dt); out["substeps"] = int(model.substeps); out["ts"] = ts
    np.savez(Path(a.out) / f"model_{a.seed}.npz", **out)
    print("b", b, "dt", model.dt, "substeps", model.substeps, "ys", ys, "us", us, "qmax", qmax, "zmax", zmax)
    print("残留 A=4 y", out["A4_y_um"][-2048:].mean(), "z", out["A4_z"][-2048:].mean(), "q", out["A4_q"][-2048:].mean())
    print("|V'(q*) + z*| A=4", abs(float(model._jet(torch.tensor([[out['A4_q'][-1]]], dtype=F64))[1][0, 0]) + out["A4_z"][-1]))
    print("aL 範囲", out["el_aL"].min(), out["el_aL"].max(), "aU 範囲", out["el_aU"].min(), out["el_aU"].max(), "phi 範囲", out["el_phi"].min(), out["el_phi"].max())


@torch.no_grad()
def step_stages(model, x, u, un):
    """model.step と同じ順で 1 標本を回し，各小刻みの 7 段の直後のエネルギーと供給を返す."""
    q, p, z = x[:, :1], x[:, 1:2], x[:, 2:2 + model.m]
    uf = model._u_at(x, u, un)
    n = model.substeps; h = model.dt / n
    E = lambda: model.energy(torch.cat([q, p, z], 1))[0, 0].item()
    rows = []
    for i in range(n):
        ua, ub = uf(i / n), uf((i + 1) / n)
        r = {"E0": E()}
        p = p / (1 + h / 2 * model.damping_rate(q, p, ua)); r["D1"] = E()
        z = z / (1 + h / 2 * model.relax_rate(q, p, ua)); r["R1"] = E()
        Bu = model._force_in(ua); p1 = p + h / 2 * Bu; r["sup1"] = (h / 2 * Bu * (p + p1) / 2)[0, 0].item(); p = p1; r["I1"] = E()
        q0, p0, z0 = q, p, z
        q, p, z = model._core(q, p, z, h); r["C"] = E()
        r["dq"] = (q - q0)[0, 0].item(); r["rej"] = bool((q == q0).all() and (p == p0).all())
        Bu = model._force_in(ub); p1 = p + h / 2 * Bu; r["sup2"] = (h / 2 * Bu * (p + p1) / 2)[0, 0].item(); p = p1; r["I2"] = E()
        z = z / (1 + h / 2 * model.relax_rate(q, p, ub)); r["R2"] = E()
        p = p / (1 + h / 2 * model.damping_rate(q, p, ub)); r["D2"] = E()
        r["p"] = p[0, 0].item(); r["z"] = z[0, 0].item(); r["q"] = q[0, 0].item()
        rows.append(r)
    x1 = torch.cat([q, p, z, u], 1)
    return x1, rows


@torch.no_grad()
def cmd_stages(a):
    args, cfg, ds, norm, model, enc = setup(a.seed)
    um, us, ym, ys = float(norm.um[0]), float(norm.us[0]), float(norm.ym[0]), float(norm.ys[0])
    tr = ds["train"]
    u = torch.as_tensor((np.asarray(tr["u"]) - np.asarray(norm.um)) / np.asarray(norm.us), dtype=F64)
    y = torch.as_tensor((np.asarray(tr["y"]) - np.asarray(norm.ym)) / np.asarray(norm.ys), dtype=F64)
    print("train の形", u.shape, y.shape)
    if u.ndim == 2:
        u, y = u[None], y[None]
    u0, y0 = u[:1], y[:1]
    nl = args["n_lag"]
    x = enc(u0[:, :nl], y0[:, :nl])
    L = min(u0.shape[1] - 1, nl + 3000)
    rows = []
    for k in range(nl, L):
        ub, un = u0[:, k], u0[:, k + 1]
        xs, r = step_stages(model, x, ub, un)
        xr = model.step(x, ub, un)
        if not torch.equal(xs, xr):
            raise AssertionError("段の再現が model.step と違う")
        for i, q in enumerate(r):
            q["k"] = k; q["i"] = i
        rows += r
        x = xr
    keys = ["E0", "D1", "R1", "I1", "C", "I2", "R2", "D2"]
    A = np.array([[r[k] for k in keys] for r in rows])
    d = np.diff(A, axis=1)                                    # 7 段の増分
    print("増分の中央値の大きさ（D1 R1 I1 C I2 R2 D2）", np.median(np.abs(d), axis=0))
    print("最大の大きさ", np.abs(d).max(axis=0))
    print("正の増分の最大（I 以外）", [float(d[:, j].max()) for j in (0, 1, 3, 5, 6)])
    print("棄却の数", sum(r["rej"] for r in rows), "／", len(rows))
    print("供給との差の最大 |ΔI − supply|", float(np.abs(d[:, 2] - np.array([r['sup1'] for r in rows])).max()), float(np.abs(d[:, 4] - np.array([r['sup2'] for r in rows])).max()))
    Dd = -(d[:, 0] + d[:, 6]); Rd = -(d[:, 1] + d[:, 5]); Cd = -d[:, 3]; Id = d[:, 2] + d[:, 4]
    print("比の分位（0.5,0.9,0.99）：D/|I|", np.quantile(Dd / np.abs(Id), [.5, .9, .99]), "R/|I|", np.quantile(Rd / np.abs(Id), [.5, .9, .99]), "C/|I|", np.quantile(Cd / np.abs(Id), [.5, .9, .99]))
    score = np.minimum(np.minimum(Dd, Cd), np.abs(Id)) * np.minimum(Rd / np.maximum(Dd, 1e-300), 1.0) ** 0.25 * (Id > 0)
    order = np.argsort(-score)[:6]
    for j in order:
        print("候補 k", rows[j]["k"], "i", rows[j]["i"], "増分", d[j])
    best = int(order[0])
    json.dump({"keys": keys, "E": A[best].tolist(), "sup1": rows[best]["sup1"], "sup2": rows[best]["sup2"], "k": rows[best]["k"], "i": rows[best]["i"],
               "dq": rows[best]["dq"], "p": rows[best]["p"], "z": rows[best]["z"], "q": rows[best]["q"], "E_unit_J": float(us * ys)},
              open(Path(a.out) / f"stages_{a.seed}.json", "w"), indent=1)
    np.savez_compressed(Path(a.out) / f"stages_all_{a.seed}.npz", d=d, sup1=np.array([r['sup1'] for r in rows]), sup2=np.array([r['sup2'] for r in rows]))


@torch.no_grad()
def cmd_connect(a):
    args, cfg, ds, norm, model, enc = setup(a.seed)
    ts = float(cfg["Ts"])
    x0, u0, um, us, ym, ys = settled(model, enc, norm, args["n_lag"])
    k2 = torch.tensor([[a.k2]], dtype=F64); m2 = torch.tensor([[a.m2]], dtype=F64); A = a.A
    out = {}
    # ---- ポート
    n = int(model.substeps)
    tt = (np.arange(N)[:, None] + (np.arange(2 * n)[None, :] + 0.5) / (2 * n)) * ts
    shape = torch.as_tensor(CPM.load_shape(tt, ts, RAMP, HOLD), dtype=F64)
    x = x0.clone(); y0 = model.output(x, u0)[:, :1]
    x2 = y0.clone(); e = torch.zeros_like(y0); p2 = torch.zeros_like(y0)
    m2t = m2 * float(model.dt)**2; b = model.B.weight[0, 0].detach().double()
    E2f = lambda e, p2: p2**2 / (2 * m2t) + 0.5 * k2 * e**2
    tot0 = model.energy(x) + E2f(e, p2); W = torch.zeros_like(tot0)
    Y, X2, Et, Bd, Em = [y0[0, 0].item()], [x2[0, 0].item()], [tot0[0, 0].item()], [tot0[0, 0].item()], [model.energy(x)[0, 0].item()]
    for k in range(N):
        F = A * shape[k][None, :]
        x, e, p2, x2, sup, work, rr = CPM.step_port_forced(model, x, e, p2, x2, k2, m2t, b, F)
        W = W + work
        tot = model.energy(x) + E2f(e, p2)
        Y.append(model.output(x, u0)[0, 0].item()); X2.append(x2[0, 0].item()); Et.append(tot[0, 0].item()); Bd.append((tot0 + W)[0, 0].item()); Em.append(model.energy(x)[0, 0].item())
    out["port_y_um"] = np.array(Y) * ys * 1e6 + ym * 1e6; out["port_x2_um"] = np.array(X2) * ys * 1e6 + ym * 1e6; out["port_E"] = np.array(Et); out["port_B"] = np.array(Bd); out["port_Em"] = np.array(Em)
    # ---- 標本値の接続（check_memory_baselines と同じ）
    shp = torch.as_tensor(CPM.load_shape(np.arange(N + 1) * ts, ts, RAMP, HOLD), dtype=F64)
    Fe = A * shp[None, :]
    x = x0.clone(); y = model.output(x, u0)[:, :1]
    x2, v2 = y.clone(), torch.zeros_like(y); fk = k2 * (x2 - y)
    E2g = lambda x2, v2, y: 0.5 * m2 * v2**2 + 0.5 * k2 * (x2 - y)**2
    Em0 = model.energy(x); E20 = E2g(x2, v2, y); W = torch.zeros_like(y)
    Y, X2, Et, Bd, Es, Bs = [y[0, 0].item()], [x2[0, 0].item()], [(Em0 + E20)[0, 0].item()], [(Em0 + E20)[0, 0].item()], [E20[0, 0].item()], [E20[0, 0].item()]
    nit = 0
    for k in range(N):
        Fa = 0.5 * (Fe[:, k:k + 1] + Fe[:, k + 1:k + 2])
        f1 = fk
        for it in range(50):
            x1 = model.step(x, fk + u0, f1 + u0); y1 = model.output(x1, f1 + u0)[:, :1]
            v21 = v2 + (Fa - 0.5 * (fk + f1)) / m2; x21 = x2 + 0.5 * (v2 + v21)
            f_new = k2 * (x21 - y1)
            if float((f_new - f1).abs().max() / A) <= 1e-9:
                break
            if it == 49:
                nit += 1; break
            f1 = f_new
        W = W + Fa * (x21 - x2)
        x, y, x2, v2, fk = x1, y1, x21, v21, f1
        E2 = E2g(x2, v2, y)
        Y.append(y[0, 0].item()); X2.append(x2[0, 0].item()); Et.append((model.energy(x) + E2)[0, 0].item()); Bd.append((Em0 + E20 + W)[0, 0].item()); Es.append(E2[0, 0].item()); Bs.append((E20 + W)[0, 0].item())
    out["samp_y_um"] = np.array(Y) * ys * 1e6 + ym * 1e6; out["samp_x2_um"] = np.array(X2) * ys * 1e6 + ym * 1e6; out["samp_E"] = np.array(Et); out["samp_B"] = np.array(Bd); out["samp_E2"] = np.array(Es); out["samp_B2"] = np.array(Bs)
    out["ts"] = ts; out["E_unit_J"] = us * ys; out["notconv"] = nit
    np.savez_compressed(Path(a.out) / f"connect_k{a.k2}_m{a.m2}_A{A}_{a.seed}.npz", **out)
    print(a.seed, "port: 最大 E/B", float(np.max(out["port_E"] / out["port_B"])), "残留", out["port_y_um"][-2048:].mean(), " 標本: 最大 E2 − B2 ／ 最大 B2", float(np.max(out["samp_E2"] - out["samp_B2"]) / np.max(out["samp_B2"])), "残留", out["samp_y_um"][-2048:].mean(), "未収束", nit, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--seed", default="s0")
    ap.add_argument("--out", default=str(ROOT / "runs/_E55_20261105/fig_data"))
    ap.add_argument("--k2", type=float, default=3.0); ap.add_argument("--m2", type=float, default=3.0); ap.add_argument("--A", type=float, default=4.0)
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    {"pick": pick, "model": cmd_model, "stages": cmd_stages, "connect": cmd_connect}[a.cmd](a)
