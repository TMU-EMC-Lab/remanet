#!/usr/bin/env python3
"""図に使う波形を pgfplots の座標（.tex）へ書き出す（11-08）.
  python scripts/e55_lab_fig.py mem | bw | mr | errors | toy
出力：runs/_E55_20261105/fig_data/lab/*.tex と errors_*.json
"""
from __future__ import annotations
import glob, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from e55_fig_export import add, simplify, rdp  # noqa: E402

FD = ROOT / "runs/_E55_20261105/fig_data"; OUT = FD / "lab"; OUT.mkdir(exist_ok=True, parents=True)
MEM_M = ROOT / "runs/_E55_20261105/memory_test_M"
ROOTS = [str(ROOT / "runs"), "runs"]


def pulse(n, A, sig):
    s = np.zeros(n)
    i = np.arange(n)
    up = i < 750; s[up] = np.sin(np.pi / 2 * i[up] / 750) ** 2
    hold = (i >= 750) & (i < 1125); s[hold] = 1.0
    dn = (i >= 1125) & (i < 1875); s[dn] = np.cos(np.pi / 2 * (i[dn] - 1125) / 750) ** 2
    return A * sig * s


def cmd_mem():
    ref = np.load(MEM_M / "reference_baselines.npz")
    ts = float(ref["ts"]); sig = float(ref["u_std"])
    n = ref["alone_y"].shape[1]; t = np.arange(n) * ts
    for row, A in enumerate((2, 4)):
        y = ref["alone_y"][row] * 1e3; F = pulse(n, A, sig)
        with open(OUT / f"mem_F_A{A}.tex", "w") as f:
            add(f, f"memF{A}", *simplify(t, F, 0.006, 0.15))
        with open(OUT / f"mem_y_A{A}.tex", "w") as f:
            add(f, f"memY{A}", *simplify(t, y, 0.006, 0.0015))
        j = rdp(y, F, 0.0015, 0.2)
        with open(OUT / f"mem_loop_A{A}.tex", "w") as f:
            add(f, f"memL{A}", y[j], F[j])
        print(f"A={A}: F 最大 {F.max():.1f} N，y 最大 {y.max():.3f} mm，残留 {y[-2048:].mean():.4f} mm，点 {len(j)}")


def cmd_bw():
    d = np.load(ROOT / "data/boucwen_v1_1p/data.npz")
    ts = 1 / 750.0
    u = d["train_u"][0, :, 0]; x = d["train_x"][0]; y = x[:, 0] * 1e3; z = x[:, 2]
    t = np.arange(len(u)) * ts
    print("学習 u の標準偏差", u.std(), "y の標準偏差 [mm]", y.std(), "z の範囲", z.min(), z.max())
    w = (t >= 2.0) & (t < 3.0)
    with open(OUT / "bw_u_zoom.tex", "w") as f:
        add(f, "bwU", t[w] - 2.0, u[w], fy="{:.4g}")
    with open(OUT / "bw_y_zoom.tex", "w") as f:
        add(f, "bwY", t[w] - 2.0, y[w], fy="{:.4g}")
    with open(OUT / "bw_u_full.tex", "w") as f:
        add(f, "bwU", *simplify(t, u, 0.02, 2.0, nb=300), fy="{:.4g}")
    with open(OUT / "bw_y_full.tex", "w") as f:
        add(f, "bwY", *simplify(t, y, 0.02, 0.03, nb=300), fy="{:.4g}")
    # 復元力のループ：大きな往復を含む窓
    w2 = (t >= 2.0) & (t < 2.6)
    with open(OUT / "bw_loop_zoom.tex", "w") as f:
        add(f, "bwL", y[w2], z[w2], fy="{:.4g}")
    with open(OUT / "bw_loop_full.tex", "w") as f:
        j = rdp(y, z, 0.01, 1.0)
        print("loop 点", len(j))
        add(f, "bwLf", y[j], z[j], fy="{:.4g}")
    us = d["test_sinesweep_u"][0, :, 0]; ys = d["test_sinesweep_y"][0, :, 0] * 1e3; ts2 = np.arange(len(us)) * ts
    with open(OUT / "bw_ss_u.tex", "w") as f:
        add(f, "bwU", *simplify(ts2, us, 0.5, 1.0, nb=350), fy="{:.4g}")
    with open(OUT / "bw_ss_y.tex", "w") as f:
        add(f, "bwY", *simplify(ts2, ys, 0.5, 0.02, nb=350), fy="{:.4g}")
    # 周波数の範囲の確認
    U = np.abs(np.fft.rfft(u)); fr = np.fft.rfftfreq(len(u), ts); on = fr[U > 0.1 * U.max()]
    print("multisine の周波数の範囲 [Hz]", on.min(), on.max(), "sinesweep の長さ [s]", len(us) * ts)


def cmd_mr():
    d = np.load(ROOT / "data/mrdamper/data.npz")
    V, F = d["V"], d["F"]; ts = 0.005; t = np.arange(len(V)) * ts
    x = np.cumsum(V) * ts
    print("V の標準偏差", V.std(), "F の標準偏差", F.std(), "x の範囲（積分）", x.min(), x.max())
    for name, a, sty in (("V", V, "mrV"), ("F", F, "mrF")):
        j = rdp(t, a, 0.012, 0.25 if name == "V" else 1.2)
        print(name, "点", len(j))
        with open(OUT / f"mr_{name}.tex", "w") as f:
            add(f, sty, t[j], a[j], fy="{:.4g}")
    tr = np.arange(0, 2000)
    j = rdp(V[tr], F[tr], 0.15, 0.9)
    print("F-V 点", len(j))
    with open(OUT / "mr_FV.tex", "w") as f:
        add(f, "mrFV", V[tr][j], F[tr][j], fx="{:.4g}", fy="{:.4g}")
    w3 = (t >= 3.0) & (t < 4.2)
    with open(OUT / "mr_FV_zoom.tex", "w") as f:
        add(f, "mrFVz", V[w3], F[w3], fx="{:.4g}", fy="{:.4g}")
    with open(OUT / "mr_Fx_zoom.tex", "w") as f:
        add(f, "mrFxz", x[w3], F[w3], fx="{:.4g}", fy="{:.4g}")
    k = rdp(x[tr], F[tr], 0.05, 0.9)
    print("F-x 点", len(k))
    with open(OUT / "mr_Fx.tex", "w") as f:
        add(f, "mrFx", x[tr][k], F[tr][k], fx="{:.4g}", fy="{:.4g}")
    # 予測
    conds = {"prop": "hystport_n_hyst-4_relax-path_g_max-100_vzero", "spencer": "mr_spencer", "subnet": "subnet_deepsi_it3000", "phdg": "phnn_dg_port_n_x-3_dt-0.3_width-10_dg_iters-5_energy_fix-True_vzero"}
    for key, cond in conds.items():
        fs = {}
        for r in ROOTS:
            for g in glob.glob(f"{r}/mrdamper/{cond}/s*/result.json"):
                s = Path(g).parent.name
                if s not in fs:
                    fs[s] = (json.loads(Path(g).read_text()).get("test_rmse"), g)
        if not fs:
            print(key, "なし"); continue
        vals = sorted((v[0], s) for s, v in fs.items() if v[0] is not None and np.isfinite(v[0]))
        med = vals[len(vals) // 2]; p = Path(fs[med[1]][1]).parent / "yhat.npy"
        print(key, "本数", len(vals), "中央の seed", med, "yhat あり", p.exists())
        if p.exists():
            yh = np.load(p).ravel(); print("  yhat", yh.shape)
            ty = t[-len(yh):]; Fy = F[-len(yh):]
            print("  rmse（全 / 後半 1499）", np.sqrt(np.mean((yh - Fy) ** 2)), np.sqrt(np.mean((yh[-1499:] - Fy[-1499:]) ** 2)))
            w = ty >= 10.0
            with open(OUT / f"mr_pred_{key}.tex", "w") as f:
                j = rdp(ty[w], yh[w], 0.012, 1.0)
                add(f, f"mrP{key}", ty[w][j], yh[w][j], fy="{:.4g}")
            with open(OUT / f"mr_err_{key}.tex", "w") as f:
                e = yh[w] - Fy[w]
                j = rdp(ty[w], e, 0.012, 0.7)
                add(f, f"mrE{key}", ty[w][j], e[j], fy="{:.4g}")
    w = t >= 10.0
    j = rdp(t[w], F[w], 0.012, 1.0)
    with open(OUT / "mr_pred_true.tex", "w") as f:
        add(f, "mrPtrue", t[w][j], F[w][j], fy="{:.4g}")


def cmd_errors():
    import summarize_e55 as S
    S.PROPOSED = "*_relax-path_g_max-10_E55*"
    TESTS = [("boucwen_v1_1p", "ms"), ("boucwen_v1_1p", "ss"), ("boucwen_v1_L1024", "ms"), ("boucwen_v1_L1024", "ss"), ("boucwen_extrap_v1", "lowfreq")]
    out = {}
    print([m[0] for m in S.MODELS])
    for dd, key in TESTS:
        load = S.lit_vals if dd in S.LIT else S.ext_vals
        p = S.pick(S.find(ROOTS, dd, S.PROPOSED), load)
        tt = {"提案": [float(v) for v in p[2][key]]}
        for name, old, new, newl in S.MODELS:
            b = S.pick([c for pat in new for c in S.find(ROOTS, dd, pat)], load)
            if b is None:
                continue
            tt[name] = [float(v) for v in b[2][key]]
            print(dd, key, name, b[1].name, np.median(tt[name]))
        out[f"{dd}:{key}"] = tt
    (OUT / "errors_bw.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    import e55_type3_stats as T
    mr = {}
    P = T.results(ROOTS, "hystport_n_hyst-4_relax-path_g_max-100_vzero")
    mr["提案"] = [float(P[s][1]) for s in sorted(P)]
    for name, conds in T.FAMILIES:
        b = T.pick(ROOTS, conds)
        if b:
            mr[name] = [float(b[2][s][1]) for s in sorted(b[2])]
            print(name, b[1], len(mr[name]), np.median(mr[name]))
    (OUT / "errors_mr.json").write_text(json.dumps(mr, ensure_ascii=False, indent=1))


def cmd_toy():
    # 例題 1：残留の仕組み（q, z の平面）。線形ばね k，粘性 c，傾き順序つきの Duhem，緩和 κ
    k, c, m = 1.0, 3.0, 1.0
    aL, aU = 0.6, 2.5
    def run(A, kap, T=120.0, h=0.002):
        n = int(T / h); q = p = z = 0.0; Q = np.zeros(n); Z = np.zeros(n); tt = np.arange(n) * h
        for i in range(n):
            t = i * h
            F = A * np.sin(np.pi * t / 20.0) ** 2 if t < 20.0 else 0.0
            a = aL if z * p >= 0 else aU
            dq = p; dp = -k * q - z - c * p + F; dz = a * p - kap * z
            q += h * dq; p += h * dp; z += h * dz
            Q[i] = q; Z[i] = z
        return tt, Q, Z
    with open(OUT / "toy_rest.txt", "w") as flog:
        for kap, tag in ((0.0, "none"), (0.04, "time")):
            for A in (0.6, 1.2, 1.8):
                tt, Q, Z = run(A, kap)
                print(tag, A, "最後 q, z", Q[-1], Z[-1], file=flog); print(tag, A, Q[-1], Z[-1])
                with open(OUT / f"toy_{tag}_A{int(A*10)}.tex", "w") as f:
                    j = rdp(Q, Z, 0.006, 0.006)
                    add(f, f"toyPl{tag}{int(A*10)}", Q[j], Z[j])
                with open(OUT / f"toyt_{tag}_A{int(A*10)}.tex", "w") as f:
                    a, b = simplify(tt, Q, 0.4, 0.006)
                    add(f, f"toyT{tag}{int(A*10)}", a, b)
    # 例題 2：離散化とエネルギー。硬化ばね V = q^2/2 + q^4/4，外力なし，刻み h
    V = lambda q: 0.5 * q ** 2 + 0.25 * q ** 4
    dV = lambda q: q + q ** 3
    def dg(q, qn):
        d = qn - q
        return (V(qn) - V(q)) / d if abs(d) > 1e-12 else dV(q)
    h = 0.4; N = int(60 / h); q0, p0 = 2.0, 0.0
    def energy(q, p):
        return 0.5 * p ** 2 + V(q)
    res = {}
    # 陽的 Euler
    q, p = q0, p0; Q = [q]; P = [p]
    for _ in range(N):
        q, p = q + h * p, p - h * dV(q)
        Q.append(q); P.append(p)
        if abs(q) > 50: break
    res["euler"] = (Q, P)
    # RK4
    def f(q, p): return p, -dV(q)
    q, p = q0, p0; Q = [q]; P = [p]
    for _ in range(N):
        k1 = f(q, p); k2 = f(q + h / 2 * k1[0], p + h / 2 * k1[1]); k3 = f(q + h / 2 * k2[0], p + h / 2 * k2[1]); k4 = f(q + h * k3[0], p + h * k3[1])
        q, p = q + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]), p + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        Q.append(q); P.append(p)
    res["rk4"] = (Q, P)
    # 離散勾配：不動点 m 回で打ち切り，補正あり／なし
    def dgstep(q, p, iters, fix):
        pn = p - h * dV(q); qn = q + h * p - 0.5 * h * h * dV(q)
        for _ in range(iters):
            pn = p - h * dg(q, qn); qn = q + h * 0.5 * (p + pn)
        pn = p - h * dg(q, qn)
        if fix:
            r = p ** 2 - 2 * (V(qn) - V(q))
            if r < 0:
                return q, p
            pn = np.sign(pn) * np.sqrt(r)
        return qn, pn
    for tag, it, fix in (("dg2", 2, False), ("dg2fix", 2, True), ("dg50", 50, False)):
        q, p = q0, p0; Q = [q]; P = [p]
        for _ in range(N):
            q, p = dgstep(q, p, it, fix); Q.append(q); P.append(p)
        res[tag] = (Q, P)
    E0 = energy(q0, p0)
    for tag, (Q, P) in res.items():
        Q = np.array(Q); P = np.array(P); E = 0.5 * P ** 2 + 0.5 * Q ** 2 + 0.25 * Q ** 4
        tt = np.arange(len(Q)) * h
        print(tag, "長さ", len(Q), "E の最大/E0", E.max() / E0, "末尾", E[-1] / E0, "最小", E.min() / E0)
        with open(OUT / f"toye_{tag}.tex", "w") as f:
            add(f, f"toyE{tag}", tt, np.minimum(E / E0, 1e3), fy="{:.5g}")
        with open(OUT / f"toyp_{tag}.tex", "w") as f:
            mk = np.abs(Q) < 6
            add(f, f"toyP{tag}", Q[mk], P[mk], fx="{:.4g}", fy="{:.4g}")
    th = np.linspace(0, 2 * np.pi, 121)


if __name__ == "__main__":
    {"mem": cmd_mem, "bw": cmd_bw, "mr": cmd_mr, "errors": cmd_errors, "toy": cmd_toy}[sys.argv[1]]()
