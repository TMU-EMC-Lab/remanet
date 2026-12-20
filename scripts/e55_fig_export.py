#!/usr/bin/env python3
"""e55_fig_data.py と memory_test の波形を，pgfplots の座標（.tex）に変換する（11-08）.
  python scripts/e55_fig_export.py model | overview | connect
出力：runs/_E55_20261105/fig_data/tex/*.tex（paper/figures/data/ に配置）
"""
from __future__ import annotations
import glob, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FD = ROOT / "runs/_E55_20261105/fig_data"; OUT = FD / "tex"; OUT.mkdir(exist_ok=True, parents=True)
MEM = ROOT / "runs/_E55_20261105/memory_test"; MEM_M = ROOT / "runs/_E55_20261105/memory_test_M"
PROP = "phhyst_n_path-2_dg_iters-2_energy_fix-True_sym-True_input_interp-quadratic_relax-path_g_max-10_E55cont"
SEED = "s9"


def rdp(x, y, eps_x, eps_y):
    """Ramer–Douglas–Peucker（x, y を eps で割って測る）。返り値は残す添字."""
    X, Y = np.asarray(x) / eps_x, np.asarray(y) / eps_y
    keep = np.zeros(len(X), bool); keep[0] = keep[-1] = True
    st = [(0, len(X) - 1)]
    while st:
        a, b = st.pop()
        if b <= a + 1:
            continue
        dx, dy = X[b] - X[a], Y[b] - Y[a]; n = np.hypot(dx, dy)
        d = np.abs(dy * (X[a + 1:b] - X[a]) - dx * (Y[a + 1:b] - Y[a])) / n if n > 0 else np.hypot(X[a + 1:b] - X[a], Y[a + 1:b] - Y[a])
        i = int(np.argmax(d))
        if d[i] > 1.0:
            m = a + 1 + i; keep[m] = True; st += [(a, m), (m, b)]
    return np.where(keep)[0]


def minmax(t, y, nb):
    """各区間の最小と最大を時刻の順に残す（振動の包絡を失わない間引き）."""
    idx = []
    for s in np.array_split(np.arange(len(y)), nb):
        if len(s) == 0:
            continue
        a, b = s[np.argmin(y[s])], s[np.argmax(y[s])]
        idx += sorted({int(a), int(b)})
    return np.array(idx)


def coords(x, y, fx="{:.4g}", fy="{:.5g}"):
    return " ".join("(" + fx.format(a) + "," + fy.format(b) + ")" for a, b in zip(x, y))


def add(f, style, x, y, **k):
    f.write(f"\\addplot[{style}] coordinates {{{coords(x, y, **k)}}};\n")


def simplify(t, y, eps_x, eps_y, nb=400):
    i = minmax(t, y, nb)
    t2, y2 = t[i], y[i]
    j = rdp(t2, y2, eps_x, eps_y)
    return t2[j], y2[j]


def cmd_model():
    d = np.load(FD / f"model_{SEED}.npz")
    with open(OUT / "model_traj.tex", "w") as f:
        for A in (2, 4):
            y, z = d[f"A{A}_y_um"] / 1e3, d[f"A{A}_z"]
            j = rdp(y, z, 0.004, 0.012)
            f.write(f"% A = {A}, {len(j)} 点\n")
            add(f, f"mdlA{A}", y[j], z[j])
    with open(OUT / "model_rest.tex", "w") as f:
        add(f, "mdlrest", d["rest_y_um"][::4] / 1e3, d["rest_z"][::4])
    q, z = d["loop_q"], d["loop_z"]
    n_leg = len(q) // 13                                        # 1 + 2·2·3 本に相当する 13 区間（最初の上りは 1 区間）
    # 最後の 1 周（下り 2 区間＋上り 2 区間）
    last = np.arange(len(q) - 4 * n_leg, len(q))
    j = rdp(q[last], z[last], 0.02, 0.012)
    with open(OUT / "model_loop.tex", "w") as f:
        add(f, "mdlloop", q[last][j], z[last][j])
    i = np.argmax(z[last]); print("ループの頂点 q, z", q[last][i], z[last][i], "1 周の D", d["loop_D"][-1] - d["loop_D"][len(q) - 4 * n_leg])
    zg, phi, aL, aU, S = d["el_z"], d["el_phi"], d["el_aL"], d["el_aU"], d["el_S"]
    for z0 in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5):
        k = np.argmin(np.abs(zg - z0))
        print(f"z={zg[k]:.3f} phi={phi[k]:.4f} aL={aL[k]:.4f} aU={aU[k]:.4f} S={S[k]:.4f}  quad w/ S''(0): {0.5 * zg[k]**2 / phi[np.argmin(np.abs(zg))]:.4f}")
    print("残留 mm A=2,4：", d["A2_y_um"][-2048:].mean() / 1e3, d["A4_y_um"][-2048:].mean() / 1e3, " z*", d["A2_z"][-1], d["A4_z"][-1])
    print("y 範囲", d["A4_y_um"].min() / 1e3, d["A4_y_um"].max() / 1e3, "z 範囲", d["A4_z"].min(), d["A4_z"].max(), "rest z 端", d["rest_z"][0], d["rest_z"][-1], "rest y 端", d["rest_y_um"][0], d["rest_y_um"][-1])
    # 第 0 標本の y（落ち着かせた後）
    print("初期 y", d["A4_y_um"][0], "z", d["A4_z"][0])


KEYS = {"prop": (MEM_M, PROP),
        "cren": (MEM, "ren_contract_n_x-8_n_v-32_E55cont"),
        "pren": (MEM, "ren_passive_vel_n_x-16_n_v-64_E55cont"),
        "phrk": (MEM, "phnn_n_x-3_dt-0.3_input_interp-linear_E55cont"),
        "phdg": (MEM, "phnn_dg_n_x-3_dt-0.3_input_interp-linear_dg_iters-5_energy_fix-True_E55cont"),
        "phdp": (MEM, "phnn_dg_n_x-3_dt-0.3_input_interp-linear_dg_iters-5_energy_fix-True_output-position_E55cont")}


def cmd_overview():
    ref = np.load(MEM_M / "reference_baselines.npz")
    ts = float(ref["ts"]); true = ref["alone_y"][1] * 1e3
    t = np.arange(len(true)) * ts
    tt, yy = simplify(t, true, 0.02, 0.006)
    with open(OUT / "ov_true.tex", "w") as f:
        add(f, "ovtrue", tt, yy)
    res_true = true[-2048:].mean()
    print("真の残留 [mm]", res_true, "振動の標準偏差 [µm]", true[-2048:].std() * 1e3, "点", len(tt))
    for key, (root, cond) in KEYS.items():
        fs = sorted(glob.glob(str(root / "runs" / cond / "s*_alone.npz")), key=lambda p: int(Path(p).name.split("_")[0][1:]))
        with open(OUT / f"ov_{key}.tex", "w") as f:
            np_tot = 0
            for p in fs:
                y = np.load(p)["y"][1] * 1e3
                tail = y[-2048:]
                print(f"{key} {Path(p).name.split('_')[0]}：残留 {tail.mean():.4f} mm（比 {tail.mean() / res_true:.3f}），振動の標準偏差 {tail.std() * 1e3:.3g} µm，最大 {np.abs(y).max():.3g} mm")
                y = np.clip(y, -150, 150)
                a, b = simplify(t, y, 0.02, 0.006)
                add(f, "ovseed", a, b); np_tot += len(a)
            print(key, "座標の数", np_tot)


def cmd_connect():
    ref = np.load(MEM_M / "reference_baselines.npz")
    ts = float(ref["ts"]); i = 5                                 # CONFIGS の (3, 3, A = 4)
    tx = ref["coupled_x2"][i] * 1e3; ty = ref["coupled_y"][i] * 1e3
    t = np.arange(len(tx)) * ts
    with open(OUT / "cn_true.tex", "w") as f:
        add(f, "ovtrue", *simplify(t, tx, 0.02, 0.006))
    print("真の x2 残留", tx[-2048:].mean(), "y 残留", ty[-2048:].mean())
    with open(OUT / "cn_port.tex", "w") as f1, open(OUT / "cn_samp.tex", "w") as f2:
        for s in range(10):
            d = np.load(FD / f"connect_k3.0_m3.0_A4.0_s{s}.npz")
            add(f1, "ovseed", *simplify(t, d["port_x2_um"] / 1e3, 0.02, 0.006))
            x2 = np.clip(d["samp_x2_um"] / 1e3, -10, 10)
            add(f2, "ovseed", *simplify(t, x2, 0.02, 0.006, nb=500))
            print(f"s{s} port x2 残留 {d['port_x2_um'][-2048:].mean()/1e3:.4f} std {d['port_x2_um'][-2048:].std():.3g} µm，最大 E/B {np.max(d['port_E']/d['port_B']):.7f}；samp x2 残留 {d['samp_x2_um'][-2048:].mean()/1e3:.4f} std {d['samp_x2_um'][-2048:].std():.3g} µm，E 最大 {d['samp_E'].max():.4g}，B 最大 {d['samp_B'].max():.4g}，E2 最大 {d['samp_E2'].max():.4g}，B2 最大 {d['samp_B2'].max():.4g}，末尾 E {d['samp_E'][-1]:.4g}，末尾 B {d['samp_B'][-1]:.4g}")
    d = np.load(FD / f"connect_k3.0_m3.0_A4.0_{SEED}.npz")
    u = float(d["E_unit_J"]) * 1e3                                # mJ
    print("E の単位 [mJ]", u)
    with open(OUT / "cn_energy_port.tex", "w") as f:
        add(f, "enB", *simplify(t, d["port_B"] * u, 0.02, 0.01))
        add(f, "enE", *simplify(t, d["port_E"] * u, 0.02, 0.01))
    with open(OUT / "cn_energy_samp.tex", "w") as f:
        add(f, "enB", *simplify(t, d["samp_B"] * u, 0.02, 0.01))
        add(f, "enE", *simplify(t, d["samp_E"] * u, 0.02, 0.01, nb=500))
    print("port E/B の末尾", d["port_E"][-1] / d["port_B"][-1], "port B 最大 [mJ]", d["port_B"].max() * u, "port E 末尾", d["port_E"][-1] * u, "port B 末尾", d["port_B"][-1] * u)
    print("samp E 最大 [mJ]", d["samp_E"].max() * u, "B 最大", d["samp_B"].max() * u, "E 末尾", d["samp_E"][-1] * u, "B 末尾", d["samp_B"][-1] * u)


if __name__ == "__main__":
    {"model": cmd_model, "overview": cmd_overview, "connect": cmd_connect}[sys.argv[1]]()
