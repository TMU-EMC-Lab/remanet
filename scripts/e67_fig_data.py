#!/usr/bin/env python3
"""E67 の図のデータ（11-29）：11-13 の資料と同じ作り方（scripts/e55_fig_data.py，e55_fig_export.py）で，E67 の重みから書き出す.

  python scripts/e67_fig_data.py pick                 # 単体の A = 4 の残留変位の比が中央の seed（下側。e55 と同じ選び方）
  python scripts/e67_fig_data.py model   [--seed sN]  # 図 3(b)(d)：(q, z) の軌道，静止の曲線，内部要素だけの 1 周（推論だけ）
  python scripts/e67_fig_data.py connect [--seed sN]  # 硬い構造 (3, 3)，A = 4：その seed のエネルギーの時系列（推論だけ）
  python scripts/e67_fig_data.py export  [--seed sN]  # pgfplots の座標（.tex）と確認用の値（summary.json）

重みは記憶の系（boucwen_mem_v1）の主の RemaNet の仕上げのあと（_lbfgs），比較モデルも仕上げのあと。
出力：runs_e67/_final/figdata/raw（npz），runs_e67/_final/figdata/tex（.tex。paper/figures/v3/data と figures/data の同じ名前のファイルの差し替え用）
図の 10 seed の変位は，評価の記録（_memport の s*_trajectories.npz，_memconn の s*_coupled.npz・s*_alone.npz）から書き出す。
connect で計算し直した seed の変位が記録と一致することを export で確かめる。
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))

R67 = ROOT / "runs_e67"
MC = R67 / "_memconn"
COND = "phhyst_n_path-2_dg_iters-2_energy_fix-True_sym-True_input_interp-quadratic_relax-path_g_max-100_switch-sq_switch_eps-0.01_n_hyst-1_width-16_lr3e-03_E67cont_lbfgs"
OTHERS = {"cren": "ren_contract_n_x-48_n_v-192_lr3e-03_E67cont_lbfgs",
          "pren": "ren_passive_vel_n_x-8_n_v-32_act-tanh_lr1e-03_E67cont_lbfgs",
          "phrk": "phnn_input_interp-linear_n_x-6_width-32_dt-0.3_lr3e-03_E67cont_lbfgs",
          "phdg": "phnn_dg_input_interp-linear_dg_iters-5_energy_fix-True_n_x-6_width-32_dt-0.3_lr1e-03_E67cont_lbfgs",
          "subnet": "subnet_deepsi_nx24_h256_na20_lr3e-04_E67_lbfgs"}
OUT = R67 / "_final" / "figdata"; RAW = OUT / "raw"; TEX = OUT / "tex"
TAIL = 2048
I33 = 5                                                           # CONFIGS の (3, 3, A = 4)


def pick_seed():
    ref = np.load(MC / "reference_baselines.npz")
    true = float(ref["alone_y"][1][-TAIL:].mean())
    rows = sorted((float(np.load(MC / "runs" / COND / f"s{s}_alone.npz")["y"][1][-TAIL:].mean()) / true, s) for s in range(10))
    return rows, f"s{rows[4][1]}"


def fd():
    import e55_fig_data as F
    F.COND, F.RUNS, F.MEM_M = COND, R67 / "boucwen_mem_v1" / COND, MC
    return F


def fx(seed):
    import e55_fig_export as X
    X.FD, X.OUT, X.MEM, X.MEM_M, X.SEED = RAW, TEX, MC, MC, seed
    X.KEYS = {"prop": (MC, COND), **{k: (MC, c) for k, c in OTHERS.items()}}
    return X


def loopseg(X, d, f):
    """図 3(b) の 1 周：塗り（loopfill）と，除荷（loopU：|z| が減る向き）・負荷（loopL）の区間に分けた線（model_loopseg.tex と同じ形）."""
    q, z = d["loop_q"], d["loop_z"]
    n_leg = len(q) // 13
    last = np.arange(len(q) - 4 * n_leg, len(q))
    j = X.rdp(q[last], z[last], 0.02, 0.012)
    f.write("\\addplot[loopfill] coordinates {" + X.coords(q[last][j], z[last][j], fx="{:.3f}", fy="{:.4f}") + "} -- cycle;\n")
    qq, zz = q[last], z[last]
    dq = np.diff(qq, prepend=qq[0] - (qq[1] - qq[0]))
    unl = (zz * dq) < 0                                           # 除荷：z と変位の増分が逆向き
    cut = [0] + [i for i in range(1, len(qq)) if unl[i] != unl[i - 1]] + [len(qq)]
    for a, b in zip(cut[:-1], cut[1:]):
        idx = np.arange(max(a - 1, 0), b)
        k = X.rdp(qq[idx], zz[idx], 0.02, 0.012)
        f.write(f"\\addplot[{'loopU' if unl[a] else 'loopL'}] coordinates {{" + X.coords(qq[idx][k], zz[idx][k], fx="{:.3f}", fy="{:.4f}") + "};\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pick", "model", "connect", "export"])
    ap.add_argument("--seed", default=None)
    a = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True); TEX.mkdir(parents=True, exist_ok=True)
    rows, med = pick_seed()
    seed = a.seed or med
    if a.cmd == "pick":
        print(rows); print("中央の seed（下側）:", med); return
    import torch
    torch.set_num_threads(1)
    if a.cmd == "model":
        fd().cmd_model(argparse.Namespace(seed=seed, out=str(RAW))); return
    if a.cmd == "connect":
        fd().cmd_connect(argparse.Namespace(seed=seed, out=str(RAW), k2=3.0, m2=3.0, A=4.0)); return
    # ---- export
    X = fx(seed)
    S = {"seed": seed, "pick_rows": rows, "cond": COND, "others": OTHERS}
    X.cmd_model()
    d = np.load(RAW / f"model_{seed}.npz")
    with open(TEX / "model_loopseg.tex", "w") as f:
        loopseg(X, d, f)
    ref = np.load(MC / "reference_baselines.npz")
    S["model"] = {f"A{A}": {"y_end_mm": float(d[f"A{A}_y_um"][-TAIL:].mean() / 1e3), "z_end": float(d[f"A{A}_z"][-1]),
                            "y_true_mm": float(ref["alone_y"][0 if A == 2 else 1][-TAIL:].mean() * 1e3)} for A in (2, 4)}
    S["model"]["ranges"] = {"y_mm": [float(d["A4_y_um"].min() / 1e3), float(d["A4_y_um"].max() / 1e3)], "z": [float(d["A4_z"].min()), float(d["A4_z"].max())],
                            "loop_q": [float(d["loop_q"].min()), float(d["loop_q"].max())], "loop_z": [float(d["loop_z"].min()), float(d["loop_z"].max())]}
    X.cmd_overview()
    true = float(ref["alone_y"][1][-TAIL:].mean())
    S["overview_A4"] = {}
    for key, (root, cond) in X.KEYS.items():
        r = []
        for p in sorted(glob.glob(str(root / "runs" / cond / "s*_alone.npz")), key=lambda p: int(Path(p).name.split("_")[0][1:])):
            y = np.load(p)["y"][1]
            r.append({"seed": Path(p).name.split("_")[0], "ratio": float(y[-TAIL:].mean() / true), "rest_std_um": float(y[-TAIL:].std() * 1e6), "max_abs_mm": float(np.abs(y).max() * 1e3)})
        S["overview_A4"][key] = r
    # ---- connect：10 seed の変位は評価の記録から，エネルギーは計算し直した seed から
    ts = float(ref["ts"])
    tx = ref["coupled_x2"][I33] * 1e3
    t = np.arange(len(tx)) * ts
    with open(TEX / "cn_true.tex", "w") as f:
        X.add(f, "ovtrue", *X.simplify(t, tx, 0.02, 0.006))
    port_dir = R67 / "_memport" / f"boucwen_mem_v1__{COND}"
    S["connect"] = {"true_x2_residual_mm": float(tx[-TAIL:].mean()), "port": [], "samp": []}
    with open(TEX / "cn_port.tex", "w") as f1, open(TEX / "cn_samp.tex", "w") as f2:
        for s in range(10):
            xp = np.load(port_dir / f"s{s}_trajectories.npz")["outer"][I33] * 1e3
            xs = np.load(MC / "runs" / COND / f"s{s}_coupled.npz")["x2"][I33].astype(float) * 1e3
            X.add(f1, "ovseed", *X.simplify(t, xp, 0.02, 0.006))
            X.add(f2, "ovseed", *X.simplify(t, np.clip(xs, -10, 10), 0.02, 0.006, nb=500))
            S["connect"]["port"].append({"seed": s, "residual_mm": float(xp[-TAIL:].mean()), "rest_std_um": float(xp[-TAIL:].std() * 1e3)})
            S["connect"]["samp"].append({"seed": s, "residual_mm": float(xs[-TAIL:].mean()), "rest_std_um": float(xs[-TAIL:].std() * 1e3), "max_abs_mm": float(np.abs(xs).max())})
    e = np.load(RAW / f"connect_k3.0_m3.0_A4.0_{seed}.npz")
    si = int(seed[1:])
    xp = np.load(port_dir / f"s{si}_trajectories.npz")["outer"][I33] * 1e6
    xs = np.load(MC / "runs" / COND / f"s{si}_coupled.npz")["x2"][I33].astype(float) * 1e6
    S["connect"]["check_recomputed_vs_record_um"] = {"port_max_abs_diff": float(np.max(np.abs(e["port_x2_um"] - xp))),
                                                     "samp_max_abs_diff": float(np.max(np.abs(e["samp_x2_um"] - xs))),
                                                     "samp_max_abs_diff_first_2000": float(np.max(np.abs(e["samp_x2_um"][:2000] - xs[:2000])))}
    u = float(e["E_unit_J"]) * 1e3
    with open(TEX / "cn_energy_port.tex", "w") as f:
        X.add(f, "enB", *X.simplify(t, e["port_B"] * u, 0.02, 0.01))
        X.add(f, "enE", *X.simplify(t, e["port_E"] * u, 0.02, 0.01))
    with open(TEX / "cn_energy_samp.tex", "w") as f:
        X.add(f, "enB", *X.simplify(t, e["samp_B"] * u, 0.02, 0.01))
        X.add(f, "enE", *X.simplify(t, e["samp_E"] * u, 0.02, 0.01, nb=500))
    S["connect"]["energy_seed"] = {"seed": seed, "E_unit_mJ": u, "port_max_E_over_B": float(np.max(e["port_E"] / e["port_B"])),
                                   "port_B_max_mJ": float(e["port_B"].max() * u), "samp_E_max_mJ": float(e["samp_E"].max() * u), "samp_B_max_mJ": float(e["samp_B"].max() * u),
                                   "samp_max_E_over_B": float(np.max(e["samp_E"] / e["samp_B"])), "samp_E_end_mJ": float(e["samp_E"][-1] * u), "samp_B_end_mJ": float(e["samp_B"][-1] * u),
                                   "notconv": int(e["notconv"])}
    (OUT / "summary.json").write_text(json.dumps(S, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in S.items() if k not in ("overview_A4",)}, ensure_ascii=False, indent=1)[:6000])


if __name__ == "__main__":
    main()
