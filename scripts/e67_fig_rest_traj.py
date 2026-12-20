#!/usr/bin/env python3
"""E67：図 7（単体の荷重 → 除荷 → 静止，A = 4）の 10 seed の軌道を，本文の表（tab:bw-memory）と同じ静止の台本の定義で書き出し直す（11-29 夜）.

前の図の軌道は接続の台本（check_memory_baselines.py）の単体の記録（_memconn の s*_alone.npz，float32）だった。静止の台本
（scripts/e58_eval_rest.py）はモデルの軌道を保存しないので，評価の台本は変えずに，その evaluate と同じ関数・同じ順の呼び出し
（load_sim → sim.init（物理の 0 の履歴）→ 入力 0 で settle 標本 → C.pulse_shape の荷重を step / output）で軌道だけを float64 で保存する。
比は静止の台本と同じ定義（最後の 2048 標本の平均 ÷ 静止の台本の参照解の同じ窓の平均）で，runs_e67/_rest の e58_rest.json の
residual_ratio と seed・振幅ごとに比べる。

  python scripts/e67_fig_rest_traj.py run --keys prop cren pren phrk phdg [--seeds 0-9]   # 本体の venv
  python scripts/e67_fig_rest_traj.py run --keys subnet                                   # deepSI の venv
  python scripts/e67_fig_rest_traj.py export      # tex/ov_<鍵>.tex と summary.json の overview_A4 を書き直す（前のものは別名で残す）
出力：runs_e67/_final/figdata/rest_traj/<鍵>_s<seed>.npz（y：(2, 8020) [m]，振幅 A = 2, 4），check.json
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
R67 = ROOT / "runs_e67"
FIG = R67 / "_final" / "figdata"
OUTD = FIG / "rest_traj"
DATA = "boucwen_mem_v1"
TAIL = 2048
KEYS = {"prop": "phhyst_n_path-2_dg_iters-2_energy_fix-True_sym-True_input_interp-quadratic_relax-path_g_max-100_switch-sq_switch_eps-0.01_n_hyst-1_width-16_lr3e-03_E67cont_lbfgs",
        "cren": "ren_contract_n_x-48_n_v-192_lr3e-03_E67cont_lbfgs",
        "pren": "ren_passive_vel_n_x-8_n_v-32_act-tanh_lr1e-03_E67cont_lbfgs",
        "phrk": "phnn_input_interp-linear_n_x-6_width-32_dt-0.3_lr3e-03_E67cont_lbfgs",
        "phdg": "phnn_dg_input_interp-linear_dg_iters-5_energy_fix-True_n_x-6_width-32_dt-0.3_lr1e-03_E67cont_lbfgs",
        "subnet": "subnet_deepsi_nx24_h256_na20_lr3e-04_E67_lbfgs"}


def seeds_of(spec):
    a, b = spec.split("-") if "-" in spec else (spec, spec)
    return list(range(int(a), int(b) + 1))


def simulate(run):
    """e58_eval_rest.evaluate の荷重までの部分と同じ呼び出し（保持はしない。保持は荷重の後なので荷重の区間の値は変わらない）."""
    import torch
    import e58_common as C
    import e58_eval_rest as ER
    from oscsysid.simiface import load_sim
    info = C.run_info(run)
    st, meta, ytrue, key, npz = ER.load_ref(C.ref_root(run, str(R67 / "_rest"), str(ROOT / "runs/_e58_ref")), info["data"])
    sim = load_sim(run)
    B, ts, us, n_lag = len(ER.AMPS), st["ts"], st["us"], int(getattr(sim, "n_lag", 0))
    f64 = torch.float64
    z0 = torch.zeros(B, 1, dtype=f64)
    with torch.no_grad():
        s = sim.init(torch.zeros(B, n_lag, 1, dtype=f64), torch.zeros(B, n_lag, 1, dtype=f64))
        for _ in range(ER.SETTLE):
            s = sim.step(s, z0, z0)
        y_rest = sim.output(s, z0)[:, 0].numpy().copy()
        F = torch.as_tensor(np.array(ER.AMPS)[:, None] * us * C.pulse_shape(np.arange(ER.N_STEPS + 1) * ts, ts, ER.RAMP, ER.HOLD), dtype=f64)
        Y = torch.empty(B, ER.N_STEPS + 1, dtype=f64)
        Y[:, 0] = sim.output(s, F[:, :1])[:, 0]
        for k in range(ER.N_STEPS):
            s = sim.step(s, F[:, k:k + 1], F[:, k + 1:k + 2])
            Y[:, k + 1] = sim.output(s, F[:, k + 1:k + 2])[:, 0]
    return Y.numpy(), np.asarray(ytrue, dtype=np.float64), y_rest, ts, key


def cmd_run(a):
    import e58_common as C
    C.set_threads()
    OUTD.mkdir(parents=True, exist_ok=True)
    for key in a.keys:
        for s in seeds_of(a.seeds):
            out = OUTD / f"{key}_s{s}.npz"
            if out.exists():
                continue
            run = R67 / DATA / KEYS[key] / f"s{s}"
            t0 = time.time()
            Y, yt, y_rest, ts, rk = simulate(run)
            ratio = Y[:, -TAIL:].mean(1) / yt[:, -TAIL:].mean(1)
            ej = json.loads((R67 / "_rest" / DATA / KEYS[key] / f"s{s}" / "e58_rest.json").read_text())
            ref_ratio = np.array([r["residual_ratio"] for r in ej["rows"]])
            tmp = out.with_suffix(".tmp.npz")
            np.savez(tmp, y=Y.astype(np.float64), y_true=yt, y_rest=y_rest, ts=ts, amps=np.array([2.0, 4.0]), ratio=ratio,
                     ratio_e58_rest=ref_ratio, run=str(run.relative_to(ROOT)), ref_key=rk)
            tmp.replace(out)
            print(f"{key} s{s}：比 {np.round(ratio, 6).tolist()}，静止の台本 {np.round(ref_ratio, 6).tolist()}，"
                  f"相対差の最大 {np.max(np.abs(ratio - ref_ratio) / np.maximum(1, np.abs(ref_ratio))):.2e}（{time.time() - t0:.0f} s）", flush=True)


def cmd_export(a):
    import e55_fig_export as X
    X.OUT = FIG / "tex"
    ref = np.load(R67 / "_memconn" / "reference_baselines.npz")
    ts_ref = float(ref["ts"])
    stamp = time.strftime("%Y%m%d_%H%M")
    bk = FIG / f"tex_before_resttraj_{stamp}"
    bk.mkdir(parents=True, exist_ok=False)
    for k in KEYS:
        p = FIG / "tex" / f"ov_{k}.tex"
        if p.exists():
            shutil.copy2(p, bk / p.name)
    shutil.copy2(FIG / "summary.json", FIG / f"summary_before_resttraj_{stamp}.json")
    S = json.loads((FIG / "summary.json").read_text())
    chk, ov = {}, {}
    for key in KEYS:
        rows = []
        with open(FIG / "tex" / f"ov_{key}.tex", "w") as f:
            for s in range(10):
                d = np.load(OUTD / f"{key}_s{s}.npz")
                y = d["y"][1]                                       # A = 4
                ts = float(d["ts"])
                assert abs(ts - ts_ref) < 1e-12 * ts_ref, (ts, ts_ref)
                t = np.arange(len(y)) * ts
                ym = y * 1e3
                rows.append({"seed": f"s{s}", "ratio": float(d["ratio"][1]), "ratio_e58_rest": float(d["ratio_e58_rest"][1]),
                             "ratio_A2": float(d["ratio"][0]), "rest_std_um": float(y[-TAIL:].std() * 1e6), "max_abs_mm": float(np.abs(ym).max()),
                             "residual_mm": float(ym[-TAIL:].mean())})
                tt, yy = X.simplify(t, np.clip(ym, -150, 150), 0.02, 0.006)
                X.add(f, "ovseed", tt, yy)
                for i in range(2):
                    chk[f"{key}|s{s}|A{int(d['amps'][i])}"] = {"ratio": float(d["ratio"][i]), "ratio_e58_rest": float(d["ratio_e58_rest"][i]),
                                                              "rel_diff": float(abs(d["ratio"][i] - d["ratio_e58_rest"][i]) / max(1.0, abs(d["ratio_e58_rest"][i])))}
        ov[key] = rows
    if "overview_A4_before_resttraj" not in S:                       # 最初の書き出しのときだけ（前の接続の台本の値を残す）
        S["overview_A4_before_resttraj"] = S.get("overview_A4")
    S["overview_A4"] = ov
    S["overview_A4_source"] = ("静止の台本（scripts/e58_eval_rest.py）と同じ呼び出しで書き出した float64 の軌道（scripts/e67_fig_rest_traj.py，"
                               "runs_e67/_final/figdata/rest_traj）。比は静止の台本の参照解の最後の 2048 標本の平均で割った値（本文の表と同じ定義）。"
                               "前の値（接続の台本の単体の記録）は overview_A4_before_resttraj")
    (FIG / "summary.json").write_text(json.dumps(S, ensure_ascii=False, indent=1))
    mx = max(v["rel_diff"] for v in chk.values())
    (OUTD / "check.json").write_text(json.dumps({"max_rel_diff": mx, "rows": chk}, ensure_ascii=False, indent=1))
    print("静止の台本の比との相対差の最大：", mx, "（行の数", len(chk), "）。前の tex は", bk.relative_to(ROOT))
    for key, rows in ov.items():
        print(key, [round(r["ratio"], 4) for r in rows])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "export"])
    ap.add_argument("--keys", nargs="*", default=list(KEYS))
    ap.add_argument("--seeds", default="0-9")
    a = ap.parse_args()
    (cmd_run if a.cmd == "run" else cmd_export)(a)


if __name__ == "__main__":
    main()
