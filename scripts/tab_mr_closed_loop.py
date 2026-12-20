#!/usr/bin/env python3
"""MR ダンパの閉ループ（mr_closed_loop.py の res_*.json）から論文の表 tab_mr_closed_loop の本体の行を作る（10-25）.

列：Model & Exceeded & Self-osc. & Diverged & Largest ratio（括弧は構造の速度が測った範囲の中の配置だけ）
  Exceeded：D / E_ref > TOL_D（1e-6）の配置が 1 つでもある seed の数（自由振動と加振の 168 配置を合わせる）
  Self-osc.：最後の 2 s の振動のエネルギー m·v_rms² が E_ref を超え，前の 2 s より減っていない配置がある seed の数
  Diverged：発散（有限でないか |v| > 10 × 最大の速度）した配置がある seed の数
  Largest ratio：自由振動の配置での max E_s / E_s(0)（1 以下なら "$<1$"）
mr_closed_loop.summarize と同じ判定。モデルごとに res のフォルダと速度の 0（model か phys）を選ぶ。
ほかに：自励した配置の構造の振動数と最後の 4 s の振動数，発散した配置（種類・振動数・時刻・発散の前に D > 0 だったか）を JSON に。

  $REMANET_PYTHON scripts/tab_mr_closed_loop.py --zero phys --out <json> \
      --spec proposed_vzero=<dir> free_vzero=<dir> ren=<dir> ...
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

TOL_D = 1e-6
LABEL = {"proposed": "Proposed (4 internal variables)", "proposed_vzero": "Proposed (4 internal variables)",
         "free": "\\quad without slope ordering", "free_vzero": "\\quad without slope ordering",
         "ren": "Passive REN", "spencer": "Spencer et al.", "bw": "Bouc--Wen with viscosity",
         "subnet3k": "SUBNET, 3k it.", "subnet20k": "SUBNET, 20k it.", "ssnn": "SS-NN", "gru": "GRU", "lstm": "LSTM",
         "dynonet": "dynoNet-type", "gpnarx": "GP-NARX",
         "phnn_rk4": "pH NN (RK4)", "phnn_dg": "pH NN (discrete gradient)", "dmlp": "DMLP", "ddm": "Dissipative neural ODE", "relax_none_vzero": "\\quad without relaxation", "relax_path_vzero": "\\quad relaxation vanishing at rest"}
ORDER = ["proposed_vzero", "proposed", "free_vzero", "free", "relax_none_vzero", "relax_path_vzero", "free_path_vzero", "relax_zpath_vzero", "ren", "phnn_rk4", "phnn_dg", "dmlp", "ddm", "spencer", "bw", "subnet3k", "subnet20k",
         "ssnn", "gru", "lstm", "dynonet", "gpnarx"]
BLACKBOX = ["subnet3k", "subnet20k", "ssnn", "gru", "lstm", "dynonet", "gpnarx"]


def fmt_ratio(v):
    """有効数字 3 桁（100 以上は整数で，1 万以上は {,} で区切る）。1 以下は $<1$."""
    if v is None or v <= 1.0:
        return "$<1$"
    r = float(f"{v:.3g}")
    if r >= 10000:
        return f"{int(round(r)):,}".replace(",", "{,}")
    if r >= 100:
        return f"{int(round(r))}"
    return f"{v:.3g}"


def model_stats(d_res: Path, key: str, zero: str, seeds):
    rows_all = {}
    for s in seeds:
        f = d_res / f"res_{key}_s{s}.json"
        if f.exists():
            rows_all[s] = json.loads(f.read_text())
    out = {"n_seeds": len(rows_all), "seeds_A": [], "seeds_C": [], "seeds_div": [], "n_configs": None,
           "ratio_free": None, "ratio_free_inrange": None, "selfexc": [], "diverged": [], "rows_A": 0}
    for s, d in rows_all.items():
        vmax = d["stats"]["vmax"]
        rr = [r for r in d["rows"] if r["zero"] == zero]
        out["n_configs"] = len(rr)
        A = [r for r in rr if r["D_max_norm"] is not None and r["D_max_norm"] > TOL_D]
        C = [r for r in rr if r["alive"] and r["v_rms_end"] is not None and r["v_rms_end"] >= r["v_rms_prev"]
             and r["m"] * r["v_rms_end"]**2 > r["E_s0"] + (r["W_ext_abs"] or 0.0)]
        dv = [r for r in rr if not r["alive"]]
        out["rows_A"] += len(A)
        if A:
            out["seeds_A"].append(s)
        if C:
            out["seeds_C"].append(s)
        if dv:
            out["seeds_div"].append(s)
        for r in rr:
            if r["kind"] != "free" or r["D_max_norm"] is None:
                continue
            ratio = 1 + r["D_max_norm"]                              # 自由振動では E_ref = E_s(0)
            if out["ratio_free"] is None or ratio > out["ratio_free"]:
                out["ratio_free"] = ratio
            inr = r["Vrel_max_cm_s"] is not None and r["Vrel_max_cm_s"] <= 1.01 * vmax and r["alive"]
            if inr and (out["ratio_free_inrange"] is None or ratio > out["ratio_free_inrange"]):
                out["ratio_free_inrange"] = ratio
        out["selfexc"] += [{"seed": s, "kind": r["kind"], "f": r["f"], "R": r["R"], "v0_frac": r["v0_frac"], "P0": r["P0"],
                            "f_late_Hz": r["f_late_Hz"], "Vrel_max_cm_s": r["Vrel_max_cm_s"]} for r in C]
        out["diverged"] += [{"seed": s, "kind": r["kind"], "f": r["f"], "R": r["R"], "v0_frac": r["v0_frac"], "P0": r["P0"],
                             "t_div": r["t_div"], "D_max_before": r["D_max_norm"]} for r in dv]
    for k in ("seeds_A", "seeds_C", "seeds_div"):
        out["n_" + k[6:]] = len(out[k])
    out["selfexc_struct_freqs"] = sorted({x["f"] for x in out["selfexc"]})
    fl = [x["f_late_Hz"] for x in out["selfexc"] if x["f_late_Hz"] is not None]
    out["selfexc_late_freq_range"] = [min(fl), max(fl)] if fl else None
    out["diverged_struct_freqs"] = sorted({x["f"] for x in out["diverged"]})
    out["diverged_kinds"] = sorted({x["kind"] for x in out["diverged"]})
    out["diverged_D_before_pos"] = sum(1 for x in out["diverged"] if x["D_max_before"] is not None and x["D_max_before"] > TOL_D)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zero", default="phys", choices=["model", "phys"])
    ap.add_argument("--spec", nargs="+", required=True, help="鍵=res のフォルダ（mr_closed_loop.py の MODELS の鍵）")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    spec = dict(s.split("=", 1) for s in a.spec)
    res = {"zero": a.zero, "tol_D": TOL_D, "spec": spec, "models": {}}
    lines = []
    for key in sorted(spec, key=ORDER.index):
        st = model_stats(Path(spec[key]), key, a.zero, a.seeds)
        res["models"][key] = st
        rf, ri = st["ratio_free"], st["ratio_free_inrange"]
        rt = "$<1$" if rf is None or rf <= 1.0 else f"{fmt_ratio(rf)} ({fmt_ratio(ri)})"
        lines.append(f"{LABEL[key]} & {st['n_A']} & {st['n_C']} & {st['n_div']} & {rt} \\\\")
    bb = [res["models"][k] for k in BLACKBOX if k in res["models"]]
    if bb:
        res["blackbox_ranges"] = {
            "exceeded": [min(m["n_A"] for m in bb), max(m["n_A"] for m in bb)],
            "selfosc": [min(m["n_C"] for m in bb), max(m["n_C"] for m in bb)],
            "diverged": [min(m["n_div"] for m in bb), max(m["n_div"] for m in bb)],
            "ratio_all": [min(m["ratio_free"] for m in bb), max(m["ratio_free"] for m in bb)],
            "ratio_inrange": [min(m["ratio_free_inrange"] for m in bb), max(m["ratio_free_inrange"] for m in bb)]}
    res["latex_rows"] = lines
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print("\n".join(lines))
    for key, st in res["models"].items():
        print(f"{key}: 配置 {st['n_configs']}，seed {st['n_seeds']}，自励の構造の振動数 {st['selfexc_struct_freqs']}（最後の 4 s {st['selfexc_late_freq_range']}），"
              f"発散 {len(st['diverged'])} 配置（{st['diverged_kinds']}，{st['diverged_struct_freqs']} Hz，発散の前に D > 0：{st['diverged_D_before_pos']}）")
    if bb:
        print("黒箱の範囲：", res["blackbox_ranges"])


if __name__ == "__main__":
    main()
