#!/usr/bin/env python3
"""E55（11-06 夜）：型 3 のアブレーションの表の材料（緩和なし／今の緩和（型 2）／型 3。集計だけ，推論なし）.

  python scripts/e55_ablation.py mr --roots <runs の根 ...> --e55 <runs/_E55_20261105> --prop-cl <提案の閉ループの res のフォルダ> [--out <md>]
  python scripts/e55_ablation.py bw --roots <runs の根 ...> --e55 <runs/_E55_20261105> [--port-old <runs/_memory_port_20261105/port_memory/results.json>] [--out <md>]

列：試験の誤差（中央値），残留変位の比（MR は記憶の指標として「速度 0 で 1000 s 保持したあとの力の残り」），閉ループの超過，推論の時間。
MR
  試験の誤差：result.json の test_rmse（seed 0〜29 の中央値 [N]）
  保持：scripts/e55_small_hold.py の `zero` の条件（速度 0 のまま 1000 s）。|F(1000 s) − F₀| / |F(0) − F₀| を止め方（|F(0) − F₀| ≥ 1 N）の中央値 → seed の中央値
  閉ループ：tab_mr_closed_loop.model_stats（168 配置 × seed 0〜9，物理の 0）。超過／自励／発散の seed の数
  推論の時間：<e55>/timing/time_torch_M.json（serverA，1 スレッド，1 標本あたり µs）
Bouc–Wen
  試験の誤差：boucwen_v1_1p の eval_lit.json（multisine・sinesweep，µm の中央値），boucwen_extrap_v1 の result.json の test_lowfreq_rmse
  残留変位の比：<e55>/memory_test_M/runs/<条件>/s*.json（単体 A = 2 の residual_ratio の中央値）と，緩和なしの主の提案は memory_test/runs
  閉ループ（ポート結合）：<e55>/port_memory_M/<条件>/results.json の max_excess_over_bound > 1e-6 の配置がある seed の数（緩和なしは --port-old）
  推論の時間：<e55>/timing/time_bw_*.json（scripts/time_inference.py）
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from tab_mr_closed_loop import model_stats  # noqa: E402

MR_ROWS = [("緩和なし", "hystport_n_hyst-4_relax-none_vzero", "relax_none_vzero", "mr_closed_loop_relax_none"),
           ("今の緩和（型 2）", "hystport_n_hyst-4_vzero", "proposed_vzero", None),
           ("型 3（静止で 0，g_max 100）", "hystport_n_hyst-4_relax-path_g_max-100_vzero", "relax_path_vzero", "mr_closed_loop_relax_path"),
           ("型 3，g_max 10", "hystport_n_hyst-4_relax-path_g_max-10_vzero", "relax_path_vzero", "mr_closed_loop_relax_path_g10"),
           ("型 3，g_max 1", "hystport_n_hyst-4_relax-path_g_max-1_vzero", "relax_path_vzero", "mr_closed_loop_relax_path_g1"),
           ("順序なし × 型 3", "hystport_n_hyst-4_hyst-free_relax-path_g_max-100_vzero", "free_path_vzero", "mr_closed_loop_free_path"),
           ("|z| だけの緩和（g_max 100）", "hystport_n_hyst-4_relax-zpath_g_max-100_vzero", "relax_zpath_vzero", "mr_closed_loop_relax_zpath")]
BW = "phhyst_n_path-2_dg_iters-2_energy_fix-True_sym-True_input_interp-quadratic"
BW_ROWS = [("緩和なし（主の提案）", f"{BW}_E39cont", f"{BW}_E39cont", f"{BW}_E39cont"),
           ("今の緩和（型 2）", f"{BW}_relax-input_E55cont", f"{BW}_relax-input_E55cont", f"{BW}_relax-input_E55cont"),
           ("型 3（静止で 0，g_max 10）", f"{BW}_relax-path_g_max-10_E55cont", f"{BW}_relax-path_g_max-10_E55cont", f"{BW}_relax-path_g_max-10_E55cont")]


def med(v, fmt="{:.2f}"):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return (fmt.format(float(np.median(v))) + f"（{len(v)}）") if v else "--"


def mr_test(roots, cond):
    out = {}
    for r in roots:
        for f in glob.glob(str(Path(r) / "mrdamper" / cond / "s*" / "result.json")):
            s = int(Path(f).parent.name[1:])
            out.setdefault(s, json.loads(Path(f).read_text()).get("test_rmse"))
    return [out[s] for s in sorted(out)]


def mr_hold(e55, cond):
    vals = []
    for f in sorted(glob.glob(str(e55 / "small_hold" / f"small_mr_{cond}_s*.json"))):
        d = json.loads(Path(f).read_text())
        ci = [i for i, c in enumerate(d["conds"]) if c[0] == "zero"]
        if not ci or "1000" not in d["times"]:
            continue
        F0 = float(np.ravel(d["F0_N"])[0]); Fs = np.array(d["F_stop_N"], float).reshape(len(d["conds"]), -1)[ci[0]]; Ft = np.array(d["times"]["1000"]["mean_F_N"][ci[0]], float).reshape(-1)
        keep = np.abs(Fs - F0) >= 1.0
        if keep.any():
            vals.append(float(np.median(np.abs(Ft[keep] - F0) / np.abs(Fs[keep] - F0))))
    return vals


def mr_time(e55):
    t = {}
    for f in sorted(glob.glob(str(e55 / "timing" / "time_torch*.json")), key=lambda f: ("_M" not in f, f)):   # 同じ回（time_torch_M.json，負荷がそろう）を優先
        for x in json.loads(Path(f).read_text()):
            t.setdefault(x["cond"], x["us_per_sample"])
    return t


def part_mr(a):
    e55 = Path(a.e55); tm = mr_time(e55)
    L = ["# 型 3 のアブレーションの材料：MR ダンパ（自動生成：scripts/e55_ablation.py mr）", "",
         "| 型 | 試験の誤差の中央値 [N]（本数） | 速度 0 で 1000 s 保持したあとの力の残り（seed の中央値，本数） | 閉ループ 168 配置 × seed：超過／自励／発散の seed | 推論の時間 [µs/標本] |", "|---|---|---|---|---|"]
    for label, cond, key, cl in MR_ROWS:
        te = med(mr_test(a.roots, cond)); ho = med(mr_hold(e55, cond))
        d = Path(a.prop_cl) if cl is None else e55 / cl
        st = model_stats(d, key, "phys", list(range(10))) if d.exists() else None
        cls = f"{st['n_A']}／{st['n_C']}／{st['n_div']}（{st['n_seeds']} 本）" if st and st["n_seeds"] else "--"
        L.append(f"| {label} | {te} | {ho} | {cls} | {tm.get(cond, '--') if cond not in tm else f'{tm[cond]:.0f}'} |")
    return "\n".join(L) + "\n"


def bw_lit(roots, cond):
    ms, ss = [], []
    for r in roots:
        for f in glob.glob(str(Path(r) / "boucwen_v1_1p" / cond / "s*" / "eval_lit.json")):
            d = json.loads(Path(f).read_text()); ms.append(d["multisine_rmse"] * 1e6); ss.append(d["sinesweep_rmse"] * 1e6)
    return ms, ss


def bw_lowfreq(roots, cond):
    out = []
    for r in roots:
        for f in glob.glob(str(Path(r) / "boucwen_extrap_v1" / cond / "s*" / "result.json")):
            d = json.loads(Path(f).read_text())
            if "failed" not in d and d.get("test_lowfreq_rmse") is not None:
                out.append(d["test_lowfreq_rmse"] * 1e6)
    return out


def bw_mem(e55, cond):
    vals = []
    for sub in ("memory_test_M", "memory_test"):
        for f in sorted(glob.glob(str(e55 / sub / "runs" / cond / "s*.json"))):
            d = json.loads(Path(f).read_text())
            rows = [x for x in d.get("alone", []) if x["A"] == 2.0 and x["finite"]]
            if rows:
                vals.append(rows[0]["residual_ratio"])
        if vals:
            break
    return vals


def bw_port(path):
    if not path or not Path(path).exists():
        return "--"
    d = json.loads(Path(path).read_text())
    n = sum(1 for r in d["runs"] if any(x["max_excess_over_bound"] > 1e-6 for x in r["rows"]))
    return f"{n}／{len(d['runs'])}（最大 {max(x['max_excess_over_bound'] for r in d['runs'] for x in r['rows']):.1e}）"


def part_bw(a):
    e55 = Path(a.e55)
    tm = {}
    for f in sorted(glob.glob(str(e55 / "timing" / "time_bw_*.json"))):
        d = json.loads(Path(f).read_text())
        tm[Path(f).stem.replace("time_bw_", "")] = d.get("1 刻みの時間 [µs]", {})
    L = ["# 型 3 のアブレーションの材料：Bouc–Wen（自動生成：scripts/e55_ablation.py bw）", "",
         "| 型 | 1 周期 multisine [µm]（本数） | 1 周期 sinesweep [µm] | 外挿 低周波 [µm]（本数） | 単体の残留変位の比（A = 2，中央値，本数） | ポート結合 6 組：超過の seed（最大） | 推論の時間 [µs/刻み] |", "|---|---|---|---|---|---|---|"]
    for label, c_lit, c_mem, c_port in BW_ROWS:
        ms, ss = bw_lit(a.roots, c_lit); lf = bw_lowfreq(a.roots, c_lit)
        port = a.port_old if "E39cont" in c_port else e55 / "port_memory_M" / c_port / "results.json"
        t = next((v for k, v in tm.items() if k in c_lit or c_lit.endswith(k)), None)
        tt = f"{t.get('提案', '--')}" if t else "--"
        L.append(f"| {label} | {med(ms)} | {med(ss)} | {med(lf)} | {med(bw_mem(e55, c_mem))} | {bw_port(port)} | {tt} |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["mr", "bw"])
    ap.add_argument("--roots", nargs="+", required=True)
    ap.add_argument("--e55", required=True)
    ap.add_argument("--prop-cl", default=None)
    ap.add_argument("--port-old", default=None)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    txt = part_mr(a) if a.part == "mr" else part_bw(a)
    print(txt)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True); a.out.write_text(txt)


if __name__ == "__main__":
    main()
