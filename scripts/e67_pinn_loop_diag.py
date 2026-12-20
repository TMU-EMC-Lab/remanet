#!/usr/bin/env python3
"""E67：重みを非負にした PI 型の MR ダンパの閉ループで，ニュートン法が 40 回で収束せず二分法に回った標本を調べる（11-30，読むだけ＋軽い推論）.

runs_e67/_mr_closed/pinn/res_gru_s5.json の meta.loop_fail（最初の 20,000 件）から標本を選び，mr_closed_loop と同じ式
g(v) = v − a − b f(v) を，記録された状態 x で作り直す。ニュートン法を同じ規則（予測子 a + b f(a)，自動微分の傾き，傾き < 0.05 は 1 に，
刻みの上限 0.5 vmax，40 回，許容 1e-13 m/s）でたどり直し，反復の列と，根の近くの g の折れ目（傾きの変わる点）を記録する。
出力：runs_e67/_final/pinn_mr_loop_check.md と .json（集計の数も入れる）。評価の台本は変えない。
"""
import collections
import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import mr_closed_loop as M  # noqa: E402
import mrdamper as MD  # noqa: E402

R67 = ROOT / "runs_e67"


def main():
    torch.set_num_threads(1)
    f5 = R67 / "_mr_closed/pinn/res_gru_s5.json"
    j = json.loads(f5.read_text())
    run = Path(j["run"]); run = run if run.is_absolute() else ROOT / run
    st = dict(M.mr_stats())
    if MD.run_vel_center(run) == "zero":
        st = {**st, "um_data": st["um"], "um": 0.0}
    W = M.load_model("torch", run, st)
    us, ym, ys, s = st["us"], st["ym"], st["ys"], st["sign"]
    vmax = st["vmax"] / 100.0
    lf = j["meta"]["loop_fail"]

    def fvec(xi, v, uz, F_rest):
        un = (100.0 * v / us + uz).to(W.dtype)
        y = W.out(xi.expand(v.shape[0], -1) if xi.shape[0] == 1 else xi, un).double()
        return -s * (ym + ys * y - F_rest)

    picks = sorted(range(len(lf)), key=lambda i: (lf[i]["cfg"], lf[i]["k"]))[::max(1, len(lf) // 12)][:12]
    cases = []
    for ii in picks:
        e = lf[ii]
        xi = torch.tensor(e["x"], dtype=torch.float64).reshape(1, -1).to(W.dtype)
        a, b, uz, Fr = e["a"], e["b"], torch.tensor([e["uz"]], dtype=torch.float64), e["F_rest"]
        with torch.no_grad():
            fa = float(fvec(xi, torch.tensor([a], dtype=torch.float64), uz, Fr)[0])
        vb = a + b * fa
        its = []
        for it in range(40):
            vv = torch.tensor([vb], dtype=torch.float64, requires_grad=True)
            with torch.enable_grad():
                ff = fvec(xi, vv, uz, Fr)
                g = vv - a - b * ff
                dg, = torch.autograd.grad(g.sum(), vv)
            g, dg = float(g.detach()[0]), float(dg[0])
            its.append({"v": vb, "g": g, "dg": dg})
            if abs(g) <= M.TOL_G:
                break
            d = 1.0 if (not np.isfinite(dg) or dg < 0.05) else dg
            vb = vb - float(np.clip(g / d, -0.5 * vmax, 0.5 * vmax))
        # 根の近くの g の折れ目：細かい格子での差分の傾きの変化
        root = e["v"]
        span = max(abs(its[-1]["v"] - root), max(abs(t["v"] - root) for t in its[-6:]), 1e-7) * 1.5
        vs = torch.linspace(root - span, root + span, 4001, dtype=torch.float64)
        with torch.no_grad():
            gs = (vs - a - b * fvec(xi, vs, uz, Fr)).numpy()
        sl = np.diff(gs) / np.diff(vs.numpy())
        kinks = int(np.sum(np.abs(np.diff(sl)) > 1e-3 * np.median(np.abs(sl))))
        tail = its[-6:]
        cyc = len({round(t["v"], 15) for t in tail}) <= 3
        cases.append({"loop_fail_index": ii, "k": e["k"], "cfg": e["cfg"], "a": a, "b": b, "root_bisect": root, "g_bisect": max(abs(e["g_lo"]), abs(e["g_hi"])),
                      "newton_converged": abs(its[-1]["g"]) <= M.TOL_G, "n_iter": len(its), "last6": tail, "cycling_2or3": cyc,
                      "slope_min_grid": float(sl.min()), "slope_max_grid": float(sl.max()), "n_kinks_grid": kinks, "grid_halfwidth": span,
                      "v_newton_recorded": e["v_newton"], "v_newton_replayed": its[-1]["v"]})
    # 集計
    per = {}
    for tag in ("pinn", "pi_val", "pi"):
        for f in sorted(glob.glob(str(R67 / "_mr_closed" / tag / "res_*_s*.json"))):
            m = json.loads(Path(f).read_text())["meta"]
            per.setdefault(tag, {})[Path(f).stem.rsplit("_s", 1)[1]] = {k: m.get(k) for k in ("n_bisect", "n_newton_max", "n_inclusion", "n_nobracket")} | {"n_loop_fail_listed": len(m.get("loop_fail") or [])}
    rows = j["rows"]
    c = collections.Counter(e["cfg"] for e in lf)
    cfgs = [{"cfg": i, "zero": rows[i]["zero"], "kind": rows[i]["kind"], "f": rows[i]["f"], "R": rows[i]["R"], "v0_frac": rows[i]["v0_frac"], "P0": rows[i]["P0"],
             "n_listed": n, "D_max_norm": rows[i]["D_max_norm"], "alive": rows[i]["alive"], "loop_resid_max": rows[i]["loop_resid_max"]} for i, n in sorted(c.items())]
    allr = [r for f in glob.glob(str(R67 / "_mr_closed/pinn/res_*_s*.json")) for r in json.loads(Path(f).read_text())["rows"]]
    J = {"run": str(run), "per_seed": per, "seed5_cfgs_listed": cfgs, "cases": cases,
         "D_max_norm_max_all": max(r["D_max_norm"] for r in allr), "loop_resid_max_all": max(r["loop_resid_max"] for r in allr),
         "bracket_g_max_listed": max(max(abs(e["g_lo"]), abs(e["g_hi"])) for e in lf), "bracket_width_max_listed": max(e["hi"] - e["lo"] for e in lf)}
    L = ["# 重みを非負にした PI 型の MR ダンパの閉ループ：代数ループの二分法（自動生成：scripts/e67_pinn_loop_diag.py）", "",
         f"重み：{run.parent.name}。閉ループの結果は runs_e67/_mr_closed/pinn（seed 0〜9，168 配置 × 2 通りの速度の 0，4000 刻み）。", "",
         "## 数", ""]
    for tag, lab in (("pinn", "重み非負（n_ops 64）"), ("pi_val", "制約なし，検証誤差で選んだ設定（n_ops 32）"), ("pi", "制約なし，テスト誤差で選んだ設定（n_ops 64）")):
        p = per.get(tag, {})
        bis = ", ".join("s%s %s" % (k, v["n_bisect"]) for k, v in p.items() if v["n_bisect"]) or "すべて 0"
        nmax = max((v["n_newton_max"] or 0) for v in p.values()) if p else "–"
        nb = sum(v["n_bisect"] or 0 for v in p.values())
        nnb = sum(v["n_nobracket"] or 0 for v in p.values()); ninc = sum(v["n_inclusion"] or 0 for v in p.values())
        L.append(f"- {lab}：二分法 {nb} 回（seed ごと {bis}），ニュートン法の反復の最大 {nmax}，括れない {nnb}，跳びの処理 {ninc}")
    L += ["", f"seed 5 の一覧（meta.loop_fail は最初の 20,000 件だけを残す）に出た配置：{len(cfgs)} 行（速度の 0 の 2 通りが同じ値なので 22 配置），"
          f"すべて R = {sorted(set(x['R'] for x in cfgs))}。一覧の二分法の区間の両端の |g| の最大 {J['bracket_g_max_listed']:.2g} m/s，区間の幅の最大 {J['bracket_width_max_listed']:.2g} m/s。",
          f"重み非負の全 3360 行：不等式 (mr-passive) の残差 D_max_norm の最大 {J['D_max_norm_max_all']:.2g}，ループの速度の残差の最大 {J['loop_resid_max_all']:.2g} m/s。", "",
          "## ニュートン法のたどり直し（一覧から 12 標本）", "",
          "| 一覧の番号 | 刻み k | 行 | 40 回で収束 | 最後の 6 回の v の種類 ≤ 3（往復） | 最後の |g| | 格子での傾きの最小〜最大 | 折れ目の数（根の近く） | 二分法の根 − たどり直しの最後の v |", "|---|---|---|---|---|---|---|---|---|"]
    for x in cases:
        L.append(f"| {x['loop_fail_index']} | {x['k']} | {x['cfg']} | {x['newton_converged']} | {x['cycling_2or3']} | {abs(x['last6'][-1]['g']):.2g} | "
                 f"{x['slope_min_grid']:.4g}〜{x['slope_max_grid']:.4g} | {x['n_kinks_grid']} | {x['root_bisect'] - x['v_newton_replayed']:.2g} |")
    L.append("")
    out = R67 / "_final" / "pinn_mr_loop_check"
    out.with_suffix(".md").write_text("\n".join(L) + "\n")
    out.with_suffix(".json").write_text(json.dumps(J, ensure_ascii=False, indent=1, default=float))
    print("\n".join(L))


if __name__ == "__main__":
    main()
