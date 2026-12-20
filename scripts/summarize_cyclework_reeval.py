#!/usr/bin/env python3
"""cyclework_reeval.py の結果を集計する（集計だけ，モデルは回さない）.

  .venv/bin/python scripts/summarize_cyclework_reeval.py --dir runs_e67/_mr_cyc/cyclework_reeval \
      --ref runs/stress_20261021 --lit runs_mirror/lit --ext runs_mirror/ext
出力：<dir>/summary_tables.json と，表の Markdown を標準出力に。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

TOL_OK, TOL_DW = 5e-2, 1e-3
C_MAIN = "phhyst_n_path-2_dg_iters-2_energy_fix-True_sym-True_input_interp-quadratic_E39cont"
ORDER = ["提案（内部変数 4）", "順序なし", "緩和なし", "受動 REN", "Spencer ら", "Bouc–Wen＋粘性", "SS-NN", "GRU", "LSTM",
         "dynoNet 型", "GP-NARX", "SUBNET（2 万反復）", "SUBNET（3000 反復）"]
EN = {"提案（内部変数 4）": "Proposed", "順序なし": "w/o ordering", "緩和なし": "w/o relaxation", "受動 REN": "Passive REN",
      "Spencer ら": "Spencer", "Bouc–Wen＋粘性": "Bouc-Wen+visc", "SS-NN": "SS-NN", "GRU": "GRU", "LSTM": "LSTM",
      "dynoNet 型": "dynoNet-type", "GP-NARX": "GP-NARX", "SUBNET（2 万反復）": "SUBNET 20k", "SUBNET（3000 反復）": "SUBNET 3k"}


def arr(seeds, key, n=None):
    out = []
    for d in seeds.values():
        v = d.get(key)
        if v is None:
            out.append([np.nan] * (n or len(d["W_norm"])))
        else:
            out.append([np.nan if x is None else x for x in v])
    return np.array(out, float)


def model_rows(seeds):
    """seed × 入力の配列をまとめる."""
    t = {k: arr(seeds, k) for k in ("W", "W_norm", "W_prev_norm", "rel_diff", "W_full", "state_rel", "dE_Ncm", "own_Ncm", "dX_cm")}
    t["finite"] = np.array([d["finite"] for d in seeds.values()], bool)
    t["offsets"] = np.array([d["offsets"] for d in seeds.values()], float)
    with np.errstate(invalid="ignore"):
        t["ok"] = t["finite"] & np.isfinite(t["W_norm"]) & (t["rel_diff"] < TOL_OK) & (np.abs(t["W_norm"] - t["W_prev_norm"]) < TOL_DW)
    t["isf"] = np.isfinite(t["W_norm"])
    return t


def group_stats(t, gm, coarse=None):
    """gm：(seed, 入力) の真偽。論文の数え方（W_norm が有限な行）と，定常の判定を足した数え方の両方.
    coarse：(seed, 入力) の真偽（1 周期 5 標本以下の成分＝40 Hz を含む入力）。あれば 40 Hz を含まない入力だけの数も."""
    isf, ok, Wn, W = t["isf"] & gm, t["ok"] & gm, t["W_norm"], t["W"]
    neg_f, neg_ok = isf & (Wn < 0), ok & (Wn < 0)
    d = {"n_cases": int(gm.sum()), "n_finite": int(isf.sum()), "n_nonfinite": int((gm & ~t["isf"]).sum()),
         "n_steady": int(ok.sum()), "n_finite_not_steady": int((isf & ~ok).sum()),
         "n_neg_finite": int(neg_f.sum()), "n_neg_steady": int(neg_ok.sum()),
         "seeds_neg_steady": int(neg_ok.any(1).sum()),
         "min_W_norm_finite": float(np.min(Wn[isf])) if isf.any() else None,
         "min_W_norm_steady": float(np.min(Wn[ok])) if ok.any() else None,
         "min_W_Ncm_steady": float(np.min(W[ok])) if ok.any() else None,
         "min_W_full_Ncm_steady": float(np.nanmin(t["W_full"][ok])) if ok.any() else None}
    if neg_ok.any():
        d["neg_W_Ncm"] = [float(v) for v in W[neg_ok]]
        d["neg_W_full_Ncm"] = [float(v) for v in t["W_full"][neg_ok]]
        sr = t["state_rel"][neg_ok]
        d["neg_state_rel_max"] = float(np.nanmax(sr)) if np.isfinite(sr).any() else None
        d["neg_state_rel_median"] = float(np.nanmedian(sr)) if np.isfinite(sr).any() else None
        d["neg_rel_diff_max"] = float(np.max(t["rel_diff"][neg_ok]))
        if np.isfinite(t["dX_cm"][neg_ok]).any():
            d["neg_dX_cm_absmax"] = float(np.nanmax(np.abs(t["dX_cm"][neg_ok])))
    if coarse is not None:
        okf = ok & ~coarse
        d["n_steady_fine"] = int(okf.sum()); d["n_neg_steady_fine"] = int((okf & (Wn < 0)).sum())
        d["min_W_norm_fine"] = float(np.min(Wn[okf])) if okf.any() else None
        d["seeds_neg_steady_fine"] = int((okf & (Wn < 0)).any(1).sum())
    if neg_f.any() and not np.array_equal(neg_f, neg_ok):
        d["neg_not_steady"] = int((neg_f & ~neg_ok).sum())
    sr_ok = t["state_rel"][ok]
    if np.isfinite(sr_ok).any():
        d["steady_state_rel_max"] = float(np.nanmax(sr_ok)); d["steady_state_rel_median"] = float(np.nanmedian(sr_ok))
        d["n_steady_state_rel_gt_1e-3"] = int(np.sum(sr_ok > 1e-3))
    if np.isfinite(t["dE_Ncm"][ok]).any():
        de, ow = t["dE_Ncm"][ok], t["own_Ncm"][ok]
        d["dE_absmax_Ncm"] = float(np.nanmax(np.abs(de)))
        d["min_own_minus_dE_Ncm"] = float(np.nanmin(ow - de))
        d["min_own_Ncm"] = float(np.nanmin(ow))
    return d


def part_112(dirp: Path, ref: Path):
    new = {}
    for f in sorted(dirp.glob("mr112_*.json")):
        m = json.loads(f.read_text())["model"]; new[m["label"]] = m
    own0 = {}
    for f in sorted(dirp.glob("mr_own0_*.json")):
        m = json.loads(f.read_text())["model"]; own0[m["label"]] = m
    refm = {}
    for f in ("cycle_mr.json", "cycle_mr_subnet.json"):
        if (ref / f).exists():
            refm.update(json.loads((ref / f).read_text())["models"])
    j0 = json.loads((dirp / "mr112_00.json").read_text())
    um = j0["stats"]["um"]
    coarse = np.array([(sp["f"] if sp["kind"] == "sine" else sp["hi"]) >= 40.0 - 1e-9 for sp in j0["inputs"]])
    out = {}
    for lab in ORDER:
        if lab not in new:
            continue
        t = model_rows(new[lab]["seeds"])
        offs = t["offsets"]
        g0, gu = offs == 0.0, offs != 0.0
        cz = np.broadcast_to(coarse, g0.shape)
        d = {"all": group_stats(t, np.ones_like(g0), cz), "c0": group_stats(t, g0, cz), "cu": group_stats(t, gu, cz),
             "n_chunks": [v["n_chunks"] for v in new[lab]["seeds"].values()]}
        if lab in refm:                                                  # 既存の値の再現
            Wr = np.array([[np.nan if x is None else x for x in v["W"]] for v in refm[lab]["seeds"].values()], float)
            Wnr = np.array([[np.nan if x is None else x for x in v["W_norm"]] for v in refm[lab]["seeds"].values()], float)
            both = np.isfinite(Wr) & np.isfinite(t["W"])
            d["repro"] = {"max_abs_diff_W_Ncm": float(np.max(np.abs(Wr - t["W"])[both])),
                          "max_abs_W_Ncm": float(np.max(np.abs(Wr[both]))),
                          "max_abs_diff_W_norm": float(np.max(np.abs(Wnr - t["W_norm"])[both])),
                          "finite_mismatch": int((np.isfinite(Wr) != np.isfinite(t["W"])).sum()),
                          "n_neg_ref": int(np.sum(Wnr < 0)), "n_neg_new": int(np.sum(t["W_norm"] < 0)),
                          "sign_mismatch": int(np.sum((Wnr < 0) != (t["W_norm"] < 0)))}
        if lab in own0:
            t0 = model_rows(own0[lab]["seeds"])
            d["own0"] = group_stats(t0, np.ones_like(t0["isf"]), np.broadcast_to(coarse[:t0["isf"].shape[1]], t0["isf"].shape))
            d["own0"]["c_star_cm_s"] = [v["c_star_cm_s"] for v in own0[lab]["seeds"].values()]
        if "max_abs_diff_vs_subnet_run" in next(iter(new[lab]["seeds"].values())):
            d["subnet_run_check"] = next(iter(new[lab]["seeds"].values()))["max_abs_diff_vs_subnet_run"]
        out[lab] = d
    return out, um


def part_search(dirp: Path):
    out = {}
    for kind in ("passive", "free", "subnet", "phys0_passive", "phys0_free", "phys0_subnet"):
        f = dirp / f"search_{kind}.json"
        if not f.exists():
            continue
        r = json.loads(f.read_text())
        for floor in ("", "floor10_"):
            rows = [(k, s, row) for k, v in r["files"].items() if ("floor10_" in k) == bool(floor)
                    for s, rr in v["rows"].items() for row in rr]
            d = {"n_rows": len(rows)}
            # 既存の値の再現（元の入力）
            dif = [abs(row["a"]["W_norm"] - row["ref_W_norm"]) for _, _, row in rows if row["a"]["steady"] and row["ref_steady"]]
            d["repro_max_abs_diff_W_norm"] = float(max(dif)) if dif else None
            d["repro_steady_mismatch"] = int(sum(row["a"]["steady"] != row["ref_steady"] for _, _, row in rows))
            for v in ("a", "b"):
                st = [(k, s, row) for k, s, row in rows if row[v]["steady"]]
                neg = [(k, s, row) for k, s, row in st if row[v]["W_norm"] < 0]
                e = {"n_steady": len(st), "n_neg": len(neg), "seeds_neg": len({s for _, s, _ in neg}),
                     "min_W_norm": min((row[v]["W_norm"] for _, _, row in st), default=None),
                     "min_W_Ncm": min((row[v]["W_Ncm"] for _, _, row in st), default=None),
                     "mean_V_cm_s": sorted({round(row[v]["mean_V_cm_s"], 4) for _, _, row in st})[:3]}
                if neg:
                    e["neg_amp_V_range_cm_s"] = [min(row[v]["amp_V_cm_s"] for _, _, row in neg), max(row[v]["amp_V_cm_s"] for _, _, row in neg)]
                    e["neg_state_rel_max"] = max(row[v]["state_rel"] for _, _, row in neg)
                    e["neg_state_rel_median"] = float(np.median([row[v]["state_rel"] for _, _, row in neg]))
                    e["neg_min_W_Ncm"] = min(row[v]["W_Ncm"] for _, _, row in neg)
                    e["neg_by_period"] = {k: sum(1 for kk, _, _ in neg if kk == k) for k in sorted({kk for kk, _, _ in neg})}
                    # 速度が向きを変えない（|平均| > 振幅）入力の数
                    e["neg_unidirectional"] = sum(1 for _, _, row in neg if abs(row[v]["mean_V_cm_s"]) > row[v]["amp_V_cm_s"])
                    e["neg_state_rel_gt_1e-3"] = sum(1 for _, _, row in neg if row[v]["state_rel"] > 1e-3)
                    if "dE_Ncm" in neg[0][2][v]:
                        e["neg_dE_absmax_Ncm"] = max(abs(row[v]["dE_Ncm"]) for _, _, row in neg)
                        # 蓄積の変化を差し引いても負（W < ΔH）：初めに蓄えたエネルギーの放出では説明できない行
                        e["neg_W_below_dE"] = sum(1 for _, _, row in neg if row[v]["W_Ncm"] < row[v]["dE_Ncm"])
                        e["neg_own_minus_dE_max"] = max(row[v]["own_Ncm"] - row[v]["dE_Ncm"] for _, _, row in neg)
                if st and "dE_Ncm" in st[0][2][v]:
                    e["min_own_minus_dE_Ncm"] = min(row[v]["own_Ncm"] - row[v]["dE_Ncm"] for _, _, row in st)
                    e["dE_absmax_Ncm"] = max(abs(row[v]["dE_Ncm"]) for _, _, row in st)
                e["steady_state_rel_max"] = max((row[v]["state_rel"] for _, _, row in st), default=None)
                d[v] = e
            out[f"{kind}{'_floor10' if floor else ''}"] = d
    return out


def rel(a, b):
    return abs(a - b) / abs(b) if (b not in (None, 0) and a is not None and np.isfinite(a) and np.isfinite(b)) else None


def part_reject(dirp: Path, lit: Path, ext: Path):
    fs = sorted(dirp.glob("bw_reject*.json"))
    if not fs:
        return None
    r = {}
    for f in fs:
        r.update(json.loads(f.read_text())["runs"])
    out = {"by_data": {}, "total_count": {"n": 0, "neg": 0, "small": 0, "nonfinite": 0, "reject_current": 0, "min": None},
           "counter_equal_all": True}
    for run, v in sorted(r.items(), key=lambda kv: (kv[1]["data"], kv[1]["seed"])):
        dd = out["by_data"].setdefault(v["data"], {"seeds": [], "max_rel_diff": 0.0, "max_rel_key": None, "rows": []})
        dd["seeds"].append(v["seed"])
        out["counter_equal_all"] &= bool(v["counter_equal"])
        for c in [v.get("count_eval_lit"), v["count_test"]]:
            if c is None:
                continue
            T = out["total_count"]
            for k in ("n", "neg", "small", "nonfinite", "reject_current"):
                T[k] += c[k]
            if c["min"] is not None:
                T["min"] = c["min"] if T["min"] is None else min(T["min"], c["min"])
        comps = []
        # 保存の値：サーバの run のフォルダのもの（スクリプトが読んだ）と，Mac の runs_mirror のもの
        if "eval_lit" in v:
            mir = lit / v["data"] / C_MAIN / f"s{v['seed']}" / "eval_lit.json"
            stores = [("server", v.get("stored_eval_lit"))] + ([("mirror", json.loads(mir.read_text()))] if mir.exists() else [])
            for src, sv in stores:
                if sv:
                    for k in ("multisine_rmse", "sinesweep_rmse"):
                        comps.append((f"eval_lit.{k}[{src}]", v["eval_lit"][k], sv[k]))
        mir_r = (lit if v["data"].startswith("boucwen_v1") else ext) / v["data"] / C_MAIN / f"s{v['seed']}" / "result.json"
        stores = [("server", v["stored_result"])] + ([("mirror", json.loads(mir_r.read_text()))] if mir_r.exists() else [])
        for src, sv in stores:
            for k, val in v["test"].items():
                if k in sv:
                    comps.append((f"{k}[{src}]", val, sv[k]))
        row = {"seed": v["seed"], "count_test": v["count_test"], "count_eval_lit": v.get("count_eval_lit")}
        for name, a, b in comps:
            rr = rel(a, b)
            if rr is not None and rr > dd["max_rel_diff"]:
                dd["max_rel_diff"], dd["max_rel_key"] = rr, f"s{v['seed']} {name}: {a:.6g} vs {b:.6g}"
        row["values"] = {n: [a, b] for n, a, b in comps}
        dd["rows"].append(row)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--lit", type=Path, required=True)
    ap.add_argument("--ext", type=Path, required=True)
    a = ap.parse_args()
    s112, um = part_112(a.dir, a.ref)
    srch = part_search(a.dir)
    rej = part_reject(a.dir, a.lit, a.ext)
    extra = {}
    for nm in ("bw_cycle_reject_count.json", "mr_reject.json"):
        if (a.dir / nm).exists():
            extra[nm] = json.loads((a.dir / nm).read_text())
    if "mr_reject.json" in extra:
        m = extra["mr_reject.json"]
        rr = [abs(v["test_rmse"] - v["stored_test_rmse"]) / v["stored_test_rmse"] for v in m["seeds"].values()]
        extra["mr_reject_max_rel_diff_test"] = max(rr)
        extra["mr_reject_max_rel_diff_all"] = max(abs(v[f"{k}_rmse"] - v[f"stored_{k}_rmse"]) / v[f"stored_{k}_rmse"]
                                                  for v in m["seeds"].values() for k in ("fit", "val", "test"))
    cyc_bw = a.dir / "cycle_bw__reject.json"
    if cyc_bw.exists():                                                  # 周期入力の試験（Bouc–Wen，提案）を既存の値と比べる
        new = json.loads(cyc_bw.read_text())["models"]
        old = {}
        for f in sorted(a.ref.glob("cycle_bw__*.json")):
            old.update(json.loads(f.read_text())["models"])
        lab = next(iter(new))
        if lab in old:
            dmax, n_neg_new, n_neg_old, pn = 0.0, 0, 0, 0
            for s, v in new[lab]["seeds"].items():
                o = old[lab]["seeds"][s]
                for key in ("W_norm", "W_port_norm"):
                    A_ = np.array([np.nan if x is None else x for x in v[key]], float)
                    B_ = np.array([np.nan if x is None else x for x in o[key]], float)
                    dmax = max(dmax, float(np.nanmax(np.abs(A_ - B_))))
                n_neg_new += int(np.sum(np.array([np.nan if x is None else x for x in v["W_norm"]], float) < 0))
                n_neg_old += int(np.sum(np.array([np.nan if x is None else x for x in o["W_norm"]], float) < 0))
                pn += int(np.sum(np.array([np.nan if x is None else x for x in v["W_port_norm"]], float) < 0))
            extra["bw_cycle_compare"] = {"label": lab, "max_abs_diff_norm": dmax, "n_W_neg_new": n_neg_new, "n_W_neg_old": n_neg_old,
                                         "n_W_port_neg_new": pn}
    res = {"um_cm_s": um, "mr112": s112, "search": srch, "reject": rej, "extra": extra}
    (a.dir / "summary_tables.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    # ---- 表（Markdown）
    print("| モデル | 論文の数え方 W<0/有限 | 有限でない | 定常でない（有限） | c=0：W<0/定常 | c=0 最小 W/Σ|w| | c=0 最も負の W [N·cm] | c=ū：W<0/定常 | c=ū 最小 | 負の行の状態の差（最大） |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for lab, d in s112.items():
        A, c0, cu = d["all"], d["c0"], d["cu"]
        f2 = lambda x: "--" if x is None else f"{x:.3g}"
        print(f"| {lab} | {A['n_neg_finite']}/{A['n_finite']} | {A['n_nonfinite']} | {A['n_finite_not_steady']} | "
              f"{c0['n_neg_steady']}/{c0['n_steady']} | {f2(c0['min_W_norm_steady'])} | {f2(c0['min_W_Ncm_steady'])} | "
              f"{cu['n_neg_steady']}/{cu['n_steady']} | {f2(cu['min_W_norm_steady'])} | "
              f"{f2(max([x for x in (c0.get('neg_state_rel_max'), cu.get('neg_state_rel_max')) if x is not None], default=None))} |")
    print()
    for k, d in srch.items():
        print(k, json.dumps({kk: vv for kk, vv in d.items()}, ensure_ascii=False))
    if rej:
        print()
        print("棄却の回数（全体）：", rej["total_count"], "数える版と元の一致：", rej["counter_equal_all"])
        for dname, dd in rej["by_data"].items():
            print(f"  {dname}：seed {dd['seeds']}，最大の相対差 {dd['max_rel_diff']:.3g}（{dd['max_rel_key']}）")
    for k, v in extra.items():
        if k == "mr_reject.json":
            print("mr_reject count：", v["count"])
        else:
            print(k, v)


if __name__ == "__main__":
    main()
