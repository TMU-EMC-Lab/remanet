#!/usr/bin/env python3
"""E67：MR ダンパの閉ループの診断を，検証誤差で選んだ設定でやり直す（11-30，集計と軽い推論だけ。評価の台本は変えない）.

前の設定では scripts/e67_mr_dtot_check.py（始めの蓄積）と res_*.json の own_balance・cyclework の state_rel で確かめた内容を，
runs_e67/_mr_closed/<名前>_val と runs_e67/_mr_cyc/<名前>_val でまとめる。

  1〜3. 超過（D_max_norm > 1e-6，tab_mr_closed_loop と同じ）が起きた行ごとに
     (a) モデル自身の不等式：own_balance_max_norm（mr_closed_loop の B_k = C(H(x_k) − H(x_0)) − Σ_{j<k} C s(y_j − y₀)ū_j を
         E_ref(k) で割った値の全刻みでの最大）が 1e-6 以下か。各刻みの不等式 H(x') − H(x) ≤ h ȳᵀū を足し合わせた形で，
         全刻みで B_k ≤ 0 なら破れはない（各刻みの値そのものは記録にない）
     (b) 始めの蓄積 E_init = C·(H(x_0) − min_x H(x)) を上限に足すと超過が消えるか：(D_max_J − E_init) / E_ref ≤ 1e-6
         （x_0 は mr_closed_loop と同じ助走のあとの状態，min H は e67_mr_dtot_check.hmin）
     (c) 超過の大きさ：D_max_norm の最大と，自由振動の最大比 1 + D_max_norm
  4. 周期入力の負の仕事のサイクル：定常の判定（出力の窓の差 < 5%，仕事の差 < 1e-3）を満たした行の state_rel
     （最後の窓の始めと終わりの内部状態の差 / 状態の振れ幅）
  5. RemaNet：D_max_norm の最大，own_balance の最大，二分法・括れない・跳びの処理の回数，ニュートン法の最大の反復

  python scripts/e67_mr_closed_diag.py closed <名前>=<鍵> ...   # runs_e67/_mr_closed_diag/<名前>.json（DDM は DDM の venv で）
  python scripts/e67_mr_closed_diag.py summarize                # runs_e67/_final/mr_closed_diag_valsel.md と .json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
R67 = ROOT / "runs_e67"
OUT = R67 / "_mr_closed_diag"
TOL = 1e-6
CLOSED = [("remanet_val", "proposed", "RemaNet"), ("phnn_dg_val", "phnn_dg", "pH NN（離散勾配，補正あり）"),
          ("phnn_rk4_val", "phnn_rk4", "pH NN（RK4）"), ("ddm_val", "ddm", "Okamoto らの散逸的な neural ODE（参考）")]
CYC = [("phnn_rk4_val", "pH NN（RK4）"), ("ddm_val", "Okamoto らの散逸的な neural ODE"), ("subnet_val", "SUBNET"),
       ("ssnn_val", "状態空間ネットワーク"), ("lstm_val", "LSTM"), ("narx_val", "NARX"), ("remanet_val", "RemaNet"),
       ("phnn_dg_val", "pH NN（離散勾配）")]


def cmd_closed(specs):
    import torch
    import mr_closed_loop as M
    import mrdamper as MD
    from e67_mr_dtot_check import hmin
    torch.set_num_threads(1)
    st0 = M.mr_stats()
    OUT.mkdir(parents=True, exist_ok=True)
    for spec in specs:
        name, key = spec.split("=")
        d = R67 / "_mr_closed" / name
        res = {"name": name, "key": key, "seeds": {}}
        for f in sorted(d.glob(f"res_{key}_s*.json")):
            r = json.loads(f.read_text())
            run = Path(r["run"]); run = run if run.is_absolute() else ROOT / run
            st = dict(st0)
            if MD.run_vel_center(run) == "zero":
                st = {**st, "um_data": st["um"], "um": 0.0}
            W = M.load_model("torch", run, st)
            uz = torch.tensor([W.u_own0], dtype=torch.float64)
            with torch.no_grad():
                x = W.init(1, uz)
                for _ in range(M.N_SETTLE):
                    x = W.step(x, uz)
                H0 = float(W.energy(x)[0])
            Hm = hmin(W.m, x.detach().clone())
            E_init = W.C * (H0 - min(Hm, H0))
            rows = []
            for i, row in enumerate(r["rows"]):
                Eref = row["E_s0"] + (row["W_ext_abs"] or 0.0)
                Dn, DJ = row["D_max_norm"], row["D_max_J"]
                rows.append({"row": i, "zero": row["zero"], "kind": row["kind"], "f": row.get("f"), "R": row.get("R"), "v0_frac": row.get("v0_frac"),
                             "P0": row.get("P0"), "D_max_norm": Dn, "D_max_J": DJ, "E_ref_J": Eref,
                             "D_minus_init_norm": None if DJ is None else (DJ - E_init) / Eref,
                             "own_balance_max_norm": row.get("own_balance_max_norm"), "own_balance_max_J": row.get("own_balance_max_J"),
                             "alive": row["alive"], "sustained": row["sustained"]})
            m = r.get("meta", {})
            res["seeds"][str(r["seed"])] = {"run": str(run.relative_to(ROOT)) if str(run).startswith(str(ROOT)) else str(run),
                                            "H0": H0, "Hmin": Hm, "C": W.C, "E_init_J": E_init, "rows": rows,
                                            "n_bisect": m.get("n_bisect"), "n_newton_max": m.get("n_newton_max"), "n_inclusion": m.get("n_inclusion"),
                                            "n_nobracket": m.get("n_nobracket"), "n_loop_fail": len(m.get("loop_fail") or [])}
            print(f"{name} s{r['seed']}：H0 {H0:.4g}，min H {Hm:.4g}，始めの蓄積 {E_init:.3e} J", flush=True)
        (OUT / f"{name}.json").write_text(json.dumps(res, ensure_ascii=False, default=float))


def fmt(x, nd=3):
    return "–" if x is None else f"{x:.{nd}g}"


def closed_part(L, J):
    L += ["## 1〜3, 5. 閉ループ（seed 0〜9，168 配置 × 2 通りの速度の 0）", "",
          "超過は D_max_norm > 1e-6（全体のエネルギー − 上限を基準エネルギー E_ref(k) で割った値の全刻みの最大）。"
          "(a) モデル自身の不等式は own_balance_max_norm ≤ 1e-6（各刻みの不等式を足し合わせた B_k ≤ 0 が全刻みで成り立つか）。"
          "(b) 始めの蓄積 E_init = C·(H(x_0) − min H) を上限に足した超過 (D_max_J − E_init)/E_ref > 1e-6。"
          "(c) 超過の大きさは D_max_norm の最大と，自由振動の最大比 1 + D_max_norm。", ""]
    for name, _key, lab in CLOSED:
        p = OUT / f"{name}.json"
        if not p.exists():
            L += [f"### {lab}（{name}）", "", "（結果がない）", ""]; continue
        d = json.loads(p.read_text())
        allrows = [(int(s), r) for s, v in d["seeds"].items() for r in v["rows"]]
        exc = [(s, r) for s, r in allrows if r["D_max_norm"] is not None and r["D_max_norm"] > TOL]
        ob_all = [r["own_balance_max_norm"] for _, r in allrows if r["own_balance_max_norm"] is not None]
        o = {"n_rows": len(allrows), "n_exceed_rows": len(exc), "D_max_norm_max": max((r["D_max_norm"] for _, r in allrows if r["D_max_norm"] is not None), default=None),
             "own_balance_max_norm_all": max(ob_all) if ob_all else None,
             "n_bisect": sum(v["n_bisect"] or 0 for v in d["seeds"].values()), "n_newton_max": max((v["n_newton_max"] or 0) for v in d["seeds"].values()),
             "n_inclusion": sum(v["n_inclusion"] or 0 for v in d["seeds"].values()), "n_nobracket": sum(v["n_nobracket"] or 0 for v in d["seeds"].values()),
             "n_loop_fail": sum(v["n_loop_fail"] for v in d["seeds"].values()),
             "E_init_J": {s: v["E_init_J"] for s, v in d["seeds"].items()}}
        L += [f"### {lab}（{name}，{next(iter(d['seeds'].values()))['run']}）", ""]
        L.append(f"- 全 {len(allrows)} 行：D_max_norm の最大 {fmt(o['D_max_norm_max'])}，own_balance の最大 {fmt(o['own_balance_max_norm_all'])}；"
                 f"二分法 {o['n_bisect']} 回，括れない {o['n_nobracket']} 回，跳びの処理 {o['n_inclusion']} 回，ニュートン法の反復の最大 {o['n_newton_max']}")
        if exc:
            by = {}
            for s, r in exc:
                by.setdefault((s, r["zero"]), []).append(r)
            o["by_seed_zero"] = {}
            L += ["", "| seed | 速度の 0 | 超過の行（自由 / 強制） | 減衰しない行（mr_closed_loop の sustained。エネルギーの条件がなく，表の「持続」とは別） | 発散した行 | (c) D_max_norm の最大 | (c) 自由振動の最大比 | (a) 自身の不等式が破れた行 | (a) own_balance の最大 | "
                  "始めの蓄積 E_init [J] | (b) 足しても残る行 | (b) (D − E_init)/E_ref の最大 |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
            for (s, z), rs in sorted(by.items()):
                fr = [r for r in rs if r["kind"] == "free"]
                ob = [r["own_balance_max_norm"] for r in rs if r["own_balance_max_norm"] is not None]
                di = [r["D_minus_init_norm"] for r in rs if r["D_minus_init_norm"] is not None]
                rec = {"n": len(rs), "n_free": len(fr), "n_sustained": sum(r["sustained"] for r in rs), "n_dead": sum(not r["alive"] for r in rs),
                       "D_max_norm_max": max(r["D_max_norm"] for r in rs), "ratio_free_max": (1 + max(r["D_max_norm"] for r in fr)) if fr else None,
                       "n_own_viol": sum(1 for x in ob if x > TOL), "own_balance_max": max(ob) if ob else None,
                       "E_init_J": d["seeds"][str(s)]["E_init_J"], "n_remain_init": sum(1 for x in di if x > TOL), "D_minus_init_max": max(di) if di else None,
                       "rows_remain": [{k: r[k] for k in ("row", "kind", "f", "R", "v0_frac", "P0", "D_max_norm", "D_minus_init_norm", "own_balance_max_norm")}
                                       for r in rs if r["D_minus_init_norm"] is not None and r["D_minus_init_norm"] > TOL]}
                o["by_seed_zero"][f"{s}|{z}"] = rec
                L.append(f"| {s} | {z} | {rec['n']}（{rec['n_free']} / {rec['n'] - rec['n_free']}） | {rec['n_sustained']} | {rec['n_dead']} | {fmt(rec['D_max_norm_max'])} | "
                         f"{fmt(rec['ratio_free_max'])} | {rec['n_own_viol']} | {fmt(rec['own_balance_max'])} | {rec['E_init_J']:.3g} | {rec['n_remain_init']} | {fmt(rec['D_minus_init_max'])} |")
            rem = [(k, x) for k, v in o["by_seed_zero"].items() for x in v["rows_remain"]]
            seeds_exc = sorted({s for s, _ in exc}); seeds_rem = sorted({int(k.split("|")[0]) for k, _ in rem})
            seeds_own = sorted({s for s, r in exc if (r["own_balance_max_norm"] or 0) > TOL})
            o.update(seeds_exceed=seeds_exc, seeds_remain_after_init=seeds_rem, seeds_own_violation=seeds_own)
            L += ["", f"- まとめ：超過の seed {seeds_exc}；(a) 超過の行で自身の不等式が破れた seed {seeds_own or 'なし'}；"
                      f"(b) 始めの蓄積を足しても残る seed {seeds_rem or 'なし'}（{len(rem)} 行）"]
            if rem:
                L += ["", "始めの蓄積を足しても残る行：", "", "| seed｜速度の 0 | 行 | 種類 | f | R | v0 の割合 | P0 | D_max_norm | (D − E_init)/E_ref | own_balance |", "|---|---|---|---|---|---|---|---|---|---|"]
                show = sorted(rem, key=lambda kx: -kx[1]["D_minus_init_norm"])[:20]       # md は大きい順に 20 行まで（全部は json の by_seed_zero.rows_remain）
                L += [f"| {k} | {x['row']} | {x['kind']} | {x['f']} | {x['R']} | {x['v0_frac']} | {x['P0']} | {fmt(x['D_max_norm'])} | {fmt(x['D_minus_init_norm'])} | {fmt(x['own_balance_max_norm'])} |" for k, x in show]
                if len(rem) > len(show):
                    L.append(f"（ほか {len(rem) - len(show)} 行は json に）")
        else:
            L.append("- 超過した行はない")
        L.append("")
        J[name] = o


def cyc_part(L, J):
    from summarize_cyclework_reeval import model_rows
    L += ["## 4. 周期入力の負の仕事のサイクル（112 入力 × 10 seed）", "",
          "定常の判定（出力の最後の 2 窓の差 / 振れ幅 < 5%，正規化した仕事の差 < 1e-3）を満たし，仕事が負の行。"
          "state_rel は最後の窓の始めと終わりの内部状態の差の最大 / 窓の中の状態の振れ幅の最大（力に効く成分だけ。SUBNET は潜在の状態，NARX は過去の出力）。", "",
          "| モデル | 置き場 | 定常の行 | 負の仕事 | 負の seed | 仕事の最小（正規化） | 負の行の state_rel の最大 | 中央値 | ≤ 1e-3 | ≤ 1e-2 | 定常の行の state_rel の最大 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for tag, lab in CYC:
        fs = sorted((R67 / "_mr_cyc" / tag).glob("mr112_*.json"))
        if not fs:
            L.append(f"| {lab} | {tag} | 評価がない |||||||||"); continue
        mdl = json.loads(fs[0].read_text())["model"]
        seeds = list(mdl["seeds"].keys())
        t = model_rows(mdl["seeds"])
        ok, Wn, sr = t["ok"], t["W_norm"], t["state_rel"]
        neg = ok & (Wn < 0)
        items = [{"seed": int(seeds[i]), "input": int(j), "W_norm": float(Wn[i, j]), "rel_diff": float(t["rel_diff"][i, j]),
                  "state_rel": None if not np.isfinite(sr[i, j]) else float(sr[i, j]), "offset": float(t["offsets"][i, j])} for i, j in zip(*np.nonzero(neg))]
        s_neg = [x["state_rel"] for x in items if x["state_rel"] is not None]
        s_ok = sr[ok]; s_ok = s_ok[np.isfinite(s_ok)]
        o = {"tag": tag, "n_steady": int(ok.sum()), "n_neg": len(items), "seeds_neg": sorted({x["seed"] for x in items}),
             "min_W_norm_steady": float(Wn[ok].min()) if ok.any() else None, "neg_state_rel_max": max(s_neg) if s_neg else None,
             "neg_state_rel_median": float(np.median(s_neg)) if s_neg else None, "n_neg_state_le_1e-3": sum(1 for x in s_neg if x <= 1e-3),
             "n_neg_state_le_1e-2": sum(1 for x in s_neg if x <= 1e-2), "steady_state_rel_max": float(s_ok.max()) if s_ok.size else None, "neg_cycles": items}
        L.append(f"| {lab} | {tag} | {o['n_steady']} | {o['n_neg']} | {o['seeds_neg'] or '–'} | {fmt(o['min_W_norm_steady'])} | {fmt(o['neg_state_rel_max'])} | "
                 f"{fmt(o['neg_state_rel_median'])} | {o['n_neg_state_le_1e-3']} | {o['n_neg_state_le_1e-2']} | {fmt(o['steady_state_rel_max'])} |")
        J[tag] = o
    L.append("")


def cmd_summarize():
    L = ["# MR ダンパの閉ループの診断（検証誤差で選んだ設定，自動生成：scripts/e67_mr_closed_diag.py summarize）", ""]
    J = {"closed": {}, "cyc": {}}
    closed_part(L, J["closed"])
    cyc_part(L, J["cyc"])
    out = R67 / "_final" / "mr_closed_diag_valsel"
    out.with_suffix(".md").write_text("\n".join(L) + "\n")
    out.with_suffix(".json").write_text(json.dumps(J, ensure_ascii=False, indent=1, default=float))
    print("\n".join(L))


if __name__ == "__main__":
    if sys.argv[1] == "closed":
        cmd_closed(sys.argv[2:])
    elif sys.argv[1] == "summarize":
        cmd_summarize()
    else:
        raise SystemExit(__doc__)
