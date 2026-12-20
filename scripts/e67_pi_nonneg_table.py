#!/usr/bin/env python3
"""E67：重みを非負にした PI 型（pinn）の表を，今の PI 型の隣に並べて runs_e67/_final/pi_nonneg_tables.md／.json に書く（11-29 夜）.

  python scripts/e67_pi_nonneg.py table      （この台本の main を呼ぶ）

Bouc–Wen 系：e67_final_tables の表 a（1 周期：文献の手順の開ループ，閉ループ）と表 b（記憶の系：7 試験・静止・接続・閉ループ）と同じ値。
  加えて，選んだ設定，パラメータの数，ポートの閉ループのエネルギーの確かめ（e58_closed_port.json の energy_groups：
  max_excess_over_bound の最大と bound_violated の数。重みを非負にした型の energy() は作用素の蓄積関数を含む）。
MR：選んだ設定，パラメータの数，試験誤差（報告用の 30 本），閉ループ（168 配置 × 物理のゼロ，seed 0〜9：超過 / 持続 / 発散の seed と最大比），
  周期入力の負の仕事（112 入力 × 10 seed），残る力（e55_ablation.mr_hold）。今の PI 型は試験誤差で選んだ設定（原稿）と検証誤差で選んだ設定の両方。
保証の確かめ：乱数パラメータの試験（runs_e67/_pi_nonneg/random_check.json）。
"""
from __future__ import annotations

import json
import math
import os
import statistics as st
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT))
R67 = ROOT / "runs_e67"
BASE = R67 / "_pi_nonneg"
OUT = R67 / "_final" / "pi_nonneg_tables"


def rj(p):
    p = Path(p)
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def mm(v, scale=1.0, nd=3):
    v = [x * scale for x in v if isinstance(x, (int, float)) and math.isfinite(x)]
    if not v:
        return "–"
    f = lambda x: f"{x:.{nd}g}"   # noqa: E731
    return f"{f(st.median(v))}（{f(min(v))}〜{f(max(v))}）" if len(v) > 1 else f(v[0])


def port_energy(data, cdir):
    """ポートの閉ループのエネルギー：(max_excess_over_bound の最大，bound_violated の合計，max_model_balance_over_bound の最大，ファイルの数，guaranteed の札)."""
    ex, nv, mb, n, guar = [], 0, [], 0, set()
    for f in sorted((R67 / "_closed" / data / cdir.name).glob("s*/e58_closed_port.json")):
        d = rj(f)
        if not d or not d.get("energy_groups"):
            continue
        n += 1
        guar.add(str((d.get("port") or {}).get("energy")))
        for g in d["energy_groups"].values():
            if g.get("max_excess_over_bound") is not None:
                ex.append(g["max_excess_over_bound"])
            nv += int(g.get("bound_violated") or 0)
            if g.get("max_model_balance_over_bound") is not None:
                mb.append(g["max_model_balance_over_bound"])
    return {"n_files": n, "max_excess_over_bound": max(ex) if ex else None, "bound_violated": nv,
            "max_model_balance_over_bound": max(mb) if mb else None, "energy_label": sorted(guar)}


def n_params(cdir):
    for s in sorted(cdir.glob("s[0-9]*")):
        r = rj(s / "result.json")
        if r:
            return r.get("n_params_model", r.get("n_params"))
    return None


def bw_tables(L, J, state):
    import e67_final_tables as FT
    PR = FT.pairs()
    for data, title in (("boucwen_v1_1p", "Bouc–Wen 1 周期"), ("boucwen_mem_v1", "Bouc–Wen 記憶の系")):
        rows = []
        if (data, "pi") in PR:
            lab, b, f = PR[(data, "pi")]
            rows.append(("今の PI 型（Verlet，重みは自由）", b, f))
        s = state.get(data) or {}
        if s.get("chosen"):
            b = R67 / data / (s["chosen"] + "_E67cont")
            rows.append(("PI 型（重み非負，dg＋energy_fix）", b, b.parent / (b.name + "_lbfgs")))
        L += ["", f"## {title}", ""]
        if s:
            L.append(f"重み非負の選択：1 段目の最良 {s.get('stage1_best')}，延長 {s.get('extension')}，上位 5 の 10 本の中央値（best_val_rmse）："
                     + "，".join(f"{r['cond'].split('quadratic_', 1)[-1]} {r['median']:.4g}" for r in (s.get("narrow") or []) if isinstance(r.get("median"), (int, float)))
                     + f"。選んだ設定 {s.get('chosen')}（10 本の中央値 {s.get('chosen_median10')}）")
            L.append("")
        if data == "boucwen_v1_1p":
            L += ["| モデル | 段 | 設定（置き場） | パラメータ | seed | multisine [µm] | sinesweep [µm] | 強制 標本 | 強制 ポート | 荷重と除荷 標本 | 荷重と除荷 ポート | "
                  "硬い構造 標本 | 硬い構造 ポート | 発散 | ポートのエネルギーの超過の最大 / 破れた行 |", "|" + "---|" * 15]
        else:
            L += ["| モデル | 段 | 設定（置き場） | パラメータ | seed | " + " | ".join(FT.MEM_TESTS) + " | 静止：比 | 静止した数 | 単体（接続の台本） | サンプルの接続 | "
                  "閉ループ 強制 標本/ポート | 硬い構造 標本/ポート | 発散 | ポートのエネルギーの超過の最大 / 破れた行 |", "|" + "---|" * (5 + len(FT.MEM_TESTS) + 7)]
        for lab, b, f in rows:
            for stage, cdir in (("前", b), ("後", f)):
                c = FT.closed(data, cdir.name) or {}
                pe = port_energy(data, cdir)
                pes = "–" if pe["max_excess_over_bound"] is None else f"{pe['max_excess_over_bound']:.3g} / {pe['bound_violated']}"
                npar = n_params(cdir)
                rec = {"model": lab, "stage": stage, "dir": str(cdir.relative_to(ROOT)), "n_params": npar, "closed": c, "port_energy": pe}
                if data == "boucwen_v1_1p":
                    n, ms, sw = FT.lit(cdir)
                    rec.update(n=n, multisine=ms, sinesweep=sw)
                    L.append(f"| {lab} | {stage} | {cdir.name} | {npar} | {n} | {mm(ms, 1e6)} | {mm(sw, 1e6)} | {c.get('forced_s', '–')} | {c.get('forced_p', '–')} | "
                             f"{c.get('pulse_s', '–')} | {c.get('pulse_p', '–')} | {c.get('k3_s', '–')} | {c.get('k3_p', '–')} | {c.get('bad', '–')} | {pes} |")
                else:
                    n, t = FT.mem_tests(cdir)
                    r = FT.rest(data, cdir.name)
                    cn = FT.conn(data, cdir.name)
                    rec.update(n=n, tests=t, rest=r, conn=cn)
                    L.append(f"| {lab} | {stage} | {cdir.name} | {npar} | {n} | " + " | ".join(mm(t[x], 1e6) for x in FT.MEM_TESTS) +
                             f" | {mm(r['ratio'])} | {r['n_rested']}/{r['n_rows']} | {FT.ratio_cell(cn.get('alone'))} | {FT.ratio_cell(cn.get('coupled'))} | "
                             f"{c.get('forced_s', '–')} / {c.get('forced_p', '–')} | {c.get('k3_s', '–')} / {c.get('k3_p', '–')} | {c.get('bad', '–')} | {pes} |")
                J.setdefault(data, []).append(rec)
        L += ["", "ポートのエネルギー：e58_closed_port.json の energy_groups の max_excess_over_bound（max_t (E_tot − E_tot(0) − W)/S。≤ 0 が受動的）の最大と，"
              "1e-10 を超えた行の数。今の PI 型の energy() は振動子の部分だけ（作用素の蓄積を含まない）なので，その行の値は境界の確かめにならない。"
              "重み非負の型は作用素の蓄積関数 Σ w z²/2 を含む（json の port.energy の札は台本の型の判定のままで oscillator_only と出る）。"]


def mr_rows(state):
    import e67_plan as P
    import tab_mr_closed_loop as TM
    from summarize_cyclework_reeval import group_stats, model_rows
    import e55_ablation as A
    hr = BASE / "holdroot"
    hr.mkdir(parents=True, exist_ok=True)
    if not (hr / "small_hold").exists():
        os.symlink(os.path.relpath(R67 / "_mr_hold", hr), hr / "small_hold")
    out = []
    sel = rj(R67 / "e67_selection.json") or {}
    vs = rj(R67 / "_mr_valsel" / "valsel.json") or {}
    cur = sel.get("mrdamper|pi_mr|v", {}).get("chosen", {})
    m = P.pairs()["mrdamper|pi_mr|v"][0]
    items = []
    if cur:
        c = P.cfg_of(m, cur["idx"])[3]
        items.append(("今の PI 型（試験誤差で選んだ設定，原稿）", Path(P.dir_report(m, "mrdamper", "v", c, 0)).parent.name, "pi", "pi"))
    v = vs.get("pi_mr") or {}
    if v.get("report_cond"):
        items.append(("今の PI 型（検証誤差で選んだ設定）", v["report_cond"], v.get("closed_tag"), (v.get("closed_tag") or "") if v.get("changed") else "pi"))
    s = state.get("mr") or {}
    if s.get("report_cond"):
        items.append(("PI 型（重み非負，速度の中心は物理の 0）", s["report_cond"], "pinn", "pinn"))
    for lab, cond, ctag, ytag in items:
        rd = R67 / "mrdamper" / cond
        tv = [rj(rd / f"s{k}" / "result.json") for k in range(30)]
        tv = [r.get("test_rmse") for r in tv if r and "failed" not in r]
        rec = {"model": lab, "cond": cond, "n_params": n_params(rd), "test_rmse": tv}
        if ctag and (R67 / "_mr_closed" / ctag).exists():
            S = TM.model_stats(R67 / "_mr_closed" / ctag, "gru", "phys", range(10))
            rec["closed"] = {x: S[x] for x in ("n_seeds", "seeds_A", "seeds_C", "seeds_div", "ratio_free")}
        fs = sorted((R67 / "_mr_cyc" / (ytag or "")).glob("mr112_*.json")) if ytag else []
        if fs:
            mm_ = json.loads(fs[0].read_text())["model"]
            g = group_stats(model_rows(mm_["seeds"]), np.ones_like(model_rows(mm_["seeds"])["isf"], bool))
            rec["cyc"] = {x: g.get(x) for x in ("n_cases", "n_steady", "n_neg_steady", "min_W_norm_steady")}
        try:
            h = A.mr_hold(hr, cond)
            rec["hold"] = [float(x) for x in h] if h else []
        except Exception as e:                                       # noqa: BLE001
            rec["hold_error"] = f"{type(e).__name__}: {e}"
        out.append(rec)
    return out


def main():
    state = rj(BASE / "pinn_state.json") or {}
    L = ["# 重みを非負にした PI 型（E67 の手順）と今の PI 型", "",
         "scripts/e67_pi_nonneg.py（学習・選択・評価）と scripts/e67_pi_nonneg_table.py（この表）。中央値（最小〜最大）。"]
    J = {"state": state}
    rc = rj(BASE / "random_check.json")
    if rc:
        L += ["", "## 乱数パラメータの試験（保証の確かめ）", "", "| 型 | 経路の分割 | 振幅の倍率 | モデル | 破れたモデル | 破れた刻み | 刻み | 相対の破れの最大 | 非有限 |", "|---|---|---|---|---|---|---|---|---|"]
        for k, v in (rc.get("summary") or rc).items():
            if not isinstance(v, dict) or "n_models" not in v:
                continue
            kind, npth, sc = (k.split("|") + ["", "", ""])[:3]
            L.append(f"| {kind} | {npth} | {sc} | {v['n_models']} | {v['n_models_viol']} | {v['n_viol']} | {v['n_rows']} | {v['viol_rel_max']:.3g} | {v['n_nonfinite']} |")
        J["random_check"] = rc.get("summary") or rc
    bw_tables(L, J, state)
    L += ["", "## MR ダンパ", "", "| モデル | 設定（置き場） | パラメータ | 試験誤差 [N]（報告用） | 閉ループ 超過 / 持続 / 発散の seed（物理のゼロ） | 最大比 | 負の仕事 / 定常の数 | 仕事の最小（正規化） | 残る力 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in mr_rows(state):
        c = r.get("closed") or {}
        y = r.get("cyc") or {}
        f3 = f"{len(c['seeds_A'])}/{len(c['seeds_C'])}/{len(c['seeds_div'])}（{c['n_seeds']} seed）" if c else "–"
        rr = "–" if not c or c.get("ratio_free") is None else ("<1" if c["ratio_free"] <= 1 else f"{c['ratio_free']:.3g}")
        L.append(f"| {r['model']} | {r['cond']} | {r['n_params']} | {mm(r['test_rmse'])}（{len(r['test_rmse'])} 本） | {f3} | {rr} | "
                 f"{(str(y.get('n_neg_steady')) + ' / ' + str(y.get('n_steady'))) if y else '–'} | {('%.3g' % y['min_W_norm_steady']) if y.get('min_W_norm_steady') is not None else '–'} | "
                 f"{mm(r.get('hold') or [])} |")
        J.setdefault("mr", []).append(r)
    if state.get("mr"):
        s = state["mr"]
        L += ["", f"MR の重み非負の選択（検証誤差 val_rmse）：1 段目の最良 {s.get('stage1_best')}，延長 {s.get('extension')}，上位 5 の 10 本の中央値："
              + "，".join(f"{r['cond']} {r['median']:.4g}" for r in (s.get("narrow") or []) if isinstance(r.get("median"), (int, float)))
              + f"。選んだ設定 {s.get('chosen')}"]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.with_suffix(".md").write_text("\n".join(L) + "\n")
    OUT.with_suffix(".json").write_text(json.dumps(J, ensure_ascii=False, indent=1, default=str))
    print("\n".join(L))


if __name__ == "__main__":
    main()
