#!/usr/bin/env python3
"""E67：Kirchgässner の等価回路の型（kirch_passive，kirch_classical，kirch_hyper）の MR ダンパの表を，今のモデル（RemaNet，受動 REN，
重みを非負にした PI 型。どれも検証誤差で選んだ設定）の隣に並べて runs_e67/_final/kirch_mr_tables.md／.json に書く（12-07）.

  python scripts/e67_kirch.py table      （この台本の main を呼ぶ）
  python scripts/e67_kirch_table.py [--out <出力の名前（拡張子なし）>]

列：選んだ設定，パラメータの数，検証誤差・試験誤差（報告用の 30 本。中央値（最小〜最大）），閉ループ（168 配置 × 物理のゼロ，seed 0〜9：
  超過 / 持続 / 発散の seed と最大比，自分の蓄積関数を含めた収支 D_tot の最大），周期入力の負の仕事（112 入力 × 10 seed），
  残る力（速度 0 で 1000 s 保持したあとの力の残り。e55_ablation.mr_hold）。まだない値は「–」。
比べる相手の置き場：RemaNet と受動 REN は runs_e67/_mr_valsel/valsel.json（scripts/e67_mr_valsel.py），PI 型（重み非負）は
  runs_e67/_pi_nonneg/pinn_state.json（scripts/e67_pi_nonneg.py）。等価回路の型は runs_e67/_kirch/kirch_state.json（scripts/e67_kirch.py）。
保証の確かめ：乱数パラメータの試験（runs_e67/_kirch/random_check.json，scripts/e67_kirch_check.py）。
"""
from __future__ import annotations

import argparse
import json
import math
import statistics as st
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT))
R67 = ROOT / "runs_e67"
BASE = R67 / "_kirch"
OUT = R67 / "_final" / "kirch_mr_tables"
KIRCH = [("kirch_passive", "等価回路（フィードバックなし，受動的）", "あり（1 標本ごと）"),
         ("kirch_classical", "等価回路（Kirchgässner の古典の回路）", "なし"),
         ("kirch_hyper", "等価回路（Kirchgässner のゲインスケジュール）", "なし")]
# 比べる相手：(valsel.json の鍵, 表示名, 保証, mr_closed_loop の鍵, 設定が変わらなかったときの置き場の名前)
VALSEL = [("rema_mr_sq_e001", "RemaNet", "あり", "proposed", "remanet"), ("ren_p_mr", "受動 REN", "あり", "ren", "ren")]


def rj(p):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


def mm(v, nd=3):
    v = [x for x in v if isinstance(x, (int, float)) and math.isfinite(x)]
    if not v:
        return "–"
    f = lambda x: f"{x:.{nd}g}"   # noqa: E731
    return f"{f(st.median(v))}（{f(min(v))}〜{f(max(v))}）" if len(v) > 1 else f(v[0])


class _HoldRoot:
    """e55_ablation.mr_hold は <根>/small_hold を読む。その場所を runs_e67/_mr_hold に向ける."""

    def __truediv__(self, name):
        return R67 / "_mr_hold"


def dtot_max(cdir, key):
    """閉ループの自分の蓄積関数を含めた収支 D_tot（正規化）の，物理のゼロの全配置・全 seed での最大（記録のないモデルは None）."""
    vals = []
    for f in sorted(Path(cdir).glob(f"res_{key}_s*.json")):
        d = rj(f) or {}
        vals += [r["Dtot_max_norm"] for r in d.get("rows", []) if r.get("zero") == "phys" and r.get("Dtot_max_norm") is not None]
    return max(vals) if vals else None


def one_row(label, guar, cond, ctag, ckey, ytag):
    rd = R67 / "mrdamper" / cond
    res = [rj(rd / f"s{k}" / "result.json") for k in range(30)]
    res = [r for r in res if r and "failed" not in r]
    rec = {"model": label, "guarantee": guar, "cond": cond, "n_params": next((r.get("n_params_model", r.get("n_params")) for r in res), None),
           "test_rmse": [r.get("test_rmse") for r in res], "val_rmse": [r.get("val_rmse") for r in res]}
    cdir = R67 / "_mr_closed" / (ctag or "")
    if ctag and cdir.exists():
        try:
            import tab_mr_closed_loop as TM
            S = TM.model_stats(cdir, ckey, "phys", range(10))
            rec["closed"] = {x: S[x] for x in ("n_seeds", "seeds_A", "seeds_C", "seeds_div", "ratio_free")}
            rec["closed"]["Dtot_max_norm"] = dtot_max(cdir, ckey)
        except Exception as e:                                       # noqa: BLE001
            rec["closed_error"] = f"{type(e).__name__}: {e}"
    fs = sorted((R67 / "_mr_cyc" / ytag).glob("mr112_*.json")) if ytag else []
    if fs:
        try:
            from summarize_cyclework_reeval import group_stats, model_rows
            t = model_rows(json.loads(fs[0].read_text())["model"]["seeds"])
            g = group_stats(t, np.ones_like(t["isf"], bool))
            rec["cyc"] = {x: g.get(x) for x in ("n_cases", "n_steady", "n_neg_steady", "min_W_norm_steady")}
        except Exception as e:                                       # noqa: BLE001
            rec["cyc_error"] = f"{type(e).__name__}: {e}"
    try:
        import e55_ablation as A
        rec["hold"] = [float(x) for x in A.mr_hold(_HoldRoot(), cond)]
    except Exception as e:                                           # noqa: BLE001
        rec["hold_error"] = f"{type(e).__name__}: {e}"
    return rec


def mr_rows(state):
    out = []
    vs = rj(R67 / "_mr_valsel" / "valsel.json") or {}
    for pk, label, guar, ckey, name in VALSEL:
        v = vs.get(pk) or {}
        if v.get("report_cond"):
            ctag = v.get("closed_tag") or name
            out.append(one_row(f"{label}（検証誤差で選んだ設定）", guar, v["report_cond"], ctag, ckey, ctag if v.get("changed") else name))
    pn = (rj(R67 / "_pi_nonneg" / "pinn_state.json") or {}).get("mr") or {}
    if pn.get("report_cond"):
        out.append(one_row("PI 型（重み非負）", "あり", pn["report_cond"], "pinn", "gru", "pinn"))
    for key, label, guar in KIRCH:
        s = state.get(key) or {}
        if s.get("report_cond"):
            out.append(one_row(label, guar, s["report_cond"], key, "gru", key))
    return out


def main(out=None):
    out = Path(out) if out else OUT
    state = rj(BASE / "kirch_state.json") or {}
    L = ["# Kirchgässner の等価回路の型（E67 の手順，MR ダンパ）と今のモデル", "",
         "scripts/e67_kirch.py（学習・選択・評価）と scripts/e67_kirch_table.py（この表）。数は中央値（最小〜最大）。まだない値は「–」。"]
    J = {"state": state}
    rc = rj(BASE / "random_check.json")
    if rc:
        L += ["", "## 乱数パラメータの試験（kirch_passive の保証の確かめ）", "",
              "| 型 | play の数 | 振幅の倍率 | モデル | 破れたモデル | 破れた刻み | 刻み | 相対の破れの最大 | H < 0 の刻み | 非有限 |", "|---|---|---|---|---|---|---|---|---|---|"]
        for k, v in (rc.get("summary") or {}).items():
            kind, npl, sc = (k.split("|") + ["", "", ""])[:3]
            L.append(f"| {kind} | {npl.replace('n_play ', '')} | {sc.replace('scale ', '')} | {v['n_models']} | {v['n_models_viol']} | {v['n_viol']} | {v['n_rows']} | "
                     f"{v['viol_rel_max']:.3g} | {v.get('n_neg_H', '–')} | {v['n_nonfinite']} |")
        L += ["", f"破れ：ΔH − s(y − y0)Δq > {rc.get('tol_rel')} × max(|H_k|, |H_(k+1)|, |供給|)。"]
        J["random_check"] = rc
    L += ["", "## MR ダンパ", "",
          "| モデル | 保証 | 設定（置き場） | パラメータ | 検証誤差 [N] | 試験誤差 [N]（報告用） | 閉ループ 超過 / 持続 / 発散の seed（物理のゼロ） | 最大比 | "
          "D_tot の最大 | 負の仕事 / 定常の数 | 仕事の最小（正規化） | 残る力 |", "|" + "---|" * 12]
    for r in mr_rows(state):
        c, y = r.get("closed") or {}, r.get("cyc") or {}
        f3 = f"{len(c['seeds_A'])}/{len(c['seeds_C'])}/{len(c['seeds_div'])}（{c['n_seeds']} seed）" if c else "–"
        rr = "–" if not c or c.get("ratio_free") is None else ("<1" if c["ratio_free"] <= 1 else f"{c['ratio_free']:.3g}")
        dt = "–" if c.get("Dtot_max_norm") is None else f"{c['Dtot_max_norm']:.3g}"
        L.append(f"| {r['model']} | {r['guarantee']} | {r['cond']} | {r['n_params']} | {mm(r['val_rmse'])} | {mm(r['test_rmse'])}（{len(r['test_rmse'])} 本） | {f3} | {rr} | {dt} | "
                 f"{(str(y.get('n_neg_steady')) + ' / ' + str(y.get('n_steady'))) if y else '–'} | "
                 f"{('%.3g' % y['min_W_norm_steady']) if y.get('min_W_norm_steady') is not None else '–'} | {mm(r.get('hold') or [])} |")
        J.setdefault("mr", []).append(r)
    L += ["", "閉ループ：超過は D / E_ref > 1e-6 の配置がある seed，持続は自励した配置がある seed（scripts/tab_mr_closed_loop.py と同じ数え方）。"
          "D_tot は自分の蓄積関数を含めた収支（保証のある型は ≤ 0 のはず。蓄積関数の換算のないモデルは「–」）。"]
    for key, label, _ in KIRCH:
        s = state.get(key)
        if not s:
            continue
        nar = "，".join(f"{r['cond']} {r['median']:.4g}" for r in (s.get("narrow") or []) if isinstance(r.get("median"), (int, float)))
        L += ["", f"{label}（{key}）の選択（検証誤差 val_rmse）：段 {s.get('stage')}，1 段目の最良 {s.get('stage1_best')}，延長 {s.get('extension')}，"
              f"上位 5 の 10 本の中央値：{nar or '–'}。選んだ設定 {s.get('chosen')}" + (f"。{s['error']}" if s.get("error") else "")]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".md").write_text("\n".join(L) + "\n")
    out.with_suffix(".json").write_text(json.dumps(J, ensure_ascii=False, indent=1, default=str))
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None, help="出力の名前（拡張子なし。既定 runs_e67/_final/kirch_mr_tables）")
    main(ap.parse_args().out)
