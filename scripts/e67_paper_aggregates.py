#!/usr/bin/env python3
"""E67 の原稿の書き直し用の集計（11-29，読むだけ。学習も推論もしない）.

  python scripts/e67_paper_aggregates.py [--out runs_e67/_final/e67_paper_aggregates]

出力は <out>.md と <out>.json。値は報告用の seed 0〜9（MR は 0〜29），Bouc–Wen 側は仕上げのあとの重み（_lbfgs）。
数え方は原稿の今の定義（scripts/check_memory_baselines.py の summarize と同じ）に合わせる。
  1. 記憶の系の接続（tab:bw-memory，tab:supp-bw-memory）
     ・単体：runs_e67/_rest（e58_rest.json の rested。原稿の本文の表の定義）と，_memconn の alone（check_memory_baselines の rested）
     ・サンプルの接続：_memconn の coupled。静止 = check_memory_baselines.rested（振動と漂い），
       超過の seed = struct_excess_over_S > 1e-6 の設定がある seed（構造のエネルギー）
     ・ポートの接続：RemaNet は _memport（check_port_memory）。静止 = 残る振動が max(真の 3 倍, 1 µm) 以下（漂いは記録にない。
       今までの表と同じ「振動の基準」），超過の seed = max_excess_over_bound > 1e-6（構造とモデルを合わせた全体のエネルギー）。
       受動 REN は _memconn の coupled_mid（陰的でエネルギーの整合した接続）
     ・硬い構造 (3, 3) の自励の seed：静止の区間の振動が max(真の 3 倍, 1 µm) を超えるか発散した設定のある seed
     ・上界に対する比：原稿の「16 倍」は struct_excess_over_S の最大（= max_t[E2 − E2(0) − W] ／ max_t[E2(0) + W]）。
       11-07 の型 3 の記録で 15.6 → 「16 倍」，残る振動の中央値 161 µm，比 0.10〜0.22 を数え直して確かめた
  2. 「すべての seed で残留変位の比が真の値の 3% 以内」の確認（_rest，全モデル・設計要素を外した型）
  3. 探索の表（tab:supp-search）：runs_e67/e67_selection.json の候補（1 段目の 3 seed の中央値）と最終の選択（絞り込みのあと）
  4. 第 V 節：24 通りの設定の検証誤差の中央値とテスト誤差の中央値の Spearman の順位相関（モデルごと，その中央値）
  6. MR ダンパの検証誤差で選んだ設定（原稿の主）の値（scripts/e67_paper_aggregates_valsel.py，11-30）
"""
from __future__ import annotations

import argparse
import glob
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import e67_final_tables as T  # noqa: E402

R67 = ROOT / "runs_e67"
MEM = "boucwen_mem_v1"
PAIRS3 = [(0.1, 30.0), (1.0, 10.0), (3.0, 3.0)]
EXC = 1e-6
ORDER = T.ORDER
MR_ORDER = ["rema_mr_sq_e001", "ren_p_mr", "phnn_mr", "phnn_dg_mr", "dmlp", "ddm", "pi_mr", "preisach_mr", "subnet_mr", "ssnn_mr", "gru_mr", "lstm_mr", "narx_mr"]


def fin(v):
    return [x for x in v if isinstance(x, (int, float)) and np.isfinite(x)]


def mm(v, nd=3):
    v = fin(v)
    if not v:
        return "–"
    f = lambda x: f"{x:.{nd}g}"   # noqa: E731
    return f"{f(st.median(v))}（{f(min(v))}〜{f(max(v))}）"


def rng(v, nd=3):
    v = fin(v)
    return f"{min(v):.{nd}g}〜{max(v):.{nd}g}" if v else "–"


def rested(x):
    """check_memory_baselines.rested と同じ."""
    return bool(x["finite"] and not x.get("diverged", False) and x["rest_std_pred_um"] <= max(3 * x["rest_std_true_um"], 1.0)
                and abs(x["drift_pred_um"]) <= max(3 * abs(x["drift_true_um"]), 1.0))


def osc(x):
    return (not x["finite"]) or x.get("diverged", False) or x["rest_std_pred_um"] > max(3 * x["rest_std_true_um"], 1.0)


# ---------------------------------------------------------------- 1. 接続
def memconn_part(cond, part):
    """_memconn の 1 つの接続：seed ごとの行."""
    out = {}
    for f in sorted(glob.glob(str(R67 / "_memconn" / "runs" / cond / "s*.json"))):
        r = json.loads(Path(f).read_text())
        if "failed" in r or part not in r:
            continue
        out[int(str(r["seed"]).lstrip("s"))] = r[part]
    return out


def summarize_sampled(by_seed, label, kind):
    """kind：'sampled'（標本値の接続）か 'mid'（受動 REN の陰的な接続）。数え方は同じ（構造のエネルギーの超過）."""
    rows = [x for s in sorted(by_seed) for x in by_seed[s]]
    ok = [x for x in rows if x["finite"] and not x.get("diverged", False)]
    d = {"label": label, "kind": kind, "n_seeds": len(by_seed), "n_rows": len(rows),
         "ratio": [x["residual_ratio"] for x in ok], "n_rested": sum(rested(x) for x in rows),
         "n_exc_seeds": sum(1 for s in by_seed if any(x["struct_excess_over_S"] > EXC for x in by_seed[s])),
         "max_exc": max(x["struct_excess_over_S"] for x in rows) if rows else None,
         "n_div": sum(1 for x in rows if x.get("diverged", False) or not x["finite"]),
         "n_notconv": sum(1 for x in rows if x.get("n_iter_not_converged", 0) > 0),
         "outer_rel": [x.get("outer_rmse_over_peak_true") for x in ok], "by_struct": {}}
    for k2, m2 in PAIRS3:
        sel = {s: [x for x in by_seed[s] if x["k2"] == k2 and x["m2"] == m2] for s in by_seed}
        rr = [x for s in sel for x in sel[s]]
        okr = [x for x in rr if x["finite"] and not x.get("diverged", False)]
        d["by_struct"][f"{k2:g},{m2:g}"] = {
            "n_rows": len(rr), "n_rested": sum(rested(x) for x in rr), "ratio": [x["residual_ratio"] for x in okr],
            "n_exc_seeds": sum(1 for s in sel if any(x["struct_excess_over_S"] > EXC for x in sel[s])),
            "max_exc": max(x["struct_excess_over_S"] for x in rr) if rr else None,
            "n_osc_seeds": len({s for s in sel for x in sel[s] if osc(x)}),
            "rest_std_pred_um": [x["rest_std_pred_um"] for x in okr], "rest_std_true_um": [x["rest_std_true_um"] for x in okr],
            "n_div": sum(1 for x in rr if x.get("diverged", False) or not x["finite"])}
    return d


def summarize_port(cond):
    j = T.rj(R67 / "_memport" / f"{MEM}__{cond}" / "results.json")
    if not j:
        return None
    runs = j["runs"]
    rows = [x for r in runs for x in r["rows"]]
    nst = lambda xs: sum(1 for x in xs if x["rest_std_pred_um"] <= max(3 * x["rest_std_true_um"], 1.0))   # noqa: E731
    d = {"label": "port", "kind": "port", "n_seeds": len(runs), "n_rows": len(rows), "ratio": [x["residual_ratio"] for x in rows],
         "n_rested": nst(rows), "n_exc_seeds": sum(1 for r in runs if any(x["max_excess_over_bound"] > EXC for x in r["rows"])),
         "max_total_ratio": max(x["max_total_ratio"] for x in rows), "max_excess_over_bound": max(x["max_excess_over_bound"] for x in rows),
         "outer_rel": [x["outer_rmse_over_peak_true"] for x in rows], "n_errors": len(j.get("errors") or []), "by_struct": {}}
    for k2, m2 in PAIRS3:
        rr = [x for x in rows if x["k2"] == k2 and x["m2"] == m2]
        d["by_struct"][f"{k2:g},{m2:g}"] = {"n_rows": len(rr), "n_rested": nst(rr), "ratio": [x["residual_ratio"] for x in rr],
                                            "n_exc_seeds": sum(1 for r in runs if any(x["max_excess_over_bound"] > EXC for x in r["rows"] if x["k2"] == k2 and x["m2"] == m2)),
                                            "max_total_ratio": max(x["max_total_ratio"] for x in rr),
                                            "rest_std_pred_um": [x["rest_std_pred_um"] for x in rr], "rest_std_true_um": [x["rest_std_true_um"] for x in rr]}
    return d


def rest_rows(cond):
    """_rest の seed ごとの行（原稿の本文の表の単体の定義）."""
    out = {}
    for s in T.seeds(R67 / "_rest" / MEM / cond):
        j = T.rj(s / "e58_rest.json")
        if j and "rows" in j:
            out[int(s.name[1:])] = j["rows"]
    return out


def alone_rest(cond):
    by = rest_rows(cond)
    rows = [x for s in by for x in by[s]]
    return {"n_seeds": len(by), "n_rows": len(rows), "ratio": [x["residual_ratio"] for x in rows if x.get("finite")],
            "n_rested": sum(bool(x.get("rested")) for x in rows)}


def alone_memconn(cond):
    by = memconn_part(cond, "alone")
    rows = [x for s in by for x in by[s]]
    return {"n_seeds": len(by), "n_rows": len(rows), "ratio": [x["residual_ratio"] for x in rows if x["finite"]], "n_rested": sum(rested(x) for x in rows)}


def sec1(PR, L, J):
    L += ["## 1. 記憶の系：単体と接続（seed 0〜9，仕上げのあと）", "",
          "比は残留変位の比（真の系に対する）の中央値（最小〜最大）。静止はその接続の定義で数えた設定の数 / 全設定（seed × 構造 3 × 振幅 2，単体は seed × 振幅 2）。",
          "超過はエネルギーが上界を超えた設定のある seed の数 / seed の数（ポートは構造とモデルを合わせた全体のエネルギー，ほかは構造のエネルギー。閾値 1e-6）。", ""]
    J1 = {}
    # --- RemaNet
    lab, base, fin_ = PR[(MEM, "rema_sq_e001")]
    c = fin_.name
    a = alone_rest(c); am = alone_memconn(c)
    p = summarize_port(c)
    s = summarize_sampled(memconn_part(c, "coupled"), "sampled", "sampled")
    J1["RemaNet"] = {"cond": c, "alone_rest": a, "alone_memconn": am, "port": p, "sampled": s}
    L += ["### 1.1 RemaNet（tab:bw-memory の上の 3 行）", "",
          "| 行 | 比 | 静止 | 超過 | 発散 | 備考 |", "|---|---|---|---|---|---|",
          f"| 単体（_rest，本文の表の定義） | {mm(a['ratio'])} | {a['n_rested']}/{a['n_rows']} | – | – | seed {a['n_seeds']} |",
          f"| 単体（_memconn，接続の台本の定義） | {mm(am['ratio'])} | {am['n_rested']}/{am['n_rows']} | – | – | 補足資料の表の「Alone」の数え方 |",
          f"| ポートで接続 | {mm(p['ratio'])} | {p['n_rested']}/{p['n_rows']} | {p['n_exc_seeds']}/{p['n_seeds']} | – | 全体のエネルギー／上界の最大 {p['max_total_ratio']:.10g}，"
          f"構造の変位の誤差／真の最大 の中央値 {100 * st.median(p['outer_rel']):.3g}%，記録の誤り {p['n_errors']} 件 |",
          f"| サンプルで接続 | {mm(s['ratio'])} | {s['n_rested']}/{s['n_rows']} | {s['n_exc_seeds']}/{s['n_seeds']} | {s['n_div']}/{s['n_rows']} | 反復の未収束 {s['n_notconv']} 設定 |", "",
          "構造ごと（サンプルの接続。静止は seed × 振幅 2 の 20 設定）：", "",
          "| 構造 (k2, m2) | 静止 | 比の範囲 | 超過の seed | 自励の seed | 残る振動の中央値 [µm]（真） | 上界に対する超過の最大 | 発散 |", "|---|---|---|---|---|---|---|---|"]
    for k, b in s["by_struct"].items():
        L.append(f"| ({k}) | {b['n_rested']}/{b['n_rows']} | {rng(b['ratio'])} | {b['n_exc_seeds']}/{s['n_seeds']} | {b['n_osc_seeds']}/{s['n_seeds']} | "
                 f"{st.median(b['rest_std_pred_um']):.3g}（{st.median(b['rest_std_true_um']):.2g}） | {b['max_exc']:.3g} | {b['n_div']} |")
    L += ["", "構造ごと（ポートの接続）：", "", "| 構造 (k2, m2) | 静止 | 比の範囲 | 超過の seed | 全体のエネルギー／上界の最大 | 残る振動の中央値 [µm]（真） |", "|---|---|---|---|---|---|"]
    for k, b in p["by_struct"].items():
        L.append(f"| ({k}) | {b['n_rested']}/{b['n_rows']} | {rng(b['ratio'])} | {b['n_exc_seeds']}/{p['n_seeds']} | {b['max_total_ratio']:.10g} | "
                 f"{st.median(b['rest_std_pred_um']):.3g}（{st.median(b['rest_std_true_um']):.2g}） |")
    hs = s["by_struct"]["3,3"]
    two = [x for k in ("0.1,30", "1,10") for x in s["by_struct"][k]["ratio"]]
    L += ["", "本文の文に入る値（サンプルの接続）：",
          f"- 柔らかい 2 つの構造：静止 {s['by_struct']['0.1,30']['n_rested'] + s['by_struct']['1,10']['n_rested']}/40，比 {rng(two, 2)}，"
          f"超過の seed {sum(s['by_struct'][k]['n_exc_seeds'] for k in ('0.1,30', '1,10'))}（構造ごとの和）",
          f"- 硬い構造 (3, 3)：自励 {hs['n_osc_seeds']}/{s['n_seeds']} seed，残る振動の中央値 {st.median(hs['rest_std_pred_um']):.3g} µm（真の系 {st.median(hs['rest_std_true_um']):.2g} µm），"
          f"上界に対する超過の最大 {hs['max_exc']:.3g}（原稿の「16 倍」と同じ数え方），比 {rng(hs['ratio'], 2)}，発散 {hs['n_div']}", ""]
    # --- 比較モデル
    L += ["### 1.2 比較モデル（tab:bw-memory の単体の行，tab:supp-bw-memory の接続の行）", "",
          "単体（_rest）は本文の表の定義，単体（_memconn）は補足資料の表の「Alone」の定義。接続は，受動 REN は陰的でエネルギーの整合した接続（coupled_mid，表では port），ほかはサンプルの接続。",
          "", "| モデル | seed | 単体（_rest）比 | 静止 | 単体（_memconn）比 | 静止 | 接続 | 接続の比 | 静止 | 超過 | 発散 | 硬い構造 (3, 3)：自励の seed，残る振動 [µm]，超過の最大，比 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    J1["compared"] = []
    for k in ORDER:
        if k == "rema_sq_e001" or (MEM, k) not in PR:
            continue
        lab, base, fin_ = PR[(MEM, k)]
        c = fin_.name
        a = alone_rest(c); am = alone_memconn(c)
        parts = []
        if memconn_part(c, "coupled_mid"):
            parts.append(("port（coupled_mid）", summarize_sampled(memconn_part(c, "coupled_mid"), "port", "mid")))
        if memconn_part(c, "coupled"):
            parts.append(("サンプル", summarize_sampled(memconn_part(c, "coupled"), "sampled", "sampled")))
        J1["compared"].append({"model": lab, "key": k, "cond": c, "alone_rest": a, "alone_memconn": am, "conn": {n: d for n, d in parts}})
        if not parts:
            L.append(f"| {lab} | {a['n_seeds']} | {mm(a['ratio'])} | {a['n_rested']}/{a['n_rows']} | – | – | – | – | – | – | – | – |")
            continue
        for i, (n, d) in enumerate(parts):
            h = d["by_struct"]["3,3"]
            hcell = (f"{h['n_osc_seeds']}/{d['n_seeds']}，{st.median(h['rest_std_pred_um']):.3g}（真 {st.median(h['rest_std_true_um']):.2g}），{h['max_exc']:.3g}，{rng(h['ratio'], 2)}"
                     if h["rest_std_pred_um"] else f"{h['n_osc_seeds']}/{d['n_seeds']}，全部が発散か非有限")
            head = (f"| {lab} | {a['n_seeds']} | {mm(a['ratio'])} | {a['n_rested']}/{a['n_rows']} | {mm(am['ratio'])} | {am['n_rested']}/{am['n_rows']} | " if i == 0
                    else "| 〃 | | | | | | ")
            L.append(head + f"{n} | {mm(d['ratio'])} | {d['n_rested']}/{d['n_rows']} | {d['n_exc_seeds']}/{d['n_seeds']} | {d['n_div']}/{d['n_rows']} | {hcell} |")
    L += ["", "接続の構造ごと（静止 / 20，比の範囲，超過の seed）：", "", "| モデル | 接続 | (0.1, 30) | (1, 10) | (3, 3) |", "|---|---|---|---|---|"]
    for e in J1["compared"]:
        for n, d in e["conn"].items():
            cells = [f"{b['n_rested']}/{b['n_rows']}，{rng(b['ratio'], 2)}，超過 {b['n_exc_seeds']}/{d['n_seeds']}" for b in d["by_struct"].values()]
            L.append(f"| {e['model']} | {n} | " + " | ".join(cells) + " |")
    L.append("")
    J["1"] = J1


# ---------------------------------------------------------------- 2. 3% の確認
def sec2(PR, L, J):
    L += ["## 2. 「すべての seed で残留変位の比が真の値の 3% 以内」の確認（_rest，単体，seed × 振幅 2）", "",
          "seed ごとに 2 つの振幅の比がどちらも 0.97〜1.03 に入るかを数えた。|比 − 1| の最大も示す。", "",
          "| モデル | 段 | seed | 3% 以内の seed | |比 − 1| の最大 | 比の範囲 |", "|---|---|---|---|---|---|"]
    rows = []
    for k in ORDER:
        if (MEM, k) not in PR:
            continue
        lab, base, fin_ = PR[(MEM, k)]
        rows.append((lab, base.name, fin_.name))
    for tag, lab in T.ABL:
        m = [Path(x).name for x in glob.glob(str(R67 / MEM / f"phhyst_*{tag}*_E67ablcont"))]
        if m:
            rows.append(("（設計要素を外した型）" + lab, m[0], m[0] + "_lbfgs"))
    out = []
    for lab, b, f in rows:
        for stage, c in (("後", f), ("前", b)):
            by = rest_rows(c)
            if not by:
                continue
            ok = sum(1 for s in by if by[s] and all(x.get("finite") and abs(x["residual_ratio"] - 1) <= 0.03 for x in by[s]))
            dev = [abs(x["residual_ratio"] - 1) for s in by for x in by[s] if x.get("finite")]
            rr = [x["residual_ratio"] for s in by for x in by[s] if x.get("finite")]
            out.append({"model": lab, "stage": stage, "n_seeds": len(by), "n_within": ok, "max_dev": max(dev) if dev else None})
            L.append(f"| {lab} | {stage} | {len(by)} | {ok}/{len(by)} | {max(dev):.3g} | {rng(rr)} |" if dev else f"| {lab} | {stage} | {len(by)} | 0/{len(by)} | – | – |")
    L.append("")
    J["2"] = out


# ---------------------------------------------------------------- 3・4. 探索の表と順位相関
def rank(v):
    o = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
            j += 1
        for k in range(i, j + 1):
            r[o[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(a, b):
    if len(a) < 3:
        return None
    ra, rb = np.array(rank(a)), np.array(rank(b))
    ra -= ra.mean(); rb -= rb.mean()
    den = float(np.sqrt((ra**2).sum() * (rb**2).sum()))
    return float((ra * rb).sum() / den) if den > 0 else None


def in_grid(m, idx):
    si, li, ii = idx
    return 0 <= si < len(m["sizes"]) and 0 <= li < len(m["lrs"]) and 0 <= ii < len(m["items"])


def sec34(L, J):
    import e67_plan as P
    pp = P.pairs()
    S = json.loads((R67 / "e67_selection.json").read_text())
    groups = [("boucwen_v1_1p", [f"boucwen_v1_1p|{k}" for k in ORDER]), (MEM, [f"{MEM}|{k}" for k in ORDER]),
              ("mrdamper（形 1：検証の区間を残す）", [f"mrdamper|{k}|v" for k in MR_ORDER])]
    L += ["## 3. 探索の表（tab:supp-search）", "",
          "候補は 1 段目（seed 100〜102 の 3 本）の中央値。Bouc–Wen 系の選ぶ値は検証誤差（best_val_rmse），MR は試験誤差（test_rmse）。",
          "最終は絞り込み（上位 5 設定に seed 103〜109 を足した 10 本の中央値）のあとの選択。パラメータ数はモデルだけ（エンコーダを除く）。",
          "値は Bouc–Wen 系が µm，MR が N。∞ は 2 本以上が失敗した設定。延長は格子の端の外に 1 段足した設定。", ""]
    J3, J4 = {}, {}
    for gname, keys in groups:
        L += [f"### {gname}", ""]
        for key in keys:
            if key not in S or key not in pp:
                L += [f"- {key}：選択の記録がない", ""]; continue
            m = pp[key][0]; s = S[key]
            sc = 1e6 if not key.startswith("mrdamper") else 1.0
            ch = s["chosen"]
            szk = list(dict.fromkeys(kk for z in m["sizes"] for kk in z["kw"]))
            L += [f"#### {m['name']}（{key}）", "",
                  f"- 規模（{'・'.join(szk) or '–'}）：{'，'.join(z['label'] for z in m['sizes'])}（延長 {m['ext'][0]['label']}／{m['ext'][1]['label']}）；"
                  f"学習率：{'，'.join(f'{x:g}' for x in m['lrs'])}；{m['item_name']}：{'，'.join(i['label'] for i in m['items'])}",
                  f"- 最終の選択：規模 {ch['size']}，学習率 {ch['lr']:g}，{m['item_name']} {ch['item']}，パラメータ数 {ch.get('n_params_model')}，"
                  f"10 本の中央値 {ch['median'] * sc:.4g}（1 段目の 3 本 {ch.get('median3', ch['median']) * sc:.4g}）" + (f"，失敗 {ch.get('n_fail')}" if ch.get("n_fail") else ""),
                  ]
            if s.get("val_rule_choice"):
                v = s["val_rule_choice"]
                L.append(f"- 検証誤差で選んだ場合（1 段目）：{v['cond']}，検証 {v['val_median'] * sc:.4g}，試験 {v['test_median'] * sc:.4g}")
            L += ["", "| 規模 | 学習率 | 項目 | 延長 | パラメータ数 | 検証の中央値 | 試験の中央値 | 選ぶ値の中央値 | 失敗 |", "|---|---|---|---|---|---|---|---|---|"]
            vv, tt, vv_all, tt_all = [], [], [], []
            for r in s["rows"]:
                g = in_grid(m, r["idx"])
                f = lambda x: (f"{x * sc:.4g}" if isinstance(x, (int, float)) and np.isfinite(x) else "∞")   # noqa: E731
                mark = "" if g else "延長"
                star = "＊" if r["cond"] == ch["cond"] else ""
                L.append(f"| {star}{r['size']} | {r['lr']:g} | {r['item']} | {mark} | {r.get('n_params_model')} | {f(r.get('val_median'))} | {f(r.get('test_median'))} | {f(r.get('median'))} | {len(r.get('fails') or [])} |")
                ok = all(isinstance(r.get(x), (int, float)) and np.isfinite(r[x]) for x in ("val_median", "test_median"))
                if ok:
                    vv_all.append(r["val_median"]); tt_all.append(r["test_median"])
                    if g:
                        vv.append(r["val_median"]); tt.append(r["test_median"])
            rho, rho_all = spearman(vv, tt), spearman(vv_all, tt_all)
            n_grid = sum(1 for r in s["rows"] if in_grid(m, r["idx"]))
            L += ["", f"順位相関（検証の中央値と試験の中央値，Spearman）：格子 {len(vv)}/{n_grid} 設定で {rho:.3f}，延長を含む {len(vv_all)} 設定で {rho_all:.3f}" if rho is not None else "順位相関：–", ""]
            J3[key] = {"name": m["name"], "item_name": m["item_name"], "sizes": [z["label"] for z in m["sizes"]], "size_kw": szk, "lrs": m["lrs"],
                       "items": [i["label"] for i in m["items"]], "ext": [m["ext"][0]["label"], m["ext"][1]["label"]], "chosen": ch,
                       "val_rule_choice": s.get("val_rule_choice"), "rows": s["rows"]}
            okr = [r for r in s["rows"] if all(isinstance(r.get(x), (int, float)) and np.isfinite(r[x]) for x in ("val_median", "test_median"))]
            by_val = min(okr, key=lambda r: r["val_median"]) if okr else None
            by_test = min(okr, key=lambda r: r["test_median"]) if okr else None
            J4[key] = {"name": m["name"], "group": gname, "rho_grid": rho, "n_grid": len(vv), "rho_all": rho_all, "n_all": len(vv_all),
                       "test_of_val_choice": by_val["test_median"] if by_val else None, "test_best": by_test["test_median"] if by_test else None,
                       "val_choice_cond": by_val["cond"] if by_val else None, "test_choice_cond": by_test["cond"] if by_test else None, "scale": sc}
    L += ["## 4. 検証誤差と試験誤差の順位相関（第 V 節）", "",
          "24 通りの格子の設定（延長を除く。∞ の設定は除く）で，検証誤差の 3 本の中央値と試験誤差の 3 本の中央値の Spearman の順位相関。",
          "Bouc–Wen 系の試験誤差は探索で記録した値（1 周期は test_interp_rmse = マルチサイン，SUBNET は multisine_rmse；記憶の系は test_interp_rmse）。MR は形 1 の val_rmse と test_rmse。", "",
          "| モデル | Bouc–Wen 1 周期 | 記憶の系 | MR（形 1） |", "|---|---|---|---|"]
    names = {}
    for k in ORDER:
        names.setdefault(k, [f"boucwen_v1_1p|{k}", f"{MEM}|{k}", None])
    mrmap = dict(zip(ORDER, ["rema_mr_sq_e001", "phnn_mr", "phnn_dg_mr", None, "ren_p_mr", None, "pi_mr", "preisach_mr", "subnet_mr", "ssnn_mr", "gru_mr", "lstm_mr", "narx_mr"]))
    cell = lambda key: (f"{J4[key]['rho_grid']:.2f}（{J4[key]['n_grid']}）" if key in J4 and J4[key]["rho_grid"] is not None else "–")   # noqa: E731
    for k in ORDER:
        mk = f"mrdamper|{mrmap[k]}|v" if mrmap.get(k) else None
        L.append(f"| {J4.get(f'boucwen_v1_1p|{k}', {}).get('name', k)} | {cell(f'boucwen_v1_1p|{k}')} | {cell(f'{MEM}|{k}')} | {cell(mk) if mk else '–'} |")
    for k in ("dmlp", "ddm"):
        L.append(f"| {J4.get(f'mrdamper|{k}|v', {}).get('name', k)} | – | – | {cell(f'mrdamper|{k}|v')} |")
    summ = {}
    for gname, keys in groups:
        v = [J4[k]["rho_grid"] for k in keys if k in J4 and J4[k]["rho_grid"] is not None]
        summ[gname] = {"median": st.median(v) if v else None, "min": min(v) if v else None, "max": max(v) if v else None, "n_models": len(v)}
    L += ["", "| データ | モデルの数 | 中央値 | 最小〜最大 |", "|---|---|---|---|"]
    for g, d in summ.items():
        L.append(f"| {g} | {d['n_models']} | {d['median']:.2f} | {d['min']:.2f}〜{d['max']:.2f} |")
    L += ["", "1 段目の候補（格子と延長）を検証誤差の中央値で選んだときの試験誤差の中央値と，候補の中の試験誤差の中央値の最小との比（1 なら検証で選んでも試験の最良と同じ）：", "",
          "| モデル | Bouc–Wen 1 周期 | 記憶の系 | MR（形 1） |", "|---|---|---|---|"]
    def pen(key):
        d = J4.get(key)
        if not d or not d["test_best"]:
            return "–"
        return f"{d['test_of_val_choice'] / d['test_best']:.2f}（{d['test_of_val_choice'] * d['scale']:.3g} 対 {d['test_best'] * d['scale']:.3g}）"
    for k in ORDER:
        mk = f"mrdamper|{mrmap[k]}|v" if mrmap.get(k) else None
        L.append(f"| {J4.get(f'boucwen_v1_1p|{k}', {}).get('name', k)} | {pen(f'boucwen_v1_1p|{k}')} | {pen(f'{MEM}|{k}')} | {pen(mk) if mk else '–'} |")
    for k in ("dmlp", "ddm"):
        L.append(f"| {J4.get(f'mrdamper|{k}|v', {}).get('name', k)} | – | – | {pen(f'mrdamper|{k}|v')} |")
    for gname, keys in groups:
        v = [J4[k]["test_of_val_choice"] / J4[k]["test_best"] for k in keys if k in J4 and J4[k]["test_best"]]
        summ[gname]["penalty_median"] = st.median(v) if v else None; summ[gname]["penalty_max"] = max(v) if v else None
        summ[gname]["n_penalty_gt_1.05"] = sum(1 for x in v if x > 1.05)
        L.append(f"- {gname}：比の中央値 {st.median(v):.3f}，最大 {max(v):.2f}，1.05 を超えたモデル {summ[gname]['n_penalty_gt_1.05']}/{len(v)}")
    L.append("")
    J["3"] = J3; J["4"] = {"per_model": J4, "summary": summ}


IC_COLS = "| 補正 | 反復 K | 破れた刻み／全刻み | 破れた seed | 破れの最大／エネルギーの幅 | 誤差の中央値 [µm] | δ > 1e-8 の刻み／全刻み | 収束しない刻みの seed の中央値 | δ > 1e-4 の刻み | δ の最大 | 補正が作用した刻み／全刻み | 補正による出力の変化の最大 [µm] | 有限でない seed |"


def sec5_iter(L, J):
    """打ち切った反復（scripts/e55_iter_cut.py の表と同じ列。δ_k > 1e-8 を「収束しない刻み」，補正が作用 = 次の状態が相対 1e-12 より違う）."""
    L += ["## 5. 補足資料の値", "", "### 5.1 打ち切った反復（1 周期の RemaNet，multisine の試験，seed 0〜9）", "",
          "刻みの総数（分母）は 1 seed あたり 8,142（8,192 − 初期状態の推定の 50），10 seed で 81,420。"
          "「補正が作用した」は補正の有無で次の状態が相対 1e-12 より違う刻み（棄却した中心の段階を含む）。", ""]
    out = {}
    for stage, suf, pat in (("RemaNet，仕上げの前（表 e）", "E67cont", "_iter_cut/iter_bw_prop_*_E67cont_s*.json"),
                            ("RemaNet，仕上げのあと", "E67cont_lbfgs", "_iter_cut/iter_bw_prop_*_E67cont_lbfgs_s*.json"),
                            ("離散勾配の pH NN，仕上げのあと（K = 1, 2, 5, 50。学習は 5 回）", "phnn_dg_lbfgs", "_iter_cut_dg/iter_bw_dg_*_E67cont_lbfgs_s*.json")):
        fs = sorted(glob.glob(str(R67 / pat)))
        if not fs:
            continue
        rows = {}
        for f in fs:
            for r in json.loads(Path(f).read_text())["rows"]:
                rows.setdefault((r["K"], r["energy_fix"]), []).append(r)
        L += [f"#### {stage}（{len(fs)} seed）", "", IC_COLS, "|" + "---|" * 13]
        o = {}
        for (K, fx), v in sorted(rows.items(), key=lambda t: (not t[0][1], t[0][0])):
            nst = sum(x["n_steps"] for x in v)
            rep = (f"{sum(x['n_replaced'] for x in v)}／{nst}（{100 * sum(x['n_replaced'] for x in v) / nst:.1f}%） | {max(x['dy_fix_max'] for x in v):.3g}"
                   if "n_replaced" in v[0] else "– | –")
            L.append(f"| {'あり' if fx else 'なし'} | {K} | {sum(x['n_viol'] for x in v)}／{nst} | {sum(1 for x in v if x['n_viol'] > 0)}／{len(v)} | "
                     f"{max(x['viol_max_rel'] for x in v):.2e} | {st.median([x['rmse'] for x in v]):.3g} | {sum(x['n_unconverged'] for x in v)}／{nst} | "
                     f"{st.median([x['n_unconverged'] for x in v]):g} | {sum(x['n_unconverged_1e4'] for x in v)} | {max(x['iter_diff_max'] for x in v):.1e} | {rep} | "
                     f"{sum(1 for x in v if not x['finite'])} |")
            o[f"K{K}_{'fix' if fx else 'nofix'}"] = {
                "n_steps": nst, "n_viol": sum(x["n_viol"] for x in v), "viol_max_rel": max(x["viol_max_rel"] for x in v),
                "rmse_median_um": st.median([x["rmse"] for x in v]), "n_unconverged_total": sum(x["n_unconverged"] for x in v),
                "n_unconverged_seed_median": st.median([x["n_unconverged"] for x in v]), "n_unconverged_1e4": sum(x["n_unconverged_1e4"] for x in v),
                "iter_diff_max": max(x["iter_diff_max"] for x in v),
                "n_replaced": sum(x["n_replaced"] for x in v) if "n_replaced" in v[0] else None,
                "dy_fix_max_um": max(x["dy_fix_max"] for x in v) if "dy_fix_max" in v[0] else None}
        out[suf] = o
        L.append("")
    J["5.1_iter"] = out


def sec5_random(PR, L, J):
    L += ["### 5.2 乱数パラメータと学習済みの重みの破れ", ""]
    o = {}
    for name in ("random_relax_path_sq", "random_relax_path_sq_nofix"):
        j = json.loads((R67 / "_stress_random" / f"{name}.json").read_text())
        n = {sc: {k: (w["n_rows"], w["n_models"], w["n_diverged"], w["n_models_viol"]) for k, w in v.items()} for sc, v in j["results"].items()}
        o[name] = n
        L.append(f"- {name}：分母は各（広がり，条件）で n_rows = {sorted({x[0] for v in n.values() for x in v.values()})} 回のシミュレーション"
                 f"（{j['n']} 組 × 入力 {len(j['rms'])}）。発散の数はこの n_rows のうちの数，破った組は n_models（1,000）のうちの数。")
        L.append("  " + "；".join(f"広がり {sc}：" + "，".join(f"{k.replace('substeps', '').replace('_iters', '×')} 発散 {x[2]}/{x[0]}・破った組 {x[3]}/{x[1]}"
                                                         for k, x in v.items()) for sc, v in n.items()))
    L.append("")
    L += ["学習済みの重み（1 周期の RemaNet，seed 0〜4，6 入力（広帯域 RMS 1・3・10 倍，帯域の下 1・3・10 倍），_stress_random/trained__sq_*.json）：", "",
          "| 重み | 条件（分割 × 反復） | 行 | 破れた行 | 相対の超過の最大 | 絶対の超過の最大 | 発散 |", "|---|---|---|---|---|---|---|"]
    for nm in ("adam", "lbfgs"):
        j = json.loads((R67 / "_stress_random" / f"trained__sq_{nm}.json").read_text())
        for ml, m in j["models"].items():
            for k, w in m["settings"].items():
                L.append(f"| {ml} | {k.replace('substeps', '').replace('_iters', ' × ')} | {w['n_rows']} | {w['n_rows_viol']} | {w['viol_rel_max']:.2g} | {w['viol_abs_max']:.2g} | {w['n_diverged']} |")
                o.setdefault("trained", {}).setdefault(ml, {})[k] = {x: w[x] for x in ("n_rows", "n_rows_viol", "viol_rel_max", "viol_abs_max", "n_diverged")}
    L += ["", "学習済みの重み（仕上げのあと）の試験ごとの収支（e67_lbfgs_pilot.py の energy_after = eval_hyst の viol_max：刻みごとの蓄積の増分 − 供給の最大。"
          "正なら破れ）：", "", "| データ | seed | 試験 × seed | 正の viol_max の数 | viol_max の最大 | viol_frac の最大 |", "|---|---|---|---|---|---|"]
    for data in ("boucwen_v1_1p", "boucwen_mem_v1"):
        k = next((k for k in ORDER if (data, k) in PR and PR[(data, k)][0].startswith("RemaNet")), None)
        if k is None:
            continue
        f = PR[(data, k)][2]
        vs, fr, ns = [], [], 0
        for s in sorted(f.glob("s*")):
            p = s / "pilot.json"
            if not p.exists():
                continue
            ns += 1
            for t, e in (json.loads(p.read_text()).get("energy_after") or {}).items():
                if isinstance(e, dict) and e.get("viol_max") is not None:
                    vs.append(e["viol_max"]); fr.append(e.get("viol_frac") or 0.0)
        L.append(f"| {data} | {ns} | {len(vs)} | {sum(1 for v in vs if v > 0)} | {max(vs):.2g} | {max(fr):.2g} |")
        o.setdefault("trained_pilot", {})[data] = {"n_seeds": ns, "n": len(vs), "n_pos": sum(1 for v in vs if v > 0), "viol_max": max(vs), "viol_frac_max": max(fr)}
    L.append("")
    J["5.2_random"] = o


def sec5_closed(PR, L, J):
    L += ["### 5.3 閉ループの列（荷重と除荷 = pulse，硬い構造 = forced_k3），seed 0〜9，%", "",
          "定義は scripts/e67_closed_table.py（e58_table.py と同じ）：各 seed で条件の rel_rms_x2 の中央値（発散・反復の失敗を除く），正解は連続時間でつないだ真の系。"
          "発散は seed × 70 条件の合計（標本 / ポート）。", ""]
    o = {}
    for data in ("boucwen_v1_1p", "boucwen_mem_v1"):
        L += [f"#### {data}", "", "| モデル | 段 | 強制 標本 | 強制 ポート | 荷重と除荷 標本 | 荷重と除荷 ポート | 硬い構造 標本 | 硬い構造 ポート | 発散 |", "|---|---|---|---|---|---|---|---|---|"]
        for k in ORDER:
            if (data, k) not in PR:
                continue
            lab, b, f = PR[(data, k)]
            for stage, cdir in (("前", b), ("後", f)):
                c = T.closed(data, cdir.name)
                if not c:
                    continue
                L.append(f"| {lab} | {stage} | {c.get('forced_s', '–')} | {c.get('forced_p', '–')} | {c.get('pulse_s', '–')} | {c.get('pulse_p', '–')} | "
                         f"{c.get('k3_s', '–')} | {c.get('k3_p', '–')} | {c.get('bad', '–')} |")
                o.setdefault(data, []).append({"model": lab, "stage": stage, "cond": cdir.name, **{x: c.get(x) for x in
                                               ("forced_s", "forced_p", "pulse_s", "pulse_p", "k3_s", "k3_p", "bad")}})
        L.append("")
    J["5.3_closed"] = o


def sec5_mr(L, J):
    import tab_mr_closed_loop as TM
    from summarize_cyclework_reeval import group_stats, model_rows
    L += ["### 5.4 MR ダンパ（seed 0〜9，runs_e67/_mr_closed，_mr_cyc）", ""]
    o = {}
    L += ["物理的なゼロで接続した結果（zero = phys。学習の平均で中心化した型だけ model と違う）と，代数ループの処理の回数：", "",
          "名前は runs_e67/_mr_closed の下のフォルダ。モデルのクラスと重みの run は結果の json の cls と run（mr_closed_loop の --model の鍵は読み込みの種類と表示名だけで，"
          "Preisach 型・NARX・PI 型は汎用の torch の読み込み（鍵 gru）で読む）。跳びの処理・二分法・残差は 10 seed × 336 行（168 配置 × 2 通りのゼロ）× 4000 刻みの合計と最大：",
          "二分法はニュートン法が収束せず二分法に回した求解（meta.loop_fail はその一覧），跳びの処理はそのうち区間が力の跳びを挟み，両側の力の凸結合でループの式を満たした刻み。", "",
          "| 名前 | クラス | 重みの run（seed の上のフォルダ） | 中心化 | 超過 / 持続 / 発散の seed（phys） | 最大比（phys） | 超過 / 持続 / 発散の seed（model） | 最大比（model） | "
          "D_max_norm の最大（model） | 跳びの処理（inclusion）の刻み | 括れない（nobracket） | 二分法 | 残差の最大 [m/s] | meta.loop_fail の数 |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for d in sorted((R67 / "_mr_closed").iterdir()):
        fs = sorted(d.glob("res_*_s*.json"))
        if not fs:
            continue
        key = fs[0].name[4:].rsplit("_s", 1)[0]
        js = [json.loads(f.read_text()) for f in fs]
        vc = {abs(j.get("stats", {}).get("um", 0.0)) < 1e-12 for j in js}
        S = {z: TM.model_stats(d, key, z, range(10)) for z in ("phys", "model")}
        dmax = max((r["D_max_norm"] for j in js for r in j["rows"] if r["zero"] == "model" and r["D_max_norm"] is not None), default=None)
        meta = [j.get("meta", {}) for j in js]
        ninc = sum(m.get("n_inclusion", 0) or 0 for m in meta); nnb = sum(m.get("n_nobracket", 0) or 0 for m in meta)
        nbis = sum(m.get("n_bisect", 0) or 0 for m in meta); nfail = sum(len(m.get("loop_fail") or []) for m in meta)
        res = max((r.get("loop_resid_max") or 0.0 for j in js for r in j["rows"] if r.get("loop_resid_max") is not None), default=None)
        f3 = lambda s: f"{len(s['seeds_A'])}/{len(s['seeds_C'])}/{len(s['seeds_div'])}"   # noqa: E731
        rr = lambda s: "–" if s["ratio_free"] is None else ("<1" if s["ratio_free"] <= 1 else f"{s['ratio_free']:.3g}")   # noqa: E731
        cls = sorted({str(j.get("cls")) for j in js}); runs = sorted({str(j.get("run", "")).rsplit("/", 1)[0].rsplit("/", 1)[-1] for j in js})
        L.append(f"| {d.name} | {', '.join(cls)} | {', '.join(runs)} | {'物理のゼロ' if vc == {True} else '学習の平均'} | {f3(S['phys'])} | {rr(S['phys'])} | {f3(S['model'])} | {rr(S['model'])} | "
                 f"{dmax:.2g} | {ninc} | {nnb} | {nbis} | {res:.2g} | {nfail} |")
        o.setdefault("closed", {})[d.name] = {"key": key, "cls": cls, "runs": runs, "n_files": len(fs), "phys": {x: S["phys"][x] for x in ("seeds_A", "seeds_C", "seeds_div", "ratio_free")},
                                             "model": {x: S["model"][x] for x in ("seeds_A", "seeds_C", "seeds_div", "ratio_free")},
                                             "D_max_norm_max": dmax, "n_inclusion": ninc, "n_nobracket": nnb, "n_bisect": nbis, "loop_resid_max": res, "n_loop_fail": nfail}
    L += ["", "周期入力（112 入力 × 10 seed）：集計から外した実行の内訳と，仕事の最小値，負のサイクルの内部状態の差：", "",
          "| 名前 | 実行 | 集計（定常） | 外した：有限でない（失敗） | 外した：16 窓で基準に届かない | 負の仕事 | 仕事の最小値（正規化） | 負のサイクルの状態の差の最大 |", "|---|---|---|---|---|---|---|---|"]
    for d in sorted((R67 / "_mr_cyc").iterdir()):
        fs_ = sorted(d.glob("mr112_*.json"))                       # SUBNET は --only 3（mr112_03.json）
        if not fs_:
            continue
        f = fs_[0]
        m = json.loads(f.read_text())["model"]
        g = group_stats(model_rows(m["seeds"]), np.ones_like(model_rows(m["seeds"])["isf"], bool))
        L.append(f"| {d.name} | {g['n_cases']} | {g['n_steady']} | {g['n_nonfinite']} | {g['n_finite_not_steady']} | {g['n_neg_steady']} | "
                 f"{g['min_W_norm_steady']:.3g} | {('%.2g' % g['neg_state_rel_max']) if g.get('neg_state_rel_max') is not None else '–'} |")
        o.setdefault("cyc", {})[d.name] = {x: g.get(x) for x in ("n_cases", "n_steady", "n_nonfinite", "n_finite_not_steady", "n_neg_steady",
                                                                 "seeds_neg_steady", "min_W_norm_steady", "neg_state_rel_max", "neg_state_rel_median")}
    # PI 型の重み
    import torch
    pi = json.loads(sorted((R67 / "_mr_closed" / "pi").glob("res_*_s0.json"))[0].read_text())["run"]
    run = ROOT / Path(pi).parent
    neg = {}
    for s in range(10):
        p = run / f"s{s}" / "best.pt"
        if p.exists():
            w = torch.load(p, map_location="cpu", weights_only=False)["op.w"]
            neg[s] = (int((w < 0).sum()), int(w.numel()))
    L += ["", f"PI 型（{run.name}）の作用素の重み op.w の負の数 / 全数（seed ごと）：" + "，".join(f"s{s} {a}/{b}" for s, (a, b) in neg.items()),
          f"（範囲 {min(a for a, _ in neg.values())}〜{max(a for a, _ in neg.values())} / {next(iter(neg.values()))[1]}）", ""]
    o["pi_neg_weights"] = {"run": str(run.relative_to(ROOT)), "per_seed": neg}
    J["5.4_mr"] = o


def sec5_rest_drift(L, J):
    """記憶の系の RemaNet（仕上げの後，seed 0〜9）で入力 0 の静止を学習記録の 100 倍回した出力の流れ（jobs/E67_rest_drift_run.sh，
    scripts/e55_rest_drift.py bw --compile，打ち切らない）。原稿の「最大 0.006 µm」の数え直し."""
    fs = sorted((R67 / "_rest_drift").glob("drift_bw_*.json"))
    L += ["### 5.5 静止の流れ（記憶の系の RemaNet，仕上げの後，runs_e67/_rest_drift）", ""]
    if not fs:
        L += ["（結果がまだない）", ""]; return
    o = {}
    for nm, lab in (("as_trained", "学習したまま"), ("relax_off", "同じ重みで緩和なし")):
        rows = []
        for f in fs:
            r = json.loads(f.read_text())
            v = r["res"].get(nm)
            if v is None:
                continue
            last = v["rec"][-1]
            rows.append({"seed": r["seed"], "last_mult": r["last"] / r["L_train"], "n_states": len(r["names"]),
                         "dy_last_max_um": max(last["dy"]), "dy_max_um": max(max(p["dy"]) for p in v["rec"]),
                         "state_of_max": r["names"][int(np.argmax(last["dy"]))], "finite": v["finite"]})
        if not rows:
            continue
        w = max(rows, key=lambda x: x["dy_last_max_um"])
        L.append(f"- {lab}：{len(rows)} seed × {rows[0]['n_states']} 状態，長さは学習記録の {rows[0]['last_mult']:g} 倍。"
                 f"最後の |Δy| の最大 {w['dy_last_max_um']:.2g} µm（seed {w['seed']}，状態 {w['state_of_max']}），"
                 f"seed ごとの最大の中央値 {float(np.median([x['dy_last_max_um'] for x in rows])):.2g} µm，"
                 f"途中の |Δy| の最大 {max(x['dy_max_um'] for x in rows):.2g} µm，すべて有限 {all(x['finite'] for x in rows)}")
        o[nm] = rows
    L += ["", "前の値（E55）：最大 0.0056 µm（同じ台本，打ち切らない）。", ""]
    J["5.5_rest_drift"] = o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(R67 / "_final" / "e67_paper_aggregates"))
    a = ap.parse_args()
    PR = T.pairs()
    L = ["# E67：原稿の書き直し用の集計（自動生成：scripts/e67_paper_aggregates.py）", ""]
    J = {}
    sec1(PR, L, J)
    sec2(PR, L, J)
    sec34(L, J)
    sec5_iter(L, J)
    sec5_random(PR, L, J)
    sec5_closed(PR, L, J)
    sec5_mr(L, J)
    sec5_rest_drift(L, J)
    import e67_paper_aggregates_valsel as AV                         # 6 節：MR の検証誤差で選んだ設定（11-30）
    AV.sec6(L, J)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".md").write_text("\n".join(L) + "\n")
    out.with_suffix(".json").write_text(json.dumps(J, ensure_ascii=False, indent=1, default=float))
    print("\n".join(L))


if __name__ == "__main__":
    main()
