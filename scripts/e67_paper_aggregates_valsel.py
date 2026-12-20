#!/usr/bin/env python3
"""E67：論文用の集計の 6 節（11-30）。MR ダンパの検証誤差で選んだ設定（原稿の主）の値を集める（読むだけ）.

scripts/e67_paper_aggregates.py の main から sec6(L, J) を呼ぶ。中身：
  6.1 選ばれた設定（3 節の chosen と同じ形。規模・学習率・項目・10 本の検証誤差の中央値・パラメータ数）。非負の PI 型も
  6.2 RemaNet（検証誤差で選んだ設定）のパラメータの内訳
  6.3 RemaNet の不等式 (mr-passive) の残差の最大（基準エネルギーに対する比）と代数ループの処理の回数
  6.4 周期入力の試験で集計から外した実行の数（モデルごと，理由別）
  6.5 速度の中心化と，物理的なゼロで接続したときの超過・持続・発散の seed 数と最大比
  6.6 離散勾配の pH NN の跳びの処理（包含の解）を使った標本の数と，超過が起きた条件で使われたか
  6.7 PI 型（重みの符号に制約なし，検証誤差で選んだ設定）の学習後の負の重みの数（seed 0〜29）
  6.8 残る力（速度 0 で 1000 s 保持したあとの力の残り。scripts/e55_ablation.py の mr_hold）
"""
from __future__ import annotations

import json
import os
import statistics as st
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
R67 = ROOT / "runs_e67"
VALSEL = R67 / "_mr_valsel" / "valsel.json"
PINN = R67 / "_pi_nonneg" / "pinn_state.json"
REMA_GROUPS = [("傾きの MLP（g_a）", "mlp", "g_a"), ("基準の傾き（rho_w0，rho_w，rho_v，log_ell）", "names", ("rho_w0", "rho_w", "rho_v", "log_ell")),
               ("粘性の MLP（c_net）", "mlp", "c_net"), ("緩和の MLP（kap）", "mlp", "kap")]


def rj(p):
    try:
        return json.loads(Path(p).read_text())
    except Exception:                                                # noqa: BLE001
        return None


def mm(v, nd=3):
    v = [x for x in v if isinstance(x, (int, float)) and np.isfinite(x)]
    if not v:
        return "–"
    return f"{st.median(v):.{nd}g}（{min(v):.{nd}g}〜{max(v):.{nd}g}）"


def chosen_of(m, o):
    """valsel.json（pinn_state.json の mr）の 1 モデルから，3 節の chosen と同じ形の辞書を作る（値は検証誤差 val_rmse）."""
    import e67_plan as P
    import e67_valsel_tables as VT
    idx = [int(x) for x in o["chosen_idx"]]
    size, lr, item, c = P.cfg_of(m, idx)
    nr = next((r for r in o.get("narrow") or [] if r["cond"] == o["chosen"]), None) or {}
    s1 = next((r for r in o.get("stage1") or [] if r["cond"] == o["chosen"]), None) or {}
    np_ = nr.get("n_params_model") or s1.get("n_params_model") or o.get("n_params_model") or (VT.n_params(o["report_cond"]) if o.get("report_cond") else None)
    return {"rule": "val_rmse", "idx": idx, "size": size["label"], "lr": lr, "item": item["label"], "cond": o["chosen"],
            "cond_matches_plan": c["cond"] == o["chosen"], "current": idx == list(m["cur"]), "vals": nr.get("vals"),
            "median": o.get("chosen_median10"), "fails": nr.get("fails", []), "n_params_model": np_, "n_fail": nr.get("n_fail", 0),
            "median3": s1.get("median", nr.get("median3")), "report_cond": o.get("report_cond")}


def val_tags():
    """(組の鍵, 日本語の名前, 閉ループと周期入力の置き場の名前, 報告の条件) の一覧。非負の PI 型を最後に."""
    import e67_valsel_tables as VT
    V = rj(VALSEL) or {}
    out = [(pk, ja, (V.get(pk) or {}).get("closed_tag"), (V.get(pk) or {}).get("report_cond")) for pk, _n, _k, ja in VT.MODELS]
    P_ = (rj(PINN) or {}).get("mr") or {}
    if P_.get("report_cond"):
        out.append(("pinn_mr", "PI 型（重み非負）", "pinn", P_["report_cond"]))
    return out


def closed_files(tag):
    d = R67 / "_mr_closed" / (tag or "-")
    fs = sorted(d.glob("res_*_s*.json")) if tag and d.exists() else []
    return d, fs, (fs[0].name[4:].rsplit("_s", 1)[0] if fs else None)


def s61(L, J):
    import e67_plan as P
    import e67_valsel_tables as VT
    pp = P.pairs()
    V = rj(VALSEL) or {}
    L += ["### 6.1 選ばれた設定（検証誤差，3 節の chosen と同じ形）", "",
          "1 段目（seed 100〜102）の検証誤差の中央値で上位 5 設定を選び，seed 103〜109 を足した 10 本の検証誤差の中央値で決めた（runs_e67/_mr_valsel/valsel.json）。"
          "非負の PI 型は runs_e67/_pi_nonneg/pinn_state.json（Bouc–Wen 側は済んでから足す）。値は N。", "",
          "| モデル | 規模 | 学習率 | 項目 | 延長 | パラメータ数 | 10 本の検証の中央値 | 1 段目の 3 本 | 報告の条件 |", "|---|---|---|---|---|---|---|---|---|"]
    o6 = {}
    items = [(pk, ja, pp[f"mrdamper|{pk}|v"][0], V.get(pk)) for pk, _n, _k, ja in VT.MODELS if f"mrdamper|{pk}|v" in pp]
    try:
        import e67_pi_nonneg as PN
        P_ = (rj(PINN) or {}).get("mr")
        if P_ and P_.get("chosen"):
            items.append(("pinn_mr", "PI 型（重み非負）", PN.M_MR, P_))
    except Exception as e:                                           # noqa: BLE001
        L.append(f"- 非負の PI 型：読めない（{type(e).__name__}: {e}）")
    for pk, ja, m, o in items:
        if not o or not o.get("chosen"):
            L.append(f"| {ja} | – | – | – | – | – | – | – | 記録がない |"); continue
        ch = chosen_of(m, o)
        si = ch["idx"][0]; li = ch["idx"][1]
        ext = "規模" if not (0 <= si < len(m["sizes"])) else "学習率" if not (0 <= li < len(m["lrs"])) else ""
        f = lambda x: f"{x:.4g}" if isinstance(x, (int, float)) else "–"   # noqa: E731
        L.append(f"| {ja} | {ch['size']} | {ch['lr']:g} | {m['item_name']} {ch['item']} | {ext} | {ch['n_params_model']} | {f(ch['median'])} | {f(ch['median3'])} | {ch['report_cond']} |")
        o6[pk] = {"name": m["name"], "item_name": m["item_name"], "chosen": ch}
    L.append("")
    J["chosen_val"] = o6


def s62(L, J):
    import torch
    V = rj(VALSEL) or {}
    cond = (V.get("rema_mr_sq_e001") or {}).get("report_cond")
    L += ["### 6.2 RemaNet のパラメータの内訳（検証誤差で選んだ設定）", ""]
    if not cond:
        L += ["（記録がない）", ""]; return
    per, tot_seed = None, {}
    for s in range(30):
        p = R67 / "mrdamper" / cond / f"s{s}" / "best.pt"
        if not p.exists():
            continue
        sd = torch.load(p, map_location="cpu", weights_only=False)
        cnt = {g: 0 for g, *_ in REMA_GROUPS}; other = {}
        for k, v in sd.items():
            if not hasattr(v, "numel"):
                continue
            head = k.split(".")[0]
            for g, kind, key in REMA_GROUPS:
                if (kind == "mlp" and head == key and "." in k) or (kind == "names" and head in key):
                    cnt[g] += int(v.numel()); break
            else:
                other[k] = int(v.numel())
        tot_seed[s] = sum(cnt.values()) + sum(other.values())
        if per is None:
            per = (cnt, other)
    cnt, other = per
    tot = sum(cnt.values()) + sum(other.values())
    L += [f"条件 {cond}（seed 0 の best.pt。30 seed の合計はすべて {sorted(set(tot_seed.values()))}）。", "",
          "| 部分 | 数 |", "|---|---|"] + [f"| {g} | {n} |" for g, n in cnt.items()] + \
         [f"| その他（{'，'.join(f'{k} {n}' for k, n in other.items())}） | {sum(other.values())} |", f"| 合計 | {tot} |", ""]
    J["rema_params"] = {"cond": cond, "groups": cnt, "other": other, "total": tot, "total_by_seed": tot_seed}


def closed_summary(tag):
    import tab_mr_closed_loop as TM
    d, fs, key = closed_files(tag)
    if not fs:
        return None
    js = [json.loads(f.read_text()) for f in fs]
    out = {"tag": tag, "key": key, "n_files": len(fs), "run": str(js[0].get("run", "")).rsplit("/", 1)[0],
           "vel_center": "phys" if all(abs(j.get("stats", {}).get("um", 0.0)) < 1e-12 for j in js) else "vmean"}
    for z in ("phys", "model"):
        S = TM.model_stats(d, key, z, range(10))
        dm = [r["D_max_norm"] for j in js for r in j["rows"] if r["zero"] == z and r["D_max_norm"] is not None]
        out[z] = {"seeds_A": S["seeds_A"], "seeds_C": S["seeds_C"], "seeds_div": S["seeds_div"], "ratio_free": S["ratio_free"],
                  "D_max_norm_max": max(dm) if dm else None}
    meta = [j.get("meta", {}) for j in js]
    out.update(n_bisect=sum(m.get("n_bisect", 0) or 0 for m in meta), n_inclusion=sum(m.get("n_inclusion", 0) or 0 for m in meta),
               n_nobracket=sum(m.get("n_nobracket", 0) or 0 for m in meta),
               loop_resid_max=max((r.get("loop_resid_max") or 0.0 for j in js for r in j["rows"]), default=None),
               n_rows=sum(len(j["rows"]) for j in js), n_steps=4000)
    return out


def s63(L, J):
    V = rj(VALSEL) or {}
    L += ["### 6.3 RemaNet の不等式 (mr-passive) の残差と代数ループの処理（閉ループ，seed 0〜9，168 配置 × 2 通りのゼロ）", "",
          "残差は D_max_norm（max_k [E_s(k) − E_s(0) − W_ext(k) − C(H(k) − H(0)) + …] を基準エネルギー E_ref(k) で割った値）の全行・全標本での最大。"
          "正なら不等式が破れている。", ""]
    o = {}
    for lab, tag in (("検証誤差で選んだ設定（主）", (V.get("rema_mr_sq_e001") or {}).get("closed_tag")), ("テスト誤差で選んだ設定（前の原稿）", "remanet")):
        c = closed_summary(tag)
        if c is None:
            L.append(f"- {lab}：結果がない"); continue
        L.append(f"- {lab}（{tag}，{c['run'].rsplit('/', 1)[-1]}）：残差の最大 物理のゼロ {c['phys']['D_max_norm_max']:.2g}，学習のゼロ {c['model']['D_max_norm_max']:.2g}；"
                 f"二分法 {c['n_bisect']} 回，跳びの処理 {c['n_inclusion']} 回，括れない {c['n_nobracket']} 回（{c['n_rows']} 行 × {c['n_steps']} 刻み）；ループの残差の最大 {c['loop_resid_max']:.2g} m/s")
        o[tag] = c
    L.append("")
    J["rema_closed"] = o


def s64(L, J):
    from summarize_cyclework_reeval import group_stats, model_rows
    L += ["### 6.4 周期入力の試験で集計から外した実行（112 入力 × 10 seed，検証誤差で選んだ設定）", "",
          "| モデル | 置き場 | 実行 | 集計（定常） | 外した：有限でない | 外した：16 窓で定常の基準に届かない | 負の仕事 | 負の仕事が出た seed の数 |", "|---|---|---|---|---|---|---|---|"]
    o = {}
    for pk, ja, tag, _c in val_tags():
        fs = sorted((R67 / "_mr_cyc" / (tag or "-")).glob("mr112_*.json")) if tag else []
        if not fs:
            L.append(f"| {ja} | {tag} | – | – | – | – | – | 評価がない |"); continue
        mdl = json.loads(fs[0].read_text())["model"]
        rows = model_rows(mdl["seeds"])
        g = group_stats(rows, np.ones_like(rows["isf"], bool))
        L.append(f"| {ja} | {tag} | {g['n_cases']} | {g['n_steady']} | {g['n_nonfinite']} | {g['n_finite_not_steady']} | {g['n_neg_steady']} | {g.get('seeds_neg_steady') or '–'} |")
        o[pk] = {"tag": tag, **{x: g.get(x) for x in ("n_cases", "n_steady", "n_nonfinite", "n_finite_not_steady", "n_neg_steady", "seeds_neg_steady", "min_W_norm_steady")}}
    L.append("")
    J["cyc_excluded"] = o


def s65(L, J):
    L += ["### 6.5 速度の中心化と，物理的なゼロで接続したときの閉ループ（seed 0〜9，検証誤差で選んだ設定）", "",
          "中心化は学習時の速度の中心（閉ループの結果の stats.um が 0 なら物理のゼロ，そうでなければ学習の平均 vmean）。"
          "物理的なゼロ（zero = phys）は速度の 0 を物理の 0 にして接続した行，学習のゼロ（zero = model）は学習の平均を 0 にした行。", "",
          "| モデル | 中心化 | 超過 / 持続 / 発散の seed（物理のゼロ） | 最大比（物理のゼロ） | 超過 / 持続 / 発散の seed（学習のゼロ） | 最大比（学習のゼロ） |", "|---|---|---|---|---|---|"]
    o = {}
    f3 = lambda s: f"{len(s['seeds_A'])}/{len(s['seeds_C'])}/{len(s['seeds_div'])}"   # noqa: E731
    rr = lambda s: "–" if s["ratio_free"] is None else ("<1" if s["ratio_free"] <= 1 else f"{s['ratio_free']:.3g}")   # noqa: E731
    for pk, ja, tag, _c in val_tags():
        c = closed_summary(tag)
        if c is None:
            L.append(f"| {ja} | – | – | – | – | – |"); continue
        L.append(f"| {ja} | {'学習の平均（vmean）' if c['vel_center'] == 'vmean' else '物理のゼロ'} | {f3(c['phys'])} | {rr(c['phys'])} | {f3(c['model'])} | {rr(c['model'])} |")
        o[pk] = {"tag": tag, "vel_center": c["vel_center"], "phys": c["phys"], "model": c["model"]}
    vm = [ja for pk, ja, *_ in val_tags() if (o.get(pk) or {}).get("vel_center") == "vmean"]
    L += ["", f"学習の平均で中心化したモデル：{'，'.join(vm) or 'なし'}", ""]
    J["closed_centering"] = {"rows": o, "vmean_models": [pk for pk in o if o[pk]["vel_center"] == "vmean"]}


def s66(L, J):
    import tab_mr_closed_loop as TM
    V = rj(VALSEL) or {}
    tag = (V.get("phnn_dg_mr") or {}).get("closed_tag")
    d, fs, key = closed_files(tag)
    L += [f"### 6.6 離散勾配の pH NN の跳びの処理（{tag}，seed 0〜9）", "",
          "跳びの処理：ニュートン法が収束せず二分法に回した求解のうち，区間が力の跳びを挟み，両側の力の凸結合でループの式を満たした標本"
          "（scripts/mr_closed_loop.py の inclusion_one。meta.loop_fail の side がある要素）。超過は D_max_norm > TOL_D（tab_mr_closed_loop と同じ）。", ""]
    if not fs:
        L += ["（結果がない）", ""]; return
    per, ex_rows = {}, []
    tot_inc = 0; n_rows = 0
    for f in fs:
        j = json.loads(f.read_text())
        s = int(f.stem.rsplit("_s", 1)[1])
        lf = j["meta"].get("loop_fail") or []
        inc = [e for e in lf if "side" in e]
        assert len(inc) == j["meta"]["n_inclusion"], (f, len(inc), j["meta"]["n_inclusion"])   # 一覧は 20000 件まで（足りないと数が合わない）
        cfg_inc = {}
        for e in inc:
            cfg_inc[e["cfg"]] = cfg_inc.get(e["cfg"], 0) + 1
        rows = j["rows"]; n_rows += len(rows)
        tot_inc += len(inc)
        exc = [(i, r) for i, r in enumerate(rows) if r["D_max_norm"] is not None and r["D_max_norm"] > TM.TOL_D]
        per[s] = {"n_inclusion": len(inc), "rows_with_inclusion": len(cfg_inc), "rows": len(rows), "rows_exceed": len(exc),
                  "rows_exceed_with_inclusion": sum(1 for i, _ in exc if i in cfg_inc)}
        for i, r in exc:
            ex_rows.append({"seed": s, "row": i, "zero": r["zero"], "kind": r["kind"], "f": r.get("f"), "R": r.get("R"), "k": r.get("k"),
                            "D_max_norm": r["D_max_norm"], "n_inclusion_in_row": cfg_inc.get(i, 0)})
    n_samp = n_rows * 4000
    L += [f"- 跳びの処理を使った標本：{tot_inc}（{n_rows} 行 × 4000 刻み = {n_samp} 標本の {tot_inc / n_samp:.2g}），使った行 {sum(p['rows_with_inclusion'] for p in per.values())} / {n_rows}",
          "- seed ごと：" + "，".join(f"s{s} {p['n_inclusion']}（{p['rows_with_inclusion']} 行）" for s, p in per.items()),
          f"- 超過が起きた行：{len(ex_rows)}，そのうち跳びの処理を使った行 {sum(1 for e in ex_rows if e['n_inclusion_in_row'] > 0)}", ""]
    if ex_rows:                                                      # 行ごとの一覧は json（exceed_rows）だけ。md は seed とゼロごとにまとめる
        L += ["| seed | ゼロ | 超過の行 | そのうち跳びの処理を使った行 | D_max_norm の最大 | 種類（自由振動 / 強制） |", "|---|---|---|---|---|---|"]
        grp = {}
        for e in ex_rows:
            grp.setdefault((e["seed"], e["zero"]), []).append(e)
        for (s, z), es in sorted(grp.items()):
            L.append(f"| {s} | {z} | {len(es)} | {sum(1 for e in es if e['n_inclusion_in_row'] > 0)} | {max(e['D_max_norm'] for e in es):.3g} | "
                     f"{sum(1 for e in es if e['kind'] == 'free')} / {sum(1 for e in es if e['kind'] != 'free')} |")
        L.append("")
    J["phdg_inclusion"] = {"tag": tag, "total": tot_inc, "n_samples": n_samp, "per_seed": per, "exceed_rows": ex_rows}


def s67(L, J):
    import torch
    V = rj(VALSEL) or {}
    cond = (V.get("pi_mr") or {}).get("report_cond")
    L += ["### 6.7 PI 型（重みの符号に制約なし，検証誤差で選んだ設定）の学習後の負の重み", ""]
    if not cond:
        L += ["（記録がない）", ""]; return
    neg = {}
    for s in range(30):
        p = R67 / "mrdamper" / cond / f"s{s}" / "best.pt"
        if p.exists():
            w = torch.load(p, map_location="cpu", weights_only=False)["op.w"]
            neg[s] = (int((w < 0).sum()), int(w.numel()))
    if not neg:
        L += ["（重みがない）", ""]; return
    a = [x for x, _ in neg.values()]
    L += [f"{cond} の作用素の重み op.w の負の数 / 全数：範囲 {min(a)}〜{max(a)} / {next(iter(neg.values()))[1]}（中央値 {st.median(a):g}，{len(neg)} seed）。"
          f"負の重みがない seed {sum(1 for x in a if x == 0)} 本。", "",
          "seed ごと：" + "，".join(f"s{s} {x}" for s, (x, _) in neg.items()), ""]
    J["pi_neg_weights_val"] = {"cond": cond, "per_seed": neg}


def s68(L, J):
    import e55_ablation as A
    hr = R67 / "_valsel_abl" / "holdroot"
    hr.mkdir(parents=True, exist_ok=True)
    if not (hr / "small_hold").exists():
        os.symlink(os.path.relpath(R67 / "_mr_hold", hr), hr / "small_hold")
    V = rj(VALSEL) or {}
    lab = {}
    for pk, ja, _t, c in val_tags():
        if c:
            lab[c] = f"{ja}（検証誤差で選んだ設定）"
    S = rj(R67 / "e67_selection.json") or {}
    for pk, ja in (("rema_mr_sq_e001", "提案"), ("pi_mr", "PI 型")):
        rep = (S.get(f"mrdamper|{pk}|v") or {}).get("report") or {}
        if rep.get("dirs"):
            lab.setdefault(Path(rep["dirs"][0]).parent.name, f"{ja}（テスト誤差で選んだ設定，前の原稿）")
    conds = sorted({f.name[len("small_mr_"):].rsplit("_s", 1)[0] for f in (R67 / "_mr_hold").glob("small_mr_*_s*.json")})
    L += ["### 6.8 残る力（速度 0 で 1000 s 保持したあと，seed 0〜9）", "",
          "値は seed ごとの |F(1000 s) − F₀| / |F_stop − F₀| の中央値（止めたときの力が F₀ から 1 N 以上離れた条件だけ）の，seed の中央値（最小〜最大）。"
          "scripts/e55_ablation.py の mr_hold と同じ。E67abl・E67vabl はアブレーション（テスト誤差・検証誤差で選んだ設定の上の型）。", "",
          "| モデル | 条件 | seed 数 | 残る力の比 | 1 − 比（seed の中央値，最大） |", "|---|---|---|---|---|"]
    o = {}
    order = sorted(conds, key=lambda c: (c not in lab, "abl" in c, c))
    for c in order:
        v = A.mr_hold(hr, c)
        dv = [1.0 - x for x in v if np.isfinite(x)]
        L.append(f"| {lab.get(c, 'アブレーション' if 'abl' in c else '–')} | {c} | {len(v)} | {mm(v, 4)} | "
                 f"{(f'{st.median(dv):.2g}，{max(dv):.2g}') if dv else '–'} |")
        o[c] = {"label": lab.get(c), "vals": v}
    L.append("")
    J["hold"] = o


def sec6(L, J):
    L += ["## 6. MR ダンパ：検証誤差で選んだ設定（原稿の主）の値（scripts/e67_paper_aggregates_valsel.py）", ""]
    J6 = {}
    for f in (s61, s62, s63, s64, s65, s66, s67, s68):
        try:
            f(L, J6)
        except Exception as e:                                       # noqa: BLE001
            import traceback
            L += [f"（{f.__name__} が失敗：{type(e).__name__}: {e}）", ""]
            traceback.print_exc()
    J["6_valsel"] = J6
