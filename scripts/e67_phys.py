#!/usr/bin/env python3
"""E67：Bouc–Wen の物理モデル（boucwen_phys，真の系と同じ式）を，ほかのモデルと同じ手順で学習し直す（11-29 夜）.

  python scripts/e67_phys.py jobs              # ジョブの一覧（runs_e67/_phys/jobs_<host>.txt）を書く
  python scripts/e67_phys.py select [--final]  # 選択（runs_e67/_phys/sel_<data>.json）。--final は全部の探索の run が済んでいることを確かめる
  python scripts/e67_phys.py status            # 済んだ・失敗した本数

候補：このモデルには規模がない。探索するのは学習率（3e-4，1e-3，3e-3）と，前回（E55／E58）固定していた項目のうち選ぶ余地のある
  「線形モデルからの初期化」（あり：学習データで当てはめた線形モデルから m, c, k を始める（前回の設定）／なし：広い事前分布から引く）。
  状態空間ネットワークの項目と同じ。2 次の補間・小刻み 2・指数 ν の学習は前回のまま固定（補間を線形にすると真のパラメータでも誤差が出る）。
  格子は 3 × 2 = 6 通り。延長の学習率（1e-4，1e-2）は端が選ばれたときだけ候補に入る（E67 の規則）。先回りして全部を同時に学習する。
選び方（E67 の Bouc–Wen 系と同じ）：
  1 段目：seed 100〜102 の best_val_rmse の中央値（失敗は +∞，2 本以上の失敗は ∞）。同点はパラメータ数（同じ）→ 学習率が前回の値（1e-3）に
    近い → 項目が前回の値（あり）。選んだ学習率が端なら，同じ項目でその向きに 1 段足した設定を候補に加えて選び直す（1 回だけ）
  絞り込み：1 段目の上位 5 設定（∞ は除く）について seed 100〜109 の 10 本の中央値（失敗は除く，半分以上の失敗は候補から外す）が最小の設定
  報告：選んだ設定の seed 0〜9（_E67cont）と仕上げのあと（_E67cont_lbfgs）。選ばれなかった設定の報告の run は使わない
"""
from __future__ import annotations

import argparse
import json
import math
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R67 = ROOT / "runs_e67"
PH = R67 / "_phys"
DATAS = ["boucwen_v1_1p", "boucwen_mem_v1"]
LRS = [3e-4, 1e-3, 3e-3]
LR_EXT = {3e-4: 1e-4, 3e-3: 1e-2}
ITEMS = [True, False]                     # 線形モデルからの初期化：あり（前回）／なし
CUR = (1e-3, True)
SEARCH = list(range(100, 110)); STAGE1 = SEARCH[:3]; REPORT = list(range(10))


def cond(lr, lin):
    return f"boucwen_phys_lr{lr:.0e}" if lin else f"boucwen_phys_lin_init-False_lr{lr:.0e}"


def all_cfgs():
    return [(lr, lin) for lr in sorted(LRS + list(LR_EXT.values())) for lin in ITEMS]


def val(data, c, seed):
    """(状態, 値)：done / fail / pending."""
    p = R67 / data / f"{c}_E67s" / f"s{seed}" / "result.json"
    p1 = R67 / data / f"{c}_E67s1" / f"s{seed}" / "result.json"
    for q in (p1, p):
        if q.exists():
            r = json.loads(q.read_text())
            if "failed" in r:
                return "fail", math.inf, r["failed"]
    if p.exists():
        v = json.loads(p.read_text()).get("best_val_rmse")
        return ("done", float(v), None) if v is not None and math.isfinite(v) else ("fail", math.inf, "best_val_rmse が有限でない")
    return "pending", None, None


def key(lr, lin, m):
    return (m, abs(math.log10(lr) - math.log10(CUR[0])), 0 if lin == CUR[1] else 1, lr)


def median_inf(vs, max_fail):
    nf = sum(1 for v in vs if not math.isfinite(v))
    if nf >= max_fail:
        return math.inf
    return st.median(vs)


def select(data, final=False):
    rows, pend = [], []
    for lr, lin in all_cfgs():
        c = cond(lr, lin)
        r = {"lr": lr, "lin_init": lin, "cond": c, "grid": lr in LRS, "seeds": {}}
        for s in SEARCH:
            stt, v, why = val(data, c, s)
            r["seeds"][s] = {"state": stt, "val": v, "why": why}
            if stt == "pending" and (s in STAGE1 or True):
                pend.append((c, s))
        v3 = [r["seeds"][s]["val"] for s in STAGE1]
        r["median3"] = median_inf(v3, 2) if all(x is not None for x in v3) else None
        rows.append(r)
    out = {"data": data, "rows": rows, "pending": len(pend)}
    if any(r["median3"] is None for r in rows if r["grid"]):
        out["status"] = "1 段目が未完"; return out
    grid = [r for r in rows if r["grid"]]
    ch1 = min(grid, key=lambda r: key(r["lr"], r["lin_init"], r["median3"]))
    cands = list(grid)
    ext = None
    if ch1["lr"] in LR_EXT and math.isfinite(ch1["median3"]):
        ext = next(r for r in rows if r["lr"] == LR_EXT[ch1["lr"]] and r["lin_init"] == ch1["lin_init"])
        if ext["median3"] is None:
            out["status"] = "延長の 1 段目が未完"; out["stage1_first"] = ch1["cond"]; return out
        cands.append(ext)
    ch1b = min(cands, key=lambda r: key(r["lr"], r["lin_init"], r["median3"]))
    top = sorted([r for r in cands if math.isfinite(r["median3"])], key=lambda r: key(r["lr"], r["lin_init"], r["median3"]))[:5]
    out.update({"stage1_first": ch1["cond"], "extension": ext["cond"] if ext else None, "stage1": ch1b["cond"], "top5": [r["cond"] for r in top]})
    for r in top:
        vs = [r["seeds"][s]["val"] for s in SEARCH]
        if any(v is None for v in vs):
            out["status"] = "絞り込みが未完"; return out
        fin = [v for v in vs if math.isfinite(v)]
        r["n_fail10"] = len(vs) - len(fin)
        r["median10"] = st.median(fin) if len(fin) > len(vs) / 2 else math.inf
    ok = [r for r in top if math.isfinite(r["median10"])]
    ch = min(ok, key=lambda r: key(r["lr"], r["lin_init"], r["median10"]))
    out.update({"status": "最終", "chosen": ch["cond"], "chosen_lr": ch["lr"], "chosen_lin_init": ch["lin_init"],
                "chosen_median10": ch["median10"], "report_dirs": [f"runs_e67/{data}/{ch['cond']}_E67cont/s{s}" for s in REPORT],
                "finished_dirs": [f"runs_e67/{data}/{ch['cond']}_E67cont_lbfgs/s{s}" for s in REPORT]})
    return out


def cmd_select(a):
    PH.mkdir(parents=True, exist_ok=True)
    res = {}
    for d in DATAS:
        o = select(d, a.final)
        (PH / f"sel_{d}.json").write_text(json.dumps(o, ensure_ascii=False, indent=1, default=str))
        res[d] = o
        print(d, o["status"], o.get("chosen"), o.get("top5"), "pending", o["pending"])
    return res


def cmd_jobs(a):
    """報告の run（仕上げまで）は速い serverB と serverA，探索の run は serverA と serverC。1 周期と記憶の系を交互に並べる。"""
    rep, sea = [], []
    prio = lambda lr: 0 if lr in LRS else 1          # noqa: E731  格子の設定を先に
    for lr, lin in sorted(all_cfgs(), key=lambda x: (prio(x[0]), x)):
        for s in REPORT:
            for d in DATAS:
                rep.append(f"bash jobs/E67_phys_one.sh {d} {lr:g} {lin} {s} report")
        for s in SEARCH:
            for d in DATAS:
                sea.append(f"bash jobs/E67_phys_one.sh {d} {lr:g} {lin} {s} search")
    split = {"serverB": rep[:a.n_serverB], "serverA": rep[a.n_serverB:] + sea[:a.n_serverA_search], "serverC": sea[a.n_serverA_search:]}
    PH.mkdir(parents=True, exist_ok=True)
    for h, L in split.items():
        (PH / f"jobs_{h}.txt").write_text("\n".join(L) + "\n")
        print(h, len(L))


def cmd_status(a):
    for d in DATAS:
        n = {"done": 0, "fail": 0, "pending": 0}
        why = []
        for lr, lin in all_cfgs():
            for s in SEARCH:
                stt, v, w = val(d, cond(lr, lin), s)
                n[stt] += 1
                if w:
                    why.append((cond(lr, lin), s, w))
        rep = {"cont": 0, "lbfgs": 0}
        for lr, lin in all_cfgs():
            for s in REPORT:
                rep["cont"] += (R67 / d / f"{cond(lr, lin)}_E67cont" / f"s{s}" / "result.json").exists()
                rep["lbfgs"] += (R67 / d / f"{cond(lr, lin)}_E67cont_lbfgs" / f"s{s}" / "result.json").exists()
        print(d, "探索", n, "報告", rep, "失敗", why[:20])


def cmd_table(a):
    """選ばれた設定の報告の run（仕上げの前と後）の値を，ほかのモデルと同じ関数で表にする（runs_e67/_phys/phys_table.md・.json）."""
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    import e67_final_tables as T
    import e67_paper_aggregates as A
    L = ["# E67：Bouc–Wen の物理モデル（boucwen_phys）の学習し直し（自動生成：scripts/e67_phys.py table）", "",
         "値は seed の中央値（最小〜最大）。閉ループは % で，定義は scripts/e67_closed_table.py（強制 24 条件，荷重と除荷 6，硬い構造 8，発散は seed × 70 条件の合計（標本 / ポート））。",
         "記憶の系の接続は scripts/check_memory_baselines.py（e67_paper_aggregates の summarize_sampled と同じ数え方）。", ""]
    J = {}

    def nf(v):                                                  # 有限でない seed の数（中央値と範囲からは除く）
        k = sum(1 for x in v if not (isinstance(x, (int, float)) and math.isfinite(x)))
        return f"（有限でない {k}）" if k else ""
    for d in DATAS:
        sel = json.loads((PH / f"sel_{d}.json").read_text())
        if sel.get("status") != "最終":
            L += [f"## {d}：選択が未完（{sel.get('status')}）", ""]; continue
        c = sel["chosen"]
        L += [f"## {d}", "", f"選んだ設定：{c}（学習率 {sel['chosen_lr']:g}，線形モデルからの初期化 {'あり' if sel['chosen_lin_init'] else 'なし'}，"
              f"選択用 10 seed の検証の中央値 {sel['chosen_median10'] * 1e6:.3f} µm）。1 段目の最良 {sel['stage1']}，延長 {sel.get('extension')}，上位 5 {sel['top5']}", ""]
        L += ["探索の候補（1 段目の 3 seed の中央値，絞り込みの 10 seed の中央値 [µm]，失敗の seed）：", "", "| 設定 | 格子 | 3 seed | 10 seed | 失敗（選択用 100〜109） |", "|---|---|---|---|---|"]
        for r in sel["rows"]:
            fails = [f"s{s}：{v['why']}" for s, v in r["seeds"].items() if v["state"] == "fail"]
            m3 = r.get("median3"); m10 = r.get("median10")
            f6 = lambda x: "–" if x is None else ("∞" if x == float("inf") or x == "inf" else f"{float(x) * 1e6:.3f}")   # noqa: E731
            L.append(f"| {r['cond']} | {'格子' if r['grid'] else '延長'} | {f6(m3)} | {f6(m10)} | {'；'.join(fails) or '0'} |")
        L.append("")
        out = {"chosen": c, "selection": {k: v for k, v in sel.items() if k != "rows"}}
        hdr = False
        for stage, suf in (("仕上げの前", "_E67cont"), ("仕上げのあと", "_E67cont_lbfgs")):
            cdir = R67 / d / f"{c}{suf}"
            fin = [s for s in range(10) if (cdir / f"s{s}" / "result.json").exists()]
            fails = {}
            for s in REPORT:
                lg = PH / "logs" / f"{d}__{c}__report__s{s}.log"
                if lg.exists() and "FAIL" in lg.read_text():
                    fails[s] = [x for x in lg.read_text().splitlines() if "FAIL" in x][-1]
            cl = T.closed(d, cdir.name) or {}
            e = {"n": len(fin), "failed": fails, "closed": cl}
            if d == "boucwen_v1_1p":
                n, ms, sw = T.lit(cdir)
                e.update({"lit_n": n, "multisine": ms, "sinesweep": sw})
                if not hdr:
                    L += ["| 段 | seed | multisine [µm] | sinesweep [µm] | 強制 標本 | 強制 ポート | 荷重と除荷 標本 | 荷重と除荷 ポート | 硬い構造 標本 | 硬い構造 ポート | 発散 |", "|---|---|---|---|---|---|---|---|---|---|---|"]; hdr = True
                L.append(f"| {stage} | {len(fin)} | {T.mm(ms, 1e6)}{nf(ms)} | {T.mm(sw, 1e6)}{nf(sw)} | "
                         f"{cl.get('forced_s', '–')} | {cl.get('forced_p', '–')} | {cl.get('pulse_s', '–')} | {cl.get('pulse_p', '–')} | {cl.get('k3_s', '–')} | {cl.get('k3_p', '–')} | {cl.get('bad', '–')} |")
            else:
                n, t = T.mem_tests(cdir)
                ar = A.alone_rest(cdir.name)
                sm = A.memconn_part(cdir.name, "coupled")
                ss = A.summarize_sampled(sm, "sampled", "sampled") if sm else None
                e.update({"tests": t, "alone_rest": ar, "sampled": ss})
                if not hdr:
                    L += ["| 段 | seed | " + " | ".join(T.MEM_TESTS) + " | 静止：比 | 静止 | 強制 標本 | 強制 ポート | 荷重と除荷 標本 | 荷重と除荷 ポート | 硬い構造 標本 | 硬い構造 ポート | 発散 |",
                          "|---|---|" + "---|" * len(T.MEM_TESTS) + "---|---|---|---|---|---|---|---|---|"]; hdr = True
                L.append(f"| {stage} | {len(fin)} | " + " | ".join(T.mm(t[x], 1e6) for x in T.MEM_TESTS) + f" | {A.mm(ar['ratio'])} | {ar['n_rested']}/{ar['n_rows']} | "
                         f"{cl.get('forced_s', '–')} | {cl.get('forced_p', '–')} | {cl.get('pulse_s', '–')} | {cl.get('pulse_p', '–')} | {cl.get('k3_s', '–')} | {cl.get('k3_p', '–')} | {cl.get('bad', '–')} |")
                if ss:
                    h = ss["by_struct"]["3,3"]
                    e["stiff_sampled"] = {"n_osc_seeds": h["n_osc_seeds"], "rest_std_pred_um_median": st.median(h["rest_std_pred_um"]) if h["rest_std_pred_um"] else None,
                                          "rest_std_true_um_median": st.median(h["rest_std_true_um"]) if h["rest_std_true_um"] else None,
                                          "max_exc": h["max_exc"], "n_exc_seeds": h["n_exc_seeds"], "n_div": h["n_div"]}
                    L.append(f"|  | サンプルの接続 | 比 {A.mm(ss['ratio'])}，静止 {ss['n_rested']}/{ss['n_rows']}，超過の seed {ss['n_exc_seeds']}/{ss['n_seeds']}，発散 {ss['n_div']}/{ss['n_rows']}；"
                             f"硬い構造 (3, 3)：自励の seed {h['n_osc_seeds']}/{ss['n_seeds']}，残る振動の中央値 "
                             + (f"{st.median(h['rest_std_pred_um']):.3g} µm（真 {st.median(h['rest_std_true_um']):.2g} µm）" if h["rest_std_pred_um"] else "–")
                             + f"，上界に対する超過の最大 {h['max_exc']:.3g} |" + " |" * (len(T.MEM_TESTS) + 9))
            if fails:
                L.append(f"|  | 失敗 | " + "；".join(f"s{s}：{w}" for s, w in fails.items()) + " |")
            out[stage] = e
        L.append("")
        J[d] = out
    (PH / "phys_table.md").write_text("\n".join(L) + "\n")
    (PH / "phys_table.json").write_text(json.dumps(J, ensure_ascii=False, indent=1, default=str))
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["jobs", "select", "status", "table"])
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--n-serverB", type=int, default=89)
    ap.add_argument("--n-serverA-search", type=int, default=69)
    a = ap.parse_args()
    {"jobs": cmd_jobs, "select": cmd_select, "status": cmd_status, "table": cmd_table}[a.cmd](a)


if __name__ == "__main__":
    main()
