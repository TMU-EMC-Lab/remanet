#!/usr/bin/env python3
"""E67 の最終の表（Bouc–Wen 系，seed 0〜9，中央値（最小〜最大））を 1 つの md と json にまとめる.

  python scripts/e67_final_tables.py [--out runs_e67/_final/e67_final_tables.md]
  python scripts/e67_final_tables.py --check     # 原稿（E55・E58 の run）の値を同じ関数で出し直して，access/data/e58_table.json と比べる

定義（原稿の表 tab:supp-closed と同じ。scripts/e58_table.py・e58_summarize.py・e67_closed_table.py の定義をそのまま使う）
  開ループ（1 周期・5 周期）：文献の手順の 2 試験の RMSE [µm]（<run>/eval_lit.json の multisine_rmse / sinesweep_rmse。
      SUBNET は result.json の同名の値。どちらも静止から回し，multisine は 2 周期目，sinesweep は先頭 2000 点を除く）
  開ループ（記憶の系）：result.json の test_<試験>_rmse [µm]（エンコーダで初期状態を推定する学習時の評価。原稿の記憶の系の列と同じ）
  静止：runs_e67/_rest/<データ>/<条件>/s*/e58_rest.json。残留変位の比は有限の行（seed × 振幅）の中央値（最小〜最大），
      静止した数は rested の行の数 / 行の総数（e58_summarize.rest_table と同じ）
  接続（記憶の系）：サンプル＝runs_e67/_memconn/runs/<条件>/s*.json の coupled の行，単体＝同じ alone の行，
      ポート＝runs_e67/_memport/<データ>__<条件>/results.json の runs[].rows。どれも残留変位の比（有限の行）と発散の数
  閉ループ：runs_e67/_closed/<データ>/<条件>（scripts/e67_closed_table.one。強制・荷重と除荷・硬い構造の誤差 [%] と発散の数）
  仕上げ前＝報告用の run（scripts/e67_finish_feed.report_dirs），仕上げ後＝同じ名前に _lbfgs を付けた置き場
"""
import argparse
import glob
import json
import re
import statistics as st
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import e67_closed_table as CT  # noqa: E402

R67 = ROOT / "runs_e67"
MEM_TESTS = ["interp", "lowfreq", "stop", "step", "amp50", "amp70", "arrow"]
BW = ["boucwen_v1_1p", "boucwen_mem_v1"]
ORDER = ["rema_sq_e001", "phnn", "phnn_dg", "ren_c", "ren_p", "mlpz", "pi", "preisach", "subnet", "ssnn", "gru", "lstm", "narx"]
ABL = [("relax-input", "緩和率が静止で正（relax-input）"), ("relax-none", "緩和なし（relax-none）"),
       ("hyst-free", "傾きの順序の制約なし（hyst-free）"), ("storage-quad", "2 次の蓄積（storage-quad）")]


def mm(v, scale=1.0, nd=3):
    v = [x * scale for x in v if isinstance(x, (int, float)) and np.isfinite(x)]
    if not v:
        return "–"
    f = lambda x: f"{x:.{nd}g}"   # noqa: E731
    return f"{f(st.median(v))}（{f(min(v))}〜{f(max(v))}）" if len(v) > 1 else f(v[0])


def med(v):
    v = [x for x in v if isinstance(x, (int, float)) and np.isfinite(x)]
    return st.median(v) if v else None


def seeds(cdir):
    return sorted([s for s in Path(cdir).glob("s[0-9]*") if s.is_dir()], key=lambda s: int(s.name[1:]))


def rj(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


# ---- 開ループ
def lit(cdir):
    """1 周期・5 周期：seed ごとの (multisine, sinesweep) [m]."""
    ms, sw, n = [], [], 0
    for s in seeds(cdir):
        r = rj(s / "result.json")
        if r is None:
            continue
        e = rj(s / "eval_lit.json") or r
        n += 1
        ms.append(e.get("multisine_rmse")); sw.append(e.get("sinesweep_rmse"))
    return n, ms, sw


def mem_tests(cdir):
    out, n = {k: [] for k in MEM_TESTS}, 0
    for s in seeds(cdir):
        r = rj(s / "result.json")
        if r is None:
            continue
        n += 1
        for k in MEM_TESTS:
            out[k].append(r.get(f"test_{k}_rmse"))
    return n, out


# ---- 静止と接続
def rest(data, cond):
    rows = []
    for s in seeds(R67 / "_rest" / data / cond):
        j = rj(s / "e58_rest.json")
        if j and "rows" in j:
            rows += j["rows"]
    fin = [x for x in rows if x.get("finite")]
    return {"ratio": [x["residual_ratio"] for x in fin], "n_rested": sum(bool(x.get("rested")) for x in rows), "n_rows": len(rows)}


def conn(data, cond):
    out = {}
    fs = sorted(glob.glob(str(R67 / "_memconn" / "runs" / cond / "s*.json")))
    for part in ("alone", "coupled"):
        rows = [x for f in fs for x in json.loads(Path(f).read_text()).get(part, [])]
        fin = [x for x in rows if x.get("finite") and not x.get("diverged")]
        out[part] = {"ratio": [x["residual_ratio"] for x in fin], "n_bad": len(rows) - len(fin), "n_rows": len(rows), "n_seeds": len(fs)}
    j = rj(R67 / "_memport" / f"{data}__{cond}" / "results.json")
    if j:
        rows = [x for r in j.get("runs", []) for x in r.get("rows", [])]
        fin = [x for x in rows if isinstance(x.get("residual_ratio"), (int, float)) and np.isfinite(x["residual_ratio"]) and not x.get("diverged")]
        out["port"] = {"ratio": [x["residual_ratio"] for x in fin], "n_bad": len(rows) - len(fin), "n_rows": len(rows), "n_seeds": len(j.get("runs", []))}
    return out


def ratio_cell(d):
    if not d or not d.get("n_rows"):
        return "–"
    return f"{mm(d['ratio'])}，{d['n_bad']}/{d['n_rows']}"


def closed(data, cond):
    d = R67 / "_closed" / data / cond
    if not d.is_dir():
        return None
    r = CT.one(d)
    return r if (r["n_sample"] or r["n_port"]) else None


# ---- 置き場
def pairs():
    import e67_plan as P
    import e67_finish_feed as F
    out = {}
    for key, (m, d, f) in P.pairs().items():
        if d not in BW:
            continue
        dirs = F.report_dirs(key, m, d, f)
        if not dirs:
            continue
        base = dirs[0][1].parent
        out[(d, m["key"])] = (m.get("name") or m["key"], base, base.parent / (base.name + F.SUFFIX))
    return out


def sel_cond(base):
    return base.name


def table_a(PR, L, J):
    L += ["", "## a. Bouc–Wen 1 周期：開ループ（文献の手順）と閉ループ", "",
          "開ループは µm，閉ループは構造の変位の誤差 / 正解の RMS [%]（標本値の接続 / ポート）。発散は標本 / ポートの条件の数（seed × 70 条件）。",
          "", "| モデル | 段 | seed | multisine [µm] | sinesweep [µm] | 強制 標本 | 強制 ポート | 荷重と除荷 標本 | 荷重と除荷 ポート | 硬い構造 標本 | 硬い構造 ポート | 発散 | 置き場 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k in ORDER:
        if ("boucwen_v1_1p", k) not in PR:
            continue
        lab, b, f = PR[("boucwen_v1_1p", k)]
        for stage, cdir in (("前", b), ("後", f)):
            n, ms, sw = lit(cdir)
            c = closed("boucwen_v1_1p", cdir.name) or {}
            J.setdefault("a", []).append({"model": lab, "stage": stage, "dir": str(cdir.relative_to(ROOT)), "n": n, "multisine": ms, "sinesweep": sw, "closed": c})
            L.append(f"| {lab} | {stage} | {n} | {mm(ms, 1e6)} | {mm(sw, 1e6)} | {c.get('forced_s', '–')} | {c.get('forced_p', '–')} | "
                     f"{c.get('pulse_s', '–')} | {c.get('pulse_p', '–')} | {c.get('k3_s', '–')} | {c.get('k3_p', '–')} | {c.get('bad', '–')} | {cdir.relative_to(ROOT)} |")


def table_b(PR, L, J):
    L += ["", "## b. 記憶の系：7 試験・静止・接続", "",
          "試験は µm。静止は残留変位の比（真の系に対する），静止した行 / 全行（seed × 振幅 2）。接続は残留変位の比，発散か非有限の行 / 全行。",
          "", "| モデル | 段 | seed | " + " | ".join(MEM_TESTS) + " | 静止：比 | 静止した数 | 単体（接続の台本） | サンプルの接続 | ポートの接続 | 閉ループ 強制 標本/ポート | 発散 |",
          "|---|---|---|" + "---|" * len(MEM_TESTS) + "---|---|---|---|---|---|---|"]
    for k in ORDER:
        if ("boucwen_mem_v1", k) not in PR:
            continue
        lab, b, f = PR[("boucwen_mem_v1", k)]
        for stage, cdir in (("前", b), ("後", f)):
            n, t = mem_tests(cdir)
            r = rest("boucwen_mem_v1", cdir.name)
            cn = conn("boucwen_mem_v1", cdir.name)
            c = closed("boucwen_mem_v1", cdir.name) or {}
            J.setdefault("b", []).append({"model": lab, "stage": stage, "dir": str(cdir.relative_to(ROOT)), "n": n, "tests": t, "rest": r, "conn": cn, "closed": c})
            L.append(f"| {lab} | {stage} | {n} | " + " | ".join(mm(t[x], 1e6) for x in MEM_TESTS) +
                     f" | {mm(r['ratio'])} | {r['n_rested']}/{r['n_rows']} | {ratio_cell(cn.get('alone'))} | {ratio_cell(cn.get('coupled'))} | "
                     f"{ratio_cell(cn.get('port'))} | {c.get('forced_s', '–')} / {c.get('forced_p', '–')} | {c.get('bad', '–')} |")


def table_c(PR, L, J):
    L += ["", "## c. 設計要素を外した型（Bouc–Wen 側）", "",
          "1 周期は文献の手順の誤差 [µm]，閉ループは 1 周期の強制（標本 / ポート）[%] と発散。記憶の系は残留変位の比・静止した数・低周波の試験 [µm]。",
          "", "| 型 | 段 | 1 周期 multisine | 1 周期 sinesweep | 1 周期 強制 標本 | 1 周期 強制 ポート | 1 周期 荷重と除荷 標本/ポート | 発散 | 記憶 比 | 記憶 静止 | 記憶 低周波 | 記憶 内挿 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    rows = [("提案（RemaNet）", PR[("boucwen_v1_1p", "rema_sq_e001")][1].name, PR[("boucwen_mem_v1", "rema_sq_e001")][1].name)]
    for tag, lab in ABL:
        a = [Path(x).name for x in glob.glob(str(R67 / "boucwen_v1_1p" / f"phhyst_*{tag}*_E67ablcont"))]
        m = [Path(x).name for x in glob.glob(str(R67 / "boucwen_mem_v1" / f"phhyst_*{tag}*_E67ablcont"))]
        rows.append((lab, a[0] if a else None, m[0] if m else None))
    for lab, c1, cm in rows:
        for stage, suf in (("前", ""), ("後", "_lbfgs")):
            n, ms, sw = lit(R67 / "boucwen_v1_1p" / (c1 + suf)) if c1 else (0, [], [])
            c = (closed("boucwen_v1_1p", c1 + suf) if c1 else None) or {}
            r = rest("boucwen_mem_v1", cm + suf) if cm else {"ratio": [], "n_rested": 0, "n_rows": 0}
            nm, t = mem_tests(R67 / "boucwen_mem_v1" / (cm + suf)) if cm else (0, {k: [] for k in MEM_TESTS})
            J.setdefault("c", []).append({"model": lab, "stage": stage, "cond_1p": c1, "cond_mem": cm, "n_1p": n, "multisine": ms, "sinesweep": sw,
                                          "closed": c, "rest": r, "n_mem": nm, "lowfreq": t["lowfreq"], "interp": t["interp"]})
            L.append(f"| {lab} | {stage} | {mm(ms, 1e6)} | {mm(sw, 1e6)} | {c.get('forced_s', '–')} | {c.get('forced_p', '–')} | "
                     f"{c.get('pulse_s', '–')} / {c.get('pulse_p', '–')} | {c.get('bad', '–')} | {mm(r['ratio'])} | {r['n_rested']}/{r['n_rows']} | "
                     f"{mm(t['lowfreq'], 1e6)} | {mm(t['interp'], 1e6)} |")


def train_y_std(data):
    z = np.load(ROOT / "data" / data / "data.npz")
    key = [k for k in z.files if k.startswith("train") and k.endswith("y")]
    return float(np.nanstd(z[key[0]])) if key else None


def table_d(PR, L, J):
    L += ["", "## d. 5 周期：RemaNet と SUBNET の 1 周期と 5 周期（仕上げの前後）", "",
          "開ループは文献の手順 [µm]。閉ループは強制と荷重と除荷（標本値の接続）[%]。パラメータ数はモデルだけ / エンコーダ込み。"
          "学習の誤差は仕上げの最良の巡の学習の損失（正規化した MSE）を出力の標準偏差で戻した RMSE [µm]（測定雑音 8 µm を含む），"
          "検証は 2 記録の RMSE [µm]（雑音を含む）。SUBNET の 2 つの設定は構造が同じ（nx 10，隠れ層 2 × 64，na = nb = 20）で，"
          "学習だけが違う：既定 = deepSI の既定（Adam，lr 1e-3，150k 反復），E67 = E67 の探索で選んだ設定（AdamW，weight decay 0，lr 3e-4，150k 反復）。",
          "", "| モデル | 設定 | データ | 段 | seed | パラメータ数（モデル / エンコーダ込み） | multisine | sinesweep | 強制 | 荷重と除荷 | 発散 | 検証 | 学習（最良の巡） | 最良の巡 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    rema1 = PR[("boucwen_v1_1p", "rema_sq_e001")][1].name
    ent = [("RemaNet", "E67 の主", "boucwen_v1_1p", R67 / "boucwen_v1_1p" / rema1), ("RemaNet", "E67 の主", "boucwen_v1_5p", R67 / "boucwen_v1_5p" / rema1)]
    for data in ("boucwen_v1_1p", "boucwen_v1_5p"):
        ent.append(("SUBNET", "既定（前の値）", data, ROOT / "runs" / data / "subnet_deepsi_default_150k"))
        ent.append(("SUBNET", "E67（nx10・h64・lr 3e-4）", data, R67 / data / "subnet_deepsi_nx10_h64_na20_lr3e-04_E67"))
    for lab, cfg, data, b in ent:
        ys0 = train_y_std(data)
        r0 = next((rj(s / "result.json") for s in seeds(b) if (s / "result.json").exists()), {}) if b.is_dir() else {}
        npm = [r0.get("n_params_model")] if r0 else []                       # 仕上げの前後で同じモデル（仕上げの result.json には数がない）
        npe = [(r0.get("n_params_model") or 0) + (r0.get("n_params_enc") or 0)] if r0 else []
        for stage, cdir in (("前", b), ("後", b.parent / (b.name + "_lbfgs"))):
            if stage == "後" and not cdir.is_dir() and not (lab == "SUBNET" and data == "boucwen_v1_5p"):
                continue                                                        # 1 周期の既定の SUBNET は仕上げていない
            n, ms, sw = lit(cdir)
            va, tr, br = [], [], []
            for s in seeds(cdir):
                r = rj(s / "result.json") or {}
                p = rj(s / "pilot.json")
                va.append(r.get("best_val_rmse"))
                ys = ((r.get("norm") or {}).get("ystd")) or ys0
                if p:
                    br.append(p.get("best_round"))
                    h = {x["round"]: x for x in p["history"]}
                    x = h.get(p.get("best_round"), {})
                    if "train_loss" in x and ys:
                        tr.append(float(np.sqrt(x["train_loss"])) * float(ys))
            c = closed(data, cdir.name) or (CT.one(cdir) if cdir.is_dir() else None) or {}
            if not (c.get("n_sample") or c.get("n_port")):
                c = {}
            J.setdefault("d", []).append({"model": lab, "cfg": cfg, "data": data, "stage": stage, "dir": str(cdir.relative_to(ROOT)), "n": n, "multisine": ms,
                                          "sinesweep": sw, "closed": c, "val": va, "train_rmse_best": tr, "best_round": br,
                                          "n_params_model": npm[:1], "n_params_with_enc": npe[:1]})
            L.append(f"| {lab} | {cfg} | {data.replace('boucwen_v1_', '')} | {stage} | {n} | {npm[0] if npm else '–'} / {npe[0] if npe else '–'} | "
                     f"{mm(ms, 1e6)} | {mm(sw, 1e6)} | {c.get('forced_s', '–')} | {c.get('pulse_s', '–')} | {c.get('bad', '–')} | {mm(va, 1e6)} | "
                     f"{mm(tr, 1e6)} | {sorted(br) if br else '–'} |")
    # seed ごとの 5 周期の仕上げ
    L += ["", "5 周期の RemaNet の仕上げの seed ごとの値（µm）：", "", "| seed | 最良の巡 | 検証 前 → 後 | multisine 前 → 後 | sinesweep 前 → 後 |", "|---|---|---|---|---|"]
    b = R67 / "boucwen_v1_5p" / rema1
    for s in seeds(b):
        f = b.parent / (b.name + "_lbfgs") / s.name
        e0, e1 = rj(s / "eval_lit.json") or {}, rj(f / "eval_lit.json") or {}
        p = rj(f / "pilot.json") or {}
        g = lambda e, k: f"{e[k] * 1e6:.2f}" if isinstance(e.get(k), (int, float)) else "–"   # noqa: E731
        L.append(f"| {s.name} | {p.get('best_round', '–')} | {p.get('val_before', 0) * 1e6:.3f} → {p.get('val_after', 0) * 1e6:.3f} | "
                 f"{g(e0, 'multisine_rmse')} → {g(e1, 'multisine_rmse')} | {g(e0, 'sinesweep_rmse')} → {g(e1, 'sinesweep_rmse')} |")


def table_e(L, J):
    L += ["", "## e. 乱数のパラメータと，打ち切った反復", ""]
    for name, lab in (("random_relax_path_sq", "エネルギーの補正あり（提案）"), ("random_relax_path_sq_nofix", "補正なし")):
        j = rj(R67 / "_stress_random" / f"{name}.json")
        if not j:
            continue
        L += [f"乱数の重み 1000 個 × 入力 2（{lab}）：", "", "| 重みの大きさ | 刻みの分割 × 反復 | 発散 | 供給を超えた行 | 超えたモデル | 相対の超過の最大 |", "|---|---|---|---|---|---|"]
        for sc, v in j["results"].items():
            for k, w in v.items():
                L.append(f"| {sc} | {k.replace('substeps', '').replace('_iters', ' × ')} | {w['n_diverged']} | {w['n_rows_viol']}/{w['n_rows']} | "
                         f"{w['n_models_viol']}/{w['n_models']} | {w['viol_rel_max']:.2g} |")
        L.append("")
        J.setdefault("e_random", {})[name] = j["results"]
    fs = sorted(glob.glob(str(R67 / "_iter_cut" / "iter_bw_prop_*_E67cont_s*.json")))
    if fs:
        rows = {}
        for f in fs:
            for r in json.loads(Path(f).read_text())["rows"]:
                rows.setdefault((r["K"], r["energy_fix"]), []).append(r)
        L += [f"打ち切った反復（1 周期の RemaNet，仕上げ前，{len(fs)} seed，multisine の試験）：", "",
              "| 反復 K | 補正 | 供給を超えた刻み（合計） | RMSE [µm] | 収束しない刻み（中央値） |", "|---|---|---|---|---|"]
        for (K, fx), v in sorted(rows.items(), key=lambda t: (not t[0][1], t[0][0])):
            L.append(f"| {K} | {'あり' if fx else 'なし'} | {sum(x['n_viol'] for x in v)} | {mm([x['rmse'] for x in v])} | {med([x['n_unconverged'] for x in v])} |")
        J["e_iter"] = {f"{K}_{fx}": v for (K, fx), v in rows.items()}


def check(L):
    """原稿の値（access/data/e58_table.json の写し = runs/_e58_summary/e58_table.json）を，同じ関数で E55・E58 の run から出し直す."""
    J = rj(ROOT / "runs" / "_e58_summary" / "e58_table.json") or {}
    L += ["", "## 原稿の値の再現（E55・E58 の run から，この台本の関数で）", "", "| データ | 行 | 原稿の開ループ | 出し直し | 原稿の静止 | 出し直し | 原稿の強制 標本/ポート | 出し直し |", "|---|---|---|---|---|---|---|---|"]
    for data in ("boucwen_v1_1p", "boucwen_v1_5p", "boucwen_mem_v1"):
        for r in J.get(data, []):
            if r["name"] not in ("RemaNet", "SUBNET") or r["root"] != "runs":
                continue
            cdir = ROOT / "runs" / data / r["cond"]
            if data == "boucwen_mem_v1":
                n, t = mem_tests(cdir)
                op = "；".join(f"{k} {mm(t[k], 1e6)}" for k in ("interp", "lowfreq"))
                orig = "；".join(x for x in r["open"].split("；") if x.split()[0] in ("interp", "lowfreq"))
            else:
                n, ms, sw = lit(cdir)
                op, orig = f"{mm(ms, 1e6)} / {mm(sw, 1e6)}", r["open"]
            rows = []
            for s in seeds(cdir):
                j = rj(s / "e58_rest.json")
                rows += (j or {}).get("rows", [])
            fin = [x for x in rows if x.get("finite")]
            rs = f"{mm([x['residual_ratio'] for x in fin])}，{sum(bool(x.get('rested')) for x in rows)}/{len(rows)}"
            c = CT.one(cdir)
            L.append(f"| {data} | {r['name']} | {orig} | {op} | {r['rest']} | {rs} | {r['forced_s']} / {r['forced_p']} | {c['forced_s']} / {c['forced_p']} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(R67 / "_final" / "e67_final_tables.md"))
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    L, J = ["# E67 の最終の表（seed 0〜9，中央値（最小〜最大））", "", "台本：scripts/e67_final_tables.py（定義は冒頭）"], {}
    if a.check:
        check(L)
    else:
        PR = pairs()
        table_a(PR, L, J); table_b(PR, L, J); table_c(PR, L, J); table_d(PR, L, J); table_e(L, J)
    txt = "\n".join(L) + "\n"
    out = Path(a.out if not a.check else str(Path(a.out).with_name("e67_final_check.md")))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(txt)
    if not a.check:
        out.with_suffix(".json").write_text(json.dumps(J, ensure_ascii=False, indent=1, default=str))
    print(txt)


if __name__ == "__main__":
    main()
