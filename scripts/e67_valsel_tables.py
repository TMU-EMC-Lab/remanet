#!/usr/bin/env python3
"""E67：MR ダンパの 13 モデルを検証誤差で選び直した結果（scripts/e67_mr_valsel.py の valsel.json）を，テスト誤差で選んだ今の設定と
並べて表にし，図 S1(b) と図 6 のデータを書き出す（11-30，読むだけ。学習も評価も回さない）.

  python scripts/e67_valsel_tables.py tables    # runs_e67/_final/mr_valsel_tables.md と .json
  python scripts/e67_valsel_tables.py figdata   # runs_e67/_final/figdata の errors_e67_acc.json の "mr"，errors_mr_e67.json，図 6 の tex
表（モデルごとに 2 行：検証誤差で選んだ設定（主），テスト誤差で選んだ設定（補足））
  設定（報告の条件の名前），パラメータ数（result.json の n_params_model），報告の 30 seed（0〜29）の試験誤差と検証誤差の中央値（最小〜最大）[N]，
  閉ループ（scripts/e67_mr_closed_table.py の closed と cyc：seed 0〜9 の超過・持続・発散の seed の数，自由振動の最大比，周期入力の負の仕事）。
  重みを非負にした PI 型（scripts/e67_pi_nonneg.py，検証誤差で選んだもの）も 1 行足す。
  テスト誤差で選んだ設定は runs_e67/e67_selection.json の報告の run と，今の閉ループの置き場（runs_e67/_mr_closed/<名前>）。
  検証誤差で選んだ設定は valsel.json の report_cond と closed_tag（設定が同じモデルは今の置き場のまま）。
図のデータ（前のものは figdata/before_valsel_<日時>/ に移して残す）
  errors_e67_acc.json の "mr"：検証誤差で選んだ設定の 30 seed の test_N・val_N（鍵は前と同じ。非負の PI 型は pi_nonneg）。"bw" は変えない
  errors_mr_e67.json：同じ値を日本語の名前で（前と同じ形）
  tex/mr_pred_<鍵>.tex，mr_err_<鍵>.tex，mr_zoom_<鍵>.tex，mr_pred_true.tex，mr_zoom_true.tex，mr_pred_summary.json：
    scripts/e67_fig_errors_data.py と同じ書き出し。鍵は prop（RemaNet），subnet（SUBNET），guar（保証をもつ学習モデルのうち試験誤差の
    中央値が最小のもの：受動 REN，pH NN（RK4・離散勾配），DMLP，Okamoto らの型），spencer（前の run のまま）。seed は試験誤差が中央値に最も近いもの
"""
from __future__ import annotations

import json
import shutil
import statistics as st
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
R67 = ROOT / "runs_e67"
FIN = R67 / "_final"; FD = FIN / "figdata"; TEX = FD / "tex"
VALSEL = R67 / "_mr_valsel" / "valsel.json"
SEL = R67 / "e67_selection.json"
PINN = R67 / "_pi_nonneg" / "pinn_state.json"
# valsel の MODELS と同じ順と名前（閉ループの置き場の名前），図の鍵と日本語の名前は scripts/e67_fig_errors_data.py の MRKEY と同じ
MODELS = [("rema_mr_sq_e001", "remanet", "RemaNet", "提案"), ("ren_p_mr", "ren", "ren_passive", "受動 REN"),
          ("phnn_mr", "phnn_rk4", "phnn_rk4", "pH NN（RK4）"), ("phnn_dg_mr", "phnn_dg", "phnn_dg", "pH NN（離散勾配）"),
          ("dmlp", "dmlp", "dmlp", "DMLP（再実装）"), ("ddm", "ddm", "ddm", "散逸的な neural ODE（Okamoto の射影，正則化あり，状態 3，dt 0.3）"),
          ("pi_mr", "pi", "pi", "PI 型"), ("preisach_mr", "preisach", "preisach", "Preisach 型"),
          ("subnet_mr", "subnet", "subnet", "SUBNET（既定，3 千反復）"), ("ssnn_mr", "ssnn", "ssnn", "状態空間ネットワーク"),
          ("gru_mr", "gru", "gru", "GRU（8）"), ("lstm_mr", "lstm", "lstm", "LSTM（8）"), ("narx_mr", "narx", "narx", "NARX")]
# テスト誤差で選んだ行を全モデル同じ手順（Adam＋L-BFGS）にそろえる：SUBNET は L-BFGS を掛けてからテスト誤差で選び直した設定
#   （e67_selection.json の report は L-BFGS なしの設定のまま）。閉ループと周期入力は runs_e67/_mr_closed/subnet_lbfgs，_mr_cyc/subnet_lbfgs
TEST_OVERRIDE = {"subnet_mr": ("subnet_deepsi_nx16_h128_na50_lr1e-03_E67v_lbfgs", "subnet_lbfgs")}
GUARANTEED = ("ren_p_mr", "phnn_mr", "phnn_dg_mr", "dmlp", "ddm")     # 原稿の表 tab:models の「保証をもつ学習モデル」（MR にあるもの）


def rj(p):
    try:
        return json.loads(Path(p).read_text())
    except Exception:                                                # noqa: BLE001
        return None


def mm(v, nd=3):
    v = [x for x in v if isinstance(x, (int, float)) and np.isfinite(x)]
    if not v:
        return "–"
    f = lambda x: f"{x:.{nd}g}"   # noqa: E731
    return f"{f(st.median(v))}（{f(min(v))}〜{f(max(v))}）"


def runs_of(cond):
    out = []
    for s in range(30):
        r = rj(R67 / "mrdamper" / cond / f"s{s}" / "result.json")
        if r is None or "failed" in r or not np.isfinite(r.get("test_rmse", np.nan)):
            continue
        out.append((s, r))
    return out


def n_params(cond):
    for s in range(30):
        r = rj(R67 / "mrdamper" / cond / f"s{s}" / "result.json")
        if r and (r.get("n_params_model") or r.get("n_params")):
            return r.get("n_params_model", r.get("n_params"))
    return None


def closed_cell(tag):
    import e67_mr_closed_table as CT
    d = R67 / "_mr_closed" / (tag or "")
    out = {"tag": tag}
    if tag and d.exists():
        keys = {f.name[4:f.name.rindex("_s")] for f in d.glob("res_*_s*.json")}
        if len(keys) == 1:
            s_, rt, exc = CT.closed(d, keys.pop())
            out.update(n_seeds=s_["n_seeds"], n_A=s_["n_A"], n_C=s_["n_C"], n_div=s_["n_div"], ratio_free=rt, n_exc_rows=len(exc))
    cf = sorted((R67 / "_mr_cyc" / (tag or "")).glob("mr112_*.json")) if tag else []
    if cf:
        import e67_mr_closed_table as CT
        out["neg_work"] = CT.cyc(cf[0])
    return out


def rows():
    V = rj(VALSEL) or {}
    S = rj(SEL) or {}
    out = []
    for pk, name, key, ja in MODELS:
        o = V.get(pk) or {}
        rep = (S.get(f"mrdamper|{pk}|v") or {}).get("report") or {}
        tcond = Path(rep["dirs"][0]).parent.name if rep.get("dirs") else None
        vcond = o.get("report_cond")
        rec = {"pk": pk, "name": name, "key": key, "label": ja, "changed": o.get("changed"), "error": o.get("error")}
        ttag = name
        if pk in TEST_OVERRIDE:
            tcond, ttag = TEST_OVERRIDE[pk]
        for which, cond, tag in (("val", vcond, o.get("closed_tag")), ("test", tcond, ttag)):
            if cond is None:
                rec[which] = None; continue
            rr = runs_of(cond)
            rec[which] = {"cond": cond, "n_params": n_params(cond), "seeds": [s for s, _ in rr],
                          "test_N": [r["test_rmse"] for _, r in rr], "val_N": [r.get("val_rmse") for _, r in rr], "closed": closed_cell(tag)}
        out.append(rec)
    P_ = (rj(PINN) or {}).get("mr") or {}
    if P_.get("report_cond"):
        rr = runs_of(P_["report_cond"])
        out.append({"pk": "pinn_mr", "name": "pinn", "key": "pi_nonneg", "label": "PI 型（重み非負）", "changed": None,
                    "val": {"cond": P_["report_cond"], "n_params": n_params(P_["report_cond"]), "seeds": [s for s, _ in rr],
                            "test_N": [r["test_rmse"] for _, r in rr], "val_N": [r.get("val_rmse") for _, r in rr], "closed": closed_cell("pinn")},
                    "test": None})
    return out


def cmd_tables():
    R = rows()
    ch = [r for r in R if r["pk"] != "pinn_mr" and r["changed"]]
    n13 = sum(1 for r in R if r["pk"] != "pinn_mr" and r.get("val"))
    L = ["# MR ダンパ：検証誤差で選んだ設定とテスト誤差で選んだ設定（自動生成：scripts/e67_valsel_tables.py tables）", "",
         f"2 つの選び方で設定が違うモデル：{len(ch)}/{n13}（{', '.join(r['label'] for r in ch)}）。", "",
         "値は報告の 30 seed（0〜29）の中央値（最小〜最大）[N]。閉ループは seed 0〜9（scripts/e67_mr_closed_table.py と同じ定義：超過・持続・発散は "
         "168 配置のどれかで起きた seed の数，最大比は自由振動の配置の max E_s / E_s(0)，負の仕事は周期定常の行のうち仕事が負の行の数 / 周期定常の行の数）。"
         "選び方：検証の区間 [1600, 2000) の誤差（val_rmse）で E67 の規則のまま選んだもの（論文で報告する設定）と，テスト誤差で選んだもの（選び方への感度を見るための参考。論文の報告値には使っていない。SUBNET だけは L-BFGS を掛けてからテスト誤差で選び直した設定で，全モデルを Adam＋L-BFGS の同じ手順にそろえた）。", "",
         "| モデル | 選び方 | 設定 | パラメータ数 | seed | 試験誤差 [N] | 検証誤差 [N] | 超過 | 持続 | 発散 | 最大比 | 負の仕事 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in R:
        for which, lab in (("val", "検証誤差"), ("test", "テスト誤差")):
            x = r.get(which)
            if not x:
                continue
            c = x["closed"]
            same = which == "test" and r["val"] and r["val"]["cond"] == x["cond"]
            L.append(f"| {r['label'] if which == 'val' else ''} | {lab}{'（同じ）' if same else ''} | {x['cond']} | {x['n_params']} | {len(x['test_N'])} | "
                     f"{mm(x['test_N'])} | {mm(x['val_N'])} | {c.get('n_A', '–')} | {c.get('n_C', '–')} | {c.get('n_div', '–')} | "
                     f"{c.get('ratio_free', '–')} | {c.get('neg_work', '–')} |")
    L.append("")
    errs = [r for r in R if r.get("error")]
    if errs:
        L += ["選び直しで誤りが出たモデル：" + "；".join(f"{r['label']}：{r['error']}" for r in errs), ""]
    txt = "\n".join(L) + "\n"
    (FIN / "mr_valsel_tables.md").write_text(txt)
    (FIN / "mr_valsel_tables.json").write_text(json.dumps({"n_changed": len(ch), "n_models": n13, "rows": R}, ensure_ascii=False, indent=1, default=str))
    print(txt)


def cmd_figdata():
    from e55_fig_export import add, rdp
    R = {r["pk"]: r for r in rows()}
    ts_ = time.strftime("%Y%m%d_%H%M")
    bk = FD / f"before_valsel_{ts_}"
    (bk / "tex").mkdir(parents=True, exist_ok=True)
    for f in ("errors_e67_acc.json", "errors_mr_e67.json", "mr_pred_summary.json"):
        if (FD / f).exists():
            shutil.copy2(FD / f, bk / f)
    for f in sorted(TEX.glob("mr_*.tex")):                         # 前の図 6 の tex は移して残す（鍵が変わる分が古いまま残らないように）
        shutil.move(str(f), str(bk / "tex" / f.name))
    E = rj(FD / "errors_e67_acc.json") or {"bw": {}}
    E["mr"] = {}
    E["_source_mr"] = ("MR：検証誤差で選び直した設定（runs_e67/_mr_valsel/valsel.json の report_cond，scripts/e67_valsel_tables.py figdata，"
                       f"{time.strftime('%Y-%m-%d')}）の報告の run（seed 0〜29）の result.json の test_rmse と val_rmse（N）。pi_nonneg は重みを非負にした PI 型。"
                       f"前の値（テスト誤差で選んだ設定）は {bk.relative_to(ROOT)}/errors_e67_acc.json")
    J = {}
    for pk, name, key, ja in MODELS + [("pinn_mr", "pinn", "pi_nonneg", "PI 型（重み非負）")]:
        r = R.get(pk)
        if not r or not r.get("val"):
            continue
        x = r["val"]
        E["mr"][key] = {"cond": x["cond"], "seeds": x["seeds"], "test_N": x["test_N"], "val_N": x["val_N"]}
        J[ja] = x["test_N"]
    (FD / "errors_e67_acc.json").write_text(json.dumps(E, ensure_ascii=False, indent=1))
    (FD / "errors_mr_e67.json").write_text(json.dumps(J, ensure_ascii=False, indent=1))
    # 図 6
    d = np.load(ROOT / "data/mrdamper/data.npz")
    F = d["F"]; ts = 0.005; t = np.arange(len(F)) * ts
    g = min(GUARANTEED, key=lambda pk: st.median(R[pk]["val"]["test_N"]) if R.get(pk) and R[pk].get("val") else np.inf)
    picks = {"prop": "rema_mr_sq_e001", "subnet": "subnet_mr", "guar": g}
    sources = {}
    for k, pk in picks.items():
        x = R[pk]["val"]
        med = st.median(x["test_N"])
        i = int(np.argmin([abs(v - med) for v in x["test_N"]]))
        sources[k] = (R67 / "mrdamper" / x["cond"] / f"s{x['seeds'][i]}", x["test_N"][i], med, R[pk]["label"])
    sp = sorted(((rj(f).get("test_rmse"), f.parent) for f in (ROOT / "runs/mrdamper/mr_spencer").glob("s*/result.json")), key=lambda z: z[0])
    sp = [z for z in sp if z[0] is not None and np.isfinite(z[0])]
    sources["spencer"] = (sp[len(sp) // 2][1], sp[len(sp) // 2][0], st.median([z[0] for z in sp]), "Spencer（前の run）")
    info = {"_guar_candidates": {pk: st.median(R[pk]["val"]["test_N"]) for pk in GUARANTEED if R.get(pk) and R[pk].get("val")},
            "_backup": str(bk.relative_to(ROOT))}
    for key, (run, err, med, lab) in sources.items():
        yh = np.load(run / "yhat.npy").ravel()
        ty = t[-len(yh):]; Fy = F[-len(yh):]
        w = ty >= 10.0
        with open(TEX / f"mr_pred_{key}.tex", "w") as f:
            j = rdp(ty[w], yh[w], 0.012, 1.0)
            add(f, f"mrP{key}", ty[w][j], yh[w][j], fy="{:.4g}")
        with open(TEX / f"mr_err_{key}.tex", "w") as f:
            e = yh[w] - Fy[w]
            j = rdp(ty[w], e, 0.012, 0.7)
            add(f, f"mrE{key}", ty[w][j], e[j], fy="{:.4g}")
        z = (ty >= 13.0) & (ty < 14.0)
        with open(TEX / f"mr_zoom_{key}.tex", "w") as f:
            add(f, f"mrZ{key}", ty[z], yh[z], fx="{:.3f}", fy="{:.4g}")
        info[key] = {"model": lab, "run": str(Path(run).relative_to(ROOT)), "test_rmse": err, "median": med,
                     "rmse_check_last1499": float(np.sqrt(np.mean((yh[-1499:] - Fy[-1499:]) ** 2))), "n_yhat": int(len(yh))}
        print(key, info[key])
    w = t >= 10.0
    j = rdp(t[w], F[w], 0.012, 1.0)
    with open(TEX / "mr_pred_true.tex", "w") as f:
        add(f, "mrPtrue", t[w][j], F[w][j], fy="{:.4g}")
    z = (t >= 13.0) & (t < 14.0)
    with open(TEX / "mr_zoom_true.tex", "w") as f:
        add(f, "mrZtrue", t[z], F[z], fx="{:.3f}", fy="{:.4g}")
    (FD / "mr_pred_summary.json").write_text(json.dumps(info, ensure_ascii=False, indent=1))
    print("前のものは", bk)


if __name__ == "__main__":
    {"tables": cmd_tables, "figdata": cmd_figdata}[sys.argv[1]]()
