#!/usr/bin/env python3
"""E67 の図 S1（fig_errors_acc）と図 6（fig_mr_pred）のデータ（11-29，読むだけ）.

11-13 の資料の作り方（tmp/collect_fig_errors.py，scripts/e55_lab_fig.py の cmd_mr）と同じ値の取り方で，E67 の報告の run から書き出す。
  python scripts/e67_fig_errors_data.py
出力（runs_e67/_final/figdata/）
  errors_e67_acc.json：errors_e58_acc.json と同じ形（"bw"：{キー: {cond, seeds, test_um, val_um}}，"mr"：{キー: {cond, seeds, test_N, val_N}}）。
    Bouc–Wen は boucwen_v1_1p の仕上げのあと（_lbfgs）の eval_lit.json の multisine_rmse（SUBNET は result.json の multisine_rmse）と
    result.json の best_val_rmse を µm に。MR は形 1（検証の区間を残す）の報告の 30 本の result.json の test_rmse と val_rmse。
    E67 はモデルごとに設定が 1 つなので，大きさの違うキー（ren_contract_8 と _16 など）はない。
  errors_mr_e67.json：errors_mr.json と同じ形（日本語の名前：seed ごとの試験誤差 [N]）。gen_fig_errors_acc.py の MR の行の名前に合わせた。
    E67 にない行（「同じ大きさ（幅 10）」の pH NN，同じ大きさの SUBNET）は入れない。物理モデルは学習し直していないので入れない。
  tex/mr_pred_*.tex，tex/mr_err_*.tex，tex/mr_pred_true.tex：e55_lab_fig.py の cmd_mr と同じ書き出し（10 s 以降）。
    tex/mr_zoom_*.tex：図 6 拡大検証用 の 13〜14 s の全標本（今の figures/data/mr_zoom_*.tex と同じ形）。
    seed は試験誤差が 30 本の中央値に最も近いもの。Spencer のモデルは前の run（runs/mrdamper/mr_spencer）のまま。
"""
from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import e67_final_tables as T  # noqa: E402
from e55_fig_export import add, rdp  # noqa: E402

R67 = ROOT / "runs_e67"
OUT = R67 / "_final" / "figdata"; TEX = OUT / "tex"
BWKEY = {"rema_sq_e001": "RemaNet", "phnn": "phnn_rk4", "phnn_dg": "phnn_dg", "ren_c": "ren_contract", "ren_p": "ren_passive", "mlpz": "mlpz",
         "pi": "pi", "preisach": "preisach", "subnet": "subnet", "ssnn": "ssnn", "gru": "gru", "lstm": "lstm", "narx": "narx"}
MRKEY = {"rema_mr_sq_e001": ("RemaNet", "提案"), "phnn_mr": ("phnn_rk4", "pH NN（RK4）"), "phnn_dg_mr": ("phnn_dg", "pH NN（離散勾配）"),
         "ren_p_mr": ("ren_passive", "受動 REN"), "dmlp": ("dmlp", "DMLP（再実装）"),
         "ddm": ("ddm", "散逸的な neural ODE（Okamoto の射影，正則化あり，状態 3，dt 0.3）"),
         "pi_mr": ("pi", "PI 型"), "preisach_mr": ("preisach", "Preisach 型"), "subnet_mr": ("subnet", "SUBNET（既定，3 千反復）"),
         "ssnn_mr": ("ssnn", "状態空間ネットワーク"), "gru_mr": ("gru", "GRU（8）"), "lstm_mr": ("lstm", "LSTM（8）"), "narx_mr": ("narx", "NARX")}
PRED = {"prop": "rema_mr_sq_e001", "subnet": "subnet_mr", "phdg": "phnn_dg_mr"}


def main():
    TEX.mkdir(parents=True, exist_ok=True)
    S = json.loads((R67 / "e67_selection.json").read_text())
    PR = T.pairs()
    out = {"_source": "serverA runs_e67（2026-11-29 に scripts/e67_fig_errors_data.py で集めた）。"
                      "Bouc–Wen：boucwen_v1_1p の報告の run（seed 0〜9）の仕上げのあと（_lbfgs）の eval_lit.json の multisine_rmse（SUBNET は result.json の multisine_rmse）を µm に，"
                      "検証は result.json の best_val_rmse を µm に。MR：形 1 の報告の run（seed 0〜29）の result.json の test_rmse と val_rmse（N）。",
           "bw": {}, "mr": {}}
    for k, key in BWKEY.items():
        lab, base, fin = PR[("boucwen_v1_1p", k)]
        test, val, sd = [], [], []
        for s in T.seeds(fin):
            r = T.rj(s / "result.json")
            if r is None:
                continue
            e = T.rj(s / "eval_lit.json") or r
            test.append(e["multisine_rmse"] * 1e6); val.append(r["best_val_rmse"] * 1e6); sd.append(int(s.name[1:]))
        out["bw"][key] = {"cond": fin.name, "name": lab, "seeds": sd, "test_um": test, "val_um": val}
        print(f"BW {key:14s} n={len(test):2d} test_med={st.median(test):8.3f} val_med={st.median(val):8.4f}  {fin.name}")
    mrj = {}
    for k, (key, ja) in MRKEY.items():
        rep = S[f"mrdamper|{k}|v"]["report"]
        test, val, sd, dirs = [], [], [], []
        for d in rep["dirs"]:
            r = T.rj(ROOT / d / "result.json")
            if r is None or not np.isfinite(r.get("test_rmse", np.nan)):
                continue
            test.append(r["test_rmse"]); val.append(r["val_rmse"]); sd.append(int(Path(d).name[1:])); dirs.append(d)
        out["mr"][key] = {"cond": Path(rep["dirs"][0]).parent.name, "seeds": sd, "test_N": test, "val_N": val}
        mrj[ja] = test
        print(f"MR {key:14s} n={len(test):2d} test_med={st.median(test):8.3f} val_med={st.median(val):8.4f}  {out['mr'][key]['cond']}")
    (OUT / "errors_e67_acc.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    (OUT / "errors_mr_e67.json").write_text(json.dumps(mrj, ensure_ascii=False, indent=1))
    # ---- 図 6：MR の試験区間
    d = np.load(ROOT / "data/mrdamper/data.npz")
    F = d["F"]; ts = 0.005; t = np.arange(len(F)) * ts
    info = {}
    picks = {key: (out["mr"][MRKEY[k][0]], k) for key, k in PRED.items()}
    sources = {}
    for key, (m, k) in picks.items():
        med = st.median(m["test_N"])
        i = int(np.argmin([abs(x - med) for x in m["test_N"]]))
        sources[key] = (ROOT / "runs_e67/mrdamper" / m["cond"] / f"s{m['seeds'][i]}", m["test_N"][i], med)
    sp = sorted(((json.loads(g.read_text()).get("test_rmse"), g.parent) for g in (ROOT / "runs/mrdamper/mr_spencer").glob("s*/result.json")), key=lambda x: x[0])
    sp = [x for x in sp if x[0] is not None and np.isfinite(x[0])]
    sources["spencer"] = (sp[len(sp) // 2][1], sp[len(sp) // 2][0], st.median([x[0] for x in sp]))     # e55_lab_fig と同じ選び方（上側の中央）
    for key, (run, err, med) in sources.items():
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
        z = (ty >= 13.0) & (ty < 14.0)                                  # 図 6 拡大検証用：影をつけた 1 秒（全標本）
        with open(TEX / f"mr_zoom_{key}.tex", "w") as f:
            add(f, f"mrZ{key}", ty[z], yh[z], fx="{:.3f}", fy="{:.4g}")
        info[key] = {"run": str(run.relative_to(ROOT)), "test_rmse": err, "median": med,
                     "rmse_check_last1499": float(np.sqrt(np.mean((yh[-1499:] - Fy[-1499:]) ** 2))), "n_yhat": int(len(yh))}
        print(key, info[key])
    w = t >= 10.0
    j = rdp(t[w], F[w], 0.012, 1.0)
    with open(TEX / "mr_pred_true.tex", "w") as f:
        add(f, "mrPtrue", t[w][j], F[w][j], fy="{:.4g}")
    z = (t >= 13.0) & (t < 14.0)
    with open(TEX / "mr_zoom_true.tex", "w") as f:
        add(f, "mrZtrue", t[z], F[z], fx="{:.3f}", fy="{:.4g}")
    (OUT / "mr_pred_summary.json").write_text(json.dumps(info, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
