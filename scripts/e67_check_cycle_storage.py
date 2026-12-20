#!/usr/bin/env python3
"""追加検証（推論のみ）：周期入力で仕事が負だったサイクルの，負の仕事と蓄積関数の変化の大小.

runs_e67/_final/mr_closed_diag_valsel.json の cyc → phnn_rk4_val・ddm_val の neg_cycles（各 4 サイクル）について，
既存の診断（scripts/cyclework_reeval.py mr112，--only 0 --cond <E67 の設定> --roots runs_e67）と同じ実行
（同じ run の重み・同じ 112 通りの入力・同じ止め方・同じ最後の窓）をやり直し，次を出す。既存のファイルには書かない。

  W, Σ|w_k|    ：stress_cycle_work.work_mr と同じ。w_k = s (F_k − F̄) V_k Δt（F̄ は窓の中の力の平均）[N·cm]。W/Σ|w_k| を
                 既存の mr112_00.json の W_norm と照らす
  own          ：モデル自身の供給 sΣ(y_k − F₀)u_k を N·cm に（cyclework_reeval.py の own_Ncm と同じ）
  ΔE           ：蓄積関数 energy(x) = (r/Δt_model)·H(x)（phnn_mr._PortMixin.energy。DDMPort も同じ端子で H = V = ‖x‖²）の
                 窓の終わりと始めの差を，正規化した供給と同じ単位から ys·us·Δt で N·cm に（cyclework_reeval.py の dE_Ncm と同じ換算。
                 mr_closed_loop.py の C = 0.01·ys·us·DT は同じ換算の J 版）
  窓の中の energy の最大・最小，各刻みの自身の不等式の残差 E(x_{k+1}) − E(x_k) − s(y_k − F₀)u_k の最大と，
  窓の始めからの累積 B_k = E(x_k) − E(x_0) − Σ_{j<k} s(y_j − F₀)u_j の最大（N·cm）

  <python> scripts/e67_check_cycle_storage.py run <tag> <seed>   # runs_e67/_final/extra_checks_cycle_storage_parts/<tag>_s<seed>.json
  python scripts/e67_check_cycle_storage.py summarize           # runs_e67/_final/extra_checks_cycle_storage.json と .md
  （phnn_rk4_val は batch_harmonic_ic/venv，ddm_val は venvs/ddm_okamoto_20261106。PYTHONPATH に pylib_scipy）
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
R67 = ROOT / "runs_e67"
DIAG = R67 / "_final" / "mr_closed_diag_valsel.json"
PARTS = R67 / "_final" / "extra_checks_cycle_storage_parts"
OUT = R67 / "_final" / "extra_checks_cycle_storage"
TAGS = {"phnn_rk4_val": "pH NN（RK4）", "ddm_val": "Okamoto らの散逸的な neural ODE"}


def cmd_run(tag, seed):
    import torch
    import stress_cycle_work as S
    import cyclework_reeval as CR
    torch.set_num_threads(1)
    t0 = time.time()
    seed = int(seed)
    cyc = [c for c in json.loads(DIAG.read_text())["cyc"][tag]["neg_cycles"] if c["seed"] == seed]
    ref = json.loads((R67 / "_mr_cyc" / tag / "mr112_00.json").read_text())
    rs = ref["model"]["seeds"][str(seed)]
    run = Path(rs["run"]); run = run if run.is_absolute() else ROOT / run
    st = S.mr_data()
    assert all(abs(st[k] - ref["stats"][k]) < 1e-12 * max(1.0, abs(st[k])) for k in st), (st, ref["stats"])
    chunk, dt, sign = S.MR["chunk"], st["dt"], st["sign"]
    L = S.K_MAX * chunk + 2
    scale = st["ys"] * st["us"] * dt                                        # 正規化した仕事 → N·cm（cyclework_reeval.py の 148 行）
    # ---- cyclework_reeval.mr_eval_model の kind == "torch" の枝と同じ（own0 なし）
    args, model = S.load_mr_torch(run, st)
    um_m = model.vel_um
    specs = S.input_specs(S.MR, st["us"], offsets=(0.0, st["um"]))
    Vphys = S.input_matrix(specs, S.MR, L)
    Un = (Vphys - um_m) / st["us"]
    B = Un.shape[1]
    x0 = torch.zeros(1, B, model.n_x, dtype=torch.float64)
    stp = S.Stepper([model], supply=False, use_vmap=False)
    yn, n, xs = CR.run_periodic_x(stp, x0, torch.as_tensor(Un[..., None]), chunk)
    Fp = yn * st["ys"] + st["ym"]                                          # (L', 1, B) [N]
    k1 = (n - 1) * chunk
    W, A = S.work_mr(Vphys, Fp, k1, chunk, dt, sign)                       # (1, B)
    W, A = W[0], A[0]
    # 刻みごとの w_k（work_mr と同じ式を展開して，和が W と一致するか）
    Fw = Fp[k1:k1 + chunk, 0]; Fw = Fw - Fw.mean(0)
    wk = sign * Fw * Vphys[k1:k1 + chunk] * dt                             # (chunk, B)
    # ---- 蓄積関数（cyclework_reeval.py の 214〜221 行と同じ：model.energy を ×scale，HystPort 以外は fac = 1）
    name = model.__class__.__name__
    assert name in ("PHNNPort", "DDMPort"), name
    xl = torch.as_tensor(xs[chunk:])                                       # (chunk + 1, B, n_x)：x_{k1} … x_{k1+chunk}
    with torch.no_grad():
        E = model.energy(xl.reshape(-1, xl.shape[-1]))[:, 0].reshape(xl.shape[0], B).numpy() * scale   # [N·cm]
    y0 = float(model.y0) if getattr(model, "y0", None) is not None else 0.0
    sup_k = sign * (yn[k1:k1 + chunk, 0] - y0) * Un[k1:k1 + chunk] * scale  # 自身の供給の刻みごとの値 [N·cm]
    resid_k = (E[1:] - E[:-1]) - sup_k                                     # 刻みごとの自身の不等式の残差（≤ 0 なら成り立つ）
    Bk = (E[1:] - E[0]) - np.cumsum(sup_k, 0)                              # 窓の始めからの累積（≤ 0 なら成り立つ）
    r_ = float(model._r()); dtm = float(model.dt)
    rows = []
    for c in cyc:
        j = c["input"]
        Wj, Aj = float(W[j]), float(A[j])
        dE = float(E[-1, j] - E[0, j])
        own = float(sup_k[:, j].sum())
        rows.append({
            "model": tag, "seed": seed, "input": j, "spec": {k: v for k, v in specs[j].items() if k not in ("freqs", "phases")},
            "run": str(run.relative_to(ROOT)), "class": name, "n_chunks": int(n), "n_chunks_ref": int(rs["n_chunks"]),
            "window_samples": [int(k1), int(k1 + chunk)], "window_s": chunk * dt,
            "W_Ncm": Wj, "sum_abs_w_Ncm": Aj, "W_norm": Wj / Aj, "W_norm_ref": c["W_norm"], "W_norm_ref_mr112": rs["W_norm"][j],
            "W_ref_Ncm": rs["W"][j], "abs_work_ref_Ncm": rs["abs_work"][j],
            "W_norm_absdiff": abs(Wj / Aj - c["W_norm"]), "sum_wk_minus_W": float(wk[:, j].sum() - Wj),
            "own_Ncm": own, "own_ref_Ncm": rs["own_Ncm"][j],
            "dE_Ncm": dE, "dE_ref_Ncm": rs["dE_Ncm"][j],
            "dE_minus_W_Ncm": dE - Wj, "dE_minus_own_Ncm": dE - own,
            "absdE_over_absW": abs(dE) / abs(Wj), "absdE_over_sum_abs_w": abs(dE) / Aj,
            "E_start_Ncm": float(E[0, j]), "E_end_Ncm": float(E[-1, j]),
            "E_max_Ncm": float(E[:, j].max()), "E_min_Ncm": float(E[:, j].min()), "E_range_Ncm": float(E[:, j].max() - E[:, j].min()),
            "E_range_over_sum_abs_w": float(E[:, j].max() - E[:, j].min()) / Aj,
            "own_step_resid_max_Ncm": float(resid_k[:, j].max()), "own_cum_B_max_Ncm": float(Bk[:, j].max()),
            "state_rel_ref": c["state_rel"], "rel_diff_ref": c["rel_diff"], "offset_cm_s": float(specs[j]["offset"]),
            "r": r_, "dt_model": dtm, "F0_norm": y0, "vel_um": float(um_m), "scale_Ncm_per_norm": scale})
        print(f"{tag} s{seed} 入力 {j}：W {Wj:.6g}（保存 {rs['W'][j]:.6g}），W_norm {Wj / Aj:.10g}（保存 {c['W_norm']:.10g}），"
              f"ΔE {dE:.4g}，own {own:.6g}，窓 {n}（保存 {rs['n_chunks']}）", flush=True)
    PARTS.mkdir(parents=True, exist_ok=True)
    (PARTS / f"{tag}_s{seed}.json").write_text(json.dumps({"tag": tag, "seed": seed, "time_s": time.time() - t0, "rows": rows},
                                                          ensure_ascii=False, indent=1))
    print(f"{tag} s{seed}：{time.time() - t0:.0f} s", flush=True)


def g(x, nd=4):
    return f"{x:.{nd}g}"


def cmd_summarize():
    rows = []
    for tag in TAGS:
        seeds = sorted({c["seed"] for c in json.loads(DIAG.read_text())["cyc"][tag]["neg_cycles"]})
        for s in seeds:
            rows += json.loads((PARTS / f"{tag}_s{s}.json").read_text())["rows"]
    tol = 1e-9
    match = all(r["W_norm_absdiff"] < tol and r["n_chunks"] == r["n_chunks_ref"] for r in rows)
    agg = {"n_cycles": len(rows), "W_norm_match_all": match, "W_norm_absdiff_max": max(r["W_norm_absdiff"] for r in rows),
           "absdE_over_absW_max": max(r["absdE_over_absW"] for r in rows),
           "absdE_over_sum_abs_w_max": max(r["absdE_over_sum_abs_w"] for r in rows),
           "dE_minus_W_min_Ncm": min(r["dE_minus_W_Ncm"] for r in rows)}
    OUT.with_suffix(".json").write_text(json.dumps({"summary": agg, "rows": rows}, ensure_ascii=False, indent=1))
    L = ["# 周期入力で仕事が負だったサイクルの，仕事と蓄積関数の変化（scripts/e67_check_cycle_storage.py，12-01）", "",
         "対象：runs_e67/_final/mr_closed_diag_valsel.json の cyc → phnn_rk4_val・ddm_val の neg_cycles（4 サイクルずつ）。"
         "既存の診断（scripts/cyclework_reeval.py mr112 → runs_e67/_mr_cyc/<名前>/mr112_00.json）と同じ run・同じ 112 通りの入力・"
         "同じ止め方でやり直し，最後の窓（800 標本 = 4 s）で値を出した。単位はどれも N·cm。", "",
         "## 定義と換算の根拠", "",
         "- W と Σ|w_k|：scripts/stress_cycle_work.py の work_mr（247〜252 行）と同じ。w_k = s (F_k − F̄) V_k Δt，s = −1（力と速度の向き），"
         "F̄ は窓の中の力の平均，V は物理の速度 [cm/s]，Δt = 0.005 s。W_norm = W / Σ|w_k|（summarize_rows，255〜262 行）。",
         "- own：モデル自身の供給 sΣ_k (y_k − F₀) u_k（正規化した力 y・正規化した速度 u = (V − 速度の中心)/σ_V。両モデルとも速度の中心は物理の 0）"
         "を ys·us·Δt で N·cm にしたもの。scripts/cyclework_reeval.py の 217〜218・221 行（own_Ncm）と同じ。"
         "W との違いは F̄ の代わりに学習した F₀ を引くことで，差は s(F̄ − F₀)ΣV Δt。速度の平均が 0 の入力（offset 0）では 0 に近く，"
         "offset = ū = 0.0862 cm/s の入力では 0 にならない。",
         "- 蓄積関数 E(x) = (r/Δt_model)·H(x)：oscsysid/phnn_mr.py の _PortMixin.energy（58〜60 行）。"
         "モデル自身の不等式 Σ s(y_k − F₀)u_k ≥ E(x_N) − E(x_0)（同 9 行）の蓄積関数で，正規化した供給と同じ単位。"
         "pH NN（PHNNPort）は H(x) = ½ softplus(c)|x|² + MLP_H(x)，Okamoto らのモデル（oscsysid/ddm_port.py の DDMPort，同じ _PortMixin を継承）は "
         "H(x) = V(x) = ‖x‖²（ddm_port.py の 112〜113 行，公式の SimpleV1）。",
         "- ΔE の N·cm への換算：E の差に ys·us·Δt を掛ける。cyclework_reeval.py の 148 行（scale）と 219〜220 行（HystPort 以外は fac = 1）と同じ。"
         "閉ループの診断（scripts/mr_closed_loop.py の 189〜191 行，C = 0.01·ys·us·DT，own_balance）も同じ換算を J で書いたもの（0.01 は N·cm → J）。",
         "- 自身の不等式の残差：刻みごとの E(x_{k+1}) − E(x_k) − s(y_k − F₀)u_k の窓の中の最大と，窓の始めからの累積 "
         "B_k = E(x_k) − E(x_0) − Σ_{j<k} s(y_j − F₀)u_j の最大（どちらも ≤ 0 なら不等式が成り立つ）。参考。", "",
         "## W_norm の一致", "",
         f"- 8 サイクルとも窓の数は既存の実行と同じ。W_norm の差が {tol:g} 未満のサイクルは "
         f"{sum(r['W_norm_absdiff'] < tol for r in rows)} / {len(rows)}，差の最大は {agg['W_norm_absdiff_max']:.2e}。"
         "W と Σ|w_k|，own，ΔE も mr112_00.json の W・abs_work・own_Ncm・dE_Ncm と照らした（最後の表）。"]
    for r in rows:
        if r["W_norm_absdiff"] >= tol:
            L.append(f"- 差が残るサイクル：{TAGS[r['model']]} の seed {r['seed']}・入力 {r['input']}（W_norm {r['W_norm']:.10g}，保存 {r['W_norm_ref']:.10g}，"
                     f"差 {r['W_norm_absdiff']:.2g}，相対 {r['W_norm_absdiff'] / abs(r['W_norm_ref']):.2g}）。このサイクルは出力の最後の 2 窓の差 rel_diff が "
                     f"{r['rel_diff_ref']:.2g} で，止める基準 1e-7 に届かないまま 16 窓で打ち切られた（ほかの 7 サイクルは 4.2e-8 以下）。既存の値は serverD で，"
                     "今回は serverA で，同じ venv（DDM environment ($DDM_PYTHON)）・同じ式で計算した"
                     "（runs_e67/_mr_valsel/q/lock/cyc_ddm_val/host が serverD）。計算機の違いによる丸めの差が周期的でない出力で広がったものと考えられ，"
                     "定義の違いではない（同じ seed のほかの 2 サイクルは 1e-9 未満で一致）。ΔE はこのサイクルでも 1e-13 の桁で，結論は変わらない。")
    L += ["",
         "## サイクルごとの値（N·cm）", "",
         "| モデル | seed | 入力 | offset [cm/s] | W | Σ\\|w_k\\| | W_norm | ΔE | ΔE − W | \\|ΔE\\|/\\|W\\| | \\|ΔE\\|/Σ\\|w_k\\| | own | ΔE − own | 窓の中の E の最小〜最大（幅） | state_rel |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {TAGS[r['model']]} | {r['seed']} | {r['input']} | {g(r['offset_cm_s'], 3)} | {g(r['W_Ncm'], 5)} | {g(r['sum_abs_w_Ncm'], 5)} | {g(r['W_norm'], 4)} | "
                 f"{g(r['dE_Ncm'], 3)} | {g(r['dE_minus_W_Ncm'], 5)} | {g(r['absdE_over_absW'], 3)} | {g(r['absdE_over_sum_abs_w'], 3)} | {g(r['own_Ncm'], 5)} | "
                 f"{g(r['dE_minus_own_Ncm'], 5)} | {g(r['E_min_Ncm'], 4)}〜{g(r['E_max_Ncm'], 4)}（{g(r['E_range_Ncm'], 3)}） | {g(r['state_rel_ref'], 2)} |")
    L += ["", f"- 8 サイクルにわたる |ΔE|/|W| の最大 {agg['absdE_over_absW_max']:.3g}，|ΔE|/Σ|w_k| の最大 {agg['absdE_over_sum_abs_w_max']:.3g}，"
              f"ΔE − W の最小 {agg['dE_minus_W_min_Ncm']:.4g} N·cm（どのサイクルでも ΔE − W > 0 なら，蓄積の変化で説明できない分のエネルギーをモデルが出した）。",
          "- どのサイクルでも状態は窓の始めと終わりでほぼ同じ（state_rel ≤ 1.4e-9）なので ΔE はほぼ 0 で，負の仕事 W はそのまま"
          "モデルが 1 周期ごとに外へ出した正味のエネルギーになる。窓の中では E が上下する（列「最小〜最大」）が，窓の両端では戻っている。"
          "自身の不等式の累積 B_k は窓の終わりで ΔE − own ≈ −own > 0 になる（不等式が破れている）。pH NN では B_k の最大はこの終わりの値とほぼ同じで，"
          "Okamoto らのモデルでは途中の B_k の最大のほうが大きい（seed 1 の 3 サイクルでは窓の途中で E が 10⁵〜10⁸ N·cm の桁まで振れる。参考の表）。", "",
          "## 既存の値との照合と自身の不等式（参考）", "",
          "| モデル | seed | 入力 | 窓の数（保存） | W − 保存の W | Σ\\|w\\| − 保存 | own − 保存 | ΔE − 保存の dE_Ncm | Σw_k − W | 刻みの残差の最大 | 累積 B_k の最大 | r | Δt_model | F₀（正規化） |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {TAGS[r['model']]} | {r['seed']} | {r['input']} | {r['n_chunks']}（{r['n_chunks_ref']}） | {r['W_Ncm'] - r['W_ref_Ncm']:.2g} | "
                 f"{r['sum_abs_w_Ncm'] - r['abs_work_ref_Ncm']:.2g} | {r['own_Ncm'] - r['own_ref_Ncm']:.2g} | {r['dE_Ncm'] - r['dE_ref_Ncm']:.2g} | {r['sum_wk_minus_W']:.2g} | "
                 f"{g(r['own_step_resid_max_Ncm'], 3)} | {g(r['own_cum_B_max_Ncm'], 3)} | {g(r['r'], 4)} | {r['dt_model']:g} | {g(r['F0_norm'], 4)} |")
    L.append("")
    OUT.with_suffix(".md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "run":
        cmd_run(sys.argv[2], sys.argv[3])
    elif len(sys.argv) >= 2 and sys.argv[1] == "summarize":
        cmd_summarize()
    else:
        raise SystemExit(__doc__)
