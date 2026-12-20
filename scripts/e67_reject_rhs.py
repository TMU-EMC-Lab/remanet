#!/usr/bin/env python3
"""E67：主の RemaNet（仕上げの後，seed 0〜9）で，中心の段階の棄却（energy_fix で被開平数 rhs = p² − 2(ΔV + W) が 1e-30 未満のとき
小刻みの動きを捨てる。oscsysid/models.py の PHHyst._core）が，rhs が丸めの大きさのときだけ起きるのか，動いている最中に意味のある
大きさで負になることがあるのかを確かめる（11-29 夜，本文の「棄却は根号内の値が丸めで負になった場合のみ」の確かめ直し。評価だけ）.

試験（原稿と同じ台本をそのまま呼ぶ。計算は変えない）：
  multisine  Bouc–Wen のベンチマークの主の RemaNet。scripts/eval_lit.py の free_run（静止から試験の入力を 2 周期）
  sinesweep  同じ run。eval_lit.py の free_run（静止から全長）
  pulse      記憶の系の主の RemaNet。scripts/e58_eval_rest.py の evaluate（単独の負荷パルス，2 振幅，落ち着かせる区間を含む。
             保持の延長は回さない。結果は新しい置き場の tmp/ に書き，既存の結果には触らない）
記録のしかた：PHHyst._core の写し（inspect で元の文を取り，`ok = rhs >= 1e-30` の次に記録の 1 行を差し込む）に差し替える。
  記録するのは小刻みごとの rhs，|p|（小刻みの始めの運動量，正規化），ΔV，W = (f̄ − Bu)·Δq（中核で運動量にかかる力の仕事），
  ΔS = Σ_j (S_j(z') − S_j(z))，D = f̄·Δq − ΔS（散逸），桁の目安 scale = max(p², 2|ΔV|, 2|W|)。
  python scripts/e67_reject_rhs.py run --seed s0 [--out runs_e67/_reject_rhs]
  python scripts/e67_reject_rhs.py summarize [--out runs_e67/_reject_rhs]   # runs_e67/_final/reject_rhs.md と .json にも書く
"""
from __future__ import annotations

import argparse
import inspect
import json
import shutil
import sys
import textwrap
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT))
import oscsysid.models as M  # noqa: E402

BENCH = ("boucwen_v1_1p", "phhyst_n_path-2_dg_iters-2_energy_fix-True_sym-True_input_interp-quadratic_relax-path_g_max-10_switch-sq_"
         "switch_eps-0.01_n_hyst-1_width-8_lr3e-03_E67cont_lbfgs")
MEMC = ("boucwen_mem_v1", "phhyst_n_path-2_dg_iters-2_energy_fix-True_sym-True_input_interp-quadratic_relax-path_g_max-100_switch-sq_"
        "switch_eps-0.01_n_hyst-1_width-16_lr3e-03_E67cont_lbfgs")
ROUND = 1e-12                                                    # 丸めの大きさの目安（正規化した rhs の絶対値）


class Acc:
    def __init__(self):
        self.n_sub = 0; self.n_rej = 0; self.rhs_min = np.inf; self.p2_sum = 0.0; self.n_neg = 0
        self.rec = []                                            # 棄却した小刻み：(rhs, |p|, ΔV, W, ΔS, D, scale)

    def summary(self):
        R = np.concatenate(self.rec, 0) if self.rec else np.zeros((0, 7))
        d = {"n_sub": self.n_sub, "n_rej": self.n_rej, "rej_frac": self.n_rej / max(self.n_sub, 1),
             "rhs_min_all": float(self.rhs_min), "n_rhs_neg_all": self.n_neg, "p_rms_all": float(np.sqrt(self.p2_sum / max(self.n_sub, 1)))}
        if len(R):
            rhs, pa, dV, W, dS, D, sc = R.T
            i = int(np.argmin(rhs))
            d.update(rej_rhs_min=float(rhs.min()), rej_rhs_max=float(rhs.max()), rej_abs_rhs_max=float(np.abs(rhs).max()),
                     rej_n_abs_lt_round=int((np.abs(rhs) < ROUND).sum()), rej_n_rhs_lt_minus_round=int((rhs < -ROUND).sum()),
                     rej_rel_max=float((np.abs(rhs) / np.maximum(sc, 1e-300)).max()),
                     rej_p_max=float(pa.max()), rej_p_median=float(np.median(pa)), rej_D_max=float(np.abs(D).max()),
                     at_min={"rhs": float(rhs[i]), "p_abs": float(pa[i]), "dV": float(dV[i]), "W": float(W[i]), "dS": float(dS[i]),
                             "D": float(D[i]), "scale": float(sc[i]), "rel": float(abs(rhs[i]) / max(sc[i], 1e-300))})
        return d


ACC: Acc | None = None


def install():
    src = textwrap.dedent(inspect.getsource(M.PHHyst._core))
    key = "ok = rhs >= 1e-30"
    assert src.count(key) == 1
    lines = src.splitlines()
    i = next(k for k, ln in enumerate(lines) if key in ln)
    ind = lines[i][:len(lines[i]) - len(lines[i].lstrip())]
    lines.insert(i + 1, ind + "_RHS_HOOK(self, ok, rhs, p, dV_fin, fe, dq, z, z1, Bu)")
    g = dict(M.__dict__)

    def hook(self, ok, rhs, p, dV, fe, dq, z, z1, Bu):
        if ACC is None:
            return
        with torch.no_grad():
            r = rhs.reshape(-1).double(); n = r.numel()
            ACC.n_sub += n; ACC.n_rej += int((~ok).sum()); ACC.rhs_min = min(ACC.rhs_min, float(r.min()))
            ACC.n_neg += int((r < 0).sum()); ACC.p2_sum += float((p.double() ** 2).sum())
            bad = (~ok).reshape(-1)
            if bool(bad.any()):
                fb = fe if Bu is None else fe + Bu
                dS = ((self.storage_dd(z, z1) * (z1 - z)).sum(1, keepdim=True) if self.m else torch.zeros_like(p))
                W = fe * dq; D = fb * dq - dS; dVd = dV.to(p.dtype)
                sc = torch.maximum(torch.maximum(p**2, 2 * dVd.abs()), 2 * W.abs())
                cols = [rhs, p.abs(), dVd, W, dS, D, sc]
                ACC.rec.append(torch.cat([c.reshape(-1, 1).double() for c in cols], 1)[bad].numpy())
    g["_RHS_HOOK"] = hook
    exec(compile("\n".join(lines) + "\n", "<PHHyst._core（rhs を記録する写し）>", "exec"), g)
    M.PHHyst._core = g["_core"]


def cmd_run(a):
    global ACC
    torch.set_num_threads(1)
    install()
    from eval_hyst import load_run
    import eval_lit as EL
    import e58_eval_rest as ER
    out = ROOT / a.out; out.mkdir(parents=True, exist_ok=True)
    res = {"seed": a.seed, "bench_run": f"runs_e67/{BENCH[0]}/{BENCH[1]}/{a.seed}", "mem_run": f"runs_e67/{MEMC[0]}/{MEMC[1]}/{a.seed}",
           "round": ROUND}
    t0 = time.time()
    run = ROOT / "runs_e67" / BENCH[0] / BENCH[1] / a.seed
    args, cfg, ds, norm, model, enc = load_run(run)
    res["substeps_bench"] = int(model.substeps)
    lit = json.loads((run / "eval_lit.json").read_text())
    u, y = ds["test_interp"]["u"][0], ds["test_interp"]["y"][0, :, 0]
    ACC = Acc()
    yh = EL.free_run(model, enc, norm, args["n_lag"], np.concatenate([u, u]))[len(u):]
    res["multisine"] = ACC.summary()
    res["multisine"]["rmse_check"] = [float(np.sqrt(np.mean((yh - y) ** 2))), lit["multisine_rmse"]]
    u, y = ds["test_sinesweep"]["u"][0], ds["test_sinesweep"]["y"][0, :, 0]
    ACC = Acc()
    yh = EL.free_run(model, enc, norm, args["n_lag"], u)[EL.SKIP_SWEEP:]
    res["sinesweep"] = ACC.summary()
    res["sinesweep"]["rmse_check"] = [float(np.sqrt(np.mean((yh - y[EL.SKIP_SWEEP:]) ** 2))), lit["sinesweep_rmse"]]
    run = ROOT / "runs_e67" / MEMC[0] / MEMC[1] / a.seed
    res["substeps_mem"] = int(load_run(run)[4].substeps)
    tmp = out / "tmp" / a.seed
    tmp.mkdir(parents=True, exist_ok=True)
    ACC = Acc()
    ER.evaluate(run, out_dir=str(tmp / "e58"), ref_dir=str(ROOT / "runs/_e58_ref"), force=True, holds=())
    res["pulse"] = ACC.summary()
    rows = json.loads(next((tmp / "e58").rglob("e58_rest.json")).read_text())["rows"]
    base = ROOT / "runs_e67" / "_rest" / MEMC[0] / MEMC[1] / a.seed / "e58_rest.json"
    res["pulse"]["ratio_check"] = [[r["residual_ratio"] for r in rows],
                                   [r["residual_ratio"] for r in json.loads(base.read_text())["rows"]] if base.exists() else None]
    ACC = None
    shutil.rmtree(tmp)
    res["time_s"] = time.time() - t0
    (out / f"rhs_{a.seed}.json").write_text(json.dumps(res, indent=1))
    print(a.seed, "済み", round(res["time_s"]), "s", flush=True)


def cmd_summarize(a):
    out = ROOT / a.out
    fs = sorted(out.glob("rhs_s*.json"), key=lambda f: int(f.stem.split("_s")[1]))
    J = [json.loads(f.read_text()) for f in fs]
    labs = (("multisine", "マルチサイン（ベンチマーク，静止から 2 周期）"), ("sinesweep", "スイープ正弦波（ベンチマーク，静止から）"),
            ("pulse", "記憶の系の負荷パルス（単独，2 振幅，落ち着かせる区間を含む）"))
    L = ["# 主の RemaNet（仕上げの後）の中心の段階の棄却と被開平数（自動生成：scripts/e67_reject_rhs.py summarize）", "",
         f"seed {len(J)} 本（{', '.join(j['seed'] for j in J)}）。被開平数 rhs = p² − 2(ΔV + W) は正規化した単位（p は正規化した運動量）。"
         f"棄却は rhs < 1e-30 の小刻み。丸めの目安は |rhs| < {ROUND:g}。相対の大きさは |rhs| / max(p², 2|ΔV|, 2|W|)。"
         "D は小刻みの散逸 f̄·Δq − ΔS（正規化）。小刻みは行（並べて回した試験）ごとに数える。", "",
         "| 試験 | 小刻みの数（10 seed の計） | 棄却の数 | 割合 | 棄却があった seed | 棄却の rhs の最小 | 棄却のうち |rhs| < 1e-12 | 棄却のうち rhs < −1e-12 | 相対の大きさの最大 | 棄却のときの |p| の最大 | 棄却のときの |D| の最大 | 試験全体の |p| の RMS（中央値） |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    S = {}
    for key, lab in labs:
        xs = [j[key] for j in J if key in j]
        if not xs:
            continue
        nsub = sum(x["n_sub"] for x in xs); nrej = sum(x["n_rej"] for x in xs)
        rj = [x for x in xs if x["n_rej"]]
        d = {"n_sub": nsub, "n_rej": nrej, "rej_frac": nrej / max(nsub, 1), "n_seed_rej": len(rj),
             "rej_rhs_min": min((x["rej_rhs_min"] for x in rj), default=None),
             "rej_n_abs_lt_round": sum(x.get("rej_n_abs_lt_round", 0) for x in rj),
             "rej_n_rhs_lt_minus_round": sum(x.get("rej_n_rhs_lt_minus_round", 0) for x in rj),
             "rej_rel_max": max((x["rej_rel_max"] for x in rj), default=None),
             "rej_p_max": max((x["rej_p_max"] for x in rj), default=None), "rej_D_max": max((x["rej_D_max"] for x in rj), default=None),
             "p_rms_median": float(np.median([x["p_rms_all"] for x in xs])),
             "rhs_min_all": min(x["rhs_min_all"] for x in xs), "n_rhs_neg_all": sum(x["n_rhs_neg_all"] for x in xs)}
        S[key] = d
        f = lambda v, s=".2g": "—" if v is None else format(v, s)   # noqa: E731
        L.append(f"| {lab} | {nsub} | {nrej} | {d['rej_frac']:.2g} | {len(rj)}/{len(xs)} | {f(d['rej_rhs_min'])} | {d['rej_n_abs_lt_round']} | "
                 f"{d['rej_n_rhs_lt_minus_round']} | {f(d['rej_rel_max'])} | {f(d['rej_p_max'])} | {f(d['rej_D_max'])} | {d['p_rms_median']:.2g} |")
    L += ["", "seed ごと（棄却の数 / 小刻みの数，棄却の rhs の最小と，そのときの |p|・D・ΔV・W・相対の大きさ）：", ""]
    for j in J:
        parts = []
        for key, _ in labs:
            x = j.get(key)
            if not x:
                continue
            s = f"{key} {x['n_rej']}/{x['n_sub']}"
            if x["n_rej"]:
                m = x["at_min"]
                s += (f"（rhs の最小 {m['rhs']:.2g}，|p| {m['p_abs']:.2g}，D {m['D']:.2g}，ΔV {m['dV']:.2g}，W {m['W']:.2g}，相対 {m['rel']:.2g}；"
                      f"棄却の |p| の最大 {x['rej_p_max']:.2g}，|rhs| の最大 {x['rej_abs_rhs_max']:.2g}）")
            parts.append(s)
        L.append(f"- {j['seed']}：" + "；".join(parts))
    chk = []
    for j in J:
        for key in ("multisine", "sinesweep"):
            a_, b_ = j[key]["rmse_check"]; chk.append(abs(a_ - b_) / max(abs(b_), 1e-300))
        pr = j["pulse"]["ratio_check"]
        if pr[1]:
            chk += [abs(x - y) / max(abs(y), 1e-300) for x, y in zip(pr[0], pr[1])]
    L += ["", f"確かめ：記録を足した写しで回した誤差（eval_lit.json）と残留変位の比（runs_e67/_rest）の，既存の結果との相対差の最大 {max(chk):.1e}", ""]
    S["check_rel_max"] = max(chk)
    txt = "\n".join(L) + "\n"
    (out / "reject_rhs.md").write_text(txt)
    (out / "reject_rhs.json").write_text(json.dumps({"summary": S, "seeds": J}, indent=1))
    fin = out.parent / "_final"
    if fin.is_dir():
        (fin / "reject_rhs.md").write_text(txt)
        (fin / "reject_rhs.json").write_text(json.dumps({"summary": S, "seeds": J}, indent=1))
    print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "summarize"])
    ap.add_argument("--seed", default="s0")
    ap.add_argument("--out", default="runs_e67/_reject_rhs")
    a = ap.parse_args()
    {"run": cmd_run, "summarize": cmd_summarize}[a.cmd](a)
