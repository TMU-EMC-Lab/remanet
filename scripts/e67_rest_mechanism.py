#!/usr/bin/env python3
"""E67：記憶の系の負荷パルスの試験で，主の RemaNet（仕上げの後，seed 0〜9）が静止の判定を満たしたのが，力のつり合いによる静止か，
中心の段階の棄却（energy_fix で被開平数が負のとき小刻みの動きを捨てる。oscsysid/models.py の PHHyst._core）で止まったものかを確かめる
（評価のみ）.

試験は原稿と同じ台本を，そのまま呼ぶ（中身は変えない。結果は新しい置き場の tmp/ に書き，既存の結果には触らない）：
  単独           scripts/e58_eval_rest.py の evaluate（原稿の 20/20。保持の延長は回さない）
  ポートで接続   scripts/check_port_memory.py の model_trial（原稿の 60/60）
  サンプルで接続 scripts/check_memory_baselines.py の run_one の (2)（原稿の 60/60。(1) の単体の行も参考に出す）
記録のしかた（計算は変えない）：
  PHHyst._core に，棄却の行（ok が偽）を数える 1 行だけを足した写し（inspect で元の関数の文を取り，1 行を差し込む）に差し替える。
  PHHyst.step と check_port_memory.step_port_forced を包み，標本ごとに（入力の状態，出力の状態，その標本の入力，棄却の数）を残す。
  サンプルの接続の不動点反復は同じ入力の状態で step を何度も呼ぶので，同じ状態からの呼び出しは最後の 1 回（採った解）だけを残す。
量（標本の後の状態 x_{k+1} = (q, p, z) で）
  |p|：運動量（正規化）。
  力のつり合いの残差 |V'(q) + Σ_j z_j − F_in|：F_in はモデルにかかる入力の力（正規化）。単独とサンプルの接続は step の次の入力
    u_{k+1} の _force_in（Bu + f0。サンプルの接続ではばねの力の標本値），ポートの接続は b·k2·e（ポートの力。check_port_memory の
    port_half_forced の u = k2·e の静止の値）。物理の単位 [N] にも直す（÷ |b| × σ_u）。
  棄却：その標本の中心の段階（小刻みごと）で棄却された行の数。試験全体（落ち着かせる 2000 標本を含む）と終端の窓（最後の 2048 標本。
    静止の判定に使う窓）。
  python scripts/e67_rest_mechanism.py run --seed s0 [--out runs_e67/_rest_mech]
  python scripts/e67_rest_mechanism.py summarize [--out runs_e67/_rest_mech]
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
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT))
import oscsysid.models as M  # noqa: E402

MEM = "boucwen_mem_v1"
COND = ("phhyst_n_path-2_dg_iters-2_energy_fix-True_sym-True_input_interp-quadratic_relax-path_g_max-100_switch-sq_switch_eps-0.01_"
        "n_hyst-1_width-16_lr3e-03_E67cont_lbfgs")
WIN = 2048


class Rec:
    def __init__(self):
        self.e = []

    def add(self, xin, x1, kind, rej, **kw):
        d = {"x1": x1.detach().clone(), "kind": kind, "rej": rej.clone(), "B": x1.shape[0], **kw}
        if self.e and self.e[-1].get("xin") is xin:              # 同じ状態からの呼び出し（不動点反復）：最後の 1 回だけ残す
            self.e[-1] = d
        else:
            if self.e:
                self.e[-1].pop("xin", None)
            self.e.append(d)
        self.e[-1]["xin"] = xin
        self.e[-1]["link"] = len(self.e) >= 2 and self.e[-2]["x1"].shape == xin.shape and bool(torch.equal(self.e[-2]["x1"], xin))


REC = Rec()


VARIANTS = {"none": None,                                          # 原稿の中心の段階のまま（被開平数 < 1e-30 で棄却）
            "eps0": ("ok = rhs >= 1e-30", "ok = rhs >= 0"),        # 確かめ用：しきい値 ε = 0（負の被開平数だけ棄却）
            "accept": ("ok = rhs >= 1e-30", "ok = torch.ones_like(rhs, dtype=torch.bool)")}   # 確かめ用：棄却しない（|p'| = √max(rhs, 0)）


def install(variant="none"):
    src = textwrap.dedent(inspect.getsource(M.PHHyst._core))
    key = "ok = rhs >= 1e-30"
    assert src.count(key) == 1
    if VARIANTS[variant]:                                           # 確かめ用の写しだけ（原稿の計算は none）
        a, b = VARIANTS[variant]
        src = src.replace(a, b)
        if variant == "accept":
            assert src.count("torch.clamp(rhs, min=1e-30)") == 1
            src = src.replace("torch.clamp(rhs, min=1e-30)", "torch.clamp(rhs, min=0.0)")
        key = b
    lines = src.splitlines()
    i = next(k for k, ln in enumerate(lines) if key in ln)
    ind = lines[i][:len(lines[i]) - len(lines[i].lstrip())]
    lines.insert(i + 1, ind + "_REJ_HOOK(self, ok)")
    g = dict(M.__dict__)

    def hook(self, ok):
        if getattr(self, "_rej", None) is not None and self._rej.shape[0] == ok.shape[0]:
            self._rej += (~ok).reshape(-1).long()
    g["_REJ_HOOK"] = hook
    exec(compile("\n".join(lines) + "\n", "<PHHyst._core（棄却を数える写し）>", "exec"), g)
    M.PHHyst._core = g["_core"]
    orig_step = M.PHHyst.step

    def step(self, x, u, u_next=None, return_supply=False):
        self._rej = torch.zeros(x.shape[0], dtype=torch.long)
        out = orig_step(self, x, u, u_next, return_supply)
        x1 = out[0] if return_supply else out
        un = u_next if (u_next is not None and self.uses_next_input) else u
        REC.add(x, x1, "step", self._rej, fin=self._force_in(un).detach().clone())
        self._rej = None
        return out
    M.PHHyst.step = step
    import check_port_memory as CPM
    orig_port = CPM.step_port_forced

    def port(model, x, e, p2, x2, k2, m2t, b, F, with_iy=False):
        model._rej = torch.zeros(x.shape[0], dtype=torch.long)
        out = orig_port(model, x, e, p2, x2, k2, m2t, b, F, with_iy)
        REC.add(x, out[0], "port", model._rej, fin=(b * k2 * out[1]).detach().clone())
        model._rej = None
        return out
    CPM.step_port_forced = port
    return CPM


def stats(model, ents, us):
    """標本の並び（同じ B）から，終端の窓の |p|・残差の最大，棄却の数（全体と窓）を行ごとに."""
    X = torch.stack([d["x1"] for d in ents])                       # (N, B, n)
    Fi = torch.stack([d["fin"] for d in ents])[..., 0]             # (N, B)
    R = torch.stack([d["rej"] for d in ents])                      # (N, B)
    m = model.m
    q, p, z = X[..., 0], X[..., 1], X[..., 2:2 + m]
    with torch.no_grad():
        g = model._jet(q.reshape(-1, 1))[1].reshape(q.shape)
    res = (g + z.sum(-1) - Fi).abs()
    b = float(model.B.weight[0, 0])
    w = slice(len(ents) - WIN, len(ents))
    return {"n_samples": len(ents), "B": X.shape[1],
            "p_abs_max_win": p[w].abs().amax(0).tolist(), "p_abs_max_all": p.abs().amax(0).tolist(),
            "balance_resid_max_win": res[w].amax(0).tolist(), "balance_resid_max_win_N": (res[w].amax(0) / abs(b) * us).tolist(),
            "zsum_abs_max_win": z[w].sum(-1).abs().amax(0).tolist(), "fin_abs_max_win": Fi[w].abs().amax(0).tolist(),
            "rej_all": R.sum(0).tolist(), "rej_win": R[w].sum(0).tolist(), "link_ok": float(np.mean([bool(d.get("link")) for d in ents[1:]]))}


def segments(ents):
    """B が変わる所で区切る."""
    out, cur = [], []
    for d in ents:
        if cur and d["B"] != cur[-1]["B"]:
            out.append(cur); cur = []
        cur.append(d)
    if cur:
        out.append(cur)
    return out


def cmd_run(a):
    torch.set_num_threads(1)
    CPM = install(a.variant)
    if a.variant != "none":
        return cmd_run_variant(a, CPM)
    import e58_eval_rest as ER
    import check_memory_baselines as CMB
    run = ROOT / "runs_e67" / MEM / COND / a.seed
    out = ROOT / a.out
    tmp = out / "tmp" / a.seed
    tmp.mkdir(parents=True, exist_ok=True)
    res = {"run": str(run.relative_to(ROOT)), "seed": a.seed, "win": WIN}
    from eval_hyst import load_run
    args, cfg, ds, norm, model0, enc = load_run(run)
    us = float(norm.us[0])
    res["sigma_u_N"] = us
    t0 = time.time()
    # (1) 単独（e58_eval_rest）
    REC.e.clear()
    ER.evaluate(run, out_dir=str(tmp / "e58"), ref_dir=str(ROOT / "runs/_e58_ref"), force=True, holds=())
    segs = segments(REC.e)
    test = [d for s in segs for d in s][-ER.N_STEPS:]
    allr = [d for s in segs for d in s]
    model = model_of(run)
    st = stats(model, test, us)
    st["rej_all"] = torch.stack([d["rej"] for d in allr]).sum(0).tolist()
    st["n_samples_all"] = len(allr)
    st["rested_e58"] = [r["rested"] for r in json.loads(next((tmp / "e58").rglob("e58_rest.json")).read_text())["rows"]]
    res["alone"] = st
    # (2) サンプルで接続（check_memory_baselines.run_one。参照解は既存の _memconn の写し）
    REC.e.clear()
    (tmp / "memconn").mkdir(exist_ok=True)
    shutil.copy2(ROOT / "runs_e67/_memconn/reference_baselines.npz", tmp / "memconn" / "reference_baselines.npz")
    CMB.run_one(SimpleNamespace(run=str(run), out=str(tmp / "memconn")))
    segs = segments(REC.e)
    assert [len(s[0]["x1"]) for s in segs][-2:] == [len(CMB.CPM.AMPS), len(CMB.CPM.CONFIGS)], [s[0]["B"] for s in segs]
    j = json.loads((tmp / "memconn" / "runs" / COND / f"{a.seed}.json").read_text())
    st = stats(model, segs[-2], us); st["rej_all"] = (torch.stack([d["rej"] for d in segs[0]]).sum(0).sum() + torch.stack([d["rej"] for d in segs[-2]]).sum(0)).tolist()
    st["rested"] = [bool(CMB.rested(x)) for x in j["alone"]]
    res["alone_memconn"] = st
    st = stats(model, segs[-1], us); st["rej_all"] = (torch.stack([d["rej"] for d in segs[0]]).sum(0).sum() + torch.stack([d["rej"] for d in segs[-1]]).sum(0)).tolist()
    st["rested"] = [bool(CMB.rested(x)) for x in j["coupled"]]
    st["configs"] = [list(c) for c in CMB.CPM.CONFIGS]
    res["sampled"] = st
    # (3) ポートで接続（check_port_memory.model_trial。参照解は既存の _memport の写し）
    REC.e.clear()
    CPM.CONDITION, CPM.ALLOW_RELAX = f"../../runs_e67/{MEM}/{COND}", True
    ref = np.load(ROOT / "runs_e67/_memport" / f"{MEM}__{COND}" / "reference.npz")["reference"]
    design = {"ramp": CPM.RAMP, "hold": CPM.HOLD, "rest": CPM.REST}
    n_steps = 2 * CPM.RAMP + CPM.HOLD + CPM.REST
    result, ys, xs, iys = CPM.model_trial((a.seed, n_steps, CPM.SETTLE, None, design, ref))
    segs = segments(REC.e)
    port = [d for d in REC.e if d["kind"] == "port"]
    st = stats(model, port, us)
    st["rej_all"] = (torch.stack([d["rej"] for d in segs[0]]).sum() + torch.stack([d["rej"] for d in port]).sum(0)).tolist()
    st["rested"] = [x["rest_std_pred_um"] <= max(3 * x["rest_std_true_um"], 1.0) for x in result["rows"]]
    st["configs"] = [list(c) for c in CPM.CONFIGS]
    old = json.loads((ROOT / "runs_e67/_memport" / f"{MEM}__{COND}" / "results.json").read_text())
    oldr = next(r for r in old["runs"] if r["seed"] == a.seed)["rows"]
    st["same_as_existing_residual_ratio"] = max(abs(x["residual_ratio"] - y["residual_ratio"]) for x, y in zip(result["rows"], oldr))
    res["port"] = st
    res["time_s"] = time.time() - t0
    (out / f"mech_{a.seed}.json").write_text(json.dumps(res, indent=1))
    shutil.rmtree(tmp)
    print(a.seed, "済み", round(res["time_s"]), "s", flush=True)


def cmd_run_variant(a, CPM):
    """確かめ用（--variant eps0 / accept）：単独とポートの接続だけを同じ台本で回し，終端の窓の量と，状態の動き
    （窓の q の最大 − 最小，窓の最後と最初の q の差，残留変位の比）を mech_<seed>_<variant>.json に書く。原稿の結果ではない."""
    import e58_eval_rest as ER
    run = ROOT / "runs_e67" / MEM / COND / a.seed
    out = ROOT / a.out
    tmp = out / "tmp" / f"{a.seed}_{a.variant}"
    tmp.mkdir(parents=True, exist_ok=True)
    from eval_hyst import load_run
    args, cfg, ds, norm, model, enc = load_run(run)
    us = float(norm.us[0])
    res = {"run": str(run.relative_to(ROOT)), "seed": a.seed, "variant": a.variant, "core_line": VARIANTS[a.variant], "win": WIN}
    t0 = time.time()

    def qmove(ents):
        X = torch.stack([d["x1"] for d in ents])
        q = X[len(ents) - WIN:, :, 0]
        return {"q_range_win": (q.amax(0) - q.amin(0)).tolist(), "q_end_minus_start_win": (q[-1] - q[0]).tolist()}
    REC.e.clear()
    ER.evaluate(run, out_dir=str(tmp / "e58"), ref_dir=str(ROOT / "runs/_e58_ref"), force=True, holds=())
    test = [d for s in segments(REC.e) for d in s][-ER.N_STEPS:]
    st = stats(model, test, us); st.update(qmove(test))
    rows = json.loads(next((tmp / "e58").rglob("e58_rest.json")).read_text())["rows"]
    st["rested_e58"] = [r["rested"] for r in rows]; st["residual_ratio"] = [r["residual_ratio"] for r in rows]
    st["rest_std_m"] = [r["rest_std"] for r in rows]; st["drift_m"] = [r["drift"] for r in rows]
    res["alone"] = st
    if "port" not in a.parts.split(","):                               # 単独だけ（11-29 夜：seed 1〜9 の棄却しない変種）
        res["time_s"] = time.time() - t0
        (out / f"mech_{a.seed}_{a.variant}.json").write_text(json.dumps(res, indent=1))
        shutil.rmtree(tmp)
        print(a.seed, a.variant, "済み（単独だけ）", round(res["time_s"]), "s", flush=True)
        return
    REC.e.clear()
    CPM.CONDITION, CPM.ALLOW_RELAX = f"../../runs_e67/{MEM}/{COND}", True
    ref = np.load(ROOT / "runs_e67/_memport" / f"{MEM}__{COND}" / "reference.npz")["reference"]
    design = {"ramp": CPM.RAMP, "hold": CPM.HOLD, "rest": CPM.REST}
    result, ys, xs, iys = CPM.model_trial((a.seed, 2 * CPM.RAMP + CPM.HOLD + CPM.REST, CPM.SETTLE, None, design, ref))
    port = [d for d in REC.e if d["kind"] == "port"]
    st = stats(model, port, us); st.update(qmove(port))
    st["rested"] = [x["rest_std_pred_um"] <= max(3 * x["rest_std_true_um"], 1.0) for x in result["rows"]]
    st["residual_ratio"] = [x["residual_ratio"] for x in result["rows"]]
    st["rest_std_pred_um"] = [x["rest_std_pred_um"] for x in result["rows"]]
    st["configs"] = [list(c) for c in CPM.CONFIGS]
    res["port"] = st
    res["time_s"] = time.time() - t0
    (out / f"mech_{a.seed}_{a.variant}.json").write_text(json.dumps(res, indent=1))
    shutil.rmtree(tmp)
    print(a.seed, a.variant, "済み", round(res["time_s"]), "s", flush=True)


def classify(x, n_sub, frac=0.5):
    """行ごとの静止の保ち方：rej（窓の小刻みの半分以上が棄却），bal（窓で棄却 0），mix（その間）."""
    tot = WIN * n_sub
    return ["rej" if r >= frac * tot else "bal" if r == 0 else "mix" for r in x["rej_win"]]


def model_of(run):
    from eval_hyst import load_run
    return load_run(run)[4]


def cmd_summarize(a):
    out = ROOT / a.out
    fs = sorted([f for f in out.glob("mech_s*.json") if f.stem.count("_") == 1], key=lambda f: int(f.stem.split("_s")[1]))
    J = [json.loads(f.read_text()) for f in fs]
    L = ["# 記憶の系の負荷パルスの試験：静止の機構（主の RemaNet，仕上げの後）（自動生成：scripts/e67_rest_mechanism.py summarize）", "",
         f"seed {len(J)} 本。終端の窓は最後の {WIN} 標本（静止の判定の窓）。|p| は正規化した運動量，残差は |V'(q) + Σz − F_in|（正規化と N）。"
         "棄却は中心の段階で小刻みの動きを捨てた行の数（試験全体は落ち着かせる 2000 標本を含む）。", "",
         "| 試験 | 行 | 静止の判定 | 終端の窓の |p| の最大 | 残差の最大（正規化） | 残差の最大 [N] | 窓の |Σz| の最大 | 棄却（全体） | 棄却（窓） |",
         "|---|---|---|---|---|---|---|---|---|"]
    S = {}
    for key, lab, rk in (("alone", "単独（e58_eval_rest）", "rested_e58"), ("port", "ポートで接続", "rested"), ("sampled", "サンプルで接続", "rested"),
                         ("alone_memconn", "（参考）単独（check_memory_baselines）", "rested")):
        xs = [j[key] for j in J if key in j]
        if not xs:
            continue
        cat = lambda k: [v for x in xs for v in x[k]]   # noqa: E731
        d = {"n_rows": len(cat("p_abs_max_win")), "n_rested": int(sum(cat(rk))), "p_max_win": max(cat("p_abs_max_win")),
             "resid_max": max(cat("balance_resid_max_win")), "resid_max_N": max(cat("balance_resid_max_win_N")),
             "zsum_max_win": max(cat("zsum_abs_max_win")), "rej_all": int(sum(cat("rej_all"))), "rej_win": int(sum(cat("rej_win"))),
             "link_ok_min": min(x["link_ok"] for x in xs)}
        if key == "port":
            d["same_as_existing_max"] = max(x["same_as_existing_residual_ratio"] for x in xs)
        S[key] = d
        L.append(f"| {lab} | {d['n_rows']} | {d['n_rested']}/{d['n_rows']} | {d['p_max_win']:.2g} | {d['resid_max']:.2g} | {d['resid_max_N']:.2g} | "
                 f"{d['zsum_max_win']:.2g} | {d['rej_all']} | {d['rej_win']} |")
    L += ["", "確かめ：標本の並びのつながり（前の標本の出力の状態 = 次の入力の状態）の割合の最小 "
          + "，".join(f"{k} {v['link_ok_min']:.3f}" for k, v in S.items())
          + (f"。ポートの残留変位の比の既存の結果との差の最大 {S['port']['same_as_existing_max']:.1e}" if "port" in S else ""), ""]
    # 静止の保ち方の内訳（行ごと：窓の小刻みの半分以上が棄却 / 棄却 0 / その間）
    n_sub = int(model_of(ROOT / "runs_e67" / MEM / COND / "s0").substeps)
    L += [f"静止の保ち方（行 = seed × 条件。終端の窓の小刻み {WIN} × {n_sub} = {WIN * n_sub} 回のうち，半分以上が棄却なら「棄却で保つ」，"
          "棄却 0 なら「力のつり合いで保つ」，その間は「混ざる」。静止の判定を満たした行だけ数える）：", "",
          "| 試験 | 静止した行 | 棄却で保つ | 力のつり合いで保つ | 混ざる | 窓の棄却の割合（中央値，最小〜最大） |", "|---|---|---|---|---|---|"]
    for key, lab, rk in (("alone", "単独（e58_eval_rest）", "rested_e58"), ("port", "ポートで接続", "rested"), ("sampled", "サンプルで接続", "rested")):
        cls, fr = [], []
        for j in J:
            if key not in j:
                continue
            c = classify(j[key], n_sub)
            for i, ok in enumerate(j[key][rk]):
                if ok:
                    cls.append(c[i]); fr.append(j[key]["rej_win"][i] / (WIN * n_sub))
        if not cls:
            continue
        S.setdefault(key, {})["mechanism"] = {"n_rested": len(cls), "rej": cls.count("rej"), "bal": cls.count("bal"), "mix": cls.count("mix"),
                                             "rej_frac_median": float(np.median(fr)), "rej_frac_min": min(fr), "rej_frac_max": max(fr)}
        m = S[key]["mechanism"]
        L.append(f"| {lab} | {m['n_rested']} | {m['rej']} | {m['bal']} | {m['mix']} | {m['rej_frac_median']:.3f}（{m['rej_frac_min']:.3f}〜{m['rej_frac_max']:.3f}） |")
    L.append("")
    # seed 0 の行ごとの内訳と，確かめ用の変種（しきい値 0・棄却しない）
    j0 = next((j for j in J if j["seed"] == "s0"), None)
    if j0:
        L += ["seed 0 の行ごと（窓の棄却の回数，窓の |p| の最大，残差の最大 [N]）：", ""]
        for key in ("alone", "port", "sampled"):
            if key in j0:
                x = j0[key]
                cf = x.get("configs") or [[None, None, a_] for a_ in (2.0, 4.0)]
                L.append(f"- {key}：" + "；".join(f"{tuple(c)} 棄却 {r}，|p| {p:.2g}，残差 {e:.2g} N" for c, r, p, e in
                                                 zip(cf, x["rej_win"], x["p_abs_max_win"], x["balance_resid_max_win_N"])))
        for v in ("eps0", "accept"):
            f = out / f"mech_s0_{v}.json"
            if f.exists():
                jv = json.loads(f.read_text())
                L.append(f"- 確かめ用の変種 {v}（{jv['core_line'][1]}。原稿の計算ではない）：")
                for key in ("alone", "port"):
                    if key not in jv:
                        continue
                    x = jv[key]
                    L.append(f"  - {key}：窓の棄却 {x['rej_win']}，|p| の最大 {[float('%.2g' % t) for t in x['p_abs_max_win']]}，"
                             f"窓の q の動き（最大 − 最小）{[float('%.2g' % t) for t in x['q_range_win']]}，残留変位の比 {[round(t, 6) for t in x['residual_ratio']]}，"
                             f"静止 {x.get('rested_e58', x.get('rested'))}")
                S.setdefault("variants", {})[v] = jv
        L.append("")
    # 棄却しない変種（accept）の単独の 2 振幅を seed ごとに原稿の静止の評価（runs_e67/_rest）の比と比べる
    acc = []
    for f in sorted(out.glob("mech_s*_accept.json"), key=lambda f: int(f.stem.split("_")[1][1:])):
        jv = json.loads(f.read_text())
        base = ROOT / "runs_e67" / "_rest" / MEM / COND / jv["seed"] / "e58_rest.json"
        if not base.exists():
            continue
        r0 = [r["residual_ratio"] for r in json.loads(base.read_text())["rows"]]
        r1 = jv["alone"]["residual_ratio"]
        rel = max(abs(x - y) / max(abs(y), 1e-300) for x, y in zip(r1, r0))
        acc.append({"seed": jv["seed"], "ratio_accept": r1, "ratio_rest": r0, "rel_diff_max": rel,
                    "rested": jv["alone"]["rested_e58"], "rej_win": jv["alone"]["rej_win"], "q_range_win": jv["alone"]["q_range_win"]})
    if acc:
        rels = [d["rel_diff_max"] for d in acc]
        nrest = sum(sum(d["rested"]) for d in acc); nrow = sum(len(d["rested"]) for d in acc)
        S["accept_alone_seeds"] = {"rows": acc, "rel_diff_max": max(rels), "n_rested": nrest, "n_rows": nrow}
        L += [f"棄却しない変種（accept）の単独の 2 振幅，seed {len(acc)} 本（{acc[0]['seed']}〜{acc[-1]['seed']}）：残留変位の比の"
              f"原稿の静止の評価（runs_e67/_rest）との相対差の最大 {max(rels):.1e}，静止の判定 {nrest}/{nrow}，"
              f"窓の q の動きの最大 {max(v for d in acc for v in d['q_range_win']):.2g}（正規化）", ""]
        for d in acc:
            L.append(f"- {d['seed']}：比 {[round(t, 6) for t in d['ratio_accept']]}（原稿 {[round(t, 6) for t in d['ratio_rest']]}），"
                     f"相対差 {d['rel_diff_max']:.1e}，静止 {d['rested']}，窓の棄却 {d['rej_win']}")
        L.append("")
    (out / "rest_mechanism.md").write_text("\n".join(L) + "\n")
    (out / "rest_mechanism.json").write_text(json.dumps({"summary": S, "seeds": J}, indent=1))
    fin = out.parent / "_final"                                         # 集計の置き場にも同じものを置く
    if fin.is_dir():
        (fin / "rest_mechanism.md").write_text("\n".join(L) + "\n")
        (fin / "rest_mechanism.json").write_text(json.dumps({"summary": S, "seeds": J}, indent=1))
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "summarize"])
    ap.add_argument("--seed", default="s0")
    ap.add_argument("--out", default="runs_e67/_rest_mech")
    ap.add_argument("--parts", default="alone,port", help="確かめ用：変種で回す試験（alone,port。単独だけなら alone）")
    ap.add_argument("--variant", default="none", choices=list(VARIANTS), help="確かめ用：eps0（しきい値 0），accept（棄却しない）。原稿の計算は none")
    a = ap.parse_args()
    {"run": cmd_run, "summarize": cmd_summarize}[a.cmd](a)
