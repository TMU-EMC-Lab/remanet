#!/usr/bin/env python3
"""E67：重みを非負にした PI 型（oscsysid/opnn.py の nonneg=True）の確認（11-29 夜，評価だけ）.

  repro  ：既定（nonneg=False）の今の run が，書き換えの前の opnn.py（--orig に写しのパス）と同じ出力を返すか（重みをそのまま読み，
           同じ入力で 1 本回して最大の差を見る）。Bouc–Wen の pi_osc と MR の pi_port の報告用の run の seed 0
  random ：乱数のパラメータで 1 刻みの不等式の破れを数える（RemaNet の scripts/stress_random_params.py の random と同じ考え方）
    pi_osc（力 → 変位，conservative="dg"，dg_iters 2，energy_fix，input_interp quadratic，n_path 1・2）：
      v_k = E(x_{k+1}) − E(x_k) − 供給_k（E = ½p² + V(q) + Σ w z²/2，供給は step(return_supply=True)）。比べのため Verlet の版も
      （osc_verlet：同じく重みが非負の PI 型を，エネルギーの補正なしの陽的な Verlet で進める版。重みの符号が自由な PI 型ではない）
    pi_port（速度 → 力，ばねあり・なし，n_path 1・2）：v_k = r(ΔS + Δ(½k q²)) − s(y_k − F₀)Δq_k
    重み：nn.Linear は既定の初期化の範囲 U(−b, b) を scale 倍に広げて引き直し，ほかのパラメータ（log_r，w_raw，B，log_g など）は
      既定の値に N(0, (0.5·scale)²) を足す（stress_random_params と同じ）。scale = 1, 3, 10
    入力：周期 256 点のランダムな位相の multisine（正規化，102 成分，RMS 3 と 10），静止（全状態 0）から 10 周期
    破れ：pi_osc は v_k > 1e-9 × max(|E_k|, |E_{k+1}|, |供給_k|, 1e-300)（RemaNet の試験と同じ相対のしきい値）。
      pi_port は v_k > 1e-9 × max(|r·ΔS|, |供給_k|, 1e-300)（分母に蓄積そのものを入れない，より厳しい尺度）
  abs    ：random の pi_port で scale = 10 のとき 2/200 モデルに出る相対の値（最大 3.25e-5）が丸めであることの確認。同じモデルと入力で
    回し直し，破れとされた刻みの絶対値と，供給の y − F₀ の引き算の丸めの目安 ε·|F₀|·|Δq|（ε = 2⁻⁵²）を比べる。さらに，F₀ だけを 0 に
    した同じモデル（状態の動きは同じ）で供給を r·f·Δq として直接計算し，破れが消えることを見る
  python scripts/e67_pi_nonneg_check.py repro --orig <書き換え前の opnn.py>
  python scripts/e67_pi_nonneg_check.py random [--n 200] [-P 16] --out runs_e67/_pi_nonneg/random_check.json
  python scripts/e67_pi_nonneg_check.py abs [--n 200] [-P 16] --out runs_e67/_pi_nonneg/abs_check.json      # 約 2 分（5 プロセス）
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT))

TOL_REL = 1e-9
SCALES = (1, 3, 10)
SIGMA0 = 0.5


def multisine(P, f_lo, f_hi, rms, n_per, seed):
    rng = np.random.default_rng(seed)
    k = np.arange(1, P // 2)
    f = k / P
    k = k[(f >= f_lo) & (f <= f_hi)]
    t = np.arange(P * n_per)
    ph = rng.uniform(0, 2 * np.pi, len(k))
    u = np.sum(np.cos(2 * np.pi * np.outer(t, k) / P + ph), 1)
    u *= rms * math.sqrt(2 / len(k))
    ramp = np.ones_like(u); ramp[:P] = 0.5 * (1 - np.cos(np.pi * np.arange(P) / P))
    return u * ramp


def randomize(model, scale, seed):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        lin = set()
        for mod in model.modules():
            if isinstance(mod, nn.Linear):
                bnd = 1 / math.sqrt(mod.weight.shape[1])
                mod.weight.copy_((torch.rand(mod.weight.shape, generator=g, dtype=torch.float64) * 2 - 1) * scale * bnd)
                lin.add(id(mod.weight))
                if mod.bias is not None:
                    mod.bias.copy_((torch.rand(mod.bias.shape, generator=g, dtype=torch.float64) * 2 - 1) * scale * bnd)
                    lin.add(id(mod.bias))
        for p in model.parameters():
            if id(p) not in lin:
                p.add_(SIGMA0 * scale * torch.randn(p.shape, generator=g, dtype=torch.float64))


def one(job):
    kind, n_path, extra, scale, idx = job
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    import oscsysid.models  # noqa: F401（models が opnn を登録する。先に読まないと循環の import になる）
    from oscsysid.opnn import PIOsc, PIPort
    torch.manual_seed(idx)
    P_, NP = 256, 10
    U = torch.as_tensor(np.stack([multisine(P_, 1 / P_, 0.4, r, NP, 7) for r in (3.0, 10.0)], 1))   # (L, 2)
    out = {"kind": kind, "n_path": n_path, "extra": extra, "scale": scale, "idx": idx}
    with torch.no_grad():
        if kind.startswith("osc"):
            model = PIOsc(1, 1, n_ops=16, nonneg=True, conservative=("verlet" if kind == "osc_verlet" else "dg"), dg_iters=2,
                          energy_fix=(kind != "osc_verlet"), input_interp="quadratic", n_path=n_path).double()
            randomize(model, scale, 1_000_003 * SCALES.index(scale) + idx)
            x = torch.zeros(2, model.n_x, dtype=torch.float64)
            vmax, nv, n, fin = -math.inf, 0, 0, True
            for k in range(U.shape[0] - 1):
                u, un = U[k][:, None], U[k + 1][:, None]
                E0 = model.energy(x)
                x1, sup = model.step(x, u, un, return_supply=True)
                E1 = model.energy(x1)
                ok = torch.isfinite(x1).all(1, keepdim=True) & torch.isfinite(E1)
                if not bool(ok.all()):
                    fin = False
                v = E1 - E0 - sup
                sc = torch.maximum(torch.maximum(E0.abs(), E1.abs()), sup.abs()).clamp_min(1e-300)
                r = torch.where(ok, v / sc, torch.full_like(v, -math.inf))
                vmax = max(vmax, float(r.max())); nv += int((r > TOL_REL).sum()); n += int(ok.sum())
                if not bool(ok.any()):
                    break
                x = torch.where(ok, x1, x)
        else:
            model = PIPort(1, 1, n_ops=16, nonneg=True, n_path=n_path, spring=(extra == "spring")).double()
            randomize(model, scale, 2_000_003 * SCALES.index(scale) + idx)
            x = torch.zeros(2, model.n_x, dtype=torch.float64)
            vmax, nv, n, fin = -math.inf, 0, 0, True
            r_ = float(torch.exp(model.log_r)); s_ = model.sign; F0 = float(model.y0)
            k_ = float(torch.nn.functional.softplus(model.k_raw)) if model.k_raw is not None else 0.0
            for k in range(U.shape[0]):
                u = U[k][:, None]
                y = model.output(x, u)
                x1 = model.step(x, u)
                q, z, q1, z1 = x[:, :1], x[:, 1:], x1[:, :1], x1[:, 1:]
                dS = model.op.storage(z1) - model.op.storage(z) + 0.5 * k_ * (q1**2 - q**2)
                sup = s_ * (y - F0) * (q1 - q)
                v = r_ * dS - sup
                sc = torch.maximum((r_ * dS).abs(), sup.abs()).clamp_min(1e-300)
                ok = torch.isfinite(x1).all(1, keepdim=True) & torch.isfinite(y)
                if not bool(ok.all()):
                    fin = False
                rr = torch.where(ok, v / sc, torch.full_like(v, -math.inf))
                vmax = max(vmax, float(rr.max())); nv += int((rr > TOL_REL).sum()); n += int(ok.sum())
                x = torch.where(ok, x1, x)
    out.update(viol_rel_max=vmax, n_viol=nv, n_rows=n, finite=fin)
    return out


def cmd_random(a):
    jobs = [(kind, npth, extra, sc, i) for kind, extra in (("osc_dg", ""), ("osc_verlet", ""), ("port", ""), ("port", "spring"))
            for npth in (1, 2) for sc in SCALES for i in range(a.n if kind != "osc_verlet" else max(1, a.n // 4))]
    t0 = time.time()
    with Pool(a.P) as pool:
        res = pool.map(one, jobs, chunksize=4)
    S = {}
    for r in res:
        key = f"{r['kind']}{'_' + r['extra'] if r['extra'] else ''}|n_path {r['n_path']}|scale {r['scale']}"
        d = S.setdefault(key, {"n_models": 0, "n_models_viol": 0, "n_viol": 0, "n_rows": 0, "viol_rel_max": -math.inf, "n_nonfinite": 0})
        d["n_models"] += 1; d["n_models_viol"] += int(r["n_viol"] > 0); d["n_viol"] += r["n_viol"]; d["n_rows"] += r["n_rows"]
        d["viol_rel_max"] = max(d["viol_rel_max"], r["viol_rel_max"]); d["n_nonfinite"] += int(not r["finite"])
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"tol_rel": TOL_REL, "scales": SCALES, "n_per": a.n, "time_s": time.time() - t0, "summary": S}, indent=1))
    for k, d in S.items():
        print(k, d, flush=True)


def one_abs(job):
    """pi_port，scale = 10：random と同じモデルと入力で，破れとされた刻みの絶対値と丸めの目安を返す."""
    n_path, extra, idx = job
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    import oscsysid.models  # noqa: F401
    from oscsysid.opnn import PIPort
    scale, eps = 10, 2.0**-52
    U = torch.as_tensor(np.stack([multisine(256, 1 / 256, 0.4, r, 10, 7) for r in (3.0, 10.0)], 1))
    out = {"n_viol": 0, "rel_max": -math.inf, "abs_max": -math.inf, "abs_at_rel_max": None, "abs_over_rounding_max": -math.inf,
           "n_viol_direct": 0, "rel_max_direct": -math.inf}
    with torch.no_grad():
        model = PIPort(1, 1, n_ops=16, nonneg=True, n_path=n_path, spring=(extra == "spring")).double()
        randomize(model, scale, 2_000_003 * SCALES.index(scale) + idx)
        r_, F0 = float(torch.exp(model.log_r)), float(model.y0)
        direct = copy.deepcopy(model); direct.y0.zero_()          # 出力が s·r·f そのものになる（状態の更新は y0 によらない）
        x = torch.zeros(2, model.n_x, dtype=torch.float64)
        for k in range(U.shape[0]):
            u = U[k][:, None]
            y, y_d, x1 = model.output(x, u), direct.output(x, u), model._parts(x, u)[1]
            dq = x1[:, :1] - x[:, :1]
            dS = model.op.storage(x1[:, 1:]) - model.op.storage(x[:, 1:])
            if model.k_raw is not None:
                dS = dS + 0.5 * float(nn.functional.softplus(model.k_raw)) * (x1[:, :1]**2 - x[:, :1]**2)
            for sup, dst in ((model.sign * (y - F0) * dq, ""), (model.sign * y_d * dq, "_direct")):
                v = r_ * dS - sup
                rel = v / torch.maximum((r_ * dS).abs(), sup.abs()).clamp_min(1e-300)
                hit = rel > TOL_REL
                out["n_viol" + dst] += int(hit.sum()); out["rel_max" + dst] = max(out["rel_max" + dst], float(rel.max()))
                if dst == "" and bool(hit.any()):
                    j = int(rel.argmax())
                    if out["abs_at_rel_max"] is None or float(rel[j]) >= out["rel_max"]:
                        out["abs_at_rel_max"] = float(v[j])
                    out["abs_max"] = max(out["abs_max"], float(v[hit].max()))
                    out["abs_over_rounding_max"] = max(out["abs_over_rounding_max"], float((v[hit] / (eps * abs(F0) * dq[hit].abs())).max()))
            x = x1
    return {"n_path": n_path, "extra": extra, "idx": idx, **out}


def cmd_abs(a):
    jobs = [(npth, extra, i) for extra in ("", "spring") for npth in (1, 2) for i in range(a.n)]
    with Pool(a.P) as pool:
        res = pool.map(one_abs, jobs, chunksize=4)
    S = {}
    for extra in ("", "spring"):
        for npth in (1, 2):
            rs = [r for r in res if r["extra"] == extra and r["n_path"] == npth]
            hit = [r for r in rs if r["n_viol"]]
            top = max(hit, key=lambda r: r["rel_max"]) if hit else None
            S[f"port{'_spring' if extra else ''}|n_path {npth}|scale 10"] = {
                "n_models": len(rs), "n_models_viol": len(hit), "n_viol": sum(r["n_viol"] for r in rs),
                "viol_rel_max": max(r["rel_max"] for r in rs), "viol_abs_at_rel_max": top and top["abs_at_rel_max"],
                "viol_abs_max": max((r["abs_max"] for r in hit), default=None),
                "viol_abs_over_rounding_max": max((r["abs_over_rounding_max"] for r in hit), default=None),
                "n_viol_direct_supply": sum(r["n_viol_direct"] for r in rs), "viol_rel_max_direct_supply": max(r["rel_max_direct"] for r in rs)}
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"tol_rel": TOL_REL, "n_per": a.n, "rounding_scale": "2^-52 * |F0| * |dq|", "summary": S}, indent=1) + "\n")
    for k, d in S.items():
        print(k, d, flush=True)


def cmd_repro(a):
    torch.set_num_threads(1)
    spec = importlib.util.spec_from_file_location("oscsysid.opnn_orig", a.orig)
    orig = importlib.util.module_from_spec(spec); orig.__package__ = "oscsysid"; spec.loader.exec_module(orig)
    import oscsysid.opnn as new
    from eval_hyst import load_run
    res = {}
    # Bouc–Wen（pi_osc）
    import glob
    for pat in ("runs_e67/boucwen_v1_1p/pi_osc_*_E67cont_lbfgs/s0", "runs_e67/boucwen_mem_v1/pi_osc_*_E67cont_lbfgs/s0"):
        for run in sorted(glob.glob(str(ROOT / pat)))[:1]:
            args, cfg, ds, norm, model, enc = load_run(Path(run))
            sd = model.state_dict()
            kw = json.loads(args["model_kw"]) if isinstance(args["model_kw"], str) else dict(args["model_kw"])
            m_old = orig.PIOsc(1, 1, **kw).to(next(model.parameters()).dtype)
            m_old.load_state_dict(sd)
            assert type(model).__module__ == "oscsysid.opnn"
            u = torch.as_tensor((ds["test_interp"]["u"][0, :2000, :] - norm.um) / norm.us, dtype=next(model.parameters()).dtype)
            x = torch.zeros(1, model.n_x, dtype=u.dtype); xo = x.clone(); dmax = 0.0
            with torch.no_grad():
                for k in range(len(u) - 1):
                    x = model.step(x, u[k:k + 1], u[k + 1:k + 2]); xo = m_old.step(xo, u[k:k + 1], u[k + 1:k + 2])
                    dmax = max(dmax, float((x - xo).abs().max()))
            res[run] = {"max_abs_state_diff": dmax}
    # MR（pi_port）
    for run in sorted(glob.glob(str(ROOT / "runs_e67/mrdamper/pi_port_*_E67v/s0")))[:1]:
        r = json.loads((Path(run) / "result.json").read_text())
        sd = torch.load(Path(run) / "best.pt", map_location="cpu", weights_only=False)
        kw = r["args"]["model_kw"]; kw = json.loads(kw) if isinstance(kw, str) else dict(kw)
        sign = 1.0                                                 # 向きは出力の符号だけなので，比べには同じ値を使えばよい
        mn, mo = new.PIPort(1, 1, **kw, sign=sign).double(), orig.PIPort(1, 1, **kw, sign=sign).double()
        mn.load_state_dict(sd); mo.load_state_dict(sd)
        u = torch.linspace(-2, 2, 500, dtype=torch.float64)[:, None].sin() * 3
        x = torch.zeros(1, mn.n_x, dtype=torch.float64); xo = x.clone(); dmax = 0.0
        with torch.no_grad():
            for k in range(len(u)):
                y = mn.output(x, u[k:k + 1]); yo = mo.output(xo, u[k:k + 1])
                x = mn.step(x, u[k:k + 1]); xo = mo.step(xo, u[k:k + 1])
                dmax = max(dmax, float((y - yo).abs().max()), float((x - xo).abs().max()))
        res[run] = {"max_abs_diff": dmax}
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["repro", "random", "abs"])
    ap.add_argument("--orig", default=None)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("-P", type=int, default=16)
    ap.add_argument("--out", default="runs_e67/_pi_nonneg/random_check.json")
    a = ap.parse_args()
    {"repro": cmd_repro, "random": cmd_random, "abs": cmd_abs}[a.cmd](a)
