#!/usr/bin/env python3
"""追加検証（推論だけ。作業名 cyclework_reeval）.

T2（周期入力の仕事。scripts/stress_cycle_work.py・search_negative_work.py の手順をそのまま使い，値を足すだけ）
  mr112    ：MR ダンパの 112 通りの入力（速度の 0 を物理の 0 と学習の平均 ū の 2 通り × 56，seed 0〜9）を同じ手順で回し直す。
             既存の値（W）を再現したうえで，次を足す
               W_full：力の平均を引かない仕事 sΣ_k F_k V_k Δt [N·cm]（速度の偏り c があると W と違う）
               state_rel：最後の 1 周期（窓）の始めと終わりの状態の差の最大 / 最後の窓の状態の振れ幅（最大 − 最小）の最大。
                 力に効く成分だけ（hystport の内部の変位 q はばねがなければ力に効かない。Bouc–Wen＋粘性の X はばねがあれば効く）
               dE_Ncm・own_Ncm：hystport・受動 REN の蓄積関数の最後の窓での変化と，モデル自身の供給 sΣ(F − F₀)(V − ū)Δt [N·cm]
               dX_cm：Bouc–Wen＋粘性・Spencer の変位の状態 X の最後の窓でのずれ [cm]
               narx_rel（GP-NARX）：状態（過去 na 点の出力）の差 / 最後の窓の出力の振れ幅
  mr_own0  ：Bouc–Wen＋粘性・Spencer の力は変位 X = Σw（w = 正規化した速度 + 学習した偏り u₀）に依存するので，w の平均が 0 で
             ない入力では X が周期ごとにずれ，状態は周期的にならない。各 seed 自身の速度の 0（V = ū − u₀σ_V，w の平均 0）を
             中心にした同じ 56 通りで回す
  search   ：search_negative_work.py の確かめの行（seed 0〜29，周期 0.5・1・2・4 s，振幅の下限なし・1/10）の入力を作り直し，
             (a) 元の入力（正規化した速度で平均 0。物理の速度の平均は ū = 0.086 cm/s）と，(b) 物理の速度で平均 0 にずらした入力
             （u − ū/σ_V）で，同じ止め方で回し直す。状態の差・蓄積の変化も
T4（棄却則）
  bw_reject：Bouc–Wen の主の run（E39cont）を今のコード（被開平数 < 1e-30 で小刻みを捨てる）で評価し直す。eval_lit.py と同じ
             手順（multisine・sinesweep）と，oscsysid/train.py と同じ試験の RMSE（result.json の test_*_rmse）。PHHyst._core の
             被開平数を，今のソースに数える 1 行だけを足した関数で数える（< 0：旧則でも捨てる。[0, 1e-30)：旧則は 1e-30 に切り上げて
             進め，今は捨てる。有限でない値）
  bw_cycle_reject：Bouc–Wen の周期入力の試験（提案，seed 0〜4，56 通り）を回し直して同じく数える
  mr_reject：MR ダンパの提案（hystport_n_hyst-4，seed 0〜29）の当てはめ・検証・試験の RMSE を今のコードで。hystport には
             被開平数がない（ニュートン法も補正もない）ので，PHHyst._core が一度も呼ばれないことも数えて確かめる
既存の result.json・eval_lit.json・cycle_*.json には書かない。結果は --out の下の json。

  OMP_NUM_THREADS=1 $REMANET_PYTHON scripts/cyclework_reeval.py mr112 --only 0 --out <dir>
  OMP_NUM_THREADS=1 $DEEPSI_PYTHON scripts/cyclework_reeval.py mr112 --only 3 4 --out <dir>
  OMP_NUM_THREADS=1 .../sysid_venv/bin/python scripts/cyclework_reeval.py search --kind free --out <dir>
  OMP_NUM_THREADS=1 .../sysid_venv/bin/python scripts/cyclework_reeval.py bw_reject -P 30 --out <dir>
"""
from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import sys
import textwrap
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import stress_cycle_work as S  # noqa: E402

C_MAIN = "phhyst_n_path-2_dg_iters-2_energy_fix-True_sym-True_input_interp-quadratic_E39cont"
LIT = ["boucwen_v1_1p", "boucwen_v1_L4096", "boucwen_v1_L2048", "boucwen_v1_L1024"]
EXT = ["boucwen_extrap_v1", "boucwen_mem_v1"]
NEG_DIR = ROOT / "runs" / "_passivity_checks_20261022" / "negwork"


def fl(a):
    return [None if not np.isfinite(v) else float(v) for v in np.asarray(a, float).ravel()]


# ================================================================================================================ T2：112 通り
def relevant_mask(model):
    """力に効く状態の成分."""
    name = model.__class__.__name__
    if name == "HystPort":
        return np.array([model.k_raw is not None] + [True] * model.m)
    if name == "MRBoucWen":
        return np.array([model.log_k0 is not None, True])
    return np.ones(model.n_x, bool)


@torch.no_grad()
def run_periodic_x(stepper, x, U, chunk, k_min=None, k_max=None, tol=S.TOL_STOP):
    """S.run_periodic と同じ止め方・同じ出力に，状態の列（最後の 2 窓と両端，(2·chunk + 1, B, n_x)）を足したもの."""
    k_min, k_max = k_min or S.K_MIN, k_max or S.K_MAX
    ys, xs = [], [x[0]]
    k, n = 0, 0
    while n < k_max:
        for _ in range(chunk):
            y, x, s, E = stepper(x, U[k], U[k + 1])
            ys.append(y[..., 0]); xs.append(x[0])
            k += 1
        n += 1
        xs = xs[-(2 * chunk + 1):]
        if n >= k_min:
            Yc = torch.stack(ys[-2 * chunk:])
            a, b = Yc[:chunk], Yc[chunk:]
            rd = (b - a).abs().amax(0) / (b - b.mean(0)).abs().amax(0).clamp_min(1e-300)
            bad = ~torch.isfinite(rd) | (b.abs().amax(0) > 1e8)
            if bool(((rd < tol) | bad).all()):
                break
    y, x, s, E = stepper(x, U[k], U[k + 1])
    ys.append(y[..., 0])
    return torch.stack(ys).numpy(), n, torch.stack(xs).numpy()


@torch.no_grad()
def subnet_run_x(model, Un, u0n, y0n):
    """S.subnet_run（deepSI の SUBNET.forward と同じ計算，float32）に，潜在の状態の列 (L, B, nx) を足したもの."""
    B = Un.shape[1]
    full = np.concatenate([np.full((model.nb, B), float(u0n)), Un], 0).T
    up = torch.as_tensor(full[:, :model.nb], dtype=torch.float32)
    yp = torch.full((B, model.na), float(y0n), dtype=torch.float32)
    uf = torch.as_tensor(full[:, model.nb:], dtype=torch.float32)
    x = model.encoder(up, yp)
    xf = []
    for u in uf.swapaxes(0, 1):
        xf.append(x); x = model.f(x, u)
    xf = torch.stack(xf, 1)
    y = torch.unflatten(model.h(torch.flatten(xf, 0, 1)), 0, xf.shape[:2])
    return y.numpy().astype(float).T, xf.numpy().astype(float).swapaxes(0, 1)


def state_metrics(xs, chunk, mask):
    """xs：(2·chunk + 1, B, n_x)＝最後の 2 窓。返り値（行ごと）：最後の窓の始めと終わりの差の最大 / 最後の窓の振れ幅の最大，
    差の最大（正規化した単位），前の窓の同じ比."""
    xl = xs[chunk:]
    ptp = (xl.max(0) - xl.min(0))[:, mask].max(1)
    d1 = np.abs(xl[-1] - xl[0])[:, mask].max(1)
    d0 = np.abs(xs[chunk] - xs[0])[:, mask].max(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return d1 / np.maximum(ptp, 1e-300), d1, d0 / np.maximum(ptp, 1e-300), ptp


def mr_rows(Vphys, Fp, n, st):
    """S.part_mr と同じ仕事の値に，力の平均を引かない仕事を足す。Fp：(L', 1, B) [N]."""
    chunk, dt, sign = S.MR["chunk"], st["dt"], st["sign"]
    k1, k0 = S.windows(n, chunk)
    W, A = S.work_mr(Vphys, Fp, k1, chunk, dt, sign)
    Wp, Ap = S.work_mr(Vphys, Fp, k0, chunk, dt, sign)
    fin = np.isfinite(Fp).all(0) & (np.abs(Fp).max(0) < 1e6)
    d = S.summarize_rows(W[0], A[0], Wp[0], Ap[0], S.rel_diff(Fp[:, 0], n, chunk), fin[0])
    with np.errstate(invalid="ignore", over="ignore"):
        d["W_full"] = fl(sign * (Fp[k1:k1 + chunk, 0] * Vphys[k1:k1 + chunk] * dt).sum(0))
    return d


def mr_eval_model(i, roots, own0=False, cond_override=None):
    """MR_MODELS_ALL[i] を seed 0〜9 で。own0 なら，その seed 自身の速度の 0（w の平均 0）を中心にした 56 通り.
    入力の速度の偏り c は物理の単位（0 と学習の平均 ū）。モデルへの正規化はその run の速度の中心（mrdamper.py の --vel-center）で."""
    label, cond, kind = S.MR_MODELS_ALL[i]
    if cond_override:                                              # E55：検証で選んだ大きさの条件に差し替える（1 つの --only のとき）
        label, cond = f"{label}［{cond_override}］", cond_override
    st = S.mr_data()
    chunk = S.MR["chunk"]; L = S.K_MAX * chunk + 2
    scale = st["ys"] * st["us"] * st["dt"]                         # 正規化した仕事 → N·cm
    out = {"label": label, "cond": cond, "kind": kind, "seeds": {}}
    t0 = time.time()
    for s in S.MR_SEEDS:
        run = S.find_run(roots, "mrdamper", cond, s)
        if run is None:
            print("見つからない：", cond, s, flush=True); continue
        extra = {}
        um_m = st["um"]                                               # その run の速度の中心（物理の速度 [cm/s]）
        if kind == "subnet":
            r, args, model = S.load_subnet(run)
            offs = (0.0, st["um"])
        elif kind == "gp":
            import gp_narx as G
            sel, pred = S.load_mr_gp(run)
            offs = (0.0, st["um"])
        else:
            args, model = S.load_mr_torch(run, st)
            um_m = model.vel_um
            extra["vel_um"] = um_m
            if own0:
                c_star = st["um"] - float(model.u0) * st["us"]
                offs = (c_star,); extra["c_star_cm_s"] = c_star; extra["u0_norm"] = float(model.u0)
            else:
                offs = (0.0, st["um"])
        specs = S.input_specs(S.MR, st["us"], offsets=offs)
        Vphys = S.input_matrix(specs, S.MR, L)
        Un = (Vphys - um_m) / st["us"]
        B = Un.shape[1]
        if kind == "subnet":
            yn2, xf = subnet_run_x(model, Un[:-1], -st["um"] / st["us"], -st["ym"] / st["ys"])
            if s == S.MR_SEEDS[0]:                                   # 既存の回し方（S.subnet_run）と同じ値か
                ref = S.subnet_run(model, Un[:-1], -st["um"] / st["us"], -st["ym"] / st["ys"], False)
                extra["max_abs_diff_vs_subnet_run"] = float(np.nanmax(np.abs(ref - yn2)))
            yn = yn2[:, None]; n = S.K_MAX
            xs = xf[(n - 2) * chunk:n * chunk + 1]
            mask = np.ones(xs.shape[-1], bool)
        elif kind == "gp":
            h = 20
            uu = np.concatenate([np.zeros((h, B)), Un[:-1]], 0).T
            yn = G.free_run(pred, uu, np.zeros((B, h)), sel["na"], sel["nb"])[:, h:].T[:, None]
            n = S.K_MAX; xs = None
        else:
            x0 = torch.zeros(1, B, model.n_x, dtype=torch.float64)
            stp = S.Stepper([model], supply=False, use_vmap=False)
            yn, n, xs = run_periodic_x(stp, x0, torch.as_tensor(Un[..., None]), chunk)
            mask = relevant_mask(model)
        Fp = yn * st["ys"] + st["ym"]
        d = mr_rows(Vphys, Fp, n, st)
        d["run"] = str(run); d["n_chunks"] = int(n); d["offsets"] = [float(sp["offset"]) for sp in specs]
        d.update(extra)
        k1 = (n - 1) * chunk
        if xs is not None:
            sr, sa, sp_, ptp = state_metrics(xs, chunk, mask)
            d["state_rel"], d["state_abs"], d["state_rel_prev"] = fl(sr), fl(sa), fl(sp_)
            d["state_mask"] = [bool(v) for v in mask]
        else:                                                         # NARX：状態は過去 na 点の出力（入力は周期的）
            na = sel["na"]
            ye, ys_ = yn[n * chunk - na:n * chunk, 0], yn[k1 - na:k1, 0]
            yl = yn[k1:k1 + chunk + 1, 0]
            with np.errstate(invalid="ignore", divide="ignore"):
                d["state_rel"] = fl(np.abs(ye - ys_).max(0) / np.maximum(yl.max(0) - yl.min(0), 1e-300))
            d["narx_na"] = int(na)
        if kind == "torch":
            name = model.__class__.__name__
            with torch.no_grad():
                if name in ("HystPort", "RENPassive", "PHNNPort", "PHNNDGPort", "DMLP", "DDMPort"):
                    xs_t = torch.as_tensor(xs)
                    E1, E0 = model.energy(xs_t[-1])[:, 0].numpy(), model.energy(xs_t[chunk])[:, 0].numpy()
                    y0 = float(model.y0) if getattr(model, "y0", None) is not None else 0.0
                    sup = (model.sign * (yn[k1:k1 + chunk, 0] - y0) * Un[k1:k1 + chunk]).sum(0)
                    fac = float(torch.exp(model.log_r) / torch.exp(model.log_g)) if name == "HystPort" else 1.0
                    d["dE_Ncm"] = fl((E1 - E0) * fac * scale)
                    d["own_Ncm"] = fl(sup * scale)
                if name in ("MRBoucWen", "MRSpencer"):
                    d["dX_cm"] = fl((xs[-1, :, 0] - xs[chunk, :, 0]) * st["us"] * st["dt"])
        out["seeds"][str(s)] = d
        wn = np.array([np.nan if v is None else v for v in d["W_norm"]])
        print(f"{label} s{s}：{n} 窓，W_norm の最小 {np.nanmin(wn):.3g}，負 {int(np.sum(wn < 0))}，{time.time() - t0:.0f} s", flush=True)
    return out


def part_mr112(a, own0=False):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    st = S.mr_data()
    idx = a.only if a.only else range(len(S.MR_MODELS))
    for i in idx:
        if own0 and S.MR_MODELS[i][1] not in ("mr_boucwen", "mr_spencer"):
            continue
        res = {"part": "mr_own0" if own0 else "mr112", "stats": st, "fs": S.MR["fs"], "chunk": S.MR["chunk"],
               "criteria": {"TOL_OK": S.TOL_OK, "TOL_DW": S.TOL_DW, "TOL_STOP": S.TOL_STOP, "K_MIN": S.K_MIN, "K_MAX": S.K_MAX},
               "inputs": [{k: v for k, v in sp.items() if k not in ("freqs", "phases")}
                          for sp in S.input_specs(S.MR, st["us"], offsets=(0.0, st["um"]))],
               "model": mr_eval_model(i, a.roots, own0=own0, cond_override=a.cond)}
        (out / f"{res['part']}_{i:02d}.json").write_text(json.dumps(res, ensure_ascii=False))


# ================================================================================================================ T2：探索の入力
@torch.no_grad()
def verify_x(N, ens, x0, uper, P, fs, sign):
    """N.verify と同じ止め方・同じ値に，最後の周期の始めと終わりの状態と，最後の周期の状態の最大・最小を足したもの."""
    k_min = max(N.VER_MIN_PER, int(math.ceil(N.VER_MIN_SEC * fs / P)))
    k_max = max(N.VER_MAX_PER, int(math.ceil(N.VER_MAX_SEC * fs / P)))
    env = 0.5 * (1 - torch.cos(math.pi * torch.arange(P, dtype=torch.float64) / P))
    x = x0; ys = []; xs_start = []; ext = []
    n = 0
    while n < k_max:
        uu = uper * env if n == 0 else uper
        xs_start.append(x)
        yy = []; xmx = x.clone(); xmn = x.clone()
        for k in range(P):
            y, x = ens(x, uu[..., k:k + 1])
            yy.append(y[..., 0])
            xmx = torch.maximum(xmx, x); xmn = torch.minimum(xmn, x)
        ys.append(torch.stack(yy, -1)); ys = ys[-2:]; xs_start = xs_start[-2:]; ext.append((xmn, xmx)); ext = ext[-1:]
        n += 1
        if n >= k_min:
            rd = N.rel_diff(torch.cat(ys, -1), P)
            bad = ~torch.isfinite(rd) | (ys[-1].abs().amax(-1) > 1e8)
            if bool(((rd < N.TOL_STOP) | bad).all()):
                break
    y2 = torch.cat(ys, -1)
    W, A = N.cycle_work(y2[..., P:], uper, sign)
    Wp, Ap = N.cycle_work(y2[..., :P], uper, sign)
    rd = N.rel_diff(y2, P)
    fin = torch.isfinite(y2).all(-1) & (y2.abs().amax(-1) < 1e6)
    return W, A, Wp, Ap, rd, fin, n, y2, xs_start[-1], x, ext[-1][1] - ext[-1][0]


def part_search(a):
    import search_negative_work as N
    torch.set_default_dtype(torch.float64)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    st = S.mr_data()
    fs = 1.0 / st["dt"]; sign = st["sign"]; scale = st["ys"] * st["us"] * st["dt"]
    umax = (N.VMAX - abs(st["um"])) / st["us"]
    roots = a.roots_search or [str(ROOT / "runs" / "_passivity_checks_20261022" / "runs"), str(ROOT / "runs"),
                               str(ROOT / "runs" / "stress_20261021" / "runs")]
    seeds, runs, wraps, models, x0 = N.mr_models(a.kind, roots, range(30), st)
    ens = N.Ens(wraps)
    Sd = len(seeds)
    hp = not a.kind.startswith("subnet")
    um_m = N.models_center(models, st)                                    # 正規化した速度の 0 に当たる物理の速度
    # (b) の入力：従来の run（中心 ū）は物理の速度で平均 0（u − ū/σ_V），中心が物理の 0 の run は平均 ū（u + ū/σ_V，従来の端子の 0）
    shift_b = -st["um"] / st["us"] if um_m != 0.0 else st["um"] / st["us"]
    if hp:
        mask = np.array([m.k_raw is not None for m in models[:1]] + [True] * models[0].m)
    res = {"part": "search", "kind": a.kind, "seeds": seeds, "runs": runs, "stats": st, "umax_norm": umax, "vel_um": um_m,
           "shift_b_norm": shift_b, "files": {}}
    t_all = time.time()
    for tag in (a.prefix, a.prefix + "floor10_"):
        for T in N.T_LIST:
            f = Path(a.negdir) / f"negwork_mr_{a.kind}__{tag}T{T:g}.json"
            if not f.exists():
                print("無い：", f, flush=True); continue
            d = json.loads(f.read_text())
            assert d["seeds"] == seeds, (d["seeds"], seeds)
            N.SMIN = float(d.get("min_scale") or 0.0)
            rs = d["by_T"][str(float(T))]; P = rs["P"]
            per = rs["verify"]["per_seed"]
            R = len(per[str(seeds[0])])
            g = lambda key: torch.tensor([[r["input"][key] for r in per[str(s)]] for s in seeds], dtype=torch.float64)
            al, ph, rh = g("alpha"), g("phi"), g("rho")
            sc_err = float((N.amp_scale(rh) - g("scale")).abs().max())
            u = N.synth(al, ph, rh, P, umax)                                  # (S, R, P)
            ucat = torch.cat([u, u + shift_b], 1)                              # (a) 元の入力（正規化で平均 0），(b) 上の shift_b
            t0 = time.time()
            xx = x0[:, None, :].expand(Sd, 2 * R, x0.shape[-1]).clone()
            W, A, Wp, Ap, rd, fin, n, y2, xs, xe, ptp = verify_x(N, ens, xx, ucat, P, fs, sign)
            Wn, Wpn = W / A.clamp_min(1e-300), Wp / Ap.clamp_min(1e-300)
            okv = fin & torch.isfinite(Wn) & (rd < N.TOL_OK) & ((Wn - Wpn).abs() < N.TOL_DW)
            dx = (xe - xs).abs(); m_ = torch.as_tensor(mask) if hp else torch.ones(dx.shape[-1], dtype=torch.bool)
            srel = dx[..., m_].amax(-1) / ptp[..., m_].amax(-1).clamp_min(1e-300)
            if hp:                                                             # 蓄積関数の変化と自身の供給（N·cm）
                dE = torch.stack([(m.energy(xe[i]) - m.energy(xs[i]))[:, 0] * torch.exp(m.log_r) / torch.exp(m.log_g)
                                  for i, m in enumerate(models)]) * scale
                y0 = torch.stack([m.y0.reshape(()) for m in models])[:, None, None]
                own = (sign * (y2[..., P:] - y0) * ucat).sum(-1) * scale
            V = um_m + st["us"] * ucat
            rows = {}
            for i, s in enumerate(seeds):
                rr = []
                for j in range(R):
                    ref = per[str(s)][j]
                    row = {"source": ref["source"], "ref_W_norm": ref["W_norm"], "ref_steady": ref["steady"], "ref_W_Ncm": ref["W_Ncm"],
                           "random_meta": ref.get("random_meta")}
                    for v, jj in (("a", j), ("b", R + j)):
                        row[v] = {"W_norm": float(Wn[i, jj]), "W_Ncm": float(W[i, jj]) * scale, "steady": bool(okv[i, jj]),
                                  "rel_diff": float(rd[i, jj]), "dW_norm": float((Wn[i, jj] - Wpn[i, jj]).abs()),
                                  "state_rel": float(srel[i, jj]), "mean_V_cm_s": float(V[i, jj].mean()),
                                  "amp_V_cm_s": float((V[i, jj] - V[i, jj].mean()).abs().max()),
                                  "max_abs_V_cm_s": float(V[i, jj].abs().max())}
                        if hp:
                            row[v]["dE_Ncm"] = float(dE[i, jj]); row[v]["own_Ncm"] = float(own[i, jj])
                    rr.append(row)
                rows[str(s)] = rr
            key = f"{tag}T{T:g}"
            res["files"][key] = {"file": f.name, "P": P, "T": T, "min_scale": N.SMIN, "n_periods": int(n), "scale_reconstruct_err": sc_err,
                                 "rows": rows, "time_s": time.time() - t0}
            na = int((okv[:, :R] & (Wn[:, :R] < 0)).sum()); nb = int((okv[:, R:] & (Wn[:, R:] < 0)).sum())
            print(f"[{a.kind}] {key}：(a) 負 {na}/{int(okv[:, :R].sum())}，(b) 負 {nb}/{int(okv[:, R:].sum())}，"
                  f"scale の再構成の誤差 {sc_err:.2g}，{time.time() - t0:.0f} s", flush=True)
            (out / f"search_{a.prefix}{a.kind}.json").write_text(json.dumps(res, ensure_ascii=False))
    res["time_s"] = time.time() - t_all
    (out / f"search_{a.prefix}{a.kind}.json").write_text(json.dumps(res, ensure_ascii=False))


def part_search_phys0(a):
    """search_negative_work.py の探索を，物理の速度で平均 0 の入力（u = 元の合成 − ū/σ_V，最大の |V| ≤ 15.41 cm/s）でやり直す.
    乱数の候補・勾配法・確かめは元の探索と同じ（T ごとに別のプロセス，rng_seed 0，48 個 × 3 族，上位 3 個，150 反復，lr 0.05）."""
    import search_negative_work as N
    torch.set_default_dtype(torch.float64)
    st = S.mr_data()
    # 正規化した速度で平均 0 の合成から，その run の速度の中心 / σ_V を引く（従来の run：ū/σ_V，中心が物理の 0 の run：0）
    roots0 = a.roots_search or [str(ROOT / "runs" / "_passivity_checks_20261022" / "runs"), str(ROOT / "runs"),
                                str(ROOT / "runs" / "stress_20261021" / "runs")]
    cond = N.MR_CONDS[a.kind]
    run0 = next((Path(r) / "mrdamper" / cond / "s0" for r in roots0 if (Path(r) / "mrdamper" / cond / "s0" / "result.json").exists()), None)
    shift = (S.mr_center(run0, st) if (run0 is not None and not a.kind.startswith("subnet")) else st["um"]) / st["us"]
    print(f"search_phys0：{cond}，合成から引く {shift:.4g}（正規化）", flush=True)
    orig = N.synth
    N.synth = lambda *args, **kw: orig(*args, **kw) - shift
    N.SMIN = float(a.min_scale)
    roots = a.roots_search or [str(ROOT / "runs" / "_passivity_checks_20261022" / "runs"), str(ROOT / "runs"),
                               str(ROOT / "runs" / "stress_20261021" / "runs")]
    b = argparse.Namespace(kind=a.kind, roots=roots, n_seeds=30, T=[a.T], n_per_family=48, top=3, iters=150, lr=0.05, rng_seed=0,
                           tag=f"__phys0_{'floor10_' if a.min_scale else ''}T{a.T:g}", out=str(Path(a.out) / "search_phys0"))
    N.part_mr(b)


# ================================================================================================================ T4：棄却則
COUNT = {}


def reset_count():
    COUNT.clear(); COUNT.update({"n": 0, "neg": 0, "small": 0, "nonfinite": 0, "min": float("inf")})


def _count_rhs(rhs):
    r = rhs.detach()
    COUNT["n"] += r.numel()
    COUNT["neg"] += int((r < 0).sum())
    COUNT["small"] += int(((r >= 0) & (r < 1e-30)).sum())
    COUNT["nonfinite"] += int((~torch.isfinite(r)).sum())
    fr = r[torch.isfinite(r)]
    if fr.numel():
        COUNT["min"] = min(COUNT["min"], float(fr.min()))


def snapshot():
    c = dict(COUNT)
    c["reject_current"] = c["neg"] + c["small"] + c["nonfinite"]       # 今の則：rhs < 1e-30（NaN も ok = False で捨てる）
    c["reject_old"] = c["neg"] + c["nonfinite"]                        # 旧則：rhs < 0
    c["differ_old_vs_current"] = c["small"]                            # [0, 1e-30)：旧則は切り上げて進め，今の則は捨てる
    c["min"] = None if not np.isfinite(c["min"]) else c["min"]
    return c


def install_counter():
    """PHHyst._core を，今のソースの「ok = rhs >= 1e-30」の前に数える呼び出しを足しただけの関数に替える."""
    from oscsysid import models as M
    if getattr(M.PHHyst._core, "_counted", False):
        return
    orig = M.PHHyst._core
    src = textwrap.dedent(inspect.getsource(orig))
    key = "ok = rhs >= 1e-30"
    assert src.count(key) == 1, "棄却則の行が見つからない"
    src = src.replace(key, "_count_rhs(rhs); " + key)
    ns = dict(vars(M)); ns["_count_rhs"] = _count_rhs
    exec(compile(src, "<PHHyst._core（数える版）>", "exec"), ns)
    fn = ns["_core"]; fn._counted = True; fn._orig = orig
    M.PHHyst._core = fn
    reset_count()


def check_counter_equal(model, n=64, seed=0):
    """数える版と元の _core が同じ値を返すか（ランダムな状態で）."""
    from oscsysid import models as M
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(n, 1, generator=g, dtype=torch.float64); p = torch.randn(n, 1, generator=g, dtype=torch.float64) * 0.5
    z = torch.randn(n, model.m, generator=g, dtype=torch.float64) * 0.5
    p[:4] = 0.0; q[:4] = 0.0; z[:4] = 0.0                               # 静止状態（被開平数 0 近く）も入れる
    h = model.dt / model.substeps
    with torch.no_grad():
        a = M.PHHyst._core(model, q, p, z, h); b = M.PHHyst._core._orig(model, q, p, z, h)
    return all(torch.equal(x, y) for x, y in zip(a, b))


def eval_bw_run(run):
    """1 本の run：eval_lit と同じ手順（LIT のデータ）と train.py と同じ試験の RMSE。どちらも数える."""
    torch.set_num_threads(1)
    install_counter()
    from eval_hyst import load_run
    from eval_lit import SKIP_SWEEP, free_run
    from oscsysid.train import WARMUP, evaluate
    run = Path(run)
    t0 = time.time()
    a_, cfg, ds, norm, model, enc = load_run(run)
    n_lag = a_["n_lag"]
    out = {"run": str(run), "data": a_["data"], "seed": a_["seed"], "counter_equal": check_counter_equal(model)}
    stored_r = json.loads((run / "result.json").read_text())
    if a_["data"] in LIT:
        reset_count()
        u, y = ds["test_interp"]["u"][0], ds["test_interp"]["y"][0, :, 0]
        yh = free_run(model, enc, norm, n_lag, np.concatenate([u, u]))[len(u):]
        ms = float(np.sqrt(np.mean((yh - y)**2))) if np.isfinite(yh).all() else float("inf")
        u, y = ds["test_sinesweep"]["u"][0], ds["test_sinesweep"]["y"][0, :, 0]
        yh = free_run(model, enc, norm, n_lag, u)[SKIP_SWEEP:]
        sw = float(np.sqrt(np.mean((yh - y[SKIP_SWEEP:])**2))) if np.isfinite(yh).all() else float("inf")
        out["eval_lit"] = {"multisine_rmse": ms, "sinesweep_rmse": sw}
        out["count_eval_lit"] = snapshot()
        f = run / "eval_lit.json"
        out["stored_eval_lit"] = json.loads(f.read_text()) if f.exists() else None
    reset_count()
    res = {}
    for split in sorted(k for k in ds if k.startswith("test")):
        rmse, yh = evaluate(model, enc, norm, ds[split]["u"], ds[split]["y"], n_lag)
        res[f"{split}_rmse"] = rmse
        ref = ds[split]["x"][..., :1] if "x" in ds[split] else ds[split]["y"]
        e = yh - ref[:, n_lag:]
        res[f"{split}_rmse_after_warmup"] = float(np.sqrt((e[:, WARMUP:]**2).mean()))
        if split == "test_arrow":
            start = cfg.get("arrow_extrap_start", None) if isinstance(cfg, dict) else None
            start = (start or int(ref.shape[1] * 0.75)) - n_lag
            res["test_arrow_extrap_rmse"] = float(np.sqrt((e[:, start:]**2).mean()))
            res["test_arrow_noextrap_part_rmse"] = float(np.sqrt((e[:, :start]**2).mean()))
    out["test"] = res
    out["count_test"] = snapshot()
    out["stored_result"] = {k: v for k, v in stored_r.items() if k.startswith("test_") or k == "best_val_rmse"}
    out["time_s"] = time.time() - t0
    return out


def bw_runs(a):
    roots = [Path(r) for r in a.roots]
    runs = []
    for d in (a.datasets or LIT + EXT):
        for s in range(10):
            for r in roots:
                p = r / d / C_MAIN / f"s{s}"
                if (p / "result.json").exists() and (p / "best.pt").exists():
                    runs.append(str(p)); break
            else:
                print("見つからない：", d, s, flush=True)
    return runs


def part_bw_reject(a):
    from concurrent.futures import ProcessPoolExecutor
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    runs = bw_runs(a)
    print(f"{len(runs)} 本", flush=True)
    res = {"part": "bw_reject", "cond": C_MAIN, "runs": {}}
    with ProcessPoolExecutor(a.P) as ex:
        for r in ex.map(eval_bw_run, runs):
            res["runs"][r["run"]] = r
            c = r["count_test"]
            print(f"{r['data']} s{r['seed']}：棄却 {c['reject_current']}/{c['n']}（[0,1e-30) {c['small']}，負 {c['neg']}），"
                  f"最小 {c['min']}，{r['time_s']:.0f} s", flush=True)
            (out / f"bw_reject{a.tag}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))


def part_bw_cycle_reject(a):
    """Bouc–Wen の周期入力の試験（提案だけ）を，vmap を使わずに回して被開平数を数える（vmap の中では数を取り出せない）."""
    install_counter()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    orig = S.Stepper
    S.Stepper = lambda models, supply=False, use_vmap=True: orig(models, supply, False)
    reset_count()
    b = argparse.Namespace(only=[0], roots=a.roots, out=str(out), tag="__reject")
    t0 = time.time()
    S.part_bw(b)
    c = snapshot(); c["time_s"] = time.time() - t0
    (out / "bw_cycle_reject_count.json").write_text(json.dumps(c, indent=1))
    print("周期入力の試験（Bouc–Wen，提案）：", c, flush=True)


def part_mr_reject(a):
    import mrdamper as MD
    install_counter(); reset_count()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    st = S.mr_data()
    d = np.load(ROOT / "data" / "mrdamper" / "data.npz"); V, Fo = d["V"], d["F"]
    res = {"part": "mr_reject", "cond": "hystport_n_hyst-4", "seeds": {}}
    for s in range(30):
        run = S.find_run(a.roots, "mrdamper", "hystport_n_hyst-4", s)
        args, model = S.load_mr_torch(run, st)
        un = (V - model.vel_um) / st["us"]
        with torch.no_grad():
            yh = MD.run(model, torch.tensor(un)[None, :, None])[0][0, :, 0].numpy() * st["ys"] + st["ym"]
        stored = json.loads((run / "result.json").read_text())
        r = {"run": str(run)}
        fit_start = getattr(args, "fit_start", MD.SKIP)
        for nm, sl in (("fit", slice(fit_start, args.n_fit)), ("val", slice(args.n_fit, MD.N_EST)), ("test", slice(MD.N_EST, len(V)))):
            e = yh[sl] - Fo[sl]
            r[f"{nm}_rmse"] = float(np.sqrt(np.mean(e**2)))
            r[f"stored_{nm}_rmse"] = stored.get(f"{nm}_rmse")
        res["seeds"][str(s)] = r
        print(f"s{s}：試験 {r['test_rmse']:.6f}（保存 {r['stored_test_rmse']:.6f}）", flush=True)
    res["count"] = snapshot()
    (out / "mr_reject.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print("PHHyst._core の呼び出し（被開平数の数）：", res["count"], flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["mr112", "mr_own0", "search", "search_phys0", "bw_reject", "bw_cycle_reject", "mr_reject"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--roots", nargs="*", default=None, help="重みを探す runs の根（順に）。既定：<out>/runs，リポジトリの runs")
    ap.add_argument("--roots-search", nargs="*", default=None)
    ap.add_argument("--negdir", default=str(NEG_DIR))
    ap.add_argument("--only", type=int, nargs="*", default=None, help="MR_MODELS_ALL の番号（13・14 は速度の中心が物理の 0 の版，15〜17 は E55 の pH NN・DMLP，18 は公式の散逸的な neural ODE，19 は提案の緩和なし）")
    ap.add_argument("--cond", default=None, help="mr112：--only で 1 つ選んだモデルの条件（runs/mrdamper/<cond>）を差し替える（E55）")
    ap.add_argument("--kind", default="free", choices=["free", "passive", "subnet", "free_vzero", "passive_vzero"])
    ap.add_argument("-P", type=int, default=8)
    ap.add_argument("--datasets", nargs="*", default=None, help="bw_reject：データを絞る（既定：LIT + EXT）")
    ap.add_argument("--tag", default="", help="bw_reject：出力の名前 bw_reject<tag>.json")
    ap.add_argument("--prefix", default="", help="search：読む探索の結果の名前の頭（phys0_ なら物理の速度で平均 0 の探索）")
    ap.add_argument("--T", type=float, default=1.0, help="search_phys0：周期 [s]")
    ap.add_argument("--min-scale", type=float, default=0.0, help="search_phys0：振幅の下限（最大の振幅に対する比）")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    a.roots = a.roots or [str(out / "runs"), str(ROOT / "runs")]
    t0 = time.time()
    {"mr112": lambda a: part_mr112(a), "mr_own0": lambda a: part_mr112(a, own0=True), "search": part_search,
     "search_phys0": part_search_phys0,
     "bw_reject": part_bw_reject, "bw_cycle_reject": part_bw_cycle_reject, "mr_reject": part_mr_reject}[a.part](a)
    print(f"{a.part}：計 {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
