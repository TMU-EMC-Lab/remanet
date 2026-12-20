#!/usr/bin/env python3
"""E55 課題 F（11-06）：陰的な求解の反復を打ち切ったとき，モデル自身のエネルギーの不等式が破れるかを，補正あり・なしで数える（評価だけ）.

  python scripts/e55_iter_cut.py run --kind mr_dg --cond <条件> --seed 0 --roots <runs の根 ...> --out <dir>
  python scripts/e55_iter_cut.py run --kind bw_dg|bw_prop --run <run のフォルダ> --out <dir>
  python scripts/e55_iter_cut.py summarize --out <dir>

対象
  mr_dg   ：MR ダンパの pH NN（離散勾配，oscsysid/phnn_mr.PHNNDGPort）。実測の記録 3 499 点を状態 0 から自由走行。
            破れ v_k = energy(x_{k+1}) − energy(x_k) − s(y_k − F₀)u_k（端子の不等式。energy = (r/Δt)H）。誤差は試験 [2000, 3499) の RMSE [N]
  bw_dg   ：Bouc–Wen の pH NN（離散勾配，phnn_dg.PHNNDG）。試験の multisine を，最初の n_lag 点からエンコーダで初期状態を作って回す。
            破れ v_k = H(x_{k+1}) − H(x_k) − 供給_k（step(return_supply=True) の供給）。誤差は RMSE [µm]
  bw_prop ：Bouc–Wen の提案（models.PHHyst）。同じ回し方。破れ v_k = E(x_{k+1}) − E(x_k) − 供給_k
設定：補正（energy_fix）あり・なし × 反復の回数 K ∈ {1, 2, 5, 収束まで（離散勾配の不動点反復は 50 回，提案のニュートン法は 20 回）}。
  学習済みの重みはそのままで，読み込んだモデルの dg_iters と energy_fix だけを替える（学習時は離散勾配 pH NN が 5 回，提案が 2 回，どちらも補正あり）。
記録（設定ごと・seed ごと）
  viol_max      ：v_k の最大（正なら不等式の破れ）。viol_max_rel はそれを軌道の上のエネルギーの幅（最大 − 最小）で割った値
  n_viol        ：v_k > 1e-9 × エネルギーの幅 の標本の数（／全標本）
  rmse          ：誤差
  収束の度合い  ：同じ状態から K 回と K + 3 回で 1 標本進めた結果の差 δ_k = max|x_K − x_{K+3}| / max(1, max|x|)。
                  n_unconverged は δ_k > 1e-8 の標本の数，n_unconverged_1e4 は δ_k > 1e-4 の標本の数，iter_diff_max・iter_diff_med は δ_k の最大と中央値
                  （不動点反復は 1 回ごとに誤差が数分の 1 になるだけなので，5 回では 1e-8 まで届かない。しきい値 2 つと大きさそのものを残す）
補正ありのときの追加の記録（11-06）：同じ状態・同じ入力から補正なしで 1 標本進めた結果と比べ，
  n_replaced   ：次の状態が違う標本の数（補正が刻みを置き換えた・捨てた標本。差 > 1e-12·max(1, |x|)）
  dy_fix_max   ：補正による出力の変化の最大（mr_dg はその標本の力 [N]，bw_* は次の標本の変位 [µm]）。dy_fix_med は置き換えた標本での中央値
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))

KS = {"mr_dg": [1, 2, 5, 50], "bw_dg": [1, 2, 5, 50], "bw_prop": [1, 2, 5, 20]}


def traj_stats(E, viol, n_unc, rmse, K, fix, t0, rep=None):
    E, viol, dl = np.asarray(E), np.asarray(viol), np.asarray(n_unc, float)
    extra = {}
    if rep:
        dx, dy = np.asarray([r[0] for r in rep]), np.asarray([r[1] for r in rep])
        hit = dx > 1e-12
        extra = {"n_replaced": int(hit.sum()), "dy_fix_max": float(dy.max()), "dy_fix_med": float(np.median(dy[hit])) if hit.any() else 0.0}
    n_unc = int((~(dl <= 1e-8)).sum())
    rng = float(E.max() - E.min()) or 1.0
    return {"K": K, "energy_fix": fix, "n_unconverged_1e4": int((~(dl <= 1e-4)).sum()), "iter_diff_max": float(np.nanmax(dl)) if np.isfinite(dl).any() else float("inf"),
            "iter_diff_med": float(np.nanmedian(dl)), "viol_max": float(viol.max()), "viol_max_rel": float(viol.max() / rng), "n_viol": int((viol > 1e-9 * rng).sum()),
            "n_steps": int(len(viol)), "energy_range": rng, "rmse": rmse, "n_unconverged": int(n_unc), "finite": bool(np.isfinite(viol).all()), "time_s": time.time() - t0, **extra}


def differs(a, b):
    """δ = max|a − b| / max(1, max|a|)（有限でなければ inf）."""
    if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
        return float("inf")
    return float((a - b).abs().amax()) / max(1.0, float(a.abs().amax()))


@torch.no_grad()
def run_mr(a):
    import mr_closed_loop as CL
    import mrdamper as MD
    run = CL.find_run(a.roots, a.cond, a.seed)
    st = CL.mr_stats()
    if MD.run_vel_center(run) == "zero":
        st = {**st, "um_data": st["um"], "um": 0.0}
    m = CL.TorchWrap(run, st).m
    d = np.load(ROOT / "data" / "mrdamper" / "data.npz"); V, Fo = d["V"].astype(float), d["F"].astype(float)
    un = torch.tensor((V - st["um"]) / st["us"])
    y0 = m.y0 if m.y0 is not None else 0.0
    out = []
    for fix in (True, False):
        for K in KS["mr_dg"]:
            t0 = time.time()
            x = torch.zeros(1, m.n_x); E, viol, ys, n_unc, rep = [], [], [], [], []
            for k in range(len(un)):
                u = un[k].reshape(1, 1)
                m.dg_iters, m.energy_fix = K + 3, fix; m._port_cache = None
                x_more = m.step(x, u.clone()); m._port_cache = None
                m.dg_iters = K
                if fix:                                          # 補正なしの同じ刻み
                    m.energy_fix = False; uc = u.clone()
                    y_nf = m.output(x, uc); x_nf = m.step(x, uc); m._port_cache = None; m.energy_fix = True
                y = m.output(x, u); x1 = m.step(x, u)
                if fix:
                    rep.append((differs(x1, x_nf), abs(float(y - y_nf)) * st["ys"]))
                n_unc.append(differs(x1, x_more))
                e0 = float(m.energy(x))
                viol.append(float(m.energy(x1)) - e0 - float(m.sign * (y - y0) * u)); E.append(e0); ys.append(float(y))
                x = x1
            F = np.array(ys) * st["ys"] + st["ym"]
            rmse = float(np.sqrt(np.mean((F[2000:] - Fo[2000:])**2))) if np.isfinite(F).all() else float("inf")
            out.append(traj_stats(E, viol, n_unc, rmse, K, fix, t0, rep)); print(out[-1], flush=True)
    return {"kind": "mr_dg", "cond": a.cond, "seed": a.seed, "run": str(run), "unit": "N", "rows": out}


@torch.no_grad()
def run_bw(a):
    from eval_hyst import load_run
    run = Path(a.run)
    args, cfg, ds, norm, model, enc = load_run(run)
    n_lag = args["n_lag"]
    u = torch.as_tensor(norm.u(ds["test_interp"]["u"])); yv = torch.as_tensor(norm.y(ds["test_interp"]["y"]))
    ref = ds["test_interp"]["x"][..., :1] if "x" in ds["test_interp"] else ds["test_interp"]["y"]
    L = u.shape[1] if a.steps <= 0 else min(u.shape[1], n_lag + a.steps)
    out = []
    for fix in (True, False):
        for K in KS[a.kind]:
            t0 = time.time()
            x = enc(u[:, :n_lag], yv[:, :n_lag]); E, viol, ys, n_unc, rep = [], [], [], [], []
            ysc = float(norm.ys[0]) * 1e6
            for k in range(n_lag, L):
                un_ = u[:, min(k + 1, L - 1)]
                model.dg_iters, model.energy_fix = K + 3, fix
                x_more = model.step(x, u[:, k], un_)
                model.dg_iters = K
                ys.append(model.output(x, u[:, k])[:, 0])
                e0 = model.energy(x)
                x1, s_ = model.step(x, u[:, k], un_, return_supply=True)
                if fix:
                    model.energy_fix = False
                    x_nf = model.step(x, u[:, k], un_); model.energy_fix = True
                    rep.append((differs(x1, x_nf), abs(float(model.output(x1, un_)[0, 0] - model.output(x_nf, un_)[0, 0])) * ysc))
                n_unc.append(differs(x1, x_more))
                viol.append(float((model.energy(x1) - e0 - s_)[0, 0])); E.append(float(e0[0, 0]))
                x = x1
            yh = norm.y_inv(torch.stack(ys, 1).numpy()[..., None])
            e = yh - ref[:, n_lag:L]
            rmse = float(np.sqrt(np.mean(e**2)) * 1e6) if np.isfinite(yh).all() else float("inf")
            out.append(traj_stats(E, viol, n_unc, rmse, K, fix, t0, rep)); print(out[-1], flush=True)
    return {"kind": a.kind, "cond": run.parent.name, "seed": int(run.name[1:]), "run": str(run), "unit": "µm", "rows": out,
            "trained": {"dg_iters": json.loads(args["model_kw"]).get("dg_iters"), "energy_fix": json.loads(args["model_kw"]).get("energy_fix")}}


def summarize(a):
    res = {}
    for f in sorted(glob.glob(str(Path(a.out) / "iter_*.json"))):
        r = json.loads(Path(f).read_text())
        res.setdefault((r["kind"], r["cond"], r["unit"]), []).append(r)
    L = ["# E55 課題 F：反復の打ち切りと補正（自動生成：scripts/e55_iter_cut.py）", ""]
    for (kind, cond, unit), rs in res.items():
        L += [f"## {kind}：{cond}（seed {sorted(r['seed'] for r in rs)}）", "",
              f"| 補正 | 反復 | 破れた標本／全標本 | 破れた seed | 破れの最大／エネルギーの幅 | 誤差の中央値 [{unit}] | δ > 1e-8 の標本／全標本 | δ > 1e-4 の標本 | δ の最大 | 補正が置き換えた標本／全標本 | 補正による出力の変化の最大 [{unit}] | 有限でない seed |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for i in range(len(rs[0]["rows"])):
            rows = [r["rows"][i] for r in rs]
            r0 = rows[0]
            L.append(f"| {'あり' if r0['energy_fix'] else 'なし'} | {r0['K']} | {sum(x['n_viol'] for x in rows)}／{sum(x['n_steps'] for x in rows)} | "
                     f"{sum(1 for x in rows if x['n_viol'] > 0)}／{len(rows)} | {max(x['viol_max_rel'] for x in rows):.2e} | "
                     f"{np.median([x['rmse'] for x in rows]):.3g} | {sum(x['n_unconverged'] for x in rows)}／{sum(x['n_steps'] for x in rows)} | "
                     f"{sum(x['n_unconverged_1e4'] for x in rows)} | {max(x['iter_diff_max'] for x in rows):.1e} | "
                     + (f"{sum(x['n_replaced'] for x in rows)}／{sum(x['n_steps'] for x in rows)} | {max(x['dy_fix_max'] for x in rows):.3g} | " if 'n_replaced' in r0 else "– | – | ") +
                     f"{sum(1 for x in rows if not x['finite'])} |")
        L.append("")
    txt = "\n".join(L)
    (Path(a.out) / "iter_cut.md").write_text(txt); print(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["run", "summarize"])
    ap.add_argument("--kind", choices=list(KS))
    ap.add_argument("--cond"); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--roots", nargs="*", default=[])
    ap.add_argument("--run")
    ap.add_argument("--steps", type=int, default=0, help="bw_*：回す標本の数（0 なら試験の全長）")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    if a.part == "summarize":
        summarize(a); return
    torch.set_num_threads(1); torch.set_default_dtype(torch.float64)
    r = run_mr(a) if a.kind == "mr_dg" else run_bw(a)
    (Path(a.out) / f"iter_{r['kind']}_{r['cond']}_s{r['seed']}.json").write_text(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
