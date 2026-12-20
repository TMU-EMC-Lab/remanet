#!/usr/bin/env python3
"""MR ダンパの閉ループで，pH NN の超過が「モデルが始めに蓄えていたエネルギー」で説明できるかを確かめる（11-26 夜，集計だけ）.

mr_closed_loop.py の res_*.json の D_max_J（ダンパが構造に渡した正味のエネルギーの最大 [J]）を，モデルの始めの蓄積
E_init = C·(H(x_0) − min_x H(x)) [J] と比べる（C は mr_closed_loop の換算 0.01·σ_F·σ_V·Δt，H は model.energy。energy は
(r/Δt)·H で，モデルの刻み dt は energy の中に入っている）。x_0 は mr_closed_loop.simulate と同じ助走（一定の入力で 2000 標本）の
あとの状態で，同じ seed・同じ速度の 0 の配置で共通。min H は L-BFGS（始点は x_0・0・乱数 20 個）で数値的に求める.
  超過（原稿の数え方）    ：D_max_norm > 1e-6
  始めの蓄積を数えた超過  ：(D_max_J − E_init) / E_ref > 1e-6（E_ref = E_s(0) + Σ|Δt P v̄|，最後の値）
評価の台本（mr_closed_loop.py）は変えない.

  python scripts/e67_mr_dtot_check.py <名前>=<mr_closed_loop の鍵> ...      # 名前は runs_e67/_mr_closed/<名前>
"""
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import mr_closed_loop as M  # noqa: E402

TOL = 1e-6


def hmin(m, x0):
    best = float(m.energy(x0)[:, 0].min())
    g = torch.Generator().manual_seed(0)
    starts = [x0.clone(), torch.zeros_like(x0)] + [torch.randn(x0.shape, generator=g, dtype=x0.dtype) * 2 for _ in range(20)]
    for s in starts:
        x = s.clone().requires_grad_(True)
        opt = torch.optim.LBFGS([x], lr=1.0, max_iter=500, tolerance_grad=0, tolerance_change=0, line_search_fn="strong_wolfe")

        def cl():
            opt.zero_grad(); e = m.energy(x)[:, 0].sum(); e.backward(); return e
        try:
            opt.step(cl)
        except Exception:                                           # noqa: BLE001
            continue
        with torch.no_grad():
            v = float(m.energy(x)[:, 0].min())
        if v == v:
            best = min(best, v)
    return best


def main():
    torch.set_num_threads(1)
    st0 = M.mr_stats()
    for spec in sys.argv[1:]:
        name, key = spec.split("=")
        d = ROOT / "runs_e67/_mr_closed" / name
        n_rows = n_exc = n_exc_init = 0; seeds_exc, seeds_init = set(), set(); worst = None
        for f in sorted(d.glob(f"res_{key}_s*.json")):
            r = json.loads(f.read_text())
            run = Path(r["run"]); run = run if run.is_absolute() else ROOT / run
            st = dict(st0)
            import mrdamper as MD
            if MD.run_vel_center(run) == "zero":
                st = {**st, "um_data": st["um"], "um": 0.0}
            W = M.load_model("torch", run, st)
            uz = torch.tensor([W.u_own0], dtype=torch.float64)
            with torch.no_grad():
                x = W.init(1, uz)
                for _ in range(M.N_SETTLE):
                    x = W.step(x, uz)
                H0 = float(W.energy(x)[0])
            Hm = hmin(W.m, x.detach().clone())
            E_init = W.C * (H0 - min(Hm, H0))
            for row in r["rows"]:
                if row["zero"] != "model" or row["D_max_J"] is None:
                    continue
                n_rows += 1
                Eref = row["E_s0"] + (row["W_ext_abs"] or 0.0)
                exc = row["D_max_norm"] is not None and row["D_max_norm"] > TOL
                e2 = (row["D_max_J"] - E_init) / Eref
                if exc:
                    n_exc += 1; seeds_exc.add(r["seed"])
                if e2 > TOL:
                    n_exc_init += 1; seeds_init.add(r["seed"])
                if worst is None or e2 > worst[0]:
                    worst = (e2, r["seed"], row["kind"], row["f"], row["R"], row["v0_frac"], row["P0"])
            print(f"  {name} s{r['seed']}：H0 {H0:.4g}，min H {Hm:.4g}，始めの蓄積 {E_init:.3e} J", flush=True)
        print(f"{name}：配置 {n_rows}，超過 {n_exc}（seed {sorted(seeds_exc)}），始めの蓄積を数えた超過 {n_exc_init}（seed {sorted(seeds_init)}），"
              f"(D − 始めの蓄積)/E_ref の最大 {worst[0]:.3g}（seed {worst[1]}，{worst[2:]}）", flush=True)


if __name__ == "__main__":
    main()
