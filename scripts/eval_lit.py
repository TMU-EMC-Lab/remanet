#!/usr/bin/env python3
"""Bouc–Wen のベンチマークを，文献と同じ評価の手順で測り直す（学習済みの run をそのまま使う）.

  python scripts/eval_lit.py 'runs/boucwen_v1_1p/*/s*' [-P 24]     # 結果は <run>/eval_lit.json

文献の手順（Schoukens 2021，Schoukens & Tóth 2020 など。文献_BoucWen_公表値_20261014.md の 1 節）：
  multisine：試験の入力を 2 周期続けて回し，2 周期目（8192 点すべて）の誤差を取る（定常状態での誤差）
  sinesweep：初期状態 0 から回し，先頭 2000 点を除いて誤差を取る
こちらの学習時の評価（result.json）は，試験の先頭 50 点の出力からエンコーダで初期状態を推定していた。ここでは出力を
使わず，「入力 0・出力 0 の履歴」をエンコーダに渡した静止状態から始める（実機のように止まった状態から回す）。
"""
import argparse
import glob
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))

SKIP_SWEEP = 2000


@torch.no_grad()
def free_run(model, enc, norm, n_lag, u):
    """静止状態から入力 u（元の単位，形 (L, n_u)）で回し，出力（元の単位，(L,)）を返す."""
    n_u = u.shape[-1]
    u0 = torch.as_tensor(norm.u(np.zeros((1, n_lag, n_u))))
    y0 = torch.as_tensor(norm.y(np.zeros((1, n_lag, 1))))
    x = enc(u0, y0)
    un = torch.as_tensor(norm.u(u[None]))
    L = un.shape[1]; nxt = getattr(model, "uses_next_input", False)
    out = []
    for k in range(L):
        out.append(model.output(x, un[:, k])[:, 0])
        x = model.step(x, un[:, k], un[:, min(k + 1, L - 1)]) if nxt else model.step(x, un[:, k])
    return norm.y_inv(torch.stack(out, 1).numpy()[0][:, None])[:, 0]


def one(run):
    torch.set_num_threads(1)
    from eval_hyst import load_run
    run = Path(run)
    a, cfg, ds, norm, model, enc = load_run(run)
    n_lag = a["n_lag"]; out = {}
    u, y = ds["test_interp"]["u"][0], ds["test_interp"]["y"][0, :, 0]
    yh = free_run(model, enc, norm, n_lag, np.concatenate([u, u]))[len(u):]
    out["multisine_rmse"] = float(np.sqrt(np.mean((yh - y)**2))) if np.isfinite(yh).all() else float("inf")
    u, y = ds["test_sinesweep"]["u"][0], ds["test_sinesweep"]["y"][0, :, 0]
    yh = free_run(model, enc, norm, n_lag, u)[SKIP_SWEEP:]
    out["sinesweep_rmse"] = float(np.sqrt(np.mean((yh - y[SKIP_SWEEP:])**2))) if np.isfinite(yh).all() else float("inf")
    (run / "eval_lit.json").write_text(json.dumps(out, indent=1))
    return str(run.relative_to(ROOT)), {k: round(v * 1e6, 2) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("patterns", nargs="+")
    ap.add_argument("-P", type=int, default=8)
    a = ap.parse_args()
    runs = [d for p in a.patterns for d in sorted(glob.glob(str(ROOT / p)))
            if (Path(d) / "result.json").exists() and not (Path(d) / "eval_lit.json").exists()]
    with ProcessPoolExecutor(a.P) as ex:
        for name, r in ex.map(one, runs):
            print(name, r, flush=True)


if __name__ == "__main__":
    main()
