#!/usr/bin/env python3
"""oscsysid/phys.py（古典的な物理モデルの比較相手）の確かめ.

  1. boucwen_phys に真のパラメータを入れて（この試験の中だけ。学習の初期値には使わない），公式のシミュレータ
     （scripts/boucwen_sim.py の Newmark 法 15 kHz＋decimate）の出力を 750 Hz の RK4 でどこまで再現するか
     （a）公式の検証の multisine（data/<データ>/ の test_interp。文献の手順：2 周期回して 2 周期目）
     （b）新しく作った短い multisine を boucwen_sim で回したもの（3 周期回して 3 周期目）
  2. MR ダンパのモデルの積分法の誤差（細かい RK4 との差）と 1 標本あたりの時間（MR のデータの入力。値は表示しない）
  3. 状態 0・指数を学習する設定で，勾配が有限か

  .venv/bin/python scripts/test_phys.py [--data boucwen_v1_1p] [--skip-mr]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from oscsysid.data import load_dataset  # noqa: E402
from oscsysid.phys import BoucWenPhys, MRBoucWen, MRSpencer  # noqa: E402
from oscsysid.train import Normalizer  # noqa: E402

TRUTH = {"m": 2.0, "c": 10.0, "k": 5e4, "alpha": 5e4, "beta": 1e3, "gamma": 0.8, "delta": -1.1, "nu": 1.0}
TS = 1 / 750


@torch.no_grad()
def run(model, u, x0=None):
    """u: (L,) 正規化した入力。状態 0 から回し，正規化した出力 (L,) を返す."""
    U = torch.as_tensor(u, dtype=torch.float64)[None, :, None]
    x = torch.zeros(1, model.n_x, dtype=torch.float64) if x0 is None else x0
    nxt = getattr(model, "uses_next_input", False); L = U.shape[1]; out = []
    for k in range(L):
        out.append(model.output(x, U[:, k]))
        x = model.step(x, U[:, k], U[:, min(k + 1, L - 1)]) if nxt else model.step(x, U[:, k])
    return torch.cat(out, 0)[:, 0].numpy()


def truth_model(norm, substeps, nu=1.0, interp="quadratic"):
    m = BoucWenPhys(1, 1, substeps=substeps, nu=nu, input_interp=interp).double()
    m.set_physical(TRUTH, float(norm.um[0]), float(norm.us[0]), float(norm.ym[0]), float(norm.ys[0]), TS)
    return m


def test_boucwen(data):
    cfg, ds = load_dataset(ROOT / "data", data)
    norm = Normalizer(ds["train"]["u"], ds["train"]["y"])
    u, y = ds["test_interp"]["u"][0, :, 0], ds["test_interp"]["y"][0, :, 0]
    print(f"[1a] 公式の検証 multisine（{len(u)} 点，y の標準偏差 {y.std() * 1e6:.1f} µm）を真のパラメータで（2 周期目）")
    for interp, S, nu in (("linear", 2, 1.0), ("linear", 4, 1.0), ("quadratic", 1, 1.0), ("quadratic", 2, 1.0),
                          ("quadratic", 4, 1.0), ("quadratic", 2, None)):   # None：ν を学習する設定に ν = 1 を入れたもの
        m = truth_model(norm, S, nu, interp)
        t0 = time.time()
        yh = norm.y_inv(run(m, norm.u(np.concatenate([u, u])))[:, None])[len(u):, 0]
        e = yh - y
        print(f"   {interp} substeps {S}{' （ν を学習する設定）' if nu is None else ''}: RMSE {np.sqrt(np.mean(e**2)) * 1e6:.3f} µm"
              f"（相対 {np.sqrt(np.mean(e**2)) / y.std():.2e}，{time.time() - t0:.1f} s）")
    # (1a') 公式の sinesweep（文献の手順：静止から回し，先頭 2000 点を除く）。入力は 18〜52 Hz に収まる（10-17 に追加）
    us_, ys_ = ds["test_sinesweep"]["u"][0, :, 0], ds["test_sinesweep"]["y"][0, :, 0]
    print(f"[1a'] 公式の sinesweep（{len(us_)} 点）を真のパラメータで（静止から，先頭 2000 点を除く）")
    for interp, S in (("zoh", 4), ("linear", 2), ("linear", 4), ("quadratic", 1), ("quadratic", 2), ("quadratic", 4)):
        m = truth_model(norm, S, 1.0, interp)
        e = (norm.y_inv(run(m, norm.u(us_))[:, None])[:, 0] - ys_)[2000:]
        print(f"   {interp} substeps {S}: RMSE {np.sqrt(np.mean(e**2)) * 1e6:.3f} µm")
    # 自前で回した physical() の往復
    p = truth_model(norm, 2).physical(float(norm.um[0]), float(norm.us[0]), float(norm.ym[0]), float(norm.ys[0]), TS)
    print("   physical() の往復：", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in p.items()})

    # (b) 新しい短い multisine を公式のシミュレータで
    import boucwen_sim as bs
    rng = np.random.default_rng(1)
    N, P = 2048, 3
    f = np.fft.rfftfreq(N, TS); Uf = np.zeros(len(f), complex)
    band = (f >= 5) & (f <= 150); Uf[band] = np.exp(2j * np.pi * rng.random(band.sum()))
    us = np.fft.irfft(Uf, N); us *= 50 / us.std()
    yref = bs.decimate(bs.newmark(np.tile(bs.upsample_periodic(us), P + 1)))[(P - 1) * N:P * N]
    print(f"[1b] 新しい multisine（{N} 点，RMS 50 N，5〜150 Hz）を boucwen_sim（Newmark 15 kHz＋decimate）で（3 周期目）")
    for interp, S in (("linear", 2), ("quadratic", 1), ("quadratic", 2), ("quadratic", 4)):
        m = truth_model(norm, S, 1.0, interp)
        yh = norm.y_inv(run(m, norm.u(np.tile(us, P)))[:, None])[(P - 1) * N:, 0]
        e = yh - yref
        print(f"   {interp} substeps {S}: RMSE {np.sqrt(np.mean(e**2)) * 1e6:.3f} µm（相対 {np.sqrt(np.mean(e**2)) / yref.std():.2e}）")


def test_mr():
    d = np.load(ROOT / "data" / "mrdamper" / "data.npz"); V = d["V"]
    un = (V - V[:2000].mean()) / V[:2000].std()
    print("[2] MR ダンパのモデル：積分法の誤差（細かい RK4（小刻み 128）との差，正規化した力の RMSE）と速さ")
    for cls in (MRBoucWen, MRSpencer):
        for seed in range(4):
            torch.manual_seed(seed)
            ref = cls(1, 1, substeps=128, sign=-1.0).double()
            yr = run(ref, un[:1600])
            msg = []
            for integ, S in (("rk4", 4), ("rk4", 8), ("implicit", 2), ("implicit", 4)):
                m = cls(1, 1, substeps=S, integrator=integ, sign=-1.0).double(); m.load_state_dict(ref.state_dict())
                t0 = time.time(); yh = run(m, un[:1600]); t = (time.time() - t0) / 1600 * 1e6
                err = np.sqrt(np.mean((yh - yr)**2)) if np.isfinite(yh).all() else float("inf")
                msg.append(f"{integ}{S} {err:.1e}（{t:.0f} µs/標本）")
            print(f"   {cls.__name__} seed {seed}（出力の標準偏差 {yr.std():.2f}）: " + "，".join(msg))


def test_grad():
    print("[3] 状態 0・指数を学習する設定での勾配")
    for cls, kw in ((BoucWenPhys, {}), (MRBoucWen, {}), (MRBoucWen, {"integrator": "implicit"}), (MRSpencer, {}),
                    (MRSpencer, {"integrator": "implicit"})):
        torch.manual_seed(0)
        m = cls(1, 1, **kw).double()
        x = torch.zeros(4, m.n_x, dtype=torch.float64)
        u = torch.tensor([[0.0], [0.5], [-1.0], [0.0]], dtype=torch.float64)
        loss = 0.0
        for _ in range(5):
            loss = loss + (m.output(x, u)**2).sum()
            x = m.step(x, u, u)
        loss.backward()
        ok = all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
        print(f"   {cls.__name__} {kw}: 勾配が有限 {ok}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="boucwen_v1_1p")
    ap.add_argument("--skip-mr", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(1)
    test_grad()
    test_boucwen(a.data)
    if not a.skip_mr:
        test_mr()
