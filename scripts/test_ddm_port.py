#!/usr/bin/env python3
"""ddm_port（oscsysid/ddm_port.py：Okamoto & Kojima の公式のモデルを端子で包んだもの）の確認（11-06，E55 の課題 I）.

  OSC_THREADS=1 <専用の venv>/bin/python scripts/test_ddm_port.py [--timing]

1. パラメータの数（状態 3・4，幅 32，1 層）
2. step / output が公式の forward（torchdiffeq の odeint，method="euler"，標本の時刻の格子）と同じ軌道・出力になる
   （Δt は 2 進数で正確な 0.25。公式の get_u_t は floor(t/Δt) で入力の番号を決めるので，0.3 などでは丸めで 1 つ前の入力を拾う刻みがある）
3. ε → 0 では連続時間の点ごとの不等式 ∇V·(f_new + g_new u) ≤ h·u が成り立つ。既定の ε（ε_P = 1.0）での破れの大きさを表示する
4. Euler の 1 歩の破れ ΔV − Δt·h·u − Δt·(連続時間の破れ) = Δt²‖ẋ‖²（V が 2 次なので厳密）
5. no_grad の中で動く・勾配が流れる・重みの保存と読み込み・.double()
6. 射影の大きさの正則化（reg > 0）が有限の値を返す
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from oscsysid.models import MODELS, n_params  # noqa: E402

FAIL = []


def check(name, ok, msg=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  {msg}" if msg else ""), flush=True)
    if not ok:
        FAIL.append(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timing", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OSC_THREADS", "1")))
    torch.set_default_dtype(torch.float64)
    M = MODELS["ddm_port"]
    # 1
    for n, want in ((3, 779), (4, 973)):
        torch.manual_seed(0)
        m = M(1, 1, n_x=n)
        check(f"パラメータの数 n_x = {n}", n_params(m) == want, f"{n_params(m)}（見込み {want}）")
    # 2 公式の forward と同じ
    torch.manual_seed(1)
    m = M(1, 1, n_x=3, dt=0.25)
    B, L = 4, 40
    u = torch.randn(L, B, 1); x0 = 0.3 * torch.randn(B, 3)
    t = torch.arange(L) * 0.25
    y_off, x_off = m.core(x0, u, torch.tensor(0.25), t)                    # 公式：y = h(x_sol)，x_sol（時刻 × バッチ × 状態）
    x = x0; xs, hs = [], []
    for k in range(L):
        xs.append(x); hs.append(m._proj(x)[2]); x = m.step(x, u[k])
    xs, hs = torch.stack(xs), torch.stack(hs)
    check("公式の forward（odeint，euler）と同じ状態", float((xs - x_off).abs().max()) < 1e-10, f"最大の差 {float((xs - x_off).abs().max()):.2e}")
    check("公式の forward と同じ出力 h(x)", float((hs - y_off).abs().max()) < 1e-10, f"最大の差 {float((hs - y_off).abs().max()):.2e}")
    # 3・4 不等式
    for eps, nm in ((1e-12, "ε = 1e-12"), (None, "既定の ε（ε_P = 1.0，ε_f = ε_g = 0.01）")):
        torch.manual_seed(2)
        kw = {} if eps is None else dict(eps_P=eps, eps_f=eps, eps_g=eps)
        m = M(1, 1, n_x=3, dt=0.3, **kw)
        x = torch.randn(2000, 3) * torch.logspace(-3, 0.5, 2000)[:, None]; uu = torch.randn(2000, 1)
        with torch.no_grad():
            x1, dv, ct = m.one_step(x, uu)
            v = m.rhs(x, uu)
        if eps is not None:
            check(f"連続時間の点ごとの不等式（{nm}）", float(ct.max()) <= 1e-8, f"最大 {float(ct.max()):.2e}")
        else:
            print(f"     連続時間の点ごとの破れ（{nm}）：破れた点 {int((ct > 1e-12).sum())}／2000，最大 {float(ct.max()):.3e}")
        r = dv - m.dt * ct - m.dt**2 * (v**2).sum(1)
        check(f"Euler の 1 歩の破れ = Δt·(連続時間) + Δt²‖ẋ‖²（{nm}）", float(r.abs().max()) < 1e-9, f"残差 {float(r.abs().max()):.2e}")
        print(f"     Euler の 1 歩の破れ：破れた点 {int((dv > 1e-12).sum())}／2000，最大 {float(dv.max()):.3e}")
    # 5
    torch.manual_seed(3)
    m = M(1, 1, n_x=3)
    x = torch.zeros(2, 3); uu = torch.randn(2, 1)
    with torch.no_grad():
        y = m.output(x, uu); x1 = m.step(x, uu)
    check("no_grad の中で動く", bool(torch.isfinite(y).all() and torch.isfinite(x1).all()) and not y.requires_grad)
    xk = torch.zeros(2, 3); loss = 0.0
    for k in range(20):
        loss = loss + (m.output(xk, uu)**2).mean(); xk = m.step(xk, uu)
    loss.backward()
    g = [p.grad for p in m.parameters()]
    check("勾配が流れる", all(gi is not None and torch.isfinite(gi).all() for gi in g), f"勾配のない重み {sum(gi is None for gi in g)}")
    m2 = M(1, 1, n_x=3); m2.load_state_dict(m.state_dict())
    with torch.no_grad():
        d = float((m2.output(x1, uu) - m.output(x1, uu)).abs().max())
    check("重みの保存と読み込み", d == 0.0, f"差 {d:.1e}")
    m2 = m2.double().eval()
    with torch.no_grad():
        check(".double() の後も動く", bool(torch.isfinite(m2.step(x1, uu)).all()))
    # 6
    torch.manual_seed(4)
    m = M(1, 1, n_x=3, reg=1e-3)
    r1, r2, r3 = m.reg_loss(), m.reg_loss(fixed=True), m.reg_loss(fixed=True)
    check("射影の大きさの正則化", bool(torch.isfinite(r1)) and float(r2) == float(r3), f"{float(r1):.3e}，固定の点 {float(r2):.3e}")
    check("reg = 0 では None", M(1, 1, n_x=3).reg_loss() is None)
    if a.timing:
        for n, dt in ((3, 0.3), (4, 0.3)):
            torch.manual_seed(0)
            m = M(1, 1, n_x=n, dt=dt)
            opt = torch.optim.Adam(m.parameters(), 1e-3)
            ub = torch.randn(16, 200, 1); t0 = time.time()
            for _ in range(5):
                x = torch.zeros(16, n); ys = []
                for k in range(200):
                    ys.append(m.output(x, ub[:, k])); x = m.step(x, ub[:, k])
                l = (torch.stack(ys, 1)**2).mean(); opt.zero_grad(); l.backward(); opt.step()
            print(f"     学習の 1 反復（16 × 200，n_x = {n}）：{(time.time() - t0) / 5:.2f} s")
    print("\n" + ("すべて ok" if not FAIL else f"FAIL: {FAIL}"))
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
