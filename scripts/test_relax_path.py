#!/usr/bin/env python3
"""静止で 0 になる緩和（relax="path"，E55 課題 M）の確認。学習の前に研究室の計算機で回す（重みは乱数，データは使わない）.

  OSC_THREADS=1 <venv>/bin/python scripts/test_relax_path.py --g-max 100

0. パラメータの数（MR 813＝今の relax="input" と同じ）と初期の g（MR ≈ 0.0067，振動子 ≈ 0.018）
1. 不動点：振動子は p = 0，u = 0，V'(q*) + Σz* = 0 で 1 標本動かない（長く回しても動かない）。
   MR は u = 0 でどの (q, z) も動かず，割線の力が z に一致する（y = s·r·Σ w_j z_j + y0）。NaN なし。
2. 受動性：乱数のパラメータ，刻み，反復の回数で正の破れがない（丸めの範囲）。
   振動子 ΔH ≤ 供給（energy_fix），MR r·ΔH ≤ s(y − y0)·Δq。
3. 縮みの下限：緩和の段だけの縮みの積 ≥ exp(−g_max·L)。MR は L = Σ|u_k|，振動子は小刻みごとの (h/2)(|p_a| + |p_b|) の和。
   g が飽和する重み（g ≈ g_max）でも確かめる。MR は実際の step が「経路 / (1 + κ)」とビット単位で一致することも見る。
"""
from __future__ import annotations

import argparse
import itertools
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from oscsysid.models import MODELS, n_params  # noqa: E402

FAIL = []
QUICK = False


def grid(*axes):
    """--quick なら各軸を 1 つおきにして回す（全部の組は時間がかかる）."""
    return itertools.product(*[a[::2] if QUICK else a for a in axes])


def check(name, ok, msg=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  {msg}" if msg else ""), flush=True)
    if not ok:
        FAIL.append(name)


def jiggle(model, sd=0.5, saturate=False):
    """パラメータを乱数でずらす（どのパラメータでも成り立つことを見る）。saturate なら g ≈ g_max にする."""
    with torch.no_grad():
        for n, p in model.named_parameters():
            p.add_(sd * torch.randn_like(p))
        if saturate:
            model.kap[-1].bias.fill_(30.0)


def osc(g_max, **kw):
    base = dict(n_path=2, dg_iters=2, energy_fix=True, sym=True, input_interp="quadratic", relax="path", g_max=g_max)
    base.update(kw)
    return MODELS["phhyst"](1, 1, **base).double()


def mr(g_max, **kw):
    base = dict(n_hyst=4, relax="path", g_max=g_max, sign=-1.0)
    base.update(kw)
    return MODELS["hystport"](1, 1, **base).double()


def rest_state(m, B):
    """p = 0，V'(q) + Σz = 0 の状態（z の和を −V'(q) に合わせ，分け方は乱数）."""
    q = 2.0 * torch.randn(B, 1, dtype=torch.float64)
    gV = m._jet(q)[1].detach()
    d = 0.5 * torch.randn(B, m.m, dtype=torch.float64)
    d = d - d.mean(1, keepdim=True)
    z = -gV / m.m + d
    return torch.cat([q, torch.zeros_like(q), z, torch.zeros(B, m.n_x - 2 - m.m, dtype=torch.float64)], 1)


def t0(G):
    torch.manual_seed(0)
    a = mr(G); b = MODELS["hystport"](1, 1, n_hyst=4, relax="input", sign=-1.0)
    check("MR のパラメータの数", n_params(a) == 813 and n_params(b) == 813, f"path {n_params(a)}，input {n_params(b)}")
    torch.manual_seed(0); c = osc(G); torch.manual_seed(0)
    d = osc(None, relax="input")
    check("振動子のパラメータの数が relax=input と同じ", n_params(c) == n_params(d), str(n_params(c)))
    same = all(torch.equal(v, d.state_dict()[k]) for k, v in c.state_dict().items() if k != "kap.%d.bias" % (len(c.kap) - 1))
    check("同じ乱数で，バイアスのほかは relax=input と同じ初期値", same)
    x = torch.zeros(1, a.n_x, dtype=torch.float64); u = torch.ones(1, 1, dtype=torch.float64)
    feat = torch.cat([u.abs(), x[:, 1:].abs()], 1)
    g = a.relax_kappa(u.double(), feat)
    gi = torch.nn.functional.softplus(torch.tensor(-5.0))
    check("MR の初期の g", abs(float(g[0, 0]) - float(gi)) < 1e-12, f"{float(g[0, 0]):.5f}（relax=input の κ {float(gi):.5f}）")
    gc = c.relax_rate(torch.zeros(4, 1).double(), torch.ones(4, 1).double(), torch.zeros(4, 1).double())
    gd = d.relax_rate(torch.zeros(4, 1).double(), torch.ones(4, 1).double(), torch.zeros(4, 1).double())
    check("振動子の初期の g", True, f"path の κ/|p| {float(gc.mean()):.4f}（relax=input の κ {float(gd.mean()):.4f}。last 層の重みは乱数のまま）")


@torch.no_grad()
def t1(G):
    # 振動子：energy_fix は |p'| = √(p² − 2(ΔV + f̄Δq)) なので，丸めの ε が √ε に増えて p に出ることがある（Δq が丸めで 0 でないとき）。
    # これは緩和によらないので，同じ重み・同じ状態で relax="none" とも比べる。主の設定（dt 0.3，小刻み 4，反復 2）は別に数える
    rows = {}
    for sd, dt, sub, it, m_ in grid((0.0, 0.5, 1.5), (0.1, 0.3, 1.0), (4, 1), (2, 1, 5), (1, 3)):
        for relax in ("path", "none"):
            torch.manual_seed(int(1000 * sd) + sub + it + m_)
            kw = dict(dt=dt, substeps=sub, dg_iters=it, n_hyst=m_)
            m = osc(G, **kw) if relax == "path" else osc(None, relax="none", **kw)
            jiggle(m, sd)
            x = rest_state(m, 64); u = torch.zeros(64, 1, dtype=torch.float64)
            x1 = m.step(x, u, u)
            if not torch.isfinite(x1).all():
                check(f"振動子の不動点 NaN（{sd, dt, sub, it, m_, relax}）", False); continue
            one = float(((x1 - x).abs() / x.abs().clamp(min=1.0)).max())
            for _ in range(50 if QUICK else 200):
                x1 = m.step(x1, u, u)
            long_ = float(((x1 - x).abs() / x.abs().clamp(min=1.0)).max())
            rows[(relax, sd, dt, sub, it, m_)] = (one, long_)
    for relax in ("path", "none"):
        r = {k: v for k, v in rows.items() if k[0] == relax}
        w1 = max(r, key=lambda k: r[k][0]); w2 = max(r, key=lambda k: r[k][1])
        print(f"     {relax}：1 標本の相対の変化の最大 {r[w1][0]:.2e}（{w1[1:]}），長く回した最大 {r[w2][1]:.2e}（{w2[1:]}）。(sd, dt, 小刻み, 反復, 内部変数)，"
              f"変化が 1e-12 を超えた設定 {sum(v[0] > 1e-12 for v in r.values())}/{len(r)}", flush=True)
    main_cfg = {k: v for k, v in rows.items() if k[0] == "path" and k[2] == 0.3 and k[3] == 4 and k[4] == 2}
    if main_cfg:
        w = max(v[1] for v in main_cfg.values())
        check("振動子：主の設定（dt 0.3，小刻み 4，反復 2）で動かない（丸めの範囲）", w < 1e-10, f"最大 {w:.2e}（{len(main_cfg)} 設定）")
    worst = worstf = 0.0; nan = False
    for sd, m_, sat in grid((0.0, 0.5, 1.5), (1, 4), (False, True)):
        torch.manual_seed(int(1000 * sd) + m_)
        m = mr(G, n_hyst=m_); jiggle(m, sd, sat)
        x = 3.0 * torch.randn(256, m.n_x, dtype=torch.float64)
        x = torch.cat([x, torch.zeros(1, m.n_x, dtype=torch.float64)])           # z = 0 も
        u = torch.zeros(257, 1, dtype=torch.float64)
        x1 = m.step(x, u); y = m.output(x, u)
        w = torch.exp(m.log_w) if m.log_w is not None else torch.ones(m.m, dtype=torch.float64)
        yref = m.sign * torch.exp(m.log_r) * (x[:, 1:] * w).sum(1, keepdim=True) + m.y0
        nan = nan or not (torch.isfinite(x1).all() and torch.isfinite(y).all())
        worst = max(worst, float((x1 - x).abs().max())); worstf = max(worstf, float((y - yref).abs().max()))
    check("MR：u = 0 で状態がビット単位で動かない", worst == 0.0, f"最大 {worst:.2e}")
    check("MR：u = 0 の割線の力 = z（丸めの範囲）", worstf < 1e-10, f"最大 {worstf:.2e}")
    check("MR：NaN なし", not nan)


@torch.no_grad()
def t2(G):
    worst = 0.0; n = 0; nan = False
    for sd, dt, sub, it, m_, np_ in grid((0.0, 0.5, 1.5), (0.03, 0.3, 1.0), (1, 4), (1, 2, 5), (1, 3), (1, 2)):
        torch.manual_seed(int(1000 * sd) + sub * 7 + it * 3 + m_ + np_)
        m = osc(G, dt=dt, substeps=sub, dg_iters=it, n_hyst=m_, n_path=np_); jiggle(m, sd)
        B = 16; x = torch.cat([2 * torch.randn(B, 2 + m_, dtype=torch.float64), torch.zeros(B, 1, dtype=torch.float64)], 1)
        u = 2 * torch.randn(B, 1, dtype=torch.float64)
        for _ in range(60):
            un = 2 * torch.randn(B, 1, dtype=torch.float64)
            E0 = m.energy(x); x, sup = m.step(x, u, un, return_supply=True); E1 = m.energy(x)
            if not torch.isfinite(x).all():
                nan = True; break
            v = (E1 - E0 - sup) / (1 + E0.abs() + E1.abs())
            worst = max(worst, float(v.max())); n += B
            u = un
    check("振動子：ΔH − 供給 の最大（相対，正なら破れ）", worst < 1e-11 and not nan, f"{worst:.2e}（{n} 標本）")
    worst = 0.0; n = 0
    for sd, m_, np_, sat in grid((0.0, 0.5, 1.5), (1, 4), (1, 2, 4), (False, True)):
        torch.manual_seed(int(1000 * sd) + m_ + np_)
        m = mr(G, n_hyst=m_, n_path=np_); jiggle(m, sd, sat)
        B = 32; x = torch.zeros(B, m.n_x, dtype=torch.float64)
        for _ in range(200):
            u = 2 * torch.randn(B, 1, dtype=torch.float64)
            y = m.output(x, u); x1 = m.step(x, u)
            dq = torch.exp(m.log_g) * u; r = torch.exp(m.log_r)
            E0, E1 = m.energy(x), m.energy(x1)
            v = (r * (E1 - E0) - m.sign * (y - m.y0) * dq) / (1 + E0.abs() + E1.abs())
            worst = max(worst, float(v.max())); n += B; x = x1
    check("MR：r·ΔH − s(y − F₀)Δq の最大（相対，正なら破れ）", worst < 1e-11, f"{worst:.2e}（{n} 標本）")


@torch.no_grad()
def t3(G):
    worst_ratio = 0.0
    for sd, m_, sat in grid((0.0, 0.5, 1.5), (1, 4), (False, True)):
        torch.manual_seed(int(100 * sd) + m_)
        m = mr(G, n_hyst=m_); jiggle(m, sd, sat)
        B = 32; x = torch.zeros(B, m.n_x, dtype=torch.float64)
        logc = torch.zeros(B, m.m, dtype=torch.float64); L = torch.zeros(B, 1, dtype=torch.float64)
        for _ in range(200):
            u = 0.002 * torch.randn(B, 1, dtype=torch.float64) if sat else torch.randn(B, 1, dtype=torch.float64)
            z = x[:, 1:]
            feat = torch.cat([u.abs(), z.abs()], 1)
            kap = m.relax_kappa(u, feat)
            w = torch.exp(m.log_w) if m.log_w is not None else None
            dq = torch.exp(m.log_g) * u
            z_path = m.hyst_path(z, dq * w if w is not None else dq)[0]
            x1 = m.step(x, u)
            if not torch.equal(x1[:, 1:], z_path / (1 + kap)):
                check("MR：step = 経路 / (1 + κ)", False)
            logc = logc - torch.log1p(kap); L = L + u.abs(); x = x1
        slack = logc + G * L                                      # ≥ 0 なら下限を満たす
        worst_ratio = min(worst_ratio, float(slack.min()))
        gap = float((-logc / (G * L)).max())
        if sat:
            print(f"     飽和の重み（内部変数 {m_}，sd {sd}）：log の縮み / (g_max L) の最大 {gap:.4f}", flush=True)
    check("MR：縮みの積 ≥ exp(−g_max Σ|u_k|)", worst_ratio >= -1e-12, f"log の余裕の最小 {worst_ratio:.2e}")
    worst_ratio = 0.0
    for sd, sub, m_, sat in grid((0.0, 0.5, 1.5), (1, 4), (1, 3), (False, True)):
        torch.manual_seed(int(100 * sd) + m_ + sub)
        m = osc(G, substeps=sub, n_hyst=m_); jiggle(m, sd, sat)
        h = m.dt / sub
        B = 16; x = torch.cat([torch.randn(B, 2 + m_, dtype=torch.float64), torch.zeros(B, 1, dtype=torch.float64)], 1)
        rec = []
        orig = m.relax_rate

        def rate(q, p, uu, orig=orig, rec=rec):
            k = orig(q, p, uu); rec.append((k, p.abs())); return k
        m.relax_rate = rate
        u = 0.002 * torch.randn(B, 1, dtype=torch.float64) if sat else torch.randn(B, 1, dtype=torch.float64)
        for _ in range(100):
            un = 0.002 * torch.randn(B, 1, dtype=torch.float64) if sat else torch.randn(B, 1, dtype=torch.float64)
            x = m.step(x, u, un); u = un
        logc = -sum(torch.log1p(h / 2 * k) for k, _ in rec)
        L = sum(h / 2 * a for _, a in rec)
        worst_ratio = min(worst_ratio, float((logc + G * L).min()))
        if sat:
            print(f"     飽和の重み（内部変数 {m_}，小刻み {sub}，sd {sd}）：log の縮み / (g_max L) の最大 {float((-logc / (G * L)).max()):.4f}", flush=True)
    check("振動子：縮みの積 ≥ exp(−g_max Σ (h/2)(|p_a| + |p_b|))", worst_ratio >= -1e-12, f"log の余裕の最小 {worst_ratio:.2e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--g-max", type=float, required=True)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    global QUICK
    QUICK = a.quick
    torch.set_num_threads(int(os.environ.get("OSC_THREADS", "1")))
    torch.set_default_dtype(torch.float64)
    for n, f in (("0 パラメータと初期値", t0), ("1 不動点", t1), ("2 受動性", t2), ("3 縮みの下限", t3)):
        print("==", n, flush=True)
        f(a.g_max)
    print("失敗:", FAIL if FAIL else "なし")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
