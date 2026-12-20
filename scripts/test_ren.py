#!/usr/bin/env python3
"""REN（oscsysid/ren.py）の性質を，ランダムなパラメータ（いくつかの seed）で数値で確かめる.

  .venv/bin/python scripts/test_ren.py [--seeds 5] [--N 4000]

1. 平衡のニューロン：残差 |w − σ(D11 w + b)| と，逆伝播（陰関数定理）を数値微分と比べる（gradcheck）
2. 受動性（passive の中核・ren_passive_vel・ren_passive）：x_0 = 0 から，すべての N で
     S_N = Σ_{k<N} ⟨u_k, y_k⟩ ≥ 0（y は受動の組の出力：中核は y，vel は Δq，ren_passive は s(y − F₀)）
     蓄積関数つき D_N = S_N − (W(x_N) − W(x_0)) − c·νΣ|u_k|² ≥ 0（W = energy，c は vel なら g，ren_passive なら r）
   x_0 ≠ 0 の 2 本の軌道の増分版：Σ⟨Δu, Δy⟩ − ½(V(Δx_N) − V(Δx_0)) − νΣ|Δu|² ≥ 0（中核）
   どれも最小の余裕を，Σ|u||y| で割った値とともに出す。−1e-9（float64）を下回ったら失敗
3. 縮小（ren_contract と passive の中核）：同じ入力・別の初期状態の 2 本で V(Δx_{k+1}) ≤ ᾱ²V(Δx_k)（比の最大）
4. 一定の入力で平衡点がただ 1 つ：ばらばらの初期状態から回して，最後の状態・出力のばらつき
   （ren_passive_vel は REN の部分と積分器 q を分けて出す。q は縮まない）
5. キャッシュ：output → step の使い回しと，パラメータの更新後の作り直しが，キャッシュなしの計算と一致するか
6. float32：受動性の余裕（学習は float32 なので丸めの大きさを見る）
--runs <run の s* ディレクトリ ...>：学習済みのモデル（train.py・mrdamper.py の両方）について，実データの入力で x_0 = 0 から
   受動性の余裕（受動のモデルのみ），入力 0 で 16 個の初期状態から回したときのばらつきと，1 刻みあたりの縮み（時定数）を出す
"""
from __future__ import annotations

import argparse
import copy
import inspect
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from oscsysid.models import MODELS  # noqa: E402
from oscsysid.ren import RENCore, tril_equilibrium  # noqa: E402

FAIL = []


def check(name, ok, msg):
    print(f"  [{'ok' if ok else 'NG'}] {name}: {msg}", flush=True)
    if not ok:
        FAIL.append(name)


def randomize(m: torch.nn.Module, g: torch.Generator, s: float):
    """すべてのパラメータに s·N(0, 1) を足す（初期値から大きく離れたランダムなパラメータ）."""
    with torch.no_grad():
        for p in m.parameters():
            p.add_(s * torch.randn(p.shape, generator=g, dtype=p.dtype))


def inputs(kind: str, B: int, N: int, n_u: int, g: torch.Generator, dtype):
    t = torch.arange(N, dtype=dtype)
    if kind == "white":
        return 3 * torch.randn(B, N, n_u, generator=g, dtype=dtype)
    if kind == "multisine":
        f = torch.rand(B, 1, n_u, 8, generator=g, dtype=dtype) * 0.05
        ph = torch.rand(B, 1, n_u, 8, generator=g, dtype=dtype) * 2 * math.pi
        return 2 * torch.sin(2 * math.pi * f * t[None, :, None, None] + ph).sum(-1)
    if kind == "steps":                                          # 区分的に一定（長く保つ）
        lv = 5 * torch.randn(B, N // 200 + 1, n_u, generator=g, dtype=dtype)
        return lv.repeat_interleave(200, 1)[:, :N]
    if kind == "big":
        return 50 * torch.randn(B, N, n_u, generator=g, dtype=dtype)
    raise ValueError(kind)


def rollout(step_fn, out_fn, x0, u):
    xs, ys, x = [x0], [], x0
    for k in range(u.shape[1]):
        ys.append(out_fn(x, u[:, k]))
        x = step_fn(x, u[:, k])
        xs.append(x)
    return torch.stack(xs, 1), torch.stack(ys, 1)


def passive_pair(name, m, x0, u):
    """(受動の組の出力 (B, N, n)，状態 (B, N + 1, n_x)，蓄積関数 W (B, N + 1)，ν の項の係数)。
    軌道はモデルの dtype で回し，W と以降の和は float64 で測る（float32 の試験で，測る側の丸めを混ぜないため）."""
    with torch.no_grad():
        core = m if name == "core" else m.core
        core._cache = core._step_cache = None
        m64 = copy.deepcopy(m).double() if x0.dtype != torch.float64 else m
        if name == "core":
            xs, ys = rollout(lambda x, u_: m.call(x, u_)[0], lambda x, u_: m.call(x, u_)[1], x0, u)
            xs, ys = xs.double(), ys.double()
            W = 0.5 * torch.einsum("bki,ij,bkj->bk", xs, m64.metric(), xs)
            return ys, xs, W, 1.0
        xs, ys = rollout(m.step, m.output, x0, u)
        xs, ys = xs.double(), ys.double()
        B, N1, nx = xs.shape
        W = m64.energy(xs.reshape(-1, nx)).reshape(B, N1)
        if name == "ren_passive_vel":
            q = xs[:, :, m.n_ren:]
            return q[:, 1:] - q[:, :-1], xs, W, float(torch.exp(m64.log_g))
        z = m.sign * (ys - (m64.y0 if m64.y0 is not None else 0.0))
        return z, xs, W, float(m64._r())


# (活性化, 初期値, 乱れの大きさ, ν, 極形式の大きさ p（None なら乱したまま。小さいほど不等式がほぼ等号）)
CASES = (("relu", "long_memory", 0.3, 0.0, None), ("tanh", "random", 1.0, 0.1, None), ("relu", "random", 3.0, 0.0, None),
         ("relu", "random", 1.0, 0.0, 1e-2), ("tanh", "long_memory", 0.3, 0.0, 1e-2), ("tanh", "random", 1.0, 0.5, 1e-1),
         ("relu", "random", 0.3, 0.0, 0.0))


def _gamma(c):
    """passive の H の Γ = Gᵀ R⁻¹ G（対照の試験で抜くため）."""
    Id = torch.eye(c.n_u, dtype=c.X.dtype)
    M = c.X3.T @ c.X3 + c.Y3 - c.Y3.T + c.eps * Id
    D22 = c.nu * Id + M
    G = torch.cat([c.C2, c.D21 - c.D12.T, c.B2.T], 1)
    return G.T @ torch.linalg.solve(-2 * c.nu * Id + D22 + D22.T, G)


def test_passivity(seeds, N, dtype=torch.float64, tol=1e-9, kinds=("white", "multisine", "steps", "big"), broken=False):
    print(f"\n== 受動性（x_0 = 0 から，{dtype}{'，対照：Γ を抜いた壊れた版' if broken else ''}）==")
    worst, bad = {}, {}
    for seed in seeds:
        g = torch.Generator().manual_seed(1000 + seed)
        for name in ("core", "ren_passive_vel", "ren_passive"):
            for act, init, s, nu, pp in CASES:
                torch.manual_seed(seed)
                n_u = 2 if name == "core" else 1
                if name == "core":
                    m = RENCore(n_u, n_u, 6, 20, kind="passive", nu=nu, act=act, init=init)
                elif name == "ren_passive_vel":
                    m = MODELS[name](n_u, n_u, n_x=6, n_v=20, nu=nu, act=act, init=init)
                else:
                    m = MODELS[name](n_u, n_u, n_x=6, n_v=20, nu=nu, act=act, init=init, sign=-1.0)
                m = m.to(dtype)
                randomize(m, g, s)
                core = m if name == "core" else m.core
                with torch.no_grad():
                    if pp is not None:                               # 極形式の大きさを小さく：H ≈ εI + Γ（不等式がほぼ等号になる）
                        core.p.fill_(pp)
                    if name == "ren_passive_vel":
                        m.log_g.fill_(float(torch.randn(1, generator=g)))
                if broken:                                           # 対照：Γ を抜く（受動性の保証が崩れるので検出されるべき）
                    core.h_matrix = (lambda c: (lambda: (c.__class__.h_matrix(c)[0] - _gamma(c), c.__class__.h_matrix(c)[1])))(core)
                nx = m.n_x
                with torch.no_grad():                                # 丸めの許容：蓄積関数 ½xᵀPx（P = Eᵀ P_imp⁻¹ E）は H の条件数に比例して
                    cnd = float(torch.linalg.cond(core.h_matrix()[0].double()))   # 丸めが効く（p が小さいと H がほぼ特異）
                tol_D = max(tol, 100 * float(torch.finfo(dtype).eps) * cnd)
                for kind in kinds:
                    u = inputs(kind, 4, N, n_u, g, dtype)
                    z, xs, W, c = passive_pair(name, m, torch.zeros(4, nx, dtype=dtype), u)
                    u = u.double()
                    S = torch.cumsum((u * z).sum(-1), 1)                      # S_N（N = 1..）
                    scale = torch.cumsum((u.abs() * z.abs()).sum(-1), 1) + 1e-300
                    D = S - (W[:, 1:] - W[:, :1]) - c * nu * torch.cumsum((u**2).sum(-1), 1)
                    for key, v in (("S", S), ("D", D)):
                        rel = float((v / scale).min())
                        tl = tol if key == "S" else tol_D
                        k = (name, key, "ぎりぎり" if pp is not None else "ふつう")
                        if k not in worst or rel < worst[k][0]:
                            worst[k] = (rel, float(v.min()), seed, act, init, s, nu, pp, kind, cnd, tl)
                        bad[k] = bad.get(k, 0) + int(rel < -tl)
    for (name, key, grp), (rel, ab, seed, act, init, s, nu, pp, kind, cnd, tl) in sorted(worst.items()):
        lab = "Σ⟨u,y⟩" if key == "S" else "Σ⟨u,y⟩ − ΔW − νΣ|u|²"
        msg = (f"最小の余裕 {ab:.3e}（Σ|u||y| との比 {rel:.3e}；seed {seed}, {act}, {init}, 乱れ {s}, ν {nu}, p {pp}, {kind}，"
               f"cond(H) {cnd:.1e}，許容 {tl:.1e}）。許容を超えた組 {bad[(name, key, grp)]}")
        if broken:
            print(f"  （対照）{name} {grp} {lab}: {msg}")
        elif dtype != torch.float64 and grp == "ぎりぎり":             # H がほぼ特異（利得 ~ 1/ε）で float32 の丸めが効く。参考に出すだけ
            print(f"  （参考）{name} {grp} {lab}: {msg}")
        else:
            check(f"{name} {grp} {lab} ≥ 0", bad[(name, key, grp)] == 0, msg)
    if broken:
        neg = min(v[0] for (n_, k_, g_), v in worst.items() if k_ == "D")
        check("対照（Γ を抜くと破れを検出する）", neg < -1e-3, f"蓄積関数つきの余裕の比の最小 {neg:.3e}")
    return worst


def test_incremental(seeds, N, dtype=torch.float64, tol=1e-9):
    print("\n== 増分の受動性（中核，x_0 ≠ 0 の 2 本）==")
    worst = (np.inf, None)
    for seed in seeds:
        g = torch.Generator().manual_seed(2000 + seed)
        for act, init, s, nu in (("relu", "random", 1.0, 0.0), ("tanh", "long_memory", 0.5, 0.2)):
            torch.manual_seed(seed)
            m = RENCore(2, 2, 6, 20, kind="passive", nu=nu, act=act, init=init).to(dtype)
            randomize(m, g, s)
            Pm = m.metric().detach()
            x0a, x0b = 3 * torch.randn(4, 6, generator=g, dtype=dtype), 3 * torch.randn(4, 6, generator=g, dtype=dtype)
            ua, ub = inputs("white", 4, N, 2, g, dtype), inputs("steps", 4, N, 2, g, dtype)
            with torch.no_grad():
                xa, ya = rollout(lambda x, u_: m.call(x, u_)[0], lambda x, u_: m.call(x, u_)[1], x0a, ua)
                xb, yb = rollout(lambda x, u_: m.call(x, u_)[0], lambda x, u_: m.call(x, u_)[1], x0b, ub)
            dx, du, dy = xa - xb, ua - ub, ya - yb
            V = torch.einsum("bki,ij,bkj->bk", dx, Pm, dx)
            D = torch.cumsum((du * dy).sum(-1), 1) - 0.5 * (V[:, 1:] - V[:, :1]) - nu * torch.cumsum((du**2).sum(-1), 1)
            scale = torch.cumsum((du.abs() * dy.abs()).sum(-1), 1) + 0.5 * V[:, :1] + 1e-300
            rel = float((D / scale).min())
            if rel < worst[0]:
                worst = (rel, (float(D.min()), seed, act, init, s, nu))
    check("Σ⟨Δu,Δy⟩ − ½ΔV(Δx) − νΣ|Δu|² ≥ 0", worst[0] >= -tol, f"最小の比 {worst[0]:.3e}（絶対値 {worst[1][0]:.3e}，{worst[1][1:]}）")


def test_contraction(seeds, N, dtype=torch.float64, tol=1e-9):
    print("\n== 縮小（同じ入力，別の初期状態）==")
    for kind in ("contract", "passive"):
        worst_ratio, worst_final = 0.0, 0.0
        for seed in seeds:
            g = torch.Generator().manual_seed(3000 + seed)
            for act, init, s, pp in (("relu", "long_memory", 0.3, None), ("tanh", "random", 1.0, None),
                                     ("relu", "random", 3.0, None), ("relu", "random", 1.0, 1e-2), ("tanh", "long_memory", 0.3, 0.0)):
                torch.manual_seed(seed)
                m = RENCore(1, 1, 8, 32, kind=kind, act=act, init=init).to(dtype)
                randomize(m, g, s)
                if pp is not None:
                    with torch.no_grad():
                        m.p.fill_(pp)
                Pm = m.metric().detach()
                x0a, x0b = 5 * torch.randn(4, 8, generator=g, dtype=dtype), 5 * torch.randn(4, 8, generator=g, dtype=dtype)
                u = inputs("multisine", 4, N, 1, g, dtype)
                with torch.no_grad():
                    xa, _ = rollout(lambda x, u_: m.call(x, u_)[0], lambda x, u_: m.call(x, u_)[1], x0a, u)
                    xb, _ = rollout(lambda x, u_: m.call(x, u_)[0], lambda x, u_: m.call(x, u_)[1], x0b, u)
                dx = xa - xb
                V = torch.einsum("bki,ij,bkj->bk", dx, Pm, dx)
                ok = V[:, :-1] > 1e-20 * V[:, :1]
                ratio = torch.where(ok, V[:, 1:] / V[:, :-1].clamp_min(1e-300), torch.zeros_like(V[:, 1:]))
                worst_ratio = max(worst_ratio, float(ratio.max()))
                worst_final = max(worst_final, float((dx[:, -1].norm(dim=1) / dx[:, 0].norm(dim=1)).max()))
        check(f"{kind}：V(Δx_k+1)/V(Δx_k) ≤ 1", worst_ratio <= 1 + tol,
              f"比の最大 {worst_ratio:.9f}，{N} 刻み後の |Δx|/|Δx_0| の最大 {worst_final:.3e}")


def test_equilibrium(seeds, N, dtype=torch.float64):
    print(f"\n== 一定の入力で平衡点がただ 1 つ（入力 0, 0.7, −2 のそれぞれで 16 個の初期状態 |x_0| ~ 10，{N} 刻み）==")
    C = (0.0, 0.7, -2.0); K = 16
    for name in ("ren_contract", "ren_passive", "ren_passive_vel"):
        for init in ("random", "long_memory"):
            worst = {}
            for seed in seeds:
                g = torch.Generator().manual_seed(4000 + seed)
                torch.manual_seed(seed)
                m = MODELS[name](1, 1, n_x=8, n_v=32, init=init).to(dtype)
                randomize(m, g, 0.3)
                x = 10 * torch.randn(len(C) * K, m.n_x, generator=g, dtype=dtype)
                u = torch.tensor(C, dtype=dtype).repeat_interleave(K)[:, None]
                nr = m.n_ren if name == "ren_passive_vel" else m.n_x
                spread = lambda z: float(max((z[i * K:(i + 1) * K] - z[i * K:(i + 1) * K].mean(0)).abs().max() for i in range(len(C))))
                s0 = spread(x[:, :nr])
                with torch.no_grad():
                    for k in range(N):
                        x = m.step(x, u)
                        if k == N // 2:
                            s_half = spread(x[:, :nr])
                    y = m.output(x, u)
                vals = {"x（REN）": spread(x[:, :nr]) / s0, "x の半分の時点": s_half / s0}
                if name == "ren_passive_vel":
                    with torch.no_grad():
                        dq = m.velocity(x, u)[1]
                    vals.update({"Δq": spread(dq), "q（積分器）": spread(x[:, nr:]), "|Δq| の平均（流れ）": float(dq.abs().mean())})
                else:
                    vals["y"] = spread(y)
                for k_, v in vals.items():
                    worst[k_] = max(worst.get(k_, 0.0), v)
            print(f"  {name}（{init}）: 最後のばらつき（x は初期のばらつきとの比）の最大 " + "，".join(f"{k_} {v:.2e}" for k_, v in worst.items()))
            if init == "random":
                ok = worst["x（REN）"] < 1e-6 and (worst.get("y", 0.0) < 1e-6) and (worst.get("Δq", 0.0) < 1e-6)
                check(f"{name} 平衡点が 1 つ", ok, "x（ren_passive_vel は REN の部分と Δq）が 1 点に集まる。"
                      + ("q は積分器なので初期値の差がそのまま残る" if name == "ren_passive_vel" else ""))


def test_tril_and_cache(dtype=torch.float64):
    print("\n== 平衡のニューロンとキャッシュ ==")
    torch.manual_seed(0)
    for act in ("relu", "tanh"):
        b = torch.randn(5, 9, dtype=dtype, requires_grad=True)
        D = torch.randn(9, 9, dtype=dtype).tril(-1).requires_grad_(True)
        ok = torch.autograd.gradcheck(lambda b_, D_: tril_equilibrium(b_, D_.tril(-1), act), (b, D))
        check(f"tril の逆伝播（{act}）", ok, "gradcheck")
    for name in ("ren_contract", "ren_passive_vel", "ren_passive"):
        torch.manual_seed(1)
        m = MODELS[name](1, 1, n_x=4, n_v=12).to(dtype)
        m2 = MODELS[name](1, 1, n_x=4, n_v=12).to(dtype)
        opt = torch.optim.Adam(m.parameters(), lr=1e-2)
        u = torch.randn(3, 30, 1, dtype=dtype)
        err, res = 0.0, 0.0
        for it in range(5):
            x = torch.randn(3, m.n_x, dtype=dtype)
            _, ys = rollout(m.step, m.output, x, u)
            m2.load_state_dict(m.state_dict()); m2.core._cache = None
            with torch.no_grad():                                    # キャッシュなし（毎回作り直し・平衡も毎回解く）
                xx, ys2 = x, []
                for k in range(u.shape[1]):
                    ys2.append(m2.output(xx, u[:, k])); m2.core._step_cache = None; m2.core._cache = None
                    xx = m2.step(xx, u[:, k]); m2.core._step_cache = None; m2.core._cache = None
            err = max(err, float((ys.detach() - torch.stack(ys2, 1)).abs().max()))
            res = max(res, m.core.equilibrium_residual(x[:, :m.core.n_x], u[:, 0]))
            loss = (ys**2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        check(f"{name} キャッシュ", err < 1e-12, f"キャッシュなしとの差の最大 {err:.1e}（更新 5 回），平衡の残差 {res:.1e}")


def timing():
    print("\n== 速さ（1 刻み，バッチ 128，float32，前向き＋逆伝播）==")
    torch.set_default_dtype(torch.float32)
    for n_x, n_v in ((8, 32), (16, 64)):
        for name in ("ren_contract", "ren_passive_vel"):
            m = MODELS[name](1, 1, n_x=n_x, n_v=n_v)
            u = torch.randn(128, 100, 1)
            t0 = time.time()
            for _ in range(3):
                _, ys = rollout(m.step, m.output, torch.zeros(128, m.n_x), u)
                ys.pow(2).mean().backward()
            print(f"  {name} n_x {n_x} n_v {n_v}: {(time.time() - t0) / 3:.2f} s / 区間 100 刻み（パラメータ {sum(p.numel() for p in m.parameters())}）")
    torch.set_default_dtype(torch.float64)


def load_trained(run: Path):
    """学習済みの run を float64 で読み，(モデル名, モデル, 実データの入力 (1, L, n_u)) を返す."""
    a = json.loads((run / "result.json").read_text())["args"]
    kw = json.loads(a["model_kw"])
    if "n_fit" in a:                                             # scripts/mrdamper.py（入力は速度。正規化も同じ）
        d = np.load(ROOT / "data" / a["data"] / "data.npz"); V = d["V"]
        un = (V - V[:2000].mean()) / V[:2000].std()
        if "sign" in inspect.signature(MODELS[a["model"]]).parameters:
            kw.setdefault("sign", a["sign"])
        m = MODELS[a["model"]](1, 1, **kw)
        m.load_state_dict(torch.load(run / "best.pt", map_location="cpu"))
        return a["model"], m.double().eval(), torch.tensor(un)[None, :, None]
    from oscsysid.data import load_dataset
    from oscsysid.train import Normalizer
    _, ds = load_dataset(ROOT / "data", a["data"])
    norm = Normalizer(ds["train"]["u"], ds["train"]["y"])
    m = MODELS[a["model"]](ds["train"]["u"].shape[-1], 1, **kw)
    m.load_state_dict(torch.load(run / "best.pt", map_location="cpu")["model"])
    return a["model"], m.double().eval(), torch.tensor(norm.u(ds["test_interp"]["u"]))[:1]


def check_runs(runs, N):
    print(f"\n== 学習済みのモデル（float64，x_0 = 0 から実データの入力，入力 0 で {N} 刻み）==")
    for run in runs:
        name, m, u = load_trained(Path(run))
        msg = []
        if name in ("ren_passive_vel", "ren_passive"):
            z, xs, W, c = passive_pair(name, m, torch.zeros(1, m.n_x), u)
            S = torch.cumsum((u * z).sum(-1), 1); scale = torch.cumsum((u.abs() * z.abs()).sum(-1), 1) + 1e-300
            D = S - (W[:, 1:] - W[:, :1]) - c * m.core.nu * torch.cumsum((u**2).sum(-1), 1)
            msg.append(f"Σ⟨u,y⟩ の最小 {float(S.min()):.3e}，蓄積関数つきの余裕の最小 {float(D.min()):.3e}（比 {float((D / scale).min()):.2e}）")
        g = torch.Generator().manual_seed(0)
        nr = m.n_ren if name == "ren_passive_vel" else m.n_x
        x = torch.randn(16, m.n_x, generator=g, dtype=torch.float64)
        u0 = torch.zeros(16, u.shape[-1], dtype=torch.float64)
        sp = lambda z_: float((z_ - z_.mean(0)).abs().max())
        s0, q0 = sp(x[:, :nr]), (sp(x[:, nr:]) if name == "ren_passive_vel" else None)
        marks, sps = sorted({max(1, N * i // 20) for i in range(1, 21)}), []
        with torch.no_grad():
            for k in range(1, N + 1):
                x = m.step(x, u0)
                if k in marks:
                    sps.append((k, sp(x[:, :nr])))
        # 1 刻みの縮み：丸めの床（初期のばらつきの 1e-10 倍）より上にある区間どうしの比のうち，いちばん遅いもの
        ok = [(k, v) for k, v in sps if v > 1e-10 * s0]
        rates = [(v1 / v0) ** (1 / (k1 - k0)) for (k0, v0), (k1, v1) in zip(ok, ok[1:])]
        rate = max(rates) if rates else (sps[0][1] / s0) ** (1 / sps[0][0])
        tc = -1 / math.log(rate) if 0 < rate < 1 else float("inf")
        msg.append(f"状態のばらつき {s0:.2f} → {sps[len(sps) // 2 - 1][1]:.2e}（{sps[len(sps) // 2 - 1][0]} 刻み）→ {sps[-1][1]:.2e}（{N} 刻み），"
                   f"1 刻みの縮み {rate:.5f}（時定数 {tc:.0f} 刻み）")
        if name == "ren_passive_vel":
            msg.append(f"q（積分器）のばらつき {q0:.2f} → {sp(x[:, nr:]):.2f}（縮まない）")
        print(f"  {run}（{name}）\n    " + "\n    ".join(msg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--N", type=int, default=4000)
    ap.add_argument("--N-eq", type=int, default=5000)
    ap.add_argument("--no-timing", action="store_true")
    ap.add_argument("--runs", nargs="*", default=None, help="学習済みの run（s* のディレクトリ）だけを調べる")
    a = ap.parse_args()
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    if a.runs:
        check_runs(a.runs, a.N_eq)
        return
    seeds = list(range(a.seeds))
    test_tril_and_cache()
    test_passivity(seeds, a.N)
    test_passivity(seeds[:2], 1000, broken=True, kinds=("white", "steps"))
    test_incremental(seeds, a.N)
    test_contraction(seeds, a.N)
    test_equilibrium(seeds, a.N_eq)
    test_passivity(seeds[:2], 2000, dtype=torch.float32, tol=1e-4, kinds=("white", "steps"))
    if not a.no_timing:
        timing()
    print("\n失敗：" + (", ".join(FAIL) if FAIL else "なし"))
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
