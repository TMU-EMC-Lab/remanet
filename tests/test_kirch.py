"""Kirchgässner の等価回路の型（oscsysid/kirch.py：kirch_passive，kirch_classical，kirch_hyper）のテスト.

形とキャッシュと勾配，飽和の膝の補助関数，kirch_passive の 1 標本ごとの受動性（乱数のパラメータ・大きい振幅）と奇対称と静止の保持，
kirch_classical がフィードバックなしで kirch_passive と同じ写像になること，kirch_hyper の初期値（古典の回路と同じ出力）と偶関数のずれと
奇対称，scripts/mrdamper.py の build・run と 10 反復の学習，閉ループの入口（scripts/e67_kirch_wrap.py）での代数ループの求解。
serverA の venv には pytest がないので，`python tests/test_kirch.py` でも全部回せるようにしてある。
"""
import argparse
import functools
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from oscsysid.models import MODELS, n_params  # noqa: E402  （models を先に：kirch を先に読むと循環の import になる）
from oscsysid import kirch as K  # noqa: E402
from oscsysid.kirch import KirchClassicalPort, KirchHyperPort, KirchPassivePort  # noqa: E402

D64 = torch.float64
CLASSES = (KirchPassivePort, KirchClassicalPort, KirchHyperPort)


def _f64(fn):
    """既定の dtype を float64 にして回す（終わったら戻す）."""
    @functools.wraps(fn)                                             # pytest が引数（tmp_path）を見つけられるように
    def wrapped(*a, **k):
        old = torch.get_default_dtype()
        torch.set_default_dtype(D64)
        try:
            return fn(*a, **k)
        finally:
            torch.set_default_dtype(old)
    return wrapped


def _randomize(model, scale, seed):
    import e67_kirch_check as C
    C.randomize(model, scale, seed)
    return model


def _roll(model, U, x0=None):
    """U：(L, B)。output → step の順で回し，(y (L, B)，状態 (L + 1, B, n_x)) を返す."""
    x = torch.zeros(U.shape[1], model.n_x, dtype=D64) if x0 is None else x0
    ys, xs = [], [x]
    for k in range(U.shape[0]):
        ys.append(model.output(x, U[k][:, None])[:, 0])
        x = model.step(x, U[k][:, None]); xs.append(x)
    return torch.stack(ys), torch.stack(xs)


def _sig(L, B, amp=3.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(L, dtype=D64)[:, None]
    f = 0.01 + 0.04 * torch.rand(1, B, generator=g, dtype=D64)
    return amp * torch.sin(2 * math.pi * f * t + 6.28 * torch.rand(1, B, generator=g, dtype=D64)) * (1 + 0.5 * torch.sin(0.013 * t))


# ---------------------------------------------------------------------------------------------------------------- 共通
def test_registered():
    assert MODELS["kirch_passive"] is KirchPassivePort and MODELS["kirch_classical"] is KirchClassicalPort
    assert MODELS["kirch_hyper"] is KirchHyperPort
    assert K.MODELS == {"kirch_passive": KirchPassivePort, "kirch_classical": KirchClassicalPort, "kirch_hyper": KirchHyperPort}


@_f64
def test_knee_helpers():
    """_knee は C¹ で単調，_knee_int' = _knee，ポテンシャルは仕様の式と同じ値で q = 0 で 0・非負・凸，その微分が膝の力."""
    t = torch.linspace(-30, 60, 9001, dtype=D64, requires_grad=True)
    kn, ki = K._knee(t), K._knee_int(t)
    dki, = torch.autograd.grad(ki.sum(), t, create_graph=True)
    assert torch.allclose(dki, kn, rtol=1e-13, atol=0)
    dkn, = torch.autograd.grad(kn.sum(), t)
    assert bool((dkn > 0).all()) and bool((kn[1:] > kn[:-1]).all())
    eps = 1e-9                                                       # つなぎ目 K_MAX で値と傾きが連続
    a, b = torch.tensor([K.K_MAX - eps], dtype=D64), torch.tensor([K.K_MAX + eps], dtype=D64)
    assert abs(float(K._knee(b) - K._knee(a))) < 1e-8 * math.exp(K.K_MAX) * 10
    assert float(K._knee(torch.tensor([K.K_MAX + 2.0], dtype=D64))) == math.exp(K.K_MAX) * 3.0
    assert float(K._knee_int(torch.tensor([K.K_MAX + 2.0], dtype=D64))) == math.exp(K.K_MAX) * 5.0
    one = torch.tensor(1.0, dtype=D64)
    for Bs, bw in ((1.0, 0.2), (0.15, 1e-4), (3.0, 50.0), (0.5, 0.01), (0.15, 4000.0)):
        Bs_, bw_ = torch.tensor(Bs, dtype=D64), torch.tensor(bw, dtype=D64)
        q = torch.linspace(-30, 30, 2001, dtype=D64, requires_grad=True)
        V = K.knee_potential(q, one, Bs_, bw_)
        ref = bw_ * (K._knee_int((q - Bs_) / bw_) + K._knee_int((-q - Bs_) / bw_) - 2.0 * K._knee_int(-Bs_ / bw_))
        tol = 1e-12 * ref.abs() + 1e-14 * bw_ * torch.exp(-Bs_ / bw_)   # 仕様の式は q が小さいと桁落ちする（その丸めの大きさ）
        assert bool(((V - ref).abs() <= tol).all()), (Bs, bw, float((V - ref).abs().max()))
        assert float(K.knee_potential(torch.zeros(1, dtype=D64), one, Bs_, bw_)) == 0.0 and bool((V >= 0).all())
        dV, = torch.autograd.grad(V.sum(), q)
        f = K.knee_force(q, one, Bs_, bw_)
        assert torch.allclose(dV, f, rtol=1e-9, atol=1e-13 * float(f.detach().abs().max()) + 1e-300), (Bs, bw)
        assert bool((dV[1:] >= dV[:-1] * (1 - 1e-12) - 1e-300).all())  # 力が単調（ポテンシャルが凸）


@_f64
def test_shapes_cache_grad():
    """3 つの型：output / step / _parts の形，直後の step が output の結果を使い回すこと，float64 で勾配が有限."""
    torch.manual_seed(0)
    for cls in CLASSES:
        for kw in ({}, {"viscous": True, "n_play": 12}, {"n_rel": 0, "n_play": 3}):
            m = cls(1, 1, sign=-1.0, **kw)
            M, J = kw.get("n_play", 6), kw.get("n_rel", 2)
            extra = {KirchPassivePort: 0, KirchClassicalPort: 1, KirchHyperPort: 2}[cls]
            assert m.n_x == 1 + M + J + extra and m.uses_next_input is False and m.sign == -1.0
            assert all(p.dtype == D64 for p in m.parameters())
            B = 5
            x, u = 0.3 * torch.randn(B, m.n_x), torch.randn(B, 1)
            y0, x10 = m._parts(x, u)
            assert y0.shape == (B, 1) and x10.shape == (B, m.n_x)
            y = m.output(x, u)
            assert m._last is not None and m._last[0] is x
            cached = m._last[2]
            x1 = m.step(x, u)
            assert x1 is cached and m._last is None                    # 使い回したあとは空にする
            assert torch.equal(y, y0) and torch.equal(x1, x10)
            m.output(x, u)
            x1b = m.step(x, u + 1.0)                                   # 入力が違えば計算し直す
            assert m._last is None and torch.equal(x1b, m._parts(x, u + 1.0)[1]) and not torch.equal(x1b, x10)
            m.output(x, u)
            assert torch.equal(m.step(x.clone(), u), x10) and m._last is None   # 別のテンソルの状態でも計算し直す（値は同じ）
            assert torch.equal(m.step(x, u), x10)                      # output なしの step
            # 勾配（数標本を回した損失）
            U = _sig(40, 4, seed=1)
            ys, _ = _roll(m, U)
            (ys**2).mean().backward()
            for n, p in m.named_parameters():
                assert p.grad is not None and bool(torch.isfinite(p.grad).all()), (cls.__name__, n)


@_f64
def test_vmap_has_no_cache():
    """vmap の中（記憶域のないテンソル）ではキャッシュを使わず，値はまとめて計算したものと同じ."""
    torch.manual_seed(0)
    for cls in CLASSES:
        m = cls(1, 1)
        X, U = 0.3 * torch.randn(7, m.n_x), torch.randn(7, 1)
        with torch.no_grad():
            ref = m._parts(X, U)
            m._last = None
            yv = torch.func.vmap(lambda x, u: m.output(x[None], u[None])[0])(X, U)
            assert m._last is None
            xv = torch.func.vmap(lambda x, u: m.step(x[None], u[None])[0])(X, U)
        assert torch.allclose(yv, ref[0], rtol=1e-12, atol=1e-14) and torch.allclose(xv, ref[1], rtol=1e-12, atol=1e-14)


# ---------------------------------------------------------------------------------------------------------------- kirch_passive
@_f64
def test_passive_init_values():
    """初期値：a1 = softplus(−2)，Σw = 1，Σc = 0.2，Bs = 1，bw = 0.2，α = 0.5，β ∈ (0, 0.5]，r は対数等間隔."""
    m = KirchPassivePort(1, 1, n_play=6, n_rel=2)
    with torch.no_grad():
        a1, a3, r, alpha, w, beta, cz = m._coef()
        h_kn, Bs, bw = m._knee_params()
    assert abs(float(w.sum()) - 1.0) < 1e-12 and abs(float(cz.sum()) - 0.2) < 1e-12
    assert abs(float(Bs) - 1.0) < 1e-12 and abs(float(bw) - 0.2) < 1e-12 and abs(float(alpha) - 0.5) < 1e-12
    assert abs(float(r[0]) - 0.05) < 1e-12 and abs(float(r[-1]) - 2.5) < 1e-12 and bool((beta > 0).all()) and bool((beta <= 0.5).all())
    assert abs(math.exp(float(m.log_g.detach())) - 0.1) < 1e-12 and float(a1) > 0 and float(a3) > 0 and float(h_kn) > 0
    assert n_params(m) == 2 + 5 + 1 + 2 * 6 + 2 * 2 and n_params(KirchPassivePort(1, 1, viscous=True)) == n_params(m) + 1


@_f64
def test_passive_strict_discrete_passivity():
    """乱数のパラメータ（scale 1・3・10 × seed，粘性なし・あり，n_play 6・12）× 大きい振幅の multisine：
    すべての標本で s(y − y0)Δq − (H(x⁺) − H(x)) ≥ −1e-11 × 尺度，H ≥ 0."""
    import e67_kirch_check as C
    U = C.inputs()[:1024] * torch.tensor([1.0, 3.0], dtype=D64)       # RMS 3 と 30
    worst, n = 0.0, 0
    for scale in (1, 3, 10):
        for seed in range(4):
            for viscous in (False, True):
                for n_play in (6, 12):
                    for sign in (1.0, -1.0):
                        m = _randomize(KirchPassivePort(1, 1, n_play=n_play, viscous=viscous, sign=sign), scale,
                                       1000 * scale + 10 * seed + n_play + int(viscous))
                        v, sc, sc2, sup, H, ok = C.margins(m, U)
                        assert bool(ok.all()), (scale, seed, viscous, n_play)
                        assert bool((H >= 0).all())
                        r = float((v / sc).max())
                        worst = max(worst, r); n += v.numel()
                        assert r <= 1e-11, (scale, seed, viscous, n_play, sign, r)
    assert n == 3 * 4 * 2 * 2 * 2 * 2 * 1024
    # 試験に検出力があること：蓄積関数を 2 倍にすると破れる
    m = KirchPassivePort(1, 1)
    e0 = m.energy
    m.energy = lambda x: 2.0 * e0(x)
    v, sc, *_ = C.margins(m, U)
    assert float((v / sc).max()) > 1e-3


@_f64
def test_passive_energy_matches_definition_and_supply():
    """energy が仕様の式（可逆なばね＋play＋緩和）と同じ値。経路の和で Σ s(y − y0)Δq ≥ H(x_N) − H(x_0)."""
    m = _randomize(KirchPassivePort(1, 1, viscous=True, sign=-1.0), 1, 5)
    U = _sig(600, 6, amp=8.0, seed=3)
    with torch.no_grad():
        ys, xs = _roll(m, U)
        a1, a3, r, alpha, w, beta, cz = m._coef()
        h_kn, Bs, bw = m._knee_params()
        x = xs[-1]; q, p, z = x[:, :1], x[:, 1:7], x[:, 7:]
        V = 0.5 * a1 * q**2 + 0.25 * a3 * q**4 + h_kn * bw * (K._knee_int((q - Bs) / bw) + K._knee_int((-q - Bs) / bw) - 2.0 * K._knee_int(-Bs / bw))
        ref = V + 0.5 * ((q - p) ** 2 * w).sum(1, keepdim=True) + 0.5 * ((q - z) ** 2 * cz).sum(1, keepdim=True)
        H = m.energy(x)
        assert H.shape == (6, 1) and torch.allclose(H, ref, rtol=1e-10, atol=1e-12)
        dq = torch.exp(m.log_g) * U
        supply = (m.sign * (ys - m.y0) * dq).sum(0)
        dH = (m.energy(xs[-1]) - m.energy(xs[0]))[:, 0]
        assert bool((supply >= dH - 1e-11 * supply.abs()).all()) and bool((supply > 0).all())


@_f64
def test_passive_odd_symmetry():
    """y0 = 0 なら u → −u で y → −y，状態も符号が反転する."""
    for viscous in (False, True):
        m = _randomize(KirchPassivePort(1, 1, viscous=viscous, sign=-1.0), 1, 11)
        with torch.no_grad():
            m.y0.zero_()
            U = _sig(400, 3, amp=6.0, seed=2)
            ya, xa = _roll(m, U)
            yb, xb = _roll(m, -U)
        assert float(ya.abs().max()) > 1e-3
        assert torch.allclose(ya, -yb, rtol=1e-12, atol=1e-13) and torch.allclose(xa, -xb, rtol=1e-12, atol=1e-13)


@_f64
def test_passive_rest_hold():
    """u = 0 を 500 標本：緩和の枝の |q − z| は単調に 0 へ減る（β > 0）。play の枝は不感帯 |q − p| ≤ r の中へ緩んで止まり，
    力は 0 でない一定の値に落ち着く（入力が止まっても履歴が残る）."""
    m = KirchPassivePort(1, 1, n_play=6, n_rel=2)
    M = m.M
    with torch.no_grad():
        _, xs = _roll(m, torch.full((60, 2), 6.0, dtype=D64) * torch.tensor([1.0, -1.0], dtype=D64))   # q = ±36：全部の play が滑る
        x = xs[-1]
        r, beta = torch.exp(m.log_r), 0.5 * torch.sigmoid(m.beta_raw)
        assert bool(((x[:, :1] - x[:, 1:1 + M]).abs() > r).all())      # 止める直前は不感帯の外
        ez0 = (x[:, :1] - x[:, 1 + M:]).abs()
        assert bool((ez0 > 1e-2).all())
        ys, xh = _roll(m, torch.zeros(500, 2, dtype=D64), x0=x)
        q = xh[:, :, :1]
        assert torch.equal(q, x[:, :1].expand_as(q))                   # 変位は動かない
        ez = (q - xh[:, :, 1 + M:]).abs()
        assert bool((ez[1:] <= ez[:-1]).all())
        floor = 4 * torch.finfo(D64).eps * float(q.abs().max())             # q − z の引き算の丸めの大きさ
        assert torch.allclose(ez[-1], ez0 * (1 - beta) ** 500, rtol=1e-9, atol=floor) and bool((ez[-1] < 1e-5 * ez0).all())
        ep = (q - xh[:, :, 1:1 + M]).abs()
        assert bool((ep[1:] <= ep[:-1] + 1e-15).all())
        assert bool((ep[-1] <= r * (1 + 1e-12)).all()) and torch.allclose(ep[-1], r.expand_as(ep[-1]), rtol=1e-9)
        assert float((xh[-1] - xh[-2])[:, 1:1 + M].abs().max()) < 1e-9     # play は止まった
        cz = torch.nn.functional.softplus(m.cz_raw)                    # 力に残る動きは遅い緩和の枝のぶん c β |q − z| だけ
        assert float((ys[-1] - ys[-2]).abs().max()) <= float((cz * beta * ez[-2]).sum(1).max()) * (1 + 1e-6) + 1e-9
        assert float((ys[-1] - ys[-2]).abs().max()) < 1e-6 and float(ys[-1].abs().min()) > 1e-2
        assert torch.allclose(ys[-1, 0], -ys[-1, 1], rtol=1e-12)


# ---------------------------------------------------------------------------------------------------------------- kirch_classical
def _classical_from_passive(mp, sign=1.0):
    """kirch_passive と同じ写像の kirch_classical（feedback=False）：w = −w'，c = −c'，a1 = a1' + Σw' + Σc'，a3 = a3'."""
    mc = KirchClassicalPort(1, 1, n_play=mp.M, n_rel=mp.J, viscous=mp.viscous, feedback=False, sign=sign)
    a1, a3, r, alpha, w, beta, cz = mp._coef()
    with torch.no_grad():
        mc.a1.copy_(a1 + w.sum() + cz.sum()); mc.a3.copy_(a3)
        for n in ("hkn_raw", "bs_raw", "log_bw", "log_r", "alpha_raw", "beta_raw", "log_g", "y0"):
            getattr(mc, n).copy_(getattr(mp, n))
        mc.w_raw.copy_(-mp.w_raw)                                      # −softplus(−(−w_raw')) = −softplus(w_raw') = −w'
        mc.cz_raw.copy_(mp.cz_raw)                                     # −softplus(cz_raw') = −c'
        if mp.viscous:
            mc.cv_raw.copy_(mp.cv_raw)
    return mc


@_f64
def test_classical_equals_passive_without_feedback():
    for viscous in (False, True):
        for seed in range(3):
            mp = _randomize(KirchPassivePort(1, 1, n_play=8, n_rel=3, viscous=viscous, sign=-1.0), 1, 40 + seed)
            mc = _classical_from_passive(mp, sign=-1.0)
            assert float(mc.a1.detach()) > 0 and not hasattr(mc, "gam")
            U = _sig(500, 4, amp=5.0, seed=seed)
            with torch.no_grad():
                yp, xp = _roll(mp, U)
                yc, xc = _roll(mc, U)
            sc = float(yp.abs().max())
            assert sc > 1e-2 and float((yp - yc).abs().max()) < 1e-10 * sc
            assert torch.allclose(xp, xc[:, :, :mp.n_x], rtol=1e-12, atol=1e-13)
            assert torch.allclose(xc[1:, :, -1], mc.sign * (yc - mc.y0), rtol=1e-12, atol=1e-12)   # 最後の状態は 1 つ前の力 f


@_f64
def test_classical_init_feedback_and_grad():
    """初期値（w = −1/M，c = −0.2/J，始めの傾き a1 + Σw + Σc = 0.1，γ = 0）。フィードバックが出力に効き，全部のパラメータに勾配が通る."""
    m = KirchClassicalPort(1, 1, n_play=6, n_rel=2, viscous=True)
    with torch.no_grad():
        w, cz = -torch.nn.functional.softplus(-m.w_raw), -torch.nn.functional.softplus(m.cz_raw)
        assert torch.allclose(w, torch.full((6,), -1 / 6, dtype=D64), rtol=1e-12) and torch.allclose(cz, torch.full((2,), -0.1, dtype=D64), rtol=1e-12)
        assert abs(float((m.a1 + w.sum() + cz.sum()).detach()) - 0.1) < 1e-12 and float(m.a3.detach()) == 0.0
        assert float(m.gam.detach()) == 0.0 and float(m.gop.detach().abs().max()) == 0.0 and m.gop.shape == (8,)
        U = _sig(300, 3, amp=5.0, seed=4)
        y0, _ = _roll(m, U)
        m.gam.fill_(30.0); m.gop.copy_(torch.linspace(-20, 20, 8, dtype=D64))
        y1, _ = _roll(m, U)
        assert float((y1 - y0).abs().max()) > 1e-4                     # γ = 1e-3·(gam + gop) が効く
    ys, _ = _roll(m, U)
    (ys**2).mean().backward()
    for n, p in m.named_parameters():
        assert bool(torch.isfinite(p.grad).all()) and float(p.grad.abs().max()) > 0, n
    assert n_params(m) == 2 + 2 + 3 + 6 + 1 + 6 + 2 + 2 + 1 + 8 + 1


# ---------------------------------------------------------------------------------------------------------------- kirch_hyper
@_f64
def test_hyper_initial_shift_zero_and_matches_classical():
    """最後の層が 0 の初期値：ずれは厳密に 0，出力は古典の回路（同じ初期値）と同じ."""
    torch.manual_seed(3)
    for viscous in (False, True):
        mh = KirchHyperPort(1, 1, hidden=16, viscous=viscous, sign=-1.0)
        assert float(mh.sched[-1].weight.detach().abs().max()) == 0.0 and float(mh.sched[-1].bias.detach().abs().max()) == 0.0
        assert mh.sched[0].in_features == 3 and mh.sched[-1].out_features == 12 + 2 * 2 and mh.n_sched == 16
        feat = 3 * torch.randn(50, 3)
        with torch.no_grad():
            Z = mh.shifts(feat)
        assert Z.shape == (50, 16) and float(Z.abs().max()) == 0.0
        mc = KirchClassicalPort(1, 1, viscous=viscous, sign=-1.0)
        U = _sig(400, 3, amp=6.0, seed=5)
        with torch.no_grad():
            yh, xh = _roll(mh, U)
            yc, xc = _roll(mc, U)
        assert float((yh - yc).abs().max()) < 1e-12 * max(1.0, float(yc.abs().max()))
        assert torch.allclose(xh[:, :, :mc.n_x], xc, rtol=1e-12, atol=1e-13)
        assert torch.equal(xh[1:, :, -1], U)                           # 最後の状態は 1 つ前の入力
    lr, chi = mh.log_r()
    assert torch.allclose(lr, torch.linspace(math.log(0.05), math.log(2.5), 6, dtype=D64), rtol=1e-12)
    assert abs(float(chi.detach().mean())) < 1e-12 and abs(float(chi.detach().std()) - 1.0) < 1e-5


def _hyper_random(seed, **kw):
    torch.manual_seed(seed)
    m = KirchHyperPort(1, 1, **kw)
    with torch.no_grad():
        m.sched[-1].weight.normal_(0, 0.3); m.sched[-1].bias.normal_(0, 0.1)
        m.gam.fill_(20.0); m.gop_p.fill_(-15.0); m.gop_z.copy_(torch.tensor([10.0, -30.0])[:m.J])
        m.a3.fill_(0.02); m.dw[1] = 0.3
    return m


@_f64
def test_hyper_even_shift_and_odd_symmetry():
    """最後の層を乱数にしても，ずれは特徴量について偶関数。y0 = 0 なら u → −u で y → −y."""
    for viscous in (False, True):
        m = _hyper_random(7, hidden=8, viscous=viscous, sign=-1.0)
        feat = 2 * torch.randn(64, 3)
        with torch.no_grad():
            Za, Zb = m.shifts(feat), m.shifts(-feat)
            assert float(Za.abs().max()) > 1e-3 and torch.equal(Za, Zb)
            assert float(m.y0.detach()) == 0.0
            U = _sig(400, 3, amp=4.0, seed=6)
            ya, xa = _roll(m, U)
            yb, xb = _roll(m, -U)
        assert float(ya.abs().max()) > 1e-3 and bool(torch.isfinite(ya).all())
        assert torch.allclose(ya, -yb, rtol=1e-11, atol=1e-12) and torch.allclose(xa, -xb, rtol=1e-11, atol=1e-12)


@_f64
def test_hyper_schedule_changes_output_and_grad_flows():
    """ずれが出力を変える。回路の全部のパラメータと MLP の全部の層に 0 でない勾配が通る."""
    m0 = KirchHyperPort(1, 1, hidden=8, viscous=True)
    m = _hyper_random(9, hidden=8, viscous=True)
    U = _sig(300, 4, amp=5.0, seed=8)
    with torch.no_grad():
        assert float((_roll(m, U)[0] - _roll(m0, U)[0]).abs().max()) > 1e-3
    ys, _ = _roll(m, U)
    assert bool(torch.isfinite(ys).all())
    (ys**2).mean().backward()
    names = [n for n, _ in m.named_parameters()]
    for want in ("log_g", "y0", "cv_raw", "a1", "a3", "hkn_raw", "bs_raw", "log_bw", "log_r_ends", "alpha_raw", "dw", "beta_raw", "cz_raw",
                 "gam", "gop_p", "gop_z", "sched.0.weight", "sched.0.bias", "sched.2.weight", "sched.2.bias", "sched.4.weight", "sched.4.bias"):
        assert want in names, want
    for n, p in m.named_parameters():
        assert bool(torch.isfinite(p.grad).all()) and float(p.grad.abs().max()) > 0, n
    assert len(names) == 22
    h, J = 8, 2
    assert n_params(m) == (15 + 3 * J) + (3 * h + h) + (h * h + h) + (h * (12 + 2 * J) + 12 + 2 * J)   # 回路 15 + 3J（粘性つき），MLP


# ---------------------------------------------------------------------------------------------------------------- mrdamper.py と閉ループ
KWS = {"kirch_passive": {"n_play": 6, "viscous": True}, "kirch_classical": {"n_play": 6, "viscous": False}, "kirch_hyper": {"hidden": 8, "viscous": False}}


def _syn_data(tmp_path, name="mrsyn"):
    rng = np.random.default_rng(1)
    t = np.arange(2300) * 0.005
    V = 10 * np.sin(2 * np.pi * 2.5 * t) * (1 + 0.3 * np.sin(2 * np.pi * 0.2 * t)) + rng.normal(0, 0.2, t.shape)
    F = -(30 * V + 400 * np.tanh(V / 2)) + rng.normal(0, 5, t.shape)
    d = tmp_path / "data" / name
    d.mkdir(parents=True)
    np.savez(d / "data.npz", V=V, F=F)
    (d / "config.json").write_text(json.dumps({"mean_FV_train": float(np.mean(F[:2000] * V[:2000])), "Ts": 0.005}))
    return V, F


def _train(tmp_path, names):
    """形だけのデータで scripts/mrdamper.py を 10 反復＋L-BFGS 1 回。返り値 {名前: run のフォルダ}，(V, F)."""
    import mrdamper
    V, F = _syn_data(tmp_path)
    old = (mrdamper.ROOT, sys.argv)
    mrdamper.ROOT = tmp_path
    runs = {}
    try:
        for name in names:
            kwj = json.dumps(KWS[name], separators=(",", ":"))
            sys.argv = ["mrdamper.py", "--data", "mrsyn", "--model", name, "--model-kw", kwj, "--iters", "10", "--T", "50", "--batch", "4",
                        "--eval-every", "5", "--refresh", "5", "--rounds", "1", "--max-iter", "3", "--vel-center", "zero", "--tag", "_vzero"]
            mrdamper.main()
            cond = name + "_" + "_".join(f"{k}-{v}" for k, v in KWS[name].items()) + "_vzero"
            runs[name] = tmp_path / "runs" / "mrsyn" / cond / "s0"
    finally:
        mrdamper.ROOT, sys.argv = old
    return runs, (V, F)


@_f64
def test_mrdamper_build_run_train(tmp_path):
    """build（向きの符号が渡る）と run（形）。10 反復の学習で損失と RMSE が有限。best.pt を読み直すと yhat.npy と同じ."""
    import mrdamper
    for name, kw in KWS.items():
        a = argparse.Namespace(model=name, model_kw=json.dumps(kw), sign=-1.0)
        m = mrdamper.build(a, None, None)
        assert isinstance(m, MODELS[name]) and m.sign == -1.0
        u = torch.randn(3, 30, 1)
        y, xs = mrdamper.run(m, u, keep_states=True)
        assert y.shape == (3, 30, 1) and xs.shape == (3, 31, m.n_x) and bool(torch.isfinite(y).all())
        y2, _ = mrdamper.run(m, u)                                     # 状態を残さない回し方でも同じ値
        assert torch.equal(y, y2)
    runs, (V, F) = _train(tmp_path, list(KWS))
    for name, run in runs.items():
        res = json.loads((run / "result.json").read_text())
        assert "failed" not in res and res["n_bad"] == 0
        for k in ("fit_rmse", "val_rmse", "test_rmse"):
            assert np.isfinite(res[k]), (name, k)
        hist = json.loads((run / "history.json").read_text())
        assert [h["it"] for h in hist if h["stage"] == "adam"] == [5, 10] and any(h["stage"] == "lbfgs" for h in hist)
        assert res["args"]["sign"] == -1.0 and res["norm"]["um"] == 0.0
        a = argparse.Namespace(**res["args"])
        nm = res["norm"]
        un, yn = V / nm["us"], (F - nm["ym"]) / nm["ys"]
        model = mrdamper.build(a, un[a.fit_start:a.n_fit], yn[a.fit_start:a.n_fit])
        model.load_state_dict(torch.load(run / "best.pt", map_location="cpu"))
        assert res["n_params"] == n_params(model)
        with torch.no_grad():
            yh = mrdamper.run(model, torch.tensor(un)[None, :, None])[0][0, :, 0].numpy() * nm["ys"] + nm["ym"]
        assert np.abs(yh - np.load(run / "yhat.npy")).max() < 1e-9 * np.abs(F).max()


@_f64
def test_closed_loop_wrap(tmp_path):
    """scripts/e67_kirch_wrap.py で包んだ mr_closed_loop.TorchWrap：y0 と C が入り，1 標本の代数ループが解ける（残差 ≤ 1e-12 m/s）。
    kirch_passive は自分の蓄積関数を含めた収支 D_tot ≤ 0（物理の 0 で学習した run。丸めの大きさを除く）."""
    import e67_kirch_wrap as W
    CL = W.CL
    assert getattr(CL.TorchWrap.__init__, "_kirch", False)
    runs, _ = _train(tmp_path, list(KWS))
    _syn_data(tmp_path, "mrdamper")                                  # mr_closed_loop は data/mrdamper を読む。実測のデータは同梱しないので，形だけのデータを使う
    old_root = CL.ROOT; CL.ROOT = tmp_path
    try:
        _closed_loop_wrap(CL, runs)
    finally:
        CL.ROOT = old_root


def _closed_loop_wrap(CL, runs):
    st = CL.mr_stats(); st = {**st, "um_data": st["um"], "um": 0.0}
    cf = [c for c in CL.configs(st) if c["zero"] == "phys" and c["f"] in (3.0, 26.0) and c["R"] == 40.0
          and (c["v0_frac"] in (0.1, 1.0) or (c["kind"] == "exc" and c["P0"] == 40.0))]
    assert len(cf) == 6
    old = CL.N_STEPS
    CL.N_STEPS = 300
    try:
        for name, run in runs.items():
            w = CL.TorchWrap(run, st)
            assert w.cls == MODELS[name].__name__ and w.y0 == float(w.m.y0)
            if name == "kirch_passive":
                assert abs(w.C - 0.01 / float(torch.exp(w.m.log_g)) * st["ys"] * st["us"] * CL.DT) < 1e-18 and w.C > 0
                assert w.energy(w.init(2)).shape == (2,)
            else:
                assert w.C is None and w.energy(w.init(2)) is None
            rows, meta, traj = CL.simulate(w, cf, st, log=lambda s: None)
            assert len(rows) == 6 and all(r["alive"] for r in rows), name
            assert max(r["loop_resid_max"] for r in rows) <= 1e-12, (name, [r["loop_resid_max"] for r in rows])
            assert all(r["D_max_norm"] is not None and math.isfinite(r["D_max_norm"]) for r in rows)
            assert all(abs(r["F_rest"] - (st["ym"] + st["ys"] * w.y0)) < 1e-6 * st["ys"] for r in rows)   # 静止の力は F₀（状態 0・入力 0）
            if name == "kirch_passive":
                assert all(r["Dtot_max_norm"] is not None and r["Dtot_max_norm"] <= 1e-9 for r in rows), [r["Dtot_max_norm"] for r in rows]
                assert all(r["own_balance_max_norm"] <= 1e-9 for r in rows)
                assert all(r["D_max_norm"] <= 1e-9 for r in rows)      # 状態 0（蓄積が最小）から始めるので D ≤ D_tot ≤ 0
            else:
                assert all(r["Dtot_max_norm"] is None for r in rows)
    finally:
        CL.N_STEPS = old


if __name__ == "__main__":                       # pytest のない計算機（serverA の venv）用：全部の test_* を順に回す
    import inspect
    import time
    n_fail = 0
    for name, fn in list(globals().items()):
        if not (name.startswith("test_") and callable(fn)):
            continue
        t0 = time.time()
        try:
            if "tmp_path" in inspect.signature(fn).parameters:
                with tempfile.TemporaryDirectory() as td:
                    fn(Path(td))
            else:
                fn()
            print(f"PASS {name} ({time.time() - t0:.1f}s)", flush=True)
        except Exception as e:                   # noqa: BLE001
            n_fail += 1
            print(f"FAIL {name}: {type(e).__name__}: {e!r}", flush=True)
    print("failed:", n_fail)
    sys.exit(1 if n_fail else 0)
