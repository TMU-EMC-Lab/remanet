"""PHSplit の保存の部分（Verlet・離散勾配法）のテスト."""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oscsysid.models import PHSplit  # noqa: E402


def _conservative_only(m):
    """減衰と入力を切って，保存の部分だけにする."""
    with torch.no_grad():
        m.log_tau.fill_(30.0)          # 1/τ ≈ 0
        m.B.weight.zero_()
    return m.eval()


def _hardening(conservative, **kw):
    torch.manual_seed(0)
    m = PHSplit(1, 1, dt=0.7, damping="const", potential="stiffness", conservative=conservative, **kw)
    with torch.no_grad():                # k(s) ≈ softplus(κ) + s 程度に硬くなるばね
        for p in m.k.parameters():
            p.mul_(0.0)
        m.k[-1].bias.fill_(0.0)
        m.k[0].weight.fill_(1.0); m.k[-1].weight.fill_(1.0)
    return _conservative_only(m)


def _run(m, x0, n=400):
    x, H = x0, [m.energy(x0)]
    with torch.no_grad():
        for _ in range(n):
            x = m.step(x, torch.zeros(x.shape[0], 1))
            H.append(m.energy(x))
    return x, torch.cat(H, 1)


def test_dg_conserves_energy_at_large_amplitude():
    m = _hardening("dg", dg_iters=8)
    x0 = torch.tensor([[2.5, 0.0], [0.3, 0.1], [1.5, -1.0]])
    x, H = _run(m, x0)
    assert torch.isfinite(x).all()
    rel = ((H - H[:, :1]).abs() / H[:, :1]).max()
    assert rel < 1e-4, rel


def test_verlet_unstable_dg_fine_when_stiff():
    """同じ V で，振幅が大きく ω_eff·Δt > 2 になると Verlet は発散，substeps を増やすか離散勾配法なら有界."""
    x0 = torch.tensor([[2.5, 0.0]])
    xv, _ = _run(_hardening("verlet"), x0, 200)
    assert not torch.isfinite(xv).all() or xv.abs().max() > 1e3
    xs, Hs = _run(_hardening("verlet", substeps=8), x0, 200)
    assert torch.isfinite(xs).all() and (Hs.max() / Hs[0, 0]) < 1.5


def test_substeps_one_is_plain_verlet():
    torch.manual_seed(1)
    a = PHSplit(1, 1, dt=0.3, damping="input").eval()
    b = PHSplit(1, 1, dt=0.3, damping="input", substeps=1).eval()
    b.load_state_dict(a.state_dict())
    x, u = torch.randn(5, 2), torch.randn(5, 1)
    assert torch.allclose(a.step(x, u), b.step(x, u))


def test_dg_trains():
    """学習モード（二階微分を通す）で逆伝播できる."""
    torch.manual_seed(2)
    m = PHSplit(1, 1, dt=0.7, damping="input", potential="stiffness", conservative="dg").train()
    x, u = torch.randn(8, 2), torch.randn(8, 1)
    for _ in range(3):
        x = m.step(x, u)
    m.output(x).pow(2).mean().backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
    assert m.k[0].weight.grad is not None


def test_feedthrough():
    """直達あり：出力が同じ時刻の入力に線形に依存する。なしなら依存しない."""
    from oscsysid.models import BlackBoxSS
    torch.manual_seed(3)
    for m in (PHSplit(1, 1, feedthrough=True), BlackBoxSS(1, 1, n_x=2, feedthrough=True)):
        x, u = torch.randn(4, 2), torch.randn(4, 1)
        assert torch.allclose(m.output(x, u) - m.output(x, torch.zeros_like(u)), m.D(u))
    m = PHSplit(1, 1)
    assert torch.allclose(m.output(x, u), m.output(x, torch.zeros_like(u)))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)


def test_stiffness_pos_is_positive_for_all_seeds():
    s = torch.linspace(0, 100, 201)[:, None]
    for seed in range(20):
        torch.manual_seed(seed)
        m = PHSplit(1, 1, dt=0.7, potential="stiffness_pos")
        k = F.softplus(m.kappa + m.k(s))
        assert (k > 0).all()
        q = torch.linspace(-10, 10, 101)[:, None]
        assert (m.potential(q) >= 0).all()


def test_jet_matches_autograd():
    """式で計算した V', V'' と，1 刻みの結果・勾配が，自動微分の版と一致する."""
    for pot in ("mlp", "stiffness", "stiffness_pos"):
        for cons, kw in (("verlet", {"substeps": 2}), ("dg", {})):
            torch.manual_seed(1)
            a = PHSplit(1, 1, dt=0.7, potential=pot, conservative=cons, **kw).train()
            b = PHSplit(1, 1, dt=0.7, potential=pot, conservative=cons, use_jet=False, **kw).train()
            b.load_state_dict(a.state_dict())
            q = torch.linspace(-2, 2, 9)[:, None]
            ga, ha = a._grad_and_curv(q)
            gb, hb = b._grad_and_curv(q)
            assert torch.allclose(ga, gb, atol=1e-5) and torch.allclose(ha, hb, atol=1e-4)
            x = torch.randn(16, 2) * 0.8
            u = torch.randn(16, 1)
            ya, yb = a.step(x, u), b.step(x, u)
            assert torch.allclose(ya, yb, atol=1e-5), (pot, cons, (ya - yb).abs().max())
            ya.pow(2).sum().backward(); yb.pow(2).sum().backward()
            for pa, pb in zip(a.parameters(), b.parameters()):
                if pa.grad is not None:
                    assert torch.allclose(pa.grad, pb.grad, atol=1e-4, rtol=1e-3), (pot, cons)


def test_backbone_jet_matches_autograd():
    """potential="backbone" の (V', V'') を式で計算した値が，自動微分と一致する."""
    torch.manual_seed(1)
    m = PHSplit(1, 1, dt=0.7, potential="backbone", output="linear")
    q = torch.linspace(-3, 3, 41).unsqueeze(1).double(); m = m.double()
    _, g, h = m._jet(q)
    qq = q.clone().requires_grad_(True)
    (ga,) = torch.autograd.grad(m.potential(qq).sum(), qq, create_graph=True)
    (ha,) = torch.autograd.grad(ga.sum(), qq)
    assert torch.allclose(g, ga, atol=1e-10) and torch.allclose(h, ha, atol=1e-8)


def test_backbone_grows_cubic_outside():
    """backbone の力は，遠くで 3 次（V = ½ c₁ q⁴ なので V'(q)/q³ → 2·softplus(κ₁)）に伸びる."""
    torch.manual_seed(2)
    m = PHSplit(1, 1, dt=0.7, potential="backbone").double().eval()
    q = torch.tensor([[50.0], [100.0]]).double()
    ratio = (-m.force(q) / q**3).detach().squeeze()
    c1 = F.softplus(m.kappa1).item()
    assert torch.allclose(ratio, torch.full_like(ratio, 2 * c1), rtol=0.05)


def test_phnn_dissipates_without_input():
    """比較用の PHNN：入力が 0 なら連続時間で dH/dt = ∇Hᵀ(J − R)∇H ≤ 0."""
    from oscsysid.models import PHNN
    torch.manual_seed(3)
    m = PHNN(1, 1, dt=0.7).eval()
    x = torch.randn(64, 2)
    dH = (m.grad_H(x) * m.vf(x, torch.zeros(64, 1))).sum(1)
    assert (dH <= 1e-6).all()
    for out in ("general", "collocated"):
        mm = PHNN(1, 1, dt=0.7, output=out, feedthrough=True)
        x1 = mm.step(x, torch.randn(64, 1))
        assert mm.output(x1, torch.randn(64, 1)).shape == (64, 1)
