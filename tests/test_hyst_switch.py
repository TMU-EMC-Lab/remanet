"""負荷と除荷をなめらかにつなぐ切り替え（switch="sq"，11-25）のテスト：既定が今までと同じこと，順序と散逸の各項の符号，
力を入力とする PHHyst の離散時間の受動性（energy_fix を含む），速度を入力とする HystPort の受動性（mrdamper.py の確認と同じ式）."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oscsysid.models import HystPort, PHHyst  # noqa: E402

REMA = dict(n_path=2, dg_iters=2, energy_fix=True, sym=True, input_interp="quadratic", relax="path", g_max=10.0)


def _ph(seed, **kw):
    torch.manual_seed(seed)
    m = PHHyst(1, 1, **kw).double().eval()
    with torch.no_grad():
        for prm in m.g_a.parameters():
            prm.mul_(3.0)
        m.rho_w.normal_(0, 1); m.rho_v.normal_(0, 1)
        m.B.weight.fill_(1.0)
    return m


def _port(seed, **kw):
    torch.manual_seed(seed)
    m = HystPort(1, 1, **kw).double().eval()
    with torch.no_grad():
        for prm in m.g_a.parameters():
            prm.mul_(3.0)
        m.rho_w.normal_(0, 1); m.rho_v.normal_(0, 1)
        m.log_g.fill_(0.0)
        if m.relax != "none":
            for prm in m.kap.parameters():
                prm.normal_(0, 1)
    return m


def test_default_is_step_and_same_parameters():
    """引数なしは "step"。switch を足しても，パラメータの数・並び・初期値（乱数の並び）は変わらない."""
    for cls, kw in ((PHHyst, dict(n_hyst=2, **REMA)), (HystPort, dict(n_hyst=4, relax="path", g_max=100.0))):
        torch.manual_seed(0); a = cls(1, 1, **kw)
        torch.manual_seed(0); b = cls(1, 1, switch="sq", switch_eps=0.1, **kw)
        assert a.switch == "step" and b.switch == "sq"
        sa, sb = a.state_dict(), b.state_dict()
        assert list(sa) == list(sb) and all(torch.equal(sa[k], sb[k]) for k in sa)


@pytest.mark.parametrize("eps", [0.01, 0.1])
def test_order_and_dissipation_terms(eps):
    """0 < a(負荷) ≤ 1 ≤ a(除荷)，z = 0 で 1，z(1 − a)·dq ≥ 0（各項），|z| ≫ ε で今の a_L・a_U に近づく."""
    for seed in range(4):
        m = _ph(seed, n_hyst=3, switch="sq", switch_eps=eps)
        z = torch.cat([3 * torch.randn(2000, 3, dtype=torch.float64), torch.zeros(5, 3, dtype=torch.float64),
                       1e-3 * torch.randn(200, 3, dtype=torch.float64)])
        dq = torch.randn(z.shape[0], 1, dtype=torch.float64).expand_as(z)
        _, a = m._phi(z, dq)
        aL, aU = m._a(z)
        load = z * dq >= 0
        assert (a > 0).all()
        assert (a[load] <= 1 + 1e-15).all() and (a[~load] >= 1 - 1e-15).all()
        assert (z * (1 - a) * dq >= 0).all()
        assert torch.equal(a[2000:2005], torch.ones_like(a[2000:2005]))
        big = z.abs() > 100 * eps
        ref = torch.where(load, aL, aU)
        assert ((a - ref).abs()[big] <= 2e-4 * (ref - 1).abs()[big] + 1e-12).all()


@pytest.mark.parametrize("eps", [0.01, 0.1])
def test_continuous_across_zero(eps):
    """z が 0 を横切っても a は連続（今の "step" は z = 0 で a_L から a_U へ跳ぶ）."""
    m = _ph(1, n_hyst=1, switch="sq", switch_eps=eps)
    st = _ph(1, n_hyst=1)
    z = torch.tensor([[-1e-9], [1e-9]], dtype=torch.float64)
    dq = torch.ones_like(z)
    a_sq = m._phi(z, dq)[1]
    a_st = st._phi(z, dq)[1]
    assert (a_sq[1] - a_sq[0]).abs() < 1e-12
    assert (a_st[1] - a_st[0]).abs() > 1e-3


def _max_violation(m, n=200, B=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B, m.n_x, generator=g, dtype=torch.float64)
    x[:, 2:2 + m.m] *= 0.05                                     # z の小さい所（切り替えが効く所）も通る
    u = 2 * torch.randn(n + 1, B, 1, generator=g, dtype=torch.float64)
    worst = -float("inf")
    with torch.no_grad():
        for k in range(n):
            E0 = m.energy(x)
            x, s = m.step(x, u[k], u[k + 1], return_supply=True)
            worst = max(worst, (m.energy(x) - E0 - s).max().item())
    return worst


@pytest.mark.parametrize("eps", [0.01, 0.1])
@pytest.mark.parametrize("iters", [0, 1, 8])
def test_force_input_passive(eps, iters):
    """力を入力とする PHHyst（離散勾配型＋energy_fix）：反復の回数によらず ΔE ≤ 供給（今の型と同じ不等式）."""
    for seed in range(4):
        kw = dict(REMA, dg_iters=iters)
        m = _ph(seed, n_hyst=2, dt=1.0, substeps=4, switch="sq", switch_eps=eps, **kw)
        assert _max_violation(m, seed=seed) < 1e-9


@pytest.mark.parametrize("eps", [0.01, 0.1])
def test_force_input_passive_converged_without_fix(eps):
    """energy_fix なしでも，反復が収束していれば ΔE ≤ 供給（test_hyst の test_dg_passive_for_any_parameters と同じ条件）."""
    for seed in range(4):
        m = _ph(seed, n_hyst=2, dt=1.0, substeps=4, input_interp="linear", relax="input", conservative="dg", dg_iters=8,
                switch="sq", switch_eps=eps)
        assert _max_violation(m, seed=seed) < 1e-9


@pytest.mark.parametrize("eps", [0.01, 0.1])
@pytest.mark.parametrize("relax", ["path", "input"])
def test_port_passive(eps, relax):
    """HystPort：Σ s(y − F₀)Δq / r ≥ H_N − H_0（mrdamper.py の passivity_min_margin と同じ式）。各標本でも ≥."""
    for seed in range(4):
        m = _port(seed, n_hyst=4, relax=relax, g_max=100.0 if relax == "path" else None, switch="sq", switch_eps=eps)
        g = torch.Generator().manual_seed(seed)
        u = 2 * torch.randn(400, 1, 1, generator=g, dtype=torch.float64)
        x = torch.zeros(1, m.n_x, dtype=torch.float64)
        x[:, 1:] = 0.05 * torch.randn(1, m.m, generator=g, dtype=torch.float64)
        with torch.no_grad():
            H0 = m.energy(x); cum = torch.zeros(1, 1, dtype=torch.float64); worst = float("inf")
            for k in range(u.shape[0]):
                y, x1 = m._parts(x, u[k])
                dq = torch.exp(m.log_g) * u[k]
                s = m.sign * (y - m.y0) * dq / torch.exp(m.log_r)
                worst = min(worst, (s - (m.energy(x1) - m.energy(x))).item())
                cum = cum + s; x = x1
            assert worst > -1e-12
            assert (cum - (m.energy(x) - H0)).item() > -1e-10
