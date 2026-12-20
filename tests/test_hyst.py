"""PHHyst（受動的な Duhem 型の内部変数）のテスト：蓄積関数の式，離散時間の受動性，順序の制約を外すと破れること."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oscsysid.models import PHHyst  # noqa: E402


def _model(seed, **kw):
    torch.manual_seed(seed)
    m = PHHyst(1, 1, **kw).double().eval()
    with torch.no_grad():                         # 形がはっきり出るように，a の MLP と蓄積関数の重みを大きめに
        for prm in (m.g_a.parameters() if m.m else []):
            prm.mul_(3.0)
        if m.m and m.storage == "nonquad":
            m.rho_w.normal_(0, 1); m.rho_v.normal_(0, 1)
        m.B.weight.fill_(1.0)
    return m


def _max_violation(m, n=200, B=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B, m.n_x, generator=g, dtype=torch.float64)
    u = 2 * torch.randn(n + 1, B, 1, generator=g, dtype=torch.float64)
    worst = -float("inf")
    with torch.no_grad():
        for k in range(n):
            E0 = m.energy(x)
            x, s = m.step(x, u[k], u[k + 1], return_supply=True)
            worst = max(worst, (m.energy(x) - E0 - s).max().item())
    return worst


def test_storage_formulas():
    m = _model(0, n_hyst=2)
    z0 = 3 * torch.randn(64, 2, dtype=torch.float64)
    z1 = z0 + 0.1 * torch.randn(64, 2, dtype=torch.float64)
    fd = (m.storage_fn(z1) - m.storage_fn(z0)) / (z1 - z0)
    assert torch.allclose(m.storage_dd(z0, z1), fd, atol=1e-9)
    z = z0.clone().requires_grad_(True)
    (g,) = torch.autograd.grad(m.storage_fn(z).sum(), z)
    assert torch.allclose(g, z / m.phi_ref(z), atol=1e-12)            # S'(z) = z/φ_ref(z)
    assert torch.allclose(m.storage_dd(z0, z0), g, atol=1e-12)        # 割線の傾きは z1 = z0 で S'
    assert (m.storage_fn(10 * torch.randn(1000, 2, dtype=torch.float64)) >= 0).all()
    assert (m.phi_ref(10 * torch.randn(1000, 2, dtype=torch.float64)) > 0).all()


@pytest.mark.parametrize("storage", ["nonquad", "quad"])
@pytest.mark.parametrize("substeps,interp", [(1, "zoh"), (4, "linear"), (4, "quadratic")])
def test_dg_passive_for_any_parameters(storage, substeps, interp):
    """離散勾配型の中核なら，ランダムなパラメータ・大きな刻みでも「エネルギーの増分 ≤ 供給」（反復が収束していれば）."""
    for seed in range(4):
        m = _model(seed, n_hyst=2, dt=1.0, substeps=substeps, input_interp=interp, storage=storage,
                   relax="input", conservative="dg", dg_iters=8)
        assert _max_violation(m, seed=seed) < 1e-9


@pytest.mark.parametrize("interp", ["linear", "quadratic"])
def test_passive_z_passive_for_any_parameters(interp):
    """z = 0 で傾きが一致する形（passive_z）でも順序は保つので，離散勾配型なら受動的．z = 0 で a_L = a_U = 1."""
    for seed in range(4):
        m = _model(seed, n_hyst=2, dt=1.0, substeps=4, input_interp=interp, relax="input", conservative="dg", dg_iters=8,
                   hyst="passive_z", energy_fix=True)
        assert _max_violation(m, seed=seed) < 1e-9
    aL, aU = m._a(torch.zeros(3, 2, dtype=torch.float64))
    assert torch.allclose(aL, torch.ones_like(aL)) and torch.allclose(aU, torch.ones_like(aU))
    aL, aU = m._a(torch.randn(100, 2, dtype=torch.float64) * 3)
    assert (aL <= 1).all() and (aU >= 1).all()


def test_free_and_verlet_can_violate():
    """順序の制約を外すと（free），あるいは陽的な Verlet では，受動性が破れる例がある."""
    free = max(_max_violation(_model(s, n_hyst=2, dt=1.0, substeps=1, hyst="free", dg_iters=8)) for s in range(4))
    verlet = max(_max_violation(_model(s, n_hyst=2, dt=1.0, substeps=1, conservative="verlet")) for s in range(4))
    assert free > 1e-3 and verlet > 1e-3


def test_rate_independent_without_relaxation():
    """緩和なし（κ = 0）なら，q が止まると z はその値のまま残る（忘れない記憶）."""
    m = _model(0, n_hyst=1, relax="none")
    z0 = torch.tensor([[0.7], [-1.3]], dtype=torch.float64)
    z1, slope, dD = m.hyst_path(z0, torch.zeros(2, 1, dtype=torch.float64))
    assert torch.equal(z1, z0)


def test_no_hysteresis_reduces_to_oscillator():
    m = _model(0, n_hyst=0, dt=0.5, substeps=2)
    assert m.n_x == 2 and _max_violation(m) < 1e-9


def test_command_input_only_changes_dissipation():
    """力でない入力（指令）は減衰・緩和にだけ入る：指令をどう動かしても「エネルギーの増分 ≤ 力の供給」."""
    torch.manual_seed(0)
    m = PHHyst(2, 1, n_hyst=2, dt=1.0, substeps=2, relax="input", force_inputs=1, dg_iters=8).double().eval()
    g = torch.Generator().manual_seed(1)
    x = torch.randn(8, m.n_x, generator=g, dtype=torch.float64)
    worst = -float("inf")
    with torch.no_grad():
        for k in range(200):
            u = torch.cat([torch.randn(8, 1, generator=g, dtype=torch.float64), 5 * torch.randn(8, 1, generator=g, dtype=torch.float64)], 1)
            E0 = m.energy(x)
            x, s = m.step(x, u, u, return_supply=True)
            worst = max(worst, (m.energy(x) - E0 - s).max().item())
    assert worst < 1e-9 and m.output(x, u).shape == (8, 1)


def test_quadratic_input_interp():
    """2 次の補間：u_{k−1} を状態の最後に持ち回り，u_{k−1}, u_k, u_{k+1} を通る 2 次式で標本の間の入力を作る.
    入力が直線（等差）なら直線の補間と同じ動き。エネルギーは u_{k−1} を含まない."""
    kw = dict(n_hyst=2, dt=1.0, substeps=4, dg_iters=8, energy_fix=True)
    lin, quad = _model(0, input_interp="linear", **kw), _model(0, input_interp="quadratic", **kw)
    assert quad.n_x == lin.n_x + 1
    g = torch.Generator().manual_seed(0)
    x = torch.randn(8, lin.n_x, generator=g, dtype=torch.float64)
    u0, du = torch.randn(8, 1, generator=g, dtype=torch.float64), torch.randn(8, 1, generator=g, dtype=torch.float64)
    with torch.no_grad():
        xl = lin.step(x, u0, u0 + du)
        xq = quad.step(torch.cat([x, u0 - du], 1), u0, u0 + du)
        assert torch.allclose(xq[:, :-1], xl, atol=1e-12) and torch.equal(xq[:, -1:], u0)
        assert torch.allclose(quad.energy(torch.cat([x, 5 + u0], 1)), lin.energy(x), atol=1e-12)
        xq2 = quad.step(torch.cat([x, u0 + 2 * du], 1), u0, u0 + du)     # 曲がった入力では直線と違う
        assert (xq2[:, :-1] - xl).abs().max() > 1e-6


@pytest.mark.parametrize("iters", [0, 1])
def test_energy_fix_passive_without_convergence(iters):
    """energy_fix なら，ニュートン法を打ち切っても（0〜1 回），大きな刻みでも，受動性が厳密に成り立つ."""
    for seed in range(4):
        m = _model(seed, n_hyst=2, dt=3.0, substeps=1, relax="input", dg_iters=iters, n_path=1, energy_fix=True)
        assert _max_violation(m, seed=seed) < 1e-9


def test_no_spring_with_input_bias_passive():
    """ばねのない系（potential="none"）と入力の一定の偏り（input_bias）でも，離散勾配型＋energy_fix は受動的.
    偏りは一定の外力として供給に入る（EMPS 用）."""
    for seed in range(4):
        m = _model(seed, n_hyst=2, dt=0.3, substeps=2, dg_iters=1, n_path=1, energy_fix=True,
                   potential="none", input_bias=True)
        with torch.no_grad():
            m.f0.fill_(0.7)
        assert _max_violation(m, seed=seed) < 1e-9


@pytest.mark.parametrize("mode", ["core", "core_mid"])
@pytest.mark.parametrize("iters", [0, 1, 2, 8])
def test_input_in_core_passive(mode, iters):
    """入力の力を中核の式に入れ，energy_fix に入力の仕事を含める形（E59）。反復の回数によらず ΔE ≤ 供給（= Σ Bu·Δq）."""
    for seed in range(4):
        for interp in ("linear", "quadratic"):
            m = _model(seed, n_hyst=2, dt=1.0, substeps=4, input_interp=interp, relax="path", g_max=10.0, dg_iters=iters,
                       energy_fix=True, sym=True, input_mode=mode)
            assert _max_violation(m, seed=seed) < 1e-9


@pytest.mark.parametrize("iters", [0, 2])
def test_core_mid_supply_is_sample_trapezoid(iters):
    """core_mid の供給は標本の値の台形の仕事 ½(u_k + u_{k+1})(y_{k+1} − y_k) に等しい。したがって標本の組 (u, y) について
    E_{k+1} − E_k ≤ ½(u_k + u_{k+1})(y_{k+1} − y_k) が成り立つ（substeps によらない）."""
    for seed in range(4):
        m = _model(seed, n_hyst=2, dt=1.0, substeps=4, input_interp="quadratic", relax="path", g_max=10.0, dg_iters=iters,
                   energy_fix=True, sym=True, input_mode="core_mid")
        g = torch.Generator().manual_seed(seed)
        x = torch.randn(16, m.n_x, generator=g, dtype=torch.float64)
        u = 2 * torch.randn(201, 16, 1, generator=g, dtype=torch.float64)
        worst_s, worst_e = 0.0, -float("inf")
        with torch.no_grad():
            for k in range(200):
                E0, y0 = m.energy(x), m.output(x, u[k])
                x, s = m.step(x, u[k], u[k + 1], return_supply=True)
                trap = 0.5 * (u[k] + u[k + 1]) * (m.output(x, u[k + 1]) - y0)
                worst_s = max(worst_s, (s - trap).abs().max().item())
                worst_e = max(worst_e, (m.energy(x) - E0 - trap).max().item())
        assert worst_s < 1e-9 and worst_e < 1e-9


def test_core_matches_split_for_small_step():
    """入力の入れ方を替えても同じ連続時間の系の離散化なので，刻みを細かくすると軌道は一致に近づく."""
    kw = dict(n_hyst=1, dt=0.05, substeps=8, input_interp="quadratic", relax="path", g_max=10.0, dg_iters=8, energy_fix=True, sym=True)
    a, b = _model(0, **kw), _model(0, input_mode="core", **kw)
    g = torch.Generator().manual_seed(1)
    x = torch.zeros(4, a.n_x, dtype=torch.float64)
    t = torch.arange(401, dtype=torch.float64)[:, None, None] * 0.05
    u = torch.sin(t * torch.tensor([0.5, 1.0, 2.0, 3.0], dtype=torch.float64)[None, :, None])
    xa, xb = x.clone(), x.clone()
    with torch.no_grad():
        for k in range(400):
            xa = a.step(xa, u[k], u[k + 1]); xb = b.step(xb, u[k], u[k + 1])
    assert (xa[:, :1] - xb[:, :1]).abs().max() < 2e-3 * xa[:, :1].abs().max().clamp(min=1e-3)
