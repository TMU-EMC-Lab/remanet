"""データ生成器のテスト：参照解の精度と，エネルギー収支."""
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oscsysid.data import DuffingConfig, damper_command, multisine, simulate  # noqa: E402


def _inputs(cfg, n, rng):
    F = multisine(n, cfg.Ts, cfg.f_lo, cfg.f_hi, cfg.F_rms, rng)
    cols = [F] + ([damper_command(n, cfg.Ts, cfg.i_hold, rng)] if cfg.c1 else [])
    return np.stack(cols, 1)


def test_matches_scipy():
    """RK4（20 分割）が，許容誤差を厳しくした solve_ivp と一致する（0 次ホールドの入力）."""
    for c1 in (0.0, 0.8):
        cfg = DuffingConfig(c1=c1)
        rng = np.random.default_rng(0)
        u = _inputs(cfg, 400, rng)
        x = simulate(cfg, u, x0=(0.3, -0.1))
        xs = [np.array([0.3, -0.1])]
        for k in range(len(u) - 1):
            F, i = u[k, 0], (u[k, 1] if u.shape[1] > 1 else 0.0)
            f = lambda t, z: [z[1] / cfg.m, -cfg.k * z[0] - cfg.k3 * z[0]**3 - (cfg.c0 + cfg.c1 * i) * z[1] / cfg.m + F]
            xs.append(solve_ivp(f, (0, cfg.Ts), xs[-1], rtol=1e-11, atol=1e-12).y[:, -1])
        assert np.abs(x - np.array(xs)).max() < 1e-7


def test_energy_balance():
    """H = p²/2m + k q²/2 + k3 q⁴/4 の変化 = 入力の仕事 − 減衰で失った分（台形則で近似，細かい刻みで）."""
    cfg = DuffingConfig(c1=0.8, Ts=0.01, substeps=10)
    rng = np.random.default_rng(1)
    u = _inputs(cfg, 3000, rng)
    x = simulate(cfg, u)
    q, p = x[:, 0], x[:, 1]
    H = p**2 / (2 * cfg.m) + cfg.k * q**2 / 2 + cfg.k3 * q**4 / 4
    v = p / cfg.m
    d = cfg.c0 + cfg.c1 * u[:, 1]
    F = u[:-1, 0]; dd = d[:-1]  # 区間 k では入力 u[k] が一定（0 次ホールド）なので，両端とも u[k] で仕事率を測る
    P_l = F * v[:-1] - dd * v[:-1]**2
    P_r = F * v[1:] - dd * v[1:]**2
    dH_pred = np.cumsum((P_l + P_r) / 2 * cfg.Ts)
    assert np.abs((H[1:] - H[0]) - dH_pred).max() < 5e-3 * H.max()


ROOT = Path(__file__).resolve().parents[1]


def test_boucwen_newmark_states():
    """newmark_states の 1 列目が newmark と一致し，状態が台形則（Newmark の平均加速度法）と運動方程式を満たす."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from boucwen_sim import C, K, M, newmark, newmark_states

    rng = np.random.default_rng(0)
    u = np.repeat(rng.normal(0, 50, 100), 20)
    x = newmark_states(u)
    assert x.shape == (len(u), 3)
    np.testing.assert_array_equal(x[:, 0], newmark(u))
    h = 1 / 15000
    y, v, z = x.T
    a = (u - C * v - K * y - z) / M                       # 運動方程式から決まる加速度
    np.testing.assert_allclose(np.diff(v), h / 2 * (a[:-1] + a[1:]), rtol=0, atol=1e-9 * np.abs(v).max())


def test_boucwen_load():
    """Bouc–Wen のデータ（あれば）：load_dataset が dict の設定を返し，u・y の形が (本数, 長さ, 1)."""
    import pytest

    from oscsysid.data import load_dataset

    names = [n for n in ("boucwen_v1", "boucwen_extrap_v1") if (ROOT / "data" / n / "data.npz").exists()]
    if not names:
        pytest.skip("Bouc–Wen のデータがない（scripts/make_boucwen.py で作る）")
    for name in names:
        cfg, ds = load_dataset(ROOT / "data", name)
        assert isinstance(cfg, dict) and cfg["kind"] == "boucwen"
        assert abs(cfg["Ts"] - 1 / 750) < 1e-15 and cfg["init_window"] == 50
        assert {"train", "val", "test_interp"} <= set(ds)
        for s, d in ds.items():
            n, L = d["u"].shape[:2]
            assert d["u"].shape == (n, L, 1) and d["y"].shape == (n, L, 1), (name, s)
            if "x" in d:
                assert d["x"].shape == (n, L, 3)
                e = d["y"][..., 0] - d["x"][..., 0]
                if s in cfg["noise"]["splits"]:
                    assert abs(e.std() / cfg["noise"]["rms_m"] - 1) < 0.05
                else:
                    assert np.abs(e).max() == 0
    if "boucwen_extrap_v1" in names:
        cfg, ds = load_dataset(ROOT / "data", "boucwen_extrap_v1")
        k = cfg["arrow_extrap_start"]
        y = np.abs(ds["test_arrow"]["x"][0, :, 0])
        assert y[:k].max() <= cfg["train_y_true_absmax"] < y[k]
