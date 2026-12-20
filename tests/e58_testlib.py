"""E58 の比較相手（narx，gru，lstm）のテストで共通に使うもの：形の確認，短い学習，train.py で保存 → 読み込み.

pytest がない環境（serverA の venv）でも python tests/test_<名前>.py で回せるように，各テストの台本の最後から run_all を呼ぶ。
"""
from __future__ import annotations

import inspect
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from oscsysid import simiface, train  # noqa: E402
from oscsysid.models import MODELS, Encoder  # noqa: E402
import eval_hyst  # noqa: E402


def toy_data(R=4, N=400, seed=0):
    """小さな非線形系（ヒステリシスなし）：s_{k+1} = 0.8 s_k + 0.5 tanh(u_k)，y_k = s_k + 0.2 u_k。元の単位にずらして返す."""
    rng = np.random.default_rng(seed)
    u = rng.standard_normal((R, N, 1))
    y, s = np.zeros((R, N, 1)), np.zeros(R)
    for k in range(N):
        y[:, k, 0] = s + 0.2 * u[:, k, 0]
        s = 0.8 * s + 0.5 * np.tanh(u[:, k, 0])
    return 30.0 * u + 5.0, 1e-3 * y - 2e-4                    # 正規化が効くように平均と大きさをずらす


def check_shapes(name, kw, B=5):
    m = MODELS[name](1, 1, **kw).double()
    x = torch.randn(B, m.n_x, dtype=torch.float64); u = torch.randn(B, 1, dtype=torch.float64)
    y = m.output(x, u); x1 = m.step(x, u)
    assert y.shape == (B, 1) and x1.shape == (B, m.n_x), (y.shape, x1.shape)
    assert torch.isfinite(y).all() and torch.isfinite(x1).all()
    assert not getattr(m, "uses_next_input", False)
    return m


def smoke_train(name, kw, iters=20, n_lag=10, T=40, lr=1e-2):
    """同じ区間（4 本 × 長さ n_lag + T）で Adam を iters 回。最後の損失が最初より小さいこと（train.simulate で回す）."""
    torch.manual_seed(0)
    u, y = toy_data()
    norm = train.Normalizer(u, y)
    ub = torch.tensor(norm.u(u)[:, :n_lag + T]); yb = torch.tensor(norm.y(y)[:, :n_lag + T])
    m = MODELS[name](1, 1, **kw).double(); enc = Encoder(1, 1, m.n_x, n_lag).double()
    opt = torch.optim.Adam(list(m.parameters()) + list(enc.parameters()), lr=lr)
    losses = []
    for _ in range(iters):
        yh = train.simulate(m, enc, ub, yb, n_lag)
        loss = ((yh - yb[:, n_lag:])**2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    assert np.isfinite(losses).all()
    assert losses[-1] < 0.8 * losses[0], losses
    return losses


def roundtrip(name, kw, tmp_path):
    """train.main で 1 エポック（5 反復）学習して保存し，eval_hyst.load_run と simiface.TrainSim で読み直す。
    TrainSim.simulate（元の単位）が，train.main の保存した試験の予測（test_*_yhat.npy）と一致すること."""
    u, y = toy_data()
    ds = {"train": {"u": u[:2], "y": y[:2]}, "val": {"u": u[2:3], "y": y[2:3]}, "test_a": {"u": u[3:], "y": y[3:]}}
    fake = lambda *_a, **_k: ({}, ds)                              # noqa: E731
    saved = (train.load_dataset, eval_hyst.load_dataset, torch.get_default_dtype())
    train.load_dataset = eval_hyst.load_dataset = fake
    out = Path(tmp_path) / "run"
    try:
        train.main(["--data", "toy", "--model", name, "--model-kw", json.dumps(kw), "--n-lag", "10", "--T", "30",
                    "--batch", "8", "--epochs", "1", "--iters-per-epoch", "5", "--double", "--out", str(out)])
        res = json.loads((out / "result.json").read_text())
        assert res["args"]["model"] == name and "test_a_rmse" in res
        a, _, _, _, model, enc = eval_hyst.load_run(out)
        ck = torch.load(out / "best.pt", map_location="cpu")
        for k, v in model.state_dict().items():
            assert torch.equal(v, ck["model"][k]), k
        sim = simiface.load_sim(out)
        assert isinstance(sim, simiface.TrainSim) and sim.n_lag == 10
        yh = sim.simulate(ds["test_a"]["u"], ds["test_a"]["y"][:, :10]).numpy()
        ref = np.load(out / "test_a_yhat.npy")
        assert yh.shape == ref.shape, (yh.shape, ref.shape)
        assert np.abs(yh - ref).max() <= 1e-9 * np.abs(ref).max(), np.abs(yh - ref).max()
    finally:
        train.load_dataset, eval_hyst.load_dataset = saved[:2]
        torch.set_default_dtype(saved[2])
    return res


def run_all(namespace):
    """pytest なしで回す：test_ で始まる関数を順に呼ぶ（引数 tmp_path には一時フォルダを渡す）."""
    n = 0
    for nm, fn in list(namespace.items()):
        if nm.startswith("test_") and callable(fn):
            kw = {"tmp_path": Path(tempfile.mkdtemp())} if "tmp_path" in inspect.signature(fn).parameters else {}
            fn(**kw); n += 1
            print("ok", nm, flush=True)
    print(f"{n} passed")
