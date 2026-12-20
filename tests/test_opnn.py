"""古典的なヒステリシスの作用素のモデル（oscsysid/opnn.py：pi_osc，preisach_osc，pi_port，preisach_port）のテスト.

作用素の性質（停止作用素の教科書どおりのループ，刻みの細かさによらないこと，消去（wipe-out）と戻り点の記憶，入力が止まると
状態が残ること，Preisach の初期値が停止作用素の和に一致すること），振動子のラッパーが PHHystMLPz と力の作り方だけ違うこと，
パラメータ数，20 反復の学習（train.py と scripts/mrdamper.py）と，保存 → 読み込み（eval_hyst.load_run，simiface.TrainSim）の通し。
serverA の venv には pytest がないので，`python tests/test_opnn.py` でも全部回せるようにしてある。
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from oscsysid.models import MODELS, Encoder, n_params  # noqa: E402  （models を先に：greybox を先に読むと循環の import になる）
from oscsysid.greybox import PHHystMLPz  # noqa: E402
from oscsysid.opnn import PIOp, PIOsc, PIPort, PreisachOp, PreisachOsc, PreisachPort  # noqa: E402

D64 = torch.float64


def _path(*knots, step=0.05):
    """折れ線の入力（節点 knots を間隔 step 以下で結ぶ）。返り値 (入力の列（形 (L,)），各節点の位置)."""
    out, at = [float(knots[0])], [0]
    for a, b in zip(knots[:-1], knots[1:]):
        n = max(1, int(np.ceil(abs(b - a) / step - 1e-9)))
        out += list(np.linspace(a, b, n + 1)[1:]); at.append(at[-1] + n)
    return np.array(out), at


def _run(op, qs, z0):
    """入力の列 qs（形 (L,)）で作用素を回し，各時刻の状態（形 (L, B, m)）を返す."""
    q = torch.tensor(qs, dtype=D64)[:, None, None]
    z, zs = z0, [z0]
    with torch.no_grad():
        for k in range(1, len(qs)):
            z = op.update(z, q[k - 1], q[k]); zs.append(z)
    return torch.stack(zs)


def _ops(seed=0):
    """重みを乱数にした 2 つの作用素（v = q になるよう Preisach は ℓ = 1，c = 0）と，下から来た飽和の状態."""
    torch.manual_seed(seed)
    pr = PreisachOp(16, ell_init=1.0).double()
    pi = PIOp(16, r_min=0.05, r_max=1.0).double()
    with torch.no_grad():
        pr.mu.normal_(); pi.w.normal_()
    return [(pr, -torch.ones(1, pr.n_state, dtype=D64)), (pi, -pi.thresholds().detach()[None].clone())]


def test_registered():
    assert MODELS["pi_osc"] is PIOsc and MODELS["preisach_osc"] is PreisachOsc
    assert MODELS["pi_port"] is PIPort and MODELS["preisach_port"] is PreisachPort


def test_stop_textbook_loop():
    """停止作用素（r = 1）：0 → 3（負荷）→ −3（除荷）→ 3（再負荷）で教科書の平行四辺形のループ。play は P = q − S."""
    op = PIOp(1, r_min=1.0, r_max=1.0).double()
    with torch.no_grad():
        op.w.fill_(2.5)
    qs, at = _path(0, 3, -3, 3)
    S = _run(op, qs, torch.zeros(1, 1, dtype=D64))[:, 0, 0].numpy()
    i1, i2 = at[1], at[2]
    ref = np.concatenate([np.minimum(qs[:i1 + 1], 1),                 # 負荷：S = min(q, r)
                          np.maximum(qs[i1 + 1:i2 + 1] - 2, -1),      # 除荷：S = max(r − (3 − q), −r)
                          np.minimum(qs[i2 + 1:] + 2, 1)])            # 再負荷：S = min(−r + (q + 3), r)
    assert np.abs(S - ref).max() < 1e-12
    P = qs - S                                                        # play：負荷の枝は q − r，除荷の枝は q + r
    assert abs(P[i1] - 2.0) < 1e-12 and abs(P[i2] + 2.0) < 1e-12
    with torch.no_grad():                                             # 力は w·S
        f = op.force(torch.tensor(S[:, None]))[:, 0].numpy()
    assert np.abs(f - 2.5 * S).max() < 1e-12


def test_rate_independent():
    """速度によらない：同じ折れ線を細かく（0.01）・粗く（節点だけ）たどっても，節点での状態は同じ."""
    knots = (0.0, 0.7, -0.4, 0.55, -0.9, 0.3)
    for op, z0 in _ops(1):
        (fine, at), coarse = _path(*knots, step=0.01), np.array(knots)
        zf = _run(op, fine, z0); zc = _run(op, coarse, z0)
        assert len(fine) > 300 and torch.allclose(zf[at], zc, atol=1e-12, rtol=0)


def test_wipeout_and_return_point_memory():
    """Preisach の 2 つの性質（PI も Preisach の特別な場合なので同じ）.
    戻り点の記憶：…→ 0.5 → −0.1 → 0.5 と小さなループを回ると，2 回目の 0.5 の状態は 1 回目の 0.5（折り返し点）と同じ。
    消去：前の最大 0.8 を超えて 0.9 まで上がると，それまでの折り返しの記憶は消え，−1.5 → 0.9 と直接上がった状態と同じ."""
    for op, z0 in _ops(2):
        qa, ia = _path(-1.5, 0.8, -0.3, 0.5, -0.1, 0.5, 0.9, -0.6)
        za = _run(op, qa, z0)
        r1, r2 = ia[3], ia[5]
        assert torch.allclose(za[r1], za[r2], atol=1e-12, rtol=0), "戻り点の記憶"
        assert not torch.allclose(za[r1], za[ia[4]], atol=1e-6), "ループの中で状態は動く"
        for knots in ((-1.5, 0.9, -0.6), (-1.5, 0.8, -0.3, 0.9, -0.6)):
            qb, ib = _path(*knots)
            zb = _run(op, qb, z0)
            assert torch.allclose(za[ia[6]], zb[ib[-2]], atol=1e-12, rtol=0), "消去"
            assert torch.allclose(za[-1], zb[-1], atol=1e-12, rtol=0), "消去のあとも同じ"
        with torch.no_grad():                                         # 力も同じ（小さなループが閉じる）
            assert abs(float(op.force(za[r1]) - op.force(za[r2]))) < 1e-12


def test_state_held_when_input_stops():
    """入力（変位）が止まると，作用素の状態はそのまま残る（緩和しない）。端子のラッパーは速度 0 で状態と力が一定."""
    for op, z0 in _ops(3):
        z = _run(op, _path(-1.5, 0.6, -0.2)[0], z0)[-1]
        q = torch.tensor([[-0.2]], dtype=D64)
        with torch.no_grad():
            z1 = z
            for _ in range(1000):
                z1 = op.update(z1, q, q)
        assert torch.equal(z1, z)
        assert float(z.abs().min()) < 1.0 - 1e-6 or isinstance(op, PIOp)   # 途中の（飽和していない）リレーがある
    for cls in (PIPort, PreisachPort):
        torch.manual_seed(0)
        m = cls(1, 1, sign=-1.0).double()
        with torch.no_grad():
            for p_ in m.parameters():
                p_.add_(0.3 * torch.randn_like(p_))
            x = torch.zeros(2, m.n_x, dtype=D64)
            for k in range(80):
                x = m.step(x, torch.tensor([[3 * np.sin(0.2 * k)], [2 * np.cos(0.15 * k)]], dtype=D64))
            u0 = torch.zeros(2, 1, dtype=D64)
            ys, x0 = [], x
            for _ in range(300):
                ys.append(m.output(x, u0)); x = m.step(x, u0)
        assert torch.equal(x, x0)
        assert torch.equal(torch.stack(ys).amax(0), torch.stack(ys).amin(0))


def test_preisach_init_equals_stop_sum():
    """Preisach の初期値は，停止作用素の和 Σ_{d=1}^{n−1} S_{ℓd/n}[q]/(n − 1) と |q − c| ≤ ℓ の中で厳密に同じ."""
    n, ell = 12, 2.0
    old = torch.get_default_dtype()
    torch.set_default_dtype(D64)                                      # 学習（--double）と同じく float64 で作る（δ = 1/6 は float32 で丸まる）
    try:
        pr = PreisachOp(n, ell_init=ell); pi = PIOp(n - 1)
    finally:
        torch.set_default_dtype(old)
    with torch.no_grad():
        pi.log_r.copy_(torch.log(ell * torch.arange(1, n, dtype=D64) / n)); pi.w.fill_(1.0 / (n - 1))
    rng = np.random.default_rng(0)
    knots = np.concatenate([[0.0], rng.uniform(-ell, ell, 30)])
    qs = _path(*knots, step=0.03)[0]
    zr = _run(pr, qs, pr.state_from_play(torch.zeros(1, n, dtype=D64)))   # 消磁の状態（どの対角線も play の出力 0）
    zp = _run(pi, qs, torch.zeros(1, n - 1, dtype=D64))
    with torch.no_grad():
        fr = torch.stack([pr.force(z) for z in zr])[:, 0, 0]; fp = torch.stack([pi.force(z) for z in zp])[:, 0, 0]
    assert float((fr - fp).abs().max()) < 1e-12
    assert float(fr.abs().max()) > 0.3                                # 中身のある比較


def test_osc_same_as_mlpz_except_force():
    """振動子は PHHystMLPz と同じ（同じ seed で同じ初期値）。しきい値が大きく決して降伏しない停止作用素 1 個（w = 1）は，
    PHHystMLPz の初期の内部変数 ż = v と同じ力を作るので，step と output が丸めの範囲で一致する."""
    kw = {"n_path": 1, "input_interp": "quadratic"}
    torch.manual_seed(3); mz = PHHystMLPz(1, 1, n_hyst=1, conservative="verlet", **kw).double()
    torch.manual_seed(3); pi = PIOsc(1, 1, n_ops=1, r_min=1e6, r_max=1e6, **kw).double()
    sz, sp = mz.state_dict(), pi.state_dict()
    shared = [k for k in sp if k in sz]
    assert len(shared) >= 10 and all(torch.equal(sz[k], sp[k]) for k in shared)
    assert set(sp) - set(shared) == {"op.log_r", "op.w"}
    g = torch.Generator().manual_seed(0)
    x1 = x2 = torch.randn(4, 4, generator=g, dtype=D64)
    u = torch.randn(101, 4, 1, generator=g, dtype=D64)
    with torch.no_grad():
        for k in range(100):
            assert torch.allclose(mz.output(x1, u[k]), pi.output(x2, u[k]), atol=1e-12, rtol=0)
            x1, x2 = mz.step(x1, u[k], u[k + 1]), pi.step(x2, u[k], u[k + 1])
    assert torch.allclose(x1, x2, atol=1e-10, rtol=1e-10)
    for cls in (PIOsc, PreisachOsc):                                  # 状態の並び：(q, p, 作用素の状態, u_{k−1})
        m = cls(1, 1, **kw)
        assert m.n_x == 2 + m.op.n_state + 1 and m.uses_next_input


def test_param_counts():
    """振動子の部分は 678（PHHystMLPz の振動子と同じ）。作用素は PI 32（2m），Preisach 138（136＋格子の 2）。端子の外側は 341."""
    counts = {"pi_osc": 710, "preisach_osc": 816, "pi_port": 373, "preisach_port": 479}
    for name, n in counts.items():
        m = MODELS[name](1, 1, **({"input_interp": "quadratic"} if name.endswith("osc") else {}))
        assert n_params(m) == n, (name, n_params(m))
        assert 300 <= n <= 1500


def _tiny_boucwen(root: Path, name="tiny"):
    """形だけの小さなデータ（kind = boucwen）：弾塑性の要素（停止作用素）をもつ 1 自由度の振動子の応答。学習・検証・試験 1 本ずつ."""
    rng = np.random.default_rng(0)
    out = {}
    for split in ("train", "val", "test_interp"):
        u = rng.normal(size=(1, 600, 1))
        y = np.zeros_like(u); q = v = s = 0.0
        for k in range(600):
            y[0, k, 0] = q
            a = u[0, k, 0] - 0.3 * q - s - 0.1 * v
            v += 0.3 * a; q1 = q + 0.3 * v
            s = min(max(s + 0.8 * (q1 - q), -0.4), 0.4); q = q1
        out[f"{split}_u"], out[f"{split}_y"] = u, y
    d = root / "data" / name
    d.mkdir(parents=True)
    np.savez(d / "data.npz", **out)
    (d / "config.json").write_text(json.dumps({"kind": "boucwen"}))


def test_osc_fixed_batch_loss_decreases():
    """同じ区間（4 本 × 長さ 10 + 40）で Adam を 20 回：最後の損失が最初より小さい（train.simulate で回す）."""
    import oscsysid.train as tr
    with tempfile.TemporaryDirectory() as td:
        _tiny_boucwen(Path(td))
        d = np.load(Path(td) / "data" / "tiny" / "data.npz")
    u = np.concatenate([d["train_u"][:, i:i + 50] for i in (0, 120, 300, 480)])
    y = np.concatenate([d["train_y"][:, i:i + 50] for i in (0, 120, 300, 480)])
    norm = tr.Normalizer(u, y)
    ub, yb = torch.tensor(norm.u(u)), torch.tensor(norm.y(y))
    for name in ("pi_osc", "preisach_osc"):
        torch.manual_seed(0)
        m = MODELS[name](1, 1, input_interp="quadratic").double(); enc = Encoder(1, 1, m.n_x, 10).double()
        opt = torch.optim.Adam(list(m.parameters()) + list(enc.parameters()), lr=1e-2)
        losses = []
        for _ in range(20):
            loss = ((tr.simulate(m, enc, ub, yb, 10) - yb[:, 10:])**2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(loss.item())
        assert np.isfinite(losses).all() and losses[-1] < 0.8 * losses[0], (name, losses)


def test_train_smoke_and_roundtrip(tmp_path):
    """train.py で 20 反復（2 エポック × 10）→ result.json と best.pt。load_run と TrainSim.simulate が，学習の最後の評価
    （test_interp_yhat.npy）と同じ予測を返す."""
    import eval_hyst
    import oscsysid.train as tr
    from oscsysid.simiface import TrainSim, load_sim
    _tiny_boucwen(tmp_path)
    old = (tr.ROOT, eval_hyst.ROOT, torch.get_default_dtype())
    tr.ROOT = eval_hyst.ROOT = tmp_path
    try:
        for name, cls in (("pi_osc", PIOsc), ("preisach_osc", PreisachOsc)):
            run = tmp_path / "runs" / name / "s0"
            kw = json.dumps({"input_interp": "quadratic"})
            tr.main(["--data", "tiny", "--model", name, "--model-kw", kw, "--n-lag", "10", "--T", "30", "--batch", "8",
                     "--epochs", "2", "--iters-per-epoch", "10", "--double", "--out", str(run)])
            res = json.loads((run / "result.json").read_text())
            assert np.isfinite(res["best_val_rmse"]) and res["n_bad_batches"] == 0
            assert 300 <= res["n_params_model"] <= 1500
            a, _, ds, _, model, _ = eval_hyst.load_run(run)
            assert isinstance(model, cls) and a["model"] == name
            ck = torch.load(run / "best.pt", map_location="cpu")
            assert all(torch.equal(v, ck["model"][k].to(v.dtype)) for k, v in model.state_dict().items())
            sim = load_sim(run)
            assert isinstance(sim, TrainSim) and sim.uses_next_input
            u, y = ds["test_interp"]["u"], ds["test_interp"]["y"]
            yh = sim.simulate(u, y[:, :sim.n_lag]).numpy()
            ref = np.load(run / "test_interp_yhat.npy")
            assert yh.shape == ref.shape and np.abs(yh - ref).max() <= 1e-9 * np.abs(ref).max()
    finally:
        tr.ROOT, eval_hyst.ROOT = old[:2]
        torch.set_default_dtype(old[2])


def test_mrdamper_smoke_and_reload(tmp_path):
    """scripts/mrdamper.py で 20 反復＋L-BFGS 1 回（形だけのデータ）→ 有限の試験の誤差。build → best.pt で読み直すと yhat.npy と同じ."""
    import mrdamper
    rng = np.random.default_rng(1)
    t = np.arange(2300) * 0.005
    V = 10 * np.sin(2 * np.pi * 2.5 * t) * (1 + 0.3 * np.sin(2 * np.pi * 0.2 * t)) + rng.normal(0, 0.2, t.shape)
    F = -(30 * V + 400 * np.tanh(V / 2)) + rng.normal(0, 5, t.shape)
    d = tmp_path / "data" / "mrsyn"
    d.mkdir(parents=True)
    np.savez(d / "data.npz", V=V, F=F)
    (d / "config.json").write_text(json.dumps({"mean_FV_train": float(np.mean(F[:2000] * V[:2000]))}))
    old = (mrdamper.ROOT, sys.argv, torch.get_default_dtype())
    mrdamper.ROOT = tmp_path
    try:
        for name in ("pi_port", "preisach_port"):
            sys.argv = ["mrdamper.py", "--data", "mrsyn", "--model", name, "--iters", "20", "--T", "50", "--batch", "4",
                        "--eval-every", "10", "--refresh", "10", "--rounds", "1", "--max-iter", "3", "--vel-center", "zero"]
            mrdamper.main()
            run = tmp_path / "runs" / "mrsyn" / name / "s0"
            res = json.loads((run / "result.json").read_text())
            assert np.isfinite(res["test_rmse"]) and res["n_bad"] == 0
            assert res["args"]["sign"] == -1.0 and 300 <= res["n_params"] <= 1500
            a = argparse.Namespace(**res["args"])
            nm = res["norm"]
            un, yn = V / nm["us"], (F - nm["ym"]) / nm["ys"]
            model = mrdamper.build(a, un[a.fit_start:a.n_fit], yn[a.fit_start:a.n_fit])
            model.load_state_dict(torch.load(run / "best.pt", map_location="cpu"))
            assert model.sign == -1.0
            with torch.no_grad():
                yh = mrdamper.run(model, torch.tensor(un)[None, :, None])[0][0, :, 0].numpy() * nm["ys"] + nm["ym"]
            assert np.abs(yh - np.load(run / "yhat.npy")).max() < 1e-9 * np.abs(F).max()
    finally:
        mrdamper.ROOT, sys.argv = old[:2]
        torch.set_default_dtype(old[2])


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
            print(f"FAIL {name}: {type(e).__name__}: {e}", flush=True)
    print("failed:", n_fail)
    sys.exit(1 if n_fail else 0)
