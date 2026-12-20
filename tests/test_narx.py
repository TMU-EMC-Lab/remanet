"""narx（シグモイドの NN の NARX，シミュレーションの形）のテスト：形，シフトレジスタの中身，自由走行が回帰の式と一致すること，
短い学習で損失が下がること，train.py で保存 → eval_hyst.load_run・simiface.TrainSim で読み直せること.

  python tests/test_narx.py      # pytest がない環境でも回せる
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e58_testlib as T  # noqa: E402

SIZES = [{"width": 10}, {"width": 30}, {"na": 2, "nb": 0, "width": 4}, {"na": 1, "nb": 3, "nk": 1}]


def test_shapes():
    for kw in SIZES:
        m = T.check_shapes("narx", kw)
        assert m.n_x == m.na + m.nb


def test_register_shift():
    torch.manual_seed(0)
    m = T.MODELS["narx"](1, 1, na=3, nb=3, width=10).double()
    x = torch.randn(4, m.n_x, dtype=torch.float64); u = torch.randn(4, 1, dtype=torch.float64)
    y = m.output(x, u); x1 = m.step(x, u)
    assert torch.equal(x1[:, :1], y)                             # 最新の予測が先頭
    assert torch.equal(x1[:, 1:3], x[:, 0:2])                    # 古い予測は 1 つずれ，最後は捨てる
    assert torch.equal(x1[:, 3:4], u)                            # 最新の入力
    assert torch.equal(x1[:, 4:6], x[:, 3:5])


def test_freerun_matches_regression():
    """状態空間の形で回した予測が，回帰ベクトル [ŷ_{k−1..k−na}, u_k..u_{k−nb}]（nk = 1 なら u_k なし）を直接組んだ再帰と一致する."""
    for nk in (0, 1):
        _freerun(nk)


def _freerun(nk):
    torch.manual_seed(1)
    na, nb = 3, 2
    m = T.MODELS["narx"](1, 1, na=na, nb=nb, width=6, nk=nk).double()
    with torch.no_grad():
        m.lin.weight.normal_(0, 0.2); m.lin.bias.fill_(0.1)
    L = 30
    u = torch.randn(L, dtype=torch.float64)
    y0 = torch.randn(na, dtype=torch.float64); u0 = torch.randn(nb, dtype=torch.float64)   # k < 0 の値（新しい順）
    x = torch.cat([y0, u0])[None]
    ys = []
    with torch.no_grad():
        for k in range(L):
            ys.append(float(m.output(x, u[k:k + 1, None])))
            x = m.step(x, u[k:k + 1, None])
    yy, uu = list(y0.flip(0)), list(u0.flip(0))                  # 古い順に並べ直す
    with torch.no_grad():
        for k in range(L):
            uu.append(u[k])
            r = torch.stack([yy[-1 - i] for i in range(na)] + [uu[-1 - i] for i in range(nk, nb + 1)])[None]
            yk = m.lin(r) + m.net(r)
            assert abs(float(yk) - ys[k]) < 1e-12, (nk, k, float(yk), ys[k])
            yy.append(yk[0, 0])


def test_smoke_train():
    for kw in SIZES[:2]:
        T.smoke_train("narx", kw)


def test_roundtrip(tmp_path):
    T.roundtrip("narx", {"width": 10}, tmp_path)


if __name__ == "__main__":
    T.run_all(dict(globals()))
