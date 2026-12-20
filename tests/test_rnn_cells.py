"""gru・lstm（状態空間の形，train.py 用）のテスト：形，scripts/mrdamper.py の RNN と同じ重みで同じ出力になること，
短い学習で損失が下がること，train.py で保存 → eval_hyst.load_run・simiface.TrainSim で読み直せること.

  python tests/test_rnn_cells.py      # pytest がない環境でも回せる
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e58_testlib as T  # noqa: E402

CASES = [("gru", {"n_h": 8}), ("gru", {"n_h": 16}), ("lstm", {"n_h": 8}), ("lstm", {"n_h": 16})]


def test_shapes():
    for name, kw in CASES:
        m = T.check_shapes(name, kw)
        assert m.n_x == kw["n_h"] * (1 if name == "gru" else 2)


def test_same_as_mrdamper_rnn():
    """mrdamper.RNN（MR ダンパの GRU・LSTM）に state_dict をそのまま入れると，同じ入力で同じ出力になる."""
    import mrdamper
    for name, kw in CASES:
        torch.manual_seed(0)
        m = T.MODELS[name](1, 1, **kw).double()
        ref = mrdamper.RNN(1, 1, kind=name, **kw).double()
        assert set(ref.state_dict()) == set(m.state_dict())
        ref.load_state_dict(m.state_dict())
        u = torch.randn(3, 50, 1, dtype=torch.float64)
        with torch.no_grad():
            y1, _ = mrdamper.run(m, u)
            y2, _ = mrdamper.run(ref, u)
        assert torch.equal(y1, y2)


def test_smoke_train():
    for name, kw in CASES[::2]:
        T.smoke_train(name, kw)


def test_roundtrip(tmp_path):
    for name, kw in CASES[::2]:
        T.roundtrip(name, kw, Path(tmp_path) / name)


if __name__ == "__main__":
    T.run_all(dict(globals()))
