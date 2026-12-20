"""比較相手（E58，B 群）：GRU・LSTM を状態空間の形で train.py から学習する（Bouc–Wen 系のデータ用）.

セルと読み出しは scripts/mrdamper.py の RNN と同じ（MR ダンパの GRU・LSTM。属性の名前も同じなので state_dict がそのまま入れ替わる）：
  GRU ：状態 x = h（n_x = n_h），x_{k+1} = GRUCell(u_k, h_k)
  LSTM：状態 x = [h; c]（n_x = 2·n_h），(h_{k+1}, c_{k+1}) = LSTMCell(u_k, (h_k, c_k))
  出力 y_k = W[h_k; u_k] + b（直達あり）
初期化は PyTorch の既定（mrdamper.py と同じ）。train.py ではエンコーダが初期の h（LSTM は c も）を推定する。
大きさ：MR ダンパの論文の値は n_h = 8。Bouc–Wen 系では n_h = 8 と 16 を回し，検証の誤差で選ぶ。
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .models import _has_storage  # noqa: E402  E66


def lstm_cell_eq(cell, u, h, c):
    """E66：nn.LSTMCell と同じ式を普通の演算で（vmap に LSTMCell の規則がないため。まとめた学習のときだけ使う）."""
    g = torch.nn.functional.linear(u, cell.weight_ih, cell.bias_ih) + torch.nn.functional.linear(h, cell.weight_hh, cell.bias_hh)
    i, f, gg, o = g.chunk(4, 1)
    c1 = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(gg)
    return torch.sigmoid(o) * torch.tanh(c1), c1


class RNN(nn.Module):
    """GRU / LSTM のセル。状態 h（LSTM は (h, c) をつないだもの），出力 y = W[h; u] + b（mrdamper.RNN の写し）."""

    def __init__(self, n_u: int, n_y: int, kind: str = "gru", n_h: int = 8) -> None:
        super().__init__()
        if kind not in ("gru", "lstm"):
            raise ValueError(kind)
        self.kind, self.n_h = kind, n_h
        self.cell = (nn.GRUCell if kind == "gru" else nn.LSTMCell)(n_u, n_h)
        self.n_x = n_h * (1 if kind == "gru" else 2)
        self.out = nn.Linear(n_h + n_u, n_y)
        self.uses_next_input = False

    def step(self, x, u, u_next=None):
        if self.kind == "gru":
            return self.cell(u, x)
        if not _has_storage(x):                                  # E66：vmap の中
            h, c = lstm_cell_eq(self.cell, u, x[:, :self.n_h], x[:, self.n_h:])
        else:
            h, c = self.cell(u, (x[:, :self.n_h], x[:, self.n_h:]))
        return torch.cat([h, c], 1)

    def output(self, x, u):
        return self.out(torch.cat([x[:, :self.n_h], u], 1))


class GRUSS(RNN):
    """gru：状態空間の形の GRU."""

    def __init__(self, n_u: int, n_y: int, n_h: int = 8) -> None:
        super().__init__(n_u, n_y, "gru", n_h)


class LSTMSS(RNN):
    """lstm：状態空間の形の LSTM."""

    def __init__(self, n_u: int, n_y: int, n_h: int = 8) -> None:
        super().__init__(n_u, n_y, "lstm", n_h)


MODELS = {"gru": GRUSS, "lstm": LSTMSS}
