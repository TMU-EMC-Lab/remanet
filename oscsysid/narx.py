"""比較相手（E58，B 群）：シグモイドの NN による NARX を，シミュレーションの形（自由走行）で学習する.

  ŷ_k = f(r_k)，r_k = [ŷ_{k−1}, …, ŷ_{k−na}, u_k, u_{k−1}, …, u_{k−nb}]（nk = 1 なら u_k を除く）
  f(r) = Lᵀr + d + Σ_j a_j σ(b_jᵀr + c_j)    （線形の項＋1 層のシグモイドの網。σ はロジスティック関数）
MATLAB の System Identification Toolbox の MR ダンパの例（idnlarx の sigmoidnet，10 個）と同じ形で，後の論文が比較相手として
回し直したもの。その例の最後のモデルは [na nb nk] = [1 3 1]（u_k を含まない）。既定の na = nb = 3，nk = 0 は
回帰ベクトルの並びを scripts/gp_narx.py とそろえたもの（u_k を含む）。

状態空間の形：状態は自分の予測した過去の出力と過去の入力のシフトレジスタ
  x_k = [ŷ_{k−1}, …, ŷ_{k−na}, u_{k−1}, …, u_{k−nb}]（n_x = na·n_y + nb·n_u。新しいものが先）
  output(x_k, u_k) = f(r_k)，step は ŷ_k と u_k を先頭に入れて最後を捨てる。
予測を状態に戻すので，ほかのモデルと同じくシミュレーション誤差で学習する（1 段先の予測誤差ではない）。
train.py ではほかのモデルと同じくエンコーダ（過去 n_lag 点の実測）で初期のレジスタを推定し，mrdamper.py では t = 0 の状態 0 から回す。
初期化：線形の項（L，d）は 0 から始める（乱数の自己回帰の係数で区間の途中に発散しないため。最初は帰還の弱い網だけ）。
step は ŷ_k を計算し直す（網が小さいので，output と共有するキャッシュは持たない）。
"""
from __future__ import annotations

import torch
import torch.nn as nn


class NARX(nn.Module):
    """narx：シグモイドの網＋線形の項の NARX（状態 = 過去の予測と入力のシフトレジスタ）."""

    def __init__(self, n_u: int, n_y: int, na: int = 3, nb: int = 3, width: int = 10, nk: int = 0) -> None:
        super().__init__()
        if na < 1 or nb < 0 or nk not in (0, 1) or (nk == 1 and nb == 0):
            raise ValueError("na >= 1，nb >= 0，nk は 0 か 1（nk = 1 なら nb >= 1）")
        self.n_u, self.n_y, self.na, self.nb, self.nk = n_u, n_y, na, nb, nk
        self.n_x = na * n_y + nb * n_u
        n_r = self.n_x + (n_u if nk == 0 else 0)                  # 回帰ベクトルの長さ
        self.lin = nn.Linear(n_r, n_y)                            # 線形の項 Lᵀr + d
        self.net = nn.Sequential(nn.Linear(n_r, width), nn.Sigmoid(), nn.Linear(width, n_y, bias=False))
        nn.init.zeros_(self.lin.weight); nn.init.zeros_(self.lin.bias)
        self.uses_next_input = False

    def output(self, x, u):
        ny = self.na * self.n_y
        r = torch.cat([x[:, :ny], u, x[:, ny:]], 1) if self.nk == 0 else x   # [ŷ_{k−1..k−na}, u_k, u_{k−1..k−nb}]
        return self.lin(r) + self.net(r)

    def step(self, x, u, u_next=None):
        ny = self.na * self.n_y
        y = self.output(x, u)
        ys = torch.cat([y, x[:, :ny]], 1)[:, :ny]                 # [ŷ_k, ŷ_{k−1}, …, ŷ_{k−na+1}]
        us = torch.cat([u, x[:, ny:]], 1)[:, :self.nb * self.n_u]  # [u_k, …, u_{k−nb+1}]
        return torch.cat([ys, us], 1)


MODELS = {"narx": NARX}
