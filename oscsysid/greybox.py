"""比較用の灰色の箱：PHHyst の振動子に，一般に学習する NN の内部変数をつなぐ.

提案（PHHyst）の構造の効果を段階に分けて測るための，いちばん構造の少ない段：
  (a) phhyst_mlpz（ここ）：振動子＋一般の内部変数 ż = g(z, q̇)（速度に依存してよい一般の 1 階の状態。受動性の保証なし）
  (b) phhyst，hyst="free"   ：Duhem 型 ż = φ(z, sgn(z·q̇))·q̇（速度によらない形）。負荷・除荷の順序の制約なし
  (c) phhyst，hyst="passive"：Duhem 型＋「負荷 ≤ 基準 ≤ 除荷」の順序の制約（提案。どのパラメータでも受動的）
(a) → (b) で「Duhem の形（速度によらないこと）」の効果を，(b) → (c) で「順序の制約（受動性）」の効果を測る。
振動子・入力・出力・減衰・離散化はどの段も同じ（PHHyst のコードをそのまま継承する）。
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .models import PHHyst, mlp


class PHHystMLPz(PHHyst):
    """PHHyst（conservative="verlet"）の Duhem 型の内部変数だけを，一般の NN の内部変数に置き換えたもの.

    状態 x = (q, p, z_1..z_m)。振動子（学習するばね定数の位置エネルギー V，入力に依存する減衰，力の入力 B·u，
    出力 y = Bᵀq + b），離散化（1 標本を substeps 個に分け，減衰½ → 緩和½ → 入力½ → 中核 → 入力½ → 緩和½ → 減衰½），
    入力の線形補間，振動子の部分の初期値は PHHyst と同じコード（継承）。置き換えるのは hyst_force（Verlet の中核の中で
    z を進め，振動子にかかる力を返す部分）だけ。
      内部変数：ż_j = g_j(z, v)，g(z, v) = W·[z, v] + MLP([z, v])（W は線形の項，MLP は tanh・幅 width・2 層。PHHyst の
        g_a と同じ大きさ）。v は小刻みの間の平均の速度 v = Δq/h（Verlet では半刻みの運動量 p½ に等しい）。
        Duhem 型 ż = φ(z, sgn(z·v))·v は，g が v について 1 次の正の同次（速度によらない）という特別な場合。ここでは
        速度への依存（粘性的な成分）も，v = 0 での変化 g(z, 0)（緩和）も許す。z の外の量（q，p，u）は入れない
        （ヒステリシスの力は変位の履歴だけで決まるとする。PHHyst の内部変数と同じ入力）。
        sym=True なら g(−z, −v) = −g(z, v)（点対称なヒステリシス。PHHyst の sym に相当）になるよう，MLP を奇関数にする：
          ½(MLP(z, v) − MLP(−z, −v))（線形の項はもともと奇関数）
        初期値：W = [0 … 0 | 1]（ż = v。PHHyst の初期値 φ_ref ≈ 1，a ≈ 0.88〜1.13 に近い），MLP の出力の層は 0
      積分：PHHyst の経路と同じく中点法（n_path 刻み）。小刻み h の間 v は一定：
        z_{i+½} = z_i + (h/2n)·g(z_i, v)，z_{i+1} = z_i + (h/n)·g(z_{i+½}, v)
      振動子にかかる力：PHHyst の割線の力 f̄ = (ΔS + D)/Δq（蓄積関数 S が要る）の代わりに，経路の上の z の平均
        f̄ = Σ_j (1/n) Σ_i (z_{j,i} + z_{j,i+1})/2（台形則。Δq → 0 で Σz）。f̄·Δq は内部変数がする仕事 ∫z dq の近似。
        Verlet の中核（PHHyst と同じコード）：p½ = p − h/2·(V'(q) + Σz)，q' = q + h·p½，z' = 上の経路，p' = p½ − h/2·(V'(q') + f̄)
    蓄積関数がないので，受動性・エネルギーの収支の保証はない。energy() は振動子の部分 ½p² + V(q) だけを返す。
    Verlet だけに対応する（離散勾配型の中核は割線の傾きと蓄積関数を使うため）。
    """

    def __init__(self, n_u: int, n_y: int, n_hyst: int = 1, width: int = 16, conservative: str = "verlet",
                 sym: bool = False, **kw) -> None:
        if conservative != "verlet":
            raise ValueError("phhyst_mlpz は conservative='verlet' だけに対応する")
        super().__init__(n_u, n_y, n_hyst=n_hyst, width=width, conservative="verlet", sym=sym, **kw)
        # Duhem 型の部品（負荷・除荷の係数 a，基準の傾き・蓄積関数のパラメータ）は使わないので消す（パラメータ数を正しく数えるため）
        for name in ("g_a", "rho_w0", "rho_w", "rho_v", "log_ell"):
            if hasattr(self, name):
                delattr(self, name)
        m = n_hyst
        if m > 0:
            self.w_z = nn.Linear(m + 1, m, bias=False)           # 線形の項 W·[z, v]
            self.g_z = mlp(m + 1, width, m)                      # MLP([z, v])
            with torch.no_grad():
                self.w_z.weight.zero_(); self.w_z.weight[:, m].fill_(1.0)   # ż = v から始める
                self.g_z[-1].weight.zero_(); self.g_z[-1].bias.zero_()

    def zdot(self, z, v):
        """ż = g(z, v)（形 (B, m)）。v：(B, 1)."""
        zv = torch.cat([z, v], 1)
        if self.sym:                                             # 奇関数にする：½(MLP(z, v) − MLP(−z, −v))
            nl = self.g_z(torch.cat([zv, -zv], 0))
            nl = 0.5 * (nl[:z.shape[0]] - nl[z.shape[0]:])
        else:
            nl = self.g_z(zv)
        return self.w_z(zv) + nl

    def hyst_force(self, z, dq):
        """PHHyst.hyst_force の置き換え：小刻みの間 v = Δq/h で一定として z を中点法で進め，
        経路の上の z の平均（Σ_j）f̄，z'，割線の傾きの代わりの 0（離散勾配型の中核でしか使わない）を返す."""
        h = self.dt / self.substeps
        n = self.n_path
        hs = h / n
        v = dq / h
        fb = torch.zeros_like(z)
        for _ in range(n):
            zm = z + 0.5 * hs * self.zdot(z, v)
            z1 = z + hs * self.zdot(zm, v)
            fb = fb + 0.5 * (z + z1) / n
            z = z1
        return fb.sum(1, keepdim=True), z, torch.zeros_like(dq)

    def energy(self, x):
        """振動子の部分 ½p² + V(q) だけ（z の蓄積関数はない）."""
        return 0.5 * x[:, 1:2]**2 + self._jet(x[:, :1])[0]


MODELS = {"phhyst_mlpz": PHHystMLPz}
