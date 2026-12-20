"""比較相手：DMLP（Luong & Moon, "Learning Dissipative Dynamics with Dissipativity-by-Construction Discrete-Time Neural Networks,"
arXiv 2609.27188v1, 2026-09）の再実装（11-05，課題 C）。公式の実装は公開されていないので，論文の式から自前で実装した。

モデル（論文の式 (7)–(11)。L 層・幅 q の MLP で状態を更新し，線形に読み出す。離散時間の写像そのもの）：
  z¹_k = φ(W¹_u u_k + W²_1 x_k + b_1)，z^i_k = φ((W^i_2 + I_q) z^{i−1}_k + b_i)（i = 2..L。恒等接続は 2.4 節の改良版），
  x_{k+1} = B z^L_k + b_x，ŷ_k = C x_k + D u_k + b_y
  まとめて v = W_u u + W_1 x + W_2 z + b_z，z = φ(v)，x_{k+1} = B B₀ z + b_x（B₀ は最後の層を取り出す）
保証（Prop. 2.3）：φ の傾きが [α, β]（tanh：α = 0，β = 1。ρ = αβ = 0，γ = (α + β)/2 = ½）なら，LMI (16) を満たす P ≻ 0，
  Λ = diag(λ_i) ≻ 0 があれば，蓄積関数 V(Δx) = ΔxᵀPΔx について増分 (Q, S, R) 散逸：
    V(Δx_{k+1}) − V(Δx_k) ≤ [Δy; Δu]ᵀ [[Q, Sᵀ], [S, R]] [Δy; Δu]
  ここでは受動性 (Q, S, R) = (0, ½I, 0)：V(Δx_{k+1}) − V(Δx_k) ≤ ΔyᵀΔu（増分受動）。R₁ = ½(D + Dᵀ) ≻ 0 の直達が要る。
構成（2.3 節の Step 1・2 と 2.4 節の改良版。LMI を解かず，自由なパラメータから LMI を満たす (W_1, W_u, W_2, P, Λ) を作る）：
  自由：X（H = XXᵀ），Y（W_1 と同じ形），C，B，W̃_u = ΛW_u，W̃_2 = ΛW_2（論文は「C, B, ΛW_u を自由に」とだけ書くが，
    (29)–(30) の W*_2 = ΛW_2 + W_2ᵀΛ が Λ より先に要るので，ΛW_u と同じく ΛW_2 を自由変数とした【再実装の判断】），D > 0
  1. R₁ = D（スカラー，softplus で正）。G = [Cᵀ Sᵀ; −γ W̃_u]，H = XXᵀ + G R₁⁻¹ Gᵀ（式 (24)）
  2. H*_12 = H_12 の W_1 の形のブロック（最初の q 列）だけ残したもの。E = H*_12 + Y − H_12，ε₁ = ‖E‖₂ + ε₀（式 (26)）
     P = H_11 + ε₁ I（Q = 0 なので式 (27)），−γ W_1ᵀ Λ = H*_12 + Y（式 (28)）
  3. Λ = λ I，λ = max eig(M^{-1/2} K M^{-1/2}) + ε₂（式 (30)），M = I − γ(I_w2 + I_w2ᵀ)，K = H_22 + B₀ᵀBᵀPBB₀ + γ(W̃_2 + W̃_2ᵀ) + ε₁ I
     → W_u = W̃_u/λ，W_2 = W̃_2/λ，W_1 = −(H*_12 + Y)ᵀ/(γλ)
  これで [[P, −γW_1ᵀΛ], [−γΛW_1, Λ − γW*_2 − B₀ᵀBᵀPBB₀]] − G R₁⁻¹ Gᵀ ⪰ [[ε₁I, E], [Eᵀ, (ε₁ + ε₂)I]] ≻ 0（式 (22)）
MR ダンパ（速度 → 力）への当てはめ（mrdamper.py の受動 REN（ren.RENPassive）と同じ外側の形）：
  論文の 2.1 節の仮定 f(0) = 0，g(0) = 0 に合わせて b_z = b_x = 0 とし（tanh なので x = 0 が入力 0 の平衡点），
  出力 y_k = s·(C x_k + D u_k) + F₀（s = ±1 は力と速度の向き，F₀ = b_y は学習する偏り）。
  増分受動性を 0 の軌道と比べると Σ_{k<N} s(y_k − F₀)u_k ≥ V(x_N) − V(x_0)（energy(x) = xᵀPx）：HystPort・受動 REN と同じ形の保証。
  Q = 0 で LMI が厳密なので Δu = 0 なら V は減る（縮小。一定の入力で平衡点は 1 つ）。
パラメータの数（n_x = 4，q = 32，L = 2，m = p = 1）：X 68² = 4 624，Y 128，C 4，B 128，W̃_u 32，W̃_2 1 024，D 1，F₀ 1 → 5 942
  （網の実体は 2 層 × 32 だが，H = XXᵀ の直接パラメータ化で X が大きい。REN の直接パラメータ化と同じ事情）
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from .models import _has_storage  # noqa: E402  E66
import torch.nn.functional as F


def _glorot(*shape):
    return nn.init.xavier_normal_(torch.empty(*shape, dtype=torch.float64))


class DMLP(nn.Module):
    """dmlp：増分受動な離散時間 MLP（Luong & Moon 2026 の再実装）。u → y = s·(Cx + Du) + F₀."""

    def __init__(self, n_u: int, n_y: int, n_x: int = 4, width: int = 32, layers: int = 2, act: str = "tanh",
                 sign: float = 1.0, offset: bool = True, identity: bool = True, eps0: float = 1e-6, eps2: float = 1e-6,
                 d_min: float = 1e-3, bias: bool = False, x_scale: float = 1.0, d_init: float | None = None,
                 constrained: bool = True) -> None:
        super().__init__()
        if n_u != 1 or n_y != 1:
            raise ValueError("dmlp は入力・出力とも 1 次元（R₁ = D をスカラーで作る）")
        if act != "tanh":
            raise ValueError("傾き [0, 1] の tanh だけ（ρ = 0，γ = ½）")
        if layers < 1:
            raise ValueError("layers >= 1")
        n, q, L = n_x, width, layers
        self.n_x, self.n_u, self.n_y, self.q, self.L = n, n_u, n_y, q, L
        self.sign, self.identity, self.eps0, self.eps2, self.d_min = float(sign), identity, float(eps0), float(eps2), float(d_min)
        self.gamma = 0.5
        self.uses_next_input = False
        dt = torch.get_default_dtype()
        P = lambda t: nn.Parameter(t.to(dt))
        self.X = P(x_scale * _glorot(n + L * q, n + L * q))        # x_scale < 1：H（と λ）を小さく始める（実効の重みが大きく始まる）
        self.Y = P(_glorot(n, q))
        self.C = P(_glorot(n_y, n))
        self.B = P(_glorot(n, q))
        self.Wu_t = P(_glorot(q, n_u))                            # Λ W¹_u
        self.W2_t = nn.ParameterList([P(_glorot(q, q)) for _ in range(L - 1)])   # Λ W^i_2（i = 2..L）
        # D = softplus(d_raw) + d_min > 0。d_init を与えたら D の初期値がその値になるように
        self.d_raw = P(torch.zeros(1) if d_init is None else torch.full((1,), math.log(math.expm1(max(d_init - d_min, 1e-6)))))
        # bias=True（11-05 の切り分け用）：論文の式 (7)–(8) どおり隠れ層と状態の偏りを学習する。保証は増分受動性のまま
        # （入力 0 の平衡点が x = 0 でなくなるので，energy は平衡点からの差で測る必要がある。閉ループの試験に使う前に対応する）
        # constrained=False（11-05 の切り分け用）：同じ層・幅・状態・読み出しで，LMI の構成を通さず W_1・W_u・W_2・D を直接学習する
        # （保証なし。頭打ちが制約のためかを見る対照。X・Y・W̃ は使わない）
        self.constrained = constrained
        if not constrained:
            self.W1_f = P(_glorot(q, n)); self.Wu_f = P(_glorot(q, n_u))
            self.W2_f = nn.ParameterList([P(_glorot(q, q)) for _ in range(L - 1)])
            self.D_f = P(torch.zeros(1))
            del self.X, self.Y, self.Wu_t, self.W2_t, self.d_raw   # 構成の自由変数は持たない（パラメータの数に入れない）
        self.b_z = nn.ParameterList([P(torch.zeros(q)) for _ in range(L)]) if bias else None
        self.b_x = P(torch.zeros(n)) if bias else None
        self.y0 = P(torch.zeros(n_y)) if offset else None
        # M = I − γ(I_w2 + I_w2ᵀ) の M^{-1/2}（定数）
        Iw = torch.zeros(L * q, L * q, dtype=torch.float64)
        for i in range(1, L):
            Iw[i * q:(i + 1) * q, (i - 1) * q:i * q] = torch.eye(q, dtype=torch.float64)
        M = torch.eye(L * q, dtype=torch.float64) - (self.gamma * (Iw + Iw.T) if identity else 0.0)
        w, V = torch.linalg.eigh(M)
        if float(w.min()) <= 0:
            raise ValueError("M が正定でない")
        self.register_buffer("Mih", (V * w.rsqrt()) @ V.T)        # M^{-1/2}
        self.register_buffer("Iw", Iw)
        self._cache = None

    # --- 直接 → 明示的 ---
    def D(self):
        return F.softplus(self.d_raw) + self.d_min

    def _explicit(self):
        if not self.constrained:
            return {"W1": self.W1_f, "Wu": self.Wu_f, "W2": list(self.W2_f), "P": torch.eye(self.n_x, dtype=self.B.dtype), "D": self.D_f}
        n, q, L, g = self.n_x, self.q, self.L, self.gamma
        X, Y, C, B = self.X, self.Y, self.C, self.B
        D = self.D()                                             # (1,)
        R1 = D                                                   # R₁ = ½(D + Dᵀ) = D（スカラー）
        W2t = torch.zeros(L * q, L * q, dtype=X.dtype, device=X.device)
        for i, W in enumerate(self.W2_t, start=1):
            W2t[i * q:(i + 1) * q, (i - 1) * q:i * q] = W
        G = torch.cat([C.T * 0.5, -g * torch.cat([self.Wu_t, torch.zeros((L - 1) * q, self.n_u, dtype=X.dtype, device=X.device)], 0)], 0)
        H = X @ X.T + (G @ G.T) / R1                             # (n + Lq)²
        H11, H12, H22 = H[:n, :n], H[:n, n:], H[n:, n:]
        E12 = torch.cat([H12[:, :q] + Y, torch.zeros(n, (L - 1) * q, dtype=X.dtype, device=X.device)], 1)   # H*_12 + Y
        eps1 = torch.linalg.matrix_norm(E12 - H12, 2) + self.eps0
        P = H11 + eps1 * torch.eye(n, dtype=X.dtype, device=X.device)
        P2 = torch.zeros(L * q, L * q, dtype=X.dtype, device=X.device)
        P2[(L - 1) * q:, (L - 1) * q:] = B.T @ P @ B
        K = H22 + P2 + g * (W2t + W2t.T) + eps1 * torch.eye(L * q, dtype=X.dtype, device=X.device)
        Mih = self.Mih.to(K.dtype)
        Ks = Mih @ K @ Mih
        lam = torch.linalg.eigvalsh(0.5 * (Ks + Ks.T)).max() + self.eps2
        W1 = -(E12.T) / (g * lam)                                 # (Lq, n)：最初の q 行だけ非零
        Wu = self.Wu_t / lam                                      # (q, n_u)
        W2 = [W / lam for W in self.W2_t]
        return {"W1": W1[:q], "Wu": Wu, "W2": W2, "P": P, "lam": lam, "eps1": eps1, "D": D}

    def explicit(self):
        if not all(_has_storage(t) for t in self.parameters()):  # E66：vmap の中はキャッシュを使わない（式は同じ）
            return self._explicit()
        key = (torch.is_grad_enabled(),) + tuple((t.data_ptr(), t._version, t.dtype) for t in self.parameters())
        if self._cache is None or self._cache[0] != key:
            e = self._explicit()
            if e["P"].requires_grad:                             # 逆伝播が通ったらグラフが解放されるので作り直す
                import weakref
                ref = weakref.ref(self)

                def _drop(_g):
                    m = ref()
                    if m is not None:
                        m._cache = None
                e["P"].register_hook(_drop)
            self._cache = (key, e)
        return self._cache[1]

    # --- 1 標本 ---
    def hidden(self, x, u):
        e = self.explicit()
        v = u @ e["Wu"].T + x @ e["W1"].T
        z = torch.tanh(v + self.b_z[0] if self.b_z is not None else v)
        for i, W in enumerate(e["W2"], start=1):
            v = z @ W.T + (z if self.identity else 0.0)
            z = torch.tanh(v + self.b_z[i] if self.b_z is not None else v)
        return z

    def step(self, x, u, u_next=None):
        x1 = self.hidden(x, u) @ self.B.T
        return x1 + self.b_x if self.b_x is not None else x1

    def output(self, x, u=None):
        e = self.explicit()
        y = self.sign * (x @ self.C.T + e["D"] * u[:, :self.n_u])
        return y + self.y0 if self.y0 is not None else y

    def energy(self, x):
        """Σ s(y − F₀)u ≥ energy(x_N) − energy(x_0) の蓄積関数 V(x) = xᵀPx（正規化した単位）."""
        P = self.explicit()["P"]
        return ((x @ P) * x).sum(1, keepdim=True)

    @torch.no_grad()
    def lmi_min_eig(self):
        """確認用：式 (22) の行列の最小固有値（> 0 なら LMI を満たす）."""
        e = self._explicit()
        n, q, L, g = self.n_x, self.q, self.L, self.gamma
        lam, P = e["lam"], e["P"]
        W1 = torch.cat([e["W1"], torch.zeros((L - 1) * q, n, dtype=P.dtype)], 0)
        Wu = torch.cat([e["Wu"], torch.zeros((L - 1) * q, self.n_u, dtype=P.dtype)], 0)
        W2 = torch.zeros(L * q, L * q, dtype=P.dtype)
        for i, W in enumerate(e["W2"], start=1):
            W2[i * q:(i + 1) * q, (i - 1) * q:i * q] = W
        if self.identity:
            W2 = W2 + self.Iw
        Lam = lam * torch.eye(L * q, dtype=P.dtype)
        P2 = torch.zeros(L * q, L * q, dtype=P.dtype); P2[(L - 1) * q:, (L - 1) * q:] = self.B.T @ P @ self.B
        A11 = P; A12 = -g * W1.T @ Lam; A22 = Lam - g * (Lam @ W2 + W2.T @ Lam) - P2
        G = torch.cat([0.5 * self.C.T, -g * Lam @ Wu], 0)
        Mx = torch.cat([torch.cat([A11, A12], 1), torch.cat([A12.T, A22], 1)], 0) - (G @ G.T) / e["D"]
        return float(torch.linalg.eigvalsh(0.5 * (Mx + Mx.T)).min())


MODELS = {"dmlp": DMLP}
