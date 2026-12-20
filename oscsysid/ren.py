"""比較相手：Recurrent Equilibrium Network（REN；Revay, Wang, Manchester, IEEE TAC 2023，arXiv 2104.05942）.

公式の実装の直接パラメータ化（制約のないパラメータから，縮小・受動性をどのパラメータでも満たす明示的なモデルを作る写像）を
PyTorch に移した（公式は MIT ライセンス）：
  Python（acfr/RobustNeuralNetworks）：robustnn/ren_base_jax.py の RENBase（_hmatrix_to_explicit・_x_to_h_contracting・
    _x_long_memory_init・_explicit_call・tril_equlibrium_layer），robustnn/ren_jax.py の ContractingREN，robustnn/ren_torch.py
  Julia（acfr/RobustNeuralNetworks.jl）：src/ParameterTypes/passive_ren.jl の PassiveRENParams（Python 版には受動の REN が
    ない），contracting_ren.jl，utils.jl（hmatrix_to_explicit・x_to_h），src/Base/acyclic_ren_solver.jl（tril_eq_layer の逆伝播）

明示的なモデル（1 標本。x：状態 n_x 個，w：ニューロン n_v 個）：
  v_k = C1 x_k + D11 w_k + D12 u_k + b_v，w_k = σ(v_k)    D11 は狭義下三角なので，ニューロンを順に解けば厳密に決まる
  x_{k+1} = A x_k + B1 w_k + B2 u_k + b_x
  y_k     = C2 x_k + D21 w_k + D22 u_k + b_y
  σ は傾きが [0, 1] の単調な関数（公式の既定の relu か tanh。σ(0) = 0）
直接パラメータ X, p, Y1, B2, D12, C2, D21（＋ contract は D22，passive は X3, Y3）から H = p²·XᵀX/‖X‖² + εI (+ Γ) ≻ 0 を作り，
ブロックに分けて（添字 1：状態，2：ニューロン，3：次の状態）
  E = (H11 + H33/ᾱ² + Y1 − Y1ᵀ)/2，F = H31，P_imp = H33，B1_imp = H32，C1_imp = −H21，Λ = diag(H22)/2，D11_imp = −tril(H22, −1)
  A = E⁻¹F，B1 = E⁻¹B1_imp，B2 = E⁻¹B2，C1 = Λ⁻¹C1_imp，D11 = Λ⁻¹D11_imp，D12 = Λ⁻¹D12
  kind="contract"（ContractingREN）：Γ = 0，D22 は自由。どの 2 本の軌道も V(Δx_{k+1}) ≤ ᾱ²V(Δx_k)（V(x) = xᵀPx，
    P = Eᵀ P_imp⁻¹ E）で縮む。一定の入力には平衡点がただ 1 つあり，どの初期状態からもそこへ収束する
  kind="passive"（PassiveRENParams の ρ = 0 の枝，ν ≥ 0）：M = X3ᵀX3 + Y3 − Y3ᵀ + εI，D22 = νI + M，
    R = −2νI + D22 + D22ᵀ，G = [C2, D21 − D12ᵀ, B2ᵀ]，Γ = Gᵀ R⁻¹ G
    → 増分の散逸不等式 V(Δx_{k+1}) − V(Δx_k) ≤ 2⟨Δu_k, Δy_k⟩ − 2ν|Δu_k|²（増分 IQC の Q = 0，S = I，R = −2νI）。
      H ≻ 0 なので Δu = 0 なら縮む（passive も contract である）
バイアス：公式は b_x, b_v, b_y も学習する（保証は増分の性質だけ）。passive では 3 つとも 0 に固定する。σ(0) = 0 なので
  (x, u, y) = (0, 0, 0) が平衡点になり，増分の不等式を 0 の軌道と比べて
    Σ_{k<N} ⟨u_k, y_k⟩ ≥ ½(V(x_N) − V(x_0)) + νΣ_{k<N}|u_k|² ≥ −½V(x_0)（原点についての受動性。蓄積関数 ½xᵀPx）
  bias=True なら公式どおり学習する（そのときの受動性は，入力 0 の平衡点 (x*, y*) まわりの (u, y − y*) の組だけ）
初期値：init="long_memory"（公式の同定の例 examples/ren_sysid.py の設定。A ≈ I − diag(0.05·U(0, 1))）か "random"
  （ContractingREN の既定）。行列は Glorot 正規分布（Julia 版・ren_torch.py と同じ），バイアスは 0（Python 版と同じ）
ε：公式の Python 版の既定（float32 の機械イプシロン ≈ 1.19e-7）。Julia 版は 1e-12。どの dtype でも同じ値を使う
  （float32 で学習して float64 で評価しても同じモデルになるように）
"""
from __future__ import annotations

import math
import weakref

import torch
import torch.nn as nn

EPS_F32 = float(torch.finfo(torch.float32).eps)


def _act(name):
    """(σ, σ'(v) を (w, v) から求める関数)。relu の 0 での傾きは 0."""
    if name == "relu":
        return torch.relu, lambda w, v: (v > 0).to(v.dtype)
    if name == "tanh":
        return torch.tanh, lambda w, v: 1 - w**2
    raise ValueError(name)


class _TrilEq(torch.autograd.Function):
    """w = σ(D11 w + b) を，狭義下三角の D11 についてニューロンの順に解く（acyclic_ren_solver.jl の solve_tril_layer，
    ren_base_jax.py の tril_equlibrium_layer）。前向きは勾配を追わずに解き（ニューロンごとの小さな演算を逆伝播のグラフに
    積まない），逆伝播は陰関数定理（acyclic_ren_solver.jl の tril_layer_back の rrule と同じ）：
      g = (I − diag(σ') D11)⁻ᵀ ∂L/∂w，∂L/∂b = σ' ⊙ g，∂L/∂D11 = (σ' ⊙ g) wᵀ（狭義下三角の部分）."""

    @staticmethod
    def forward(ctx, b, D11, act):
        f, df = _act(act)
        n = b.shape[-1]
        v = b.clone()                                            # v_i = b_i + Σ_{j<i} D11[i, j] w_j を順に積み上げる
        w = torch.empty_like(b)
        DT = D11.t()                                             # DT[i] = D11 の i 列目（w_i が後のニューロンに入る重み）
        for i in range(n):
            wi = f(v[:, i])
            w[:, i] = wi
            if i + 1 < n:
                v[:, i + 1:].addr_(wi, DT[i, i + 1:])
        ctx.save_for_backward(w, df(w, v), D11)
        return w

    @staticmethod
    def backward(ctx, gw):
        w, J, D11 = ctx.saved_tensors
        n = w.shape[-1]
        I = torch.eye(n, dtype=w.dtype, device=w.device)
        Mt = (I - J.unsqueeze(-1) * D11).transpose(-1, -2)       # (B, n, n)：上三角，対角は 1
        g = torch.linalg.solve_triangular(Mt, gw.unsqueeze(-1), upper=True, unitriangular=True).squeeze(-1)
        gv = J * g
        return gv, torch.tril(gv.t() @ w, -1), None


def tril_equilibrium(b, D11, act="relu"):
    """b: (B, n_v)，D11: (n_v, n_v) 狭義下三角 → w: (B, n_v)."""
    return _TrilEq.apply(b, D11, act)


def _glorot(*shape):
    return nn.init.xavier_normal_(torch.empty(*shape, dtype=torch.float64))


class RENCore(nn.Module):
    """REN の直接パラメータ化（kind="contract" か "passive"）と 1 標本の計算.

    call(x, u) → (x_{k+1}, y_k)。明示的なパラメータ（A, B1, ..., D22）はパラメータが変わるまで使い回す
    （区間の T 刻みで 1 回だけ作り，逆伝播もその 1 回分だけ。逆伝播が H を通ったら作り直す）。
    同じ (x, u) で続けて呼ばれたら（output → step），前の結果を返す（平衡のニューロンを 2 回解かない）。
    """

    def __init__(self, n_u: int, n_y: int, n_x: int = 8, n_v: int = 32, kind: str = "contract", nu: float = 0.0,
                 act: str = "relu", init: str = "long_memory", abar: float = 1.0, polar: bool = True,
                 eps: float = EPS_F32, bias: bool | None = None) -> None:
        super().__init__()
        if kind not in ("contract", "passive"):
            raise ValueError(kind)
        if kind == "passive" and n_u != n_y:
            raise ValueError("passive REN は入力と出力の次元が同じ（PassiveRENParams と同じ）")
        if kind == "passive" and nu < 0:
            raise ValueError("ν < 0 では受動性を保証しない")
        if not 0 < abar <= 1:
            raise ValueError("0 < ᾱ ≤ 1")
        _act(act)
        self.n_u, self.n_y, self.n_x, self.n_v = n_u, n_y, n_x, n_v
        self.kind, self.nu, self.act, self.abar, self.polar, self.eps = kind, float(nu), act, float(abar), polar, float(eps)
        dt = torch.get_default_dtype()
        P = lambda t: nn.Parameter(t.to(dt))
        nx, nv = n_x, n_v
        self.B2 = P(_glorot(nx, n_u))
        self.D12 = P(_glorot(nv, n_u))
        if init == "random":
            X, Y1 = _glorot(2 * nx + nv, 2 * nx + nv), _glorot(nx, nx)
        elif init == "long_memory":
            X, Y1 = self._long_memory_X(nx, nv, self.eps), torch.eye(nx, dtype=torch.float64)
        else:
            raise ValueError(init)
        self.X, self.Y1 = P(X), P(Y1)
        self.p = P(torch.sqrt((X**2).sum() + self.eps).reshape(1))   # 極形式の大きさ（初期値では H = XᵀX + εI）
        self.C2 = P(_glorot(n_y, nx))
        self.D21 = P(_glorot(n_y, nv))
        if kind == "contract":
            self.D22 = P(torch.zeros(n_y, n_u, dtype=torch.float64))  # 自由（ContractingREN と同じく 0 から）
        else:
            self.X3 = P(torch.eye(n_u, dtype=torch.float64))         # D22 = νI + X3ᵀX3 + Y3 − Y3ᵀ + εI
            self.Y3 = P(torch.zeros(n_u, n_u, dtype=torch.float64))
        if bias is None:
            bias = kind == "contract"
        for nm, n in (("bx", nx), ("bv", nv), ("by", n_y)):
            z = torch.zeros(n, dtype=dt)
            if bias:
                setattr(self, nm, nn.Parameter(z))
            else:
                self.register_buffer(nm, z)
        self._cache = None                                       # (キー, 明示的なパラメータ)
        self._step_cache = None

    @staticmethod
    def _long_memory_X(nx, nv, eps):
        """ren_base_jax.py の _x_long_memory_init：E = P = I，F = I − diag(0.05·U(0, 1))，B1 = 0，C1 = 0，
        D11 は Lecun 正規分布，Λ = (λ_max(D11 + D11ᵀ)/2 + 1e-4)·I として H を組み，X = chol(H)（H = XᵀX）."""
        f64 = torch.float64
        I = torch.eye(nx, dtype=f64)
        F = I - torch.diag(0.05 * torch.rand(nx, dtype=f64))
        D11 = torch.randn(nv, nv, dtype=f64) / math.sqrt(nv)
        lam = torch.linalg.eigvalsh(D11 + D11.T).max() / 2 + 1e-4
        H22 = 2 * lam * torch.eye(nv, dtype=f64) - D11 - D11.T
        Z = torch.zeros(nx, nv, dtype=f64)
        H = torch.cat([torch.cat([I, Z, F.T], 1),               # E + Eᵀ − P = I，−C1ᵀ = 0
                       torch.cat([Z.T, H22, Z.T], 1),
                       torch.cat([F, Z, I], 1)], 0) + eps * torch.eye(2 * nx + nv, dtype=f64)
        return torch.linalg.cholesky(H).T

    # --- 直接 → 明示的 ---
    def h_matrix(self):
        """H（形 (2n_x + n_v, 2n_x + n_v)）と，passive なら D22（contract は自由な D22）."""
        X = self.X
        n = X.shape[0]
        I = torch.eye(n, dtype=X.dtype, device=X.device)
        H = X.T @ X
        if self.polar:                                           # x_to_h（極形式）。‖X‖² は ren_base_jax.py の l2_norm と同じく + ε
            H = self.p**2 * H / ((X**2).sum() + self.eps)
        H = H + self.eps * I
        if self.kind == "contract":
            return H, self.D22
        Id = torch.eye(self.n_u, dtype=X.dtype, device=X.device)
        M = self.X3.T @ self.X3 + self.Y3 - self.Y3.T + self.eps * Id
        D22 = self.nu * Id + M
        R = -2 * self.nu * Id + D22 + D22.T
        G = torch.cat([self.C2, self.D21 - self.D12.T, self.B2.T], 1)
        return H + G.T @ torch.linalg.solve(R, G), D22

    def _direct_to_explicit(self):
        nx, nv = self.n_x, self.n_v
        H, D22 = self.h_matrix()
        H11, H22, H33 = H[:nx, :nx], H[nx:nx + nv, nx:nx + nv], H[nx + nv:, nx + nv:]
        H21, H31, H32 = H[nx:nx + nv, :nx], H[nx + nv:, :nx], H[nx + nv:, nx:nx + nv]
        E = (H11 + H33 / self.abar**2 + self.Y1 - self.Y1.T) / 2
        ABB = torch.linalg.solve(E, torch.cat([H31, H32, self.B2], 1))   # [A, B1, B2] = E⁻¹[F, B1_imp, B2]
        lam_inv = (2 / torch.diagonal(H22)).unsqueeze(1)
        C1, D11, D12 = lam_inv * (-H21), lam_inv * (-torch.tril(H22, -1)), lam_inv * self.D12
        e = {"Wv": torch.cat([C1, D12], 1).T,                    # [x, u] → v の前の項
             "Wx": ABB.T,                                        # [x, w, u] → x_{k+1}
             "Wy": torch.cat([self.C2, self.D21, D22], 1).T,     # [x, w, u] → y
             "D11": D11, "E": E, "P_imp": H33}
        if H.requires_grad:                                      # 逆伝播が通ったら（グラフが解放されるので）作り直す
            ref = weakref.ref(self)

            def _drop(_g):
                m = ref()
                if m is not None:
                    m._cache = None
            H.register_hook(_drop)
        return e

    def explicit(self):
        key = (torch.is_grad_enabled(),) + tuple((t.data_ptr(), t._version, t.dtype) for t in
                                                 list(self.parameters()) + list(self.buffers()))
        if self._cache is None or self._cache[0] != key:
            self._cache = (key, self._direct_to_explicit())
        return self._cache[1]

    def metric(self):
        """増分の蓄積関数 V(Δx) = ΔxᵀPΔx の P = Eᵀ P_imp⁻¹ E（Julia の test_utils.jl の compute_p）."""
        e = self.explicit()
        return e["E"].T @ torch.linalg.solve(e["P_imp"], e["E"])

    # --- 1 標本 ---
    def call(self, x, u, cache: bool = True):
        e = self.explicit()
        gm = torch.is_grad_enabled()
        c = self._step_cache
        if (cache and c is not None and c[0] is x and c[1] == x._version and c[2] is e and c[3] == gm
                and c[4] is not None and c[5] == (u.data_ptr(), u.shape, u.stride(), u._version, u.dtype)):
            self._step_cache = None
            return c[6], c[7]
        b = torch.addmm(self.bv, torch.cat([x, u], 1), e["Wv"])
        w = tril_equilibrium(b, e["D11"], self.act)
        xwu = torch.cat([x, w, u], 1)
        x1 = torch.addmm(self.bx, xwu, e["Wx"])
        y = torch.addmm(self.by, xwu, e["Wy"])
        # u の参照も持っておく（同じ番地が別の値の入力に使い回されないように）
        self._step_cache = ((x, x._version, e, gm, u, (u.data_ptr(), u.shape, u.stride(), u._version, u.dtype), x1, y)
                            if cache else None)
        return x1, y

    @torch.no_grad()
    def equilibrium_residual(self, x, u):
        """確認用：|w − σ(D11 w + b)| の最大."""
        e = self.explicit()
        b = torch.addmm(self.bv, torch.cat([x, u], 1), e["Wv"])
        w = tril_equilibrium(b, e["D11"], self.act)
        return float((w - _act(self.act)[0](w @ e["D11"].T + b)).abs().max())


class RENContract(nn.Module):
    """ren_contract：縮小する REN（ContractingREN）で u → y を直接（受動性なし）.

    状態 x（n_x 個）。出力 y_k = C2 x_k + D21 w_k + D22 u_k + b_y（直達あり）。バイアスは公式どおり学習する。
    """

    def __init__(self, n_u: int, n_y: int, n_x: int = 8, n_v: int = 32, act: str = "relu", init: str = "long_memory",
                 abar: float = 1.0, polar: bool = True, eps: float = EPS_F32) -> None:
        super().__init__()
        self.core = RENCore(n_u, n_y, n_x, n_v, kind="contract", act=act, init=init, abar=abar, polar=polar, eps=eps)
        self.n_x = n_x
        self.uses_next_input = False

    def output(self, x, u=None):
        return self.core.call(x, u)[1]

    def step(self, x, u, u_next=None):
        return self.core.call(x, u)[0]


class RENPassiveVel(nn.Module):
    """ren_passive_vel：受動的な REN（PassiveRENParams，ρ = 0）で力 u から速度のような出力 v へ写し，和をとって変位にする.

    状態 x = (x_REN（n_x 個）, q（n_u 個）)，self.n_x = n_x + n_u。
      x_REN の更新と v_k：REN（b_x = b_v = b_y = 0）
      q_{k+1} = q_k + g·v_k（g = exp(log_g) > 0。正規化した単位で 1 標本の変位の増分は約 0.3 なので g の初期値も 0.3）
      出力 y_k = q_k + b（b は学習する一定の偏り。Σ u·Δq を変えない）
    受動性：Σ_{k<N} u_k·(q_{k+1} − q_k) = gΣ⟨u_k, v_k⟩ ≥ (g/2)(V(x_N) − V(x_0)) + gνΣ|u_k|² ≥ −(g/2)V(x_0)
      （力 × 変位の増分＝仕事の組。蓄積関数は energy(x) = (g/2)·x_RENᵀ P x_REN。q は蓄積関数に入らない）
    REN の部分は縮むので一定の入力で x_REN と v は 1 つの平衡点に向かう。q は積分器なので縮まない
      （入力 0 なら v → 0 で q はそこまでの履歴で決まる値に止まる。一定の入力 u ≠ 0 では v → v*(u) で q は流れ続けうる）。
    """

    def __init__(self, n_u: int, n_y: int, n_x: int = 8, n_v: int = 32, nu: float = 0.0, act: str = "relu",
                 init: str = "long_memory", g_init: float = 0.3, abar: float = 1.0, polar: bool = True,
                 eps: float = EPS_F32) -> None:
        super().__init__()
        if n_y != n_u:
            raise ValueError("ren_passive_vel は入力（力）と出力（変位）の次元が同じ")
        self.core = RENCore(n_u, n_u, n_x, n_v, kind="passive", nu=nu, act=act, init=init, abar=abar, polar=polar,
                            eps=eps, bias=False)
        self.n_ren, self.n_x = n_x, n_x + n_u
        self.uses_next_input = False
        self.log_g = nn.Parameter(torch.tensor([math.log(g_init)]))
        self.y_bias = nn.Parameter(torch.zeros(n_y))

    def velocity(self, x, u):
        """(x_REN の次の値, g·v_k = q_{k+1} − q_k)."""
        xr1, v = self.core.call(x[:, :self.n_ren], u, cache=False)
        return xr1, torch.exp(self.log_g) * v

    def output(self, x, u=None):
        return x[:, self.n_ren:] + self.y_bias

    def step(self, x, u, u_next=None):
        xr1, dq = self.velocity(x, u)
        return torch.cat([xr1, x[:, self.n_ren:] + dq], 1)

    def energy(self, x):
        """受動性の蓄積関数 (g/2)·x_RENᵀ P x_REN（Σ u·Δq ≥ energy(x_N) − energy(x_0)）."""
        xr = x[:, :self.n_ren]
        return 0.5 * torch.exp(self.log_g) * ((xr @ self.core.metric()) * xr).sum(1, keepdim=True)


class RENPassive(nn.Module):
    """ren_passive：受動的な REN（PassiveRENParams，ρ = 0）で u → y を直接（MR ダンパ：速度 → 力）.

    出力 y_k = s·r·y_REN,k + F₀（s = ±1 はデータで決めて固定する符号（mrdamper.py が sign を渡す），r = exp(log_r) > 0，
      F₀ は学習する偏り。offset=False・scale=False で外せる）。REN の b_x = b_v = b_y = 0。
    受動性：Σ_{k<N} u_k·s(y_k − F₀) = rΣ⟨u_k, y_REN,k⟩ ≥ (r/2)(V(x_N) − V(x_0)) + rνΣ|u_k|² ≥ −(r/2)V(x_0)
      （蓄積関数は energy(x) = (r/2)·xᵀPx）。縮むので一定の入力では状態も出力も 1 つの平衡点に向かう。
    """

    def __init__(self, n_u: int, n_y: int, n_x: int = 8, n_v: int = 32, nu: float = 0.0, act: str = "relu",
                 init: str = "long_memory", sign: float = 1.0, offset: bool = True, scale: bool = True,
                 abar: float = 1.0, polar: bool = True, eps: float = EPS_F32) -> None:
        super().__init__()
        self.core = RENCore(n_u, n_y, n_x, n_v, kind="passive", nu=nu, act=act, init=init, abar=abar, polar=polar,
                            eps=eps, bias=False)
        self.n_x = n_x
        self.uses_next_input = False
        self.sign = float(sign)
        self.y0 = nn.Parameter(torch.zeros(n_y)) if offset else None
        self.log_r = nn.Parameter(torch.zeros(1)) if scale else None

    def _r(self):
        return torch.exp(self.log_r) if self.log_r is not None else 1.0

    def output(self, x, u=None):
        y = self.sign * self._r() * self.core.call(x, u)[1]
        return y + self.y0 if self.y0 is not None else y

    def step(self, x, u, u_next=None):
        return self.core.call(x, u)[0]

    def energy(self, x):
        """受動性の蓄積関数 (r/2)·xᵀPx（Σ u·s(y − F₀) ≥ energy(x_N) − energy(x_0)）."""
        return 0.5 * self._r() * ((x @ self.core.metric()) * x).sum(1, keepdim=True)


MODELS = {"ren_contract": RENContract, "ren_passive_vel": RENPassiveVel, "ren_passive": RENPassive}
