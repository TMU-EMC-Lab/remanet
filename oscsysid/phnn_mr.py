"""MR ダンパ（速度 → 力）向けの port-Hamiltonian NN の比較相手（11-05，公平さの確認の課題 B）.

既存の pH NN（models.PHNN：RK4，Moradi ら 2023・2025 の形）と，その離散勾配の版（phnn_dg.PHNNDG）を，速度を入力・力を出力とする
受動的な端子（collocated 出力）で MR ダンパに合わせたもの。外側の形は mrdamper.py の受動 REN（ren.RENPassive）と同じ：
  y_k = s·r·(y_pH,k + d·u_k) + F₀
    s = ±1（力と速度の向き。データで決めて固定。mrdamper.py が sign を渡す），r = exp(log_r) > 0（出力の大きさ），
    d = softplus(d_raw) ≥ 0（粘性の直達。u·d·u ≥ 0 なので受動性を壊さない），F₀ は学習する一定の偏り
    u = 正規化した速度（mrdamper.py --vel-center zero なら物理の速度の 0 が u = 0）。標本の間 u は一定（0 次ホールド）
  受動性の形は HystPort・受動 REN と同じ：Σ_{k<N} s(y_k − F₀)·u_k ≥ energy(x_N) − energy(x_0)，energy(x) = (r/Δt)·H(x)
  H(x) = ½ softplus(c)|x|² + MLP_H(x) は下に有界（|x| → ∞ で ∞）。部品（H，J = B − Bᵀ，R = AAᵀ，G）は PHNN と同じ MLP
  （幅 16・2 層・tanh）で，同じ seed なら PHNN と同じ初期値から始まる

phnn_port（RK4。保証は連続時間だけ。Bouc–Wen の pH NN（RK4）と同じ立場）：
  ẋ = (J(x) − R(x))∇H(x) + G(x)·u，y_pH = G(x)ᵀ∇H(x)（標本の時刻の値），刻み Δt の RK4
  連続時間では dH/dt = −∇HᵀR∇H + y_pH·u ≤ y_pH·u。RK4 で離散化しているので，標本ごとの不等式は近似でしか成り立たない
phnn_dg_port（離散勾配＋エネルギーの補正。離散時間で厳密に受動的）：
  PHNNDG の general/collocated の枝（Gonzalez の中点の離散勾配，不動点反復 dg_iters 回，energy_fix）で x_k → x_{k+1} を解き，
  その刻みの離散の collocated 出力 ȳ_k = G(x̄)ᵀ∇̄H(x_k, x_{k+1})（x̄ = (x_k + x_{k+1})/2。energy_fix で置き換えた刻みは
  x_{k+1} = x_k + h·G(x_k)u_k，ȳ_k = G(x_k)ᵀ∇̄H(x_k, x_{k+1})）を出力に使う：y_k = s·r·(ȳ_k + d·u_k) + F₀
  energy_fix により，反復の回数・刻み幅・パラメータによらず H(x_{k+1}) − H(x_k) ≤ Δt·ȳ_k·u_k（小刻み S 個なら ȳ_k はその平均）。
  よって Σ_k s(y_k − F₀)u_k = r Σ_k (ȳ_k u_k + d u_k²) ≥ (r/Δt)(H(x_N) − H(x_0))：離散時間で厳密（丸めと ε の分を除く）
  出力は x_{k+1} を解いてから決まるので，output(x, u) と step(x, u) は同じ (x, u) の計算を共有する（REN と同じ使い回し）

どちらも n_u = n_y = 1 で使う。パラメータの数（n_x = 3，幅 16）：H 353，B 489，A 489，G 387，c 1，log_r・F₀・d_raw 3 = 1 722
（n_x = 4：2 041）。PHNN（general 出力）の 2 075 から出力の MLP を除き，端子の 3 つを足したもの。
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .models import _has_storage  # noqa: E402  E66
import torch.nn.functional as F

from .models import PHNN
from .phnn_dg import PHNNDG, _mtv, _mv


class _PortMixin:
    """端子の外側：y = s·r·(y_pH + d·u) + F₀ と，受動性の蓄積関数 energy = (r/Δt)·H."""

    def _init_port(self, n_y: int, sign: float, feedthrough: bool, offset: bool, scale: bool) -> None:
        self.sign = float(sign)
        self.log_r = nn.Parameter(torch.zeros(1)) if scale else None
        self.y0 = nn.Parameter(torch.zeros(n_y)) if offset else None
        self.d_raw = nn.Parameter(torch.full((1,), -2.0)) if feedthrough else None   # d = softplus(−2) ≈ 0.13 から

    def _r(self):
        return torch.exp(self.log_r) if self.log_r is not None else 1.0

    def _d(self):
        return F.softplus(self.d_raw) if self.d_raw is not None else 0.0

    def port_out(self, y_ph, u):
        y = self.sign * self._r() * (y_ph + self._d() * u[:, :y_ph.shape[1]])
        return y + self.y0 if self.y0 is not None else y

    def energy(self, x):
        """Σ s(y − F₀)u ≥ energy(x_N) − energy(x_0) の蓄積関数 (r/Δt)·H(x)（正規化した単位）."""
        return self._r() / self.dt * self.hamiltonian(x)


class PHNNPort(_PortMixin, PHNN):
    """phnn_port：pH NN（RK4，collocated 出力）＋端子（速度 → 力）."""

    def __init__(self, n_u: int, n_y: int, n_x: int = 3, width: int = 16, dt: float = 0.3, sign: float = 1.0,
                 feedthrough: bool = True, offset: bool = True, scale: bool = True) -> None:
        if n_u != n_y:
            raise ValueError("phnn_port は入力（速度）と出力（力）の次元が同じ")
        PHNN.__init__(self, n_u, n_y, n_x=n_x, width=width, dt=dt, output="collocated", feedthrough=False, input_interp="zoh")
        self._init_port(n_y, sign, feedthrough, offset, scale)

    def output(self, x, u=None):
        return self.port_out(PHNN.output(self, x, u), u)       # G(x)ᵀ∇H(x) → 端子


class PHNNDGPort(_PortMixin, PHNNDG):
    """phnn_dg_port：pH NN（離散勾配＋エネルギーの補正，離散の collocated 出力）＋端子（速度 → 力）."""

    def __init__(self, n_u: int, n_y: int, n_x: int = 3, width: int = 16, dt: float = 0.3, dg_iters: int = 5,
                 energy_fix: bool = True, substeps: int = 1, eps: float = 1e-12, sign: float = 1.0,
                 feedthrough: bool = True, offset: bool = True, scale: bool = True, track_reject: bool = False) -> None:
        if n_u != n_y:
            raise ValueError("phnn_dg_port は入力（速度）と出力（力）の次元が同じ")
        PHNNDG.__init__(self, n_u, n_y, n_x=n_x, width=width, dt=dt, output="collocated", feedthrough=False,
                        input_interp="zoh", dg_iters=dg_iters, energy_fix=energy_fix, substeps=substeps, eps=eps,
                        track_reject=track_reject)
        self._init_port(n_y, sign, feedthrough, offset, scale)
        self._port_cache = None

    def _sub_port(self, x, ub, h):
        """1 小刻み：(x', ȳ)。PHNNDG._sub の general の枝と同じ計算で，供給 h·ȳᵀū の代わりに ȳ を返す."""
        H0, g0 = self._H_grad(x)
        x1 = x + h * self._field(x, g0, ub)                      # 1 回目は陽的 Euler（∇̄H(x, x) = ∇H(x)）
        for _ in range(self.dg_iters - 1):
            dg, _, xm = self.disc_grad(x, x1, H0)
            x1 = x + h * self._field(xm, dg, ub)
        dg, H1, xm = self.disc_grad(x, x1, H0)
        yb = _mtv(self._Gm(xm), dg)                              # ȳ = G(x̄)ᵀ∇̄H(x, x')
        if self.energy_fix:
            fin = torch.isfinite(x1).all(1, keepdim=True)
            sup = h * (yb * ub).sum(1, keepdim=True)
            ok = (H1 - H0 <= sup) & fin
            G0 = self._Gm(x)
            xf = x + h * _mv(G0, ub)                             # 置き換え：入力だけの陽的な刻み（ΔH = h·ȳᵀū が等号で成り立つ）
            ybf = _mtv(G0, self.disc_grad(x, xf, H0)[0])
            x1 = torch.where(ok, x1, xf); yb = torch.where(ok, yb, ybf)
            if self.track_reject:
                self.n_reject += int((~ok).sum()); self.n_checked += ok.numel()
        return x1, yb

    def _parts(self, x, u):
        """1 標本の (x_{k+1}, ȳ_k)。output → step で同じ (x, u) なら使い回す（u の参照も持ち，番地の使い回しを防ぐ）."""
        gm = torch.is_grad_enabled()
        if not _has_storage(u):                                  # E66：vmap の中はキャッシュを使わない（式は同じ）
            S = self.substeps
            h = self.dt / S
            ub = u[:, :self.n_u]
            x1, ybar = x, 0.0
            for _ in range(S):
                x1, yb = self._sub_port(x1, ub, h)
                ybar = ybar + yb / S
            return x1, ybar
        uk = (u.data_ptr(), u.shape, u.stride(), u._version, u.dtype)
        c = self._port_cache
        if c is not None and c[0] is x and c[1] == x._version and c[2] == uk and c[3] == gm:
            self._port_cache = None
            return c[5], c[6]
        S = self.substeps
        h = self.dt / S
        ub = u[:, :self.n_u]
        x1, ybar = x, 0.0
        for _ in range(S):
            x1, yb = self._sub_port(x1, ub, h)
            ybar = ybar + yb / S
        self._port_cache = (x, x._version, uk, gm, u, x1, ybar)
        return x1, ybar

    def output(self, x, u=None):
        return self.port_out(self._parts(x, u)[1], u)

    def step(self, x, u, u_next=None, return_supply=False):
        x1, yb = self._parts(x, u)
        if return_supply:                                        # 供給 Δt·ȳ_k·u_k（H(x_{k+1}) − H(x_k) ≤ これ）
            return x1, self.dt * (yb * u[:, :self.n_u]).sum(1, keepdim=True)
        return x1


MODELS = {"phnn_port": PHNNPort, "phnn_dg_port": PHNNDGPort}
