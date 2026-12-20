"""MR ダンパ（速度 → 力）向け：Okamoto & Kojima「Learning Deep Dissipative Dynamics」（AAAI 2025，arXiv 2408.11479）の
公式の実装のモデル（射影つきの neural ODE）を，課題 B の pH NN と同じ端子で包んだ比較相手（11-06，E55 の課題 I）.

公式の実装：github.com/kojima-r/DeepDissipativeModel（MIT License，コミット e8013e0e4ce260c2d7cbabdb0207c32301dff54e）。
  研究室の計算機の external/DeepDissipativeModel に取得（環境変数 DDM_REPO で場所を変えられる）。
  このリポジトリには写していない。使うのは ddm/model.py の NeuralDissipativeSystem（f，g，h，L の MLP と射影 forward_proj）と
  ddm/util_config.py の既定の設定（DDMConfig）だけで，公式のコードは書き換えていない。import はモデルを作るときに初めて行う
  （公式のコードがない計算機でも，ほかのモデルの学習は動く）。

モデル（公式の dissipative の射影。Q = R = 0，S = ½I，直達 j なし）：
  ẋ = f_new(x) + g_new(x)·u，y_ode = h(x)，V(x) = ‖x‖²（公式の SimpleV1。½ は付かない），供給率 2 y_odeᵀ S u = y_ode·u
  f_new = f − P f − (‖L‖²/(‖∇V‖² + ε_f)) ∇V，g_new = g − P g + (2/(‖∇V‖² + ε_g)) ∇V (hᵀS)，P = ∇V∇Vᵀ/(‖∇V‖² + ε_P)
  ε = 0 なら ∇V·f_new = −‖L‖² ≤ 0，∇V·g_new = h で，連続時間で V̇ ≤ y_ode·u。ε > 0 では ∇V の小さいところ（原点の近く）で厳密でない。
  公式の実験（質量・ばね・ダンパ experiments/linear/run_cmd.sh → ddm-opt）は ddm/opt.py の 22〜24 行で ε_P = 1.0，ε_f = ε_g = 0.01 に固定
  して探索・再学習している（DDMConfig の既定はどれも 0.01）。ここの既定はその値（eps_P = 1.0，eps_f = eps_g = 0.01）。
  離散化は論文どおり前進 Euler（1 標本 1 刻み，刻み Δt は正規化した時間の超パラメータ dt）：x_{k+1} = x_k + Δt (f_new(x_k) + g_new(x_k) u_k)。
  公式の forward（torchdiffeq の odeint，method="euler"，標本の時刻の格子）と同じ計算（scripts/test_ddm_port.py で確かめる）。
  V が 2 次なので，Euler の 1 歩は V(x_{k+1}) = V(x_k) + Δt ∇V·ẋ + Δt²‖ẋ‖² と，必ず Δt²‖ẋ‖² だけ余分に V を増やす
  （論文は離散化した後の保証をしていない）。
外側の端子は phnn_mr._PortMixin と同じ：y_k = s·r·(h(x_k) + d·u_k) + F₀，energy(x) = (r/Δt)·V(x)。
  連続時間の不等式が標本ごとに成り立てば Σ s(y_k − F₀)u_k ≥ energy(x_N) − energy(x_0) だが，上の 2 つの理由で保証はない。
  one_step(x, u)：Euler の 1 歩の破れ V(x_{k+1}) − V(x_k) − Δt·h(x_k)·u_k と，連続時間の点ごとの破れ ∇V·(f_new + g_new u) − h·u を返す。

公式の学習の手順（ddm/trainer.py）のうち，ここで使わないもの（学習は scripts/mrdamper.py の共通の手順）：射影の大きさの正則化
  α_f‖f_new − f‖² + α_g‖g_new − g‖²（N(0, I) の 100 点，α = 0.001。reg_loss() と mrdamper.py の --reg で足せる），h の逆写像の整合の損失
  （consistency_h），勾配のクリップ 0.1，Optuna の探索，多数の軌道と初期状態 0（または真の状態）の前提。
  公式の実験の設定に合わせたもの：隠れ層 1 層・幅 32（f，g，h，L），leaky ReLU，scale_f = 0.1，diag_g = false，without_j = true，
  residual_h = true（h(x) = MLP(x) − x の先頭の成分。公式の SimpleMLP の residual_coeff の既定 −1）。

パラメータの数（状態 n，幅 w，1 層）：(n + 1)(6w + 2) + 端子 3。n = 3，w = 32 で 779，n = 4 で 973。
"""
from __future__ import annotations

import dataclasses
import os
import sys

import torch
import torch.nn as nn

from .phnn_mr import _PortMixin

DDM_REPO = os.environ.get("DDM_REPO", "external/DeepDissipativeModel")
DDM_COMMIT = "e8013e0e4ce260c2d7cbabdb0207c32301dff54e"


def _official():
    if DDM_REPO not in sys.path:
        sys.path.append(DDM_REPO)                                # 末尾に足す（公式のフォルダの名前でほかの import を隠さない）
    from ddm.model import NeuralDissipativeSystem
    from ddm.util_config import DDMConfig
    return NeuralDissipativeSystem, DDMConfig


class DDMPort(_PortMixin, nn.Module):
    """ddm_port：公式の NeuralDissipativeSystem（射影つき neural ODE，前進 Euler）＋端子（速度 → 力）."""

    def __init__(self, n_u: int, n_y: int, n_x: int = 3, width: int = 32, layers: int = 1, dt: float = 0.3,
                 eps_P: float = 1.0, eps_f: float = 0.01, eps_g: float = 0.01, mode: str = "dissipative",
                 residual_h: bool = True, scale_f: float = 0.1, sign: float = 1.0, feedthrough: bool = True,
                 offset: bool = True, scale: bool = True, reg: float = 0.0, reg_n: int = 100) -> None:
        nn.Module.__init__(self)
        if n_u != n_y:
            raise ValueError("ddm_port は入力（速度）と出力（力）の次元が同じ")
        NDS, Cfg = _official()
        cfg = dataclasses.asdict(Cfg())
        hid = [int(width)] * int(layers)
        cfg.update(state_dim=n_x, obs_dim=n_y, in_dim=n_u, dissipative_mode=mode, without_j=True, diag_g=False, diag_j=False,
                   hidden_layer_f=hid, hidden_layer_g=hid, hidden_layer_h=hid, hidden_layer_j=hid, hidden_layer_L=hid,
                   scale_f=scale_f, residual_f=False, residual_h=residual_h, consistency_h=False, identity_h=False,
                   eps_P=eps_P, eps_f=eps_f, eps_g=eps_g)
        self.core = NDS(ode_method="euler", config=cfg, device="cpu")
        self.core.j_nn = None                                    # without_j では公式の forward も j_nn を使わない（未使用の重みを数えない）
        dt_ = torch.get_default_dtype()
        Q, R, S = torch.zeros(n_y, n_y, dtype=dt_), torch.zeros(n_u, n_u, dtype=dt_), 0.5 * torch.eye(n_y, n_u, dtype=dt_)
        self._set_qrs(Q, R, S)
        self.n_u, self.n_y, self.n_x, self.dt = n_u, n_y, n_x, float(dt)
        self.reg, self.reg_n = float(reg), int(reg_n)
        self.uses_next_input = False
        self._init_port(n_y, sign, feedthrough, offset, scale)
        self._cache = None
        self._reg_x = None

    def _set_qrs(self, Q, R, S):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")                      # sqrtm(R = 0)，sqrtm(不定の [[−Q, S], [Sᵀ, R]])（直達なしでは使われない）の警告
            self.core.set_dissipative(Q, R, S)
        self.core.rootR = self.core.rootR.to(Q.dtype)
        self.core.rootQRS = self.core.rootQRS.to(Q.dtype)

    def _apply(self, fn, *args, **kw):                           # .double() などで Q，R，S（公式ではただの属性）も同じ型に
        out = super()._apply(fn, *args, **kw)
        for nm in ("Q", "R", "S", "rootR", "rootQRS"):
            setattr(self.core, nm, fn(getattr(self.core, nm)))
        self._cache = None
        return out

    # ---- 公式の射影（forward_proj）を 1 回だけ呼んで，output と step で使い回す
    def _proj(self, x):
        gm = torch.is_grad_enabled()
        c = self._cache
        if c is not None and c[0] is x and c[1] == x._version and c[2] == gm:
            return c[3], c[4], c[5]
        with torch.enable_grad():                                # 公式の get_gradv は autograd.grad を使う（no_grad の中でも動くように）
            f, g, _, h, _, _, _ = self.core.forward_proj(x)
        if not gm:
            f, g, h = f.detach(), g.detach(), h.detach()
        self._cache = (x, x._version, gm, f, g, h)
        return f, g, h

    def hamiltonian(self, x):
        return self.core.v_nn(x)[0].unsqueeze(-1)                # V(x) = ‖x‖²（公式の SimpleV1）

    def rhs(self, x, u):
        f, g, _ = self._proj(x)
        return f + torch.matmul(g, u[:, :self.n_u].unsqueeze(-1)).squeeze(-1)

    def output(self, x, u=None):
        return self.port_out(self._proj(x)[2], u)

    def step(self, x, u, u_next=None, return_supply=False):
        _, _, h = self._proj(x)
        x1 = x + self.dt * self.rhs(x, u)
        if return_supply:                                        # 供給 Δt·h(x_k)·u_k（連続時間の不等式が標本ごとに成り立てば ΔV ≤ これ）
            return x1, self.dt * (h * u[:, :self.n_u]).sum(1, keepdim=True)
        return x1

    def one_step(self, x, u):
        """(x_{k+1}，Euler の 1 歩の破れ ΔV − Δt·h·u，連続時間の点ごとの破れ ∇V·ẋ − h·u)。どちらも ≤ 0 なら不等式が成り立つ."""
        _, _, h = self._proj(x)
        v = self.rhs(x, u)
        x1 = x + self.dt * v
        sup = (h * u[:, :self.n_u]).sum(1)
        V0, V1 = self.hamiltonian(x)[:, 0], self.hamiltonian(x1)[:, 0]
        ct = (2.0 * x * v).sum(1) - sup                          # ∇V = 2x
        return x1, V1 - V0 - self.dt * sup, ct

    def reg_loss(self, fixed: bool = False):
        """公式の射影の大きさの正則化：N(0, I) の reg_n 点での mean‖f_new − f‖² + mean‖g_new − g‖²（重み reg）.

        fixed=True では点を 1 回だけ引いて使い回す（L-BFGS の直線探索のため）.
        """
        if self.reg <= 0.0:
            return None
        p = next(self.core.f_nn.parameters())
        if fixed:
            if self._reg_x is None:
                self._reg_x = torch.randn(self.reg_n, self.n_x, dtype=p.dtype)
            x = self._reg_x
        else:
            x = torch.randn(self.reg_n, self.n_x, dtype=p.dtype)
        with torch.enable_grad():
            _, _, _, _, fd, gd, _ = self.core.forward_proj(x)
        return self.reg * ((fd**2).sum(-1).mean() + (gd**2).sum((-2, -1)).mean())


MODELS = {"ddm_port": DDMPort}
