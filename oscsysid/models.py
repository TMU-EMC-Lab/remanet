"""状態空間モデル：x_{k+1} = step(x_k, u_k)，y_k = output(x_k)，初期状態は encoder(過去の入出力) で推定する.

- BlackBoxSS：SUBNET の基本形（線形の項＋MLP）
- SSNN：文献の強い比較相手（gR-SS-NN 型。学習データで当てはめた線形モデルから始める）
- PHSplit：提案。位置エネルギー V(q) の振動の部分，入力に依存する減衰（LTC の機構），入力，一般の出力を
  Strang 分割（減衰½ → 入力½ → 保存 → 入力½ → 減衰½）でつなぐ
"""
from __future__ import annotations

import importlib

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def mlp(n_in: int, width: int, n_out: int, layers: int = 2, act=nn.Tanh) -> nn.Sequential:
    mods, d = [], n_in
    for _ in range(layers):
        mods += [nn.Linear(d, width), act()]
        d = width
    mods.append(nn.Linear(d, n_out))
    return nn.Sequential(*mods)


def mlp_jet(net: nn.Sequential, x: torch.Tensor):
    """スカラー入力の MLP の値と 1 階・2 階微分 (f, f', f'') を前向きに伝える（自動微分を入れ子にしないため速い）.
    x: (B, 1)。活性化は Tanh と Softplus（β = 1）に対応."""
    a, a1, a2 = x, torch.ones_like(x), torch.zeros_like(x)
    for mod in net:
        if isinstance(mod, nn.Linear):
            a, a1, a2 = mod(a), a1 @ mod.weight.T, a2 @ mod.weight.T
        elif isinstance(mod, nn.Tanh):
            t = torch.tanh(a); d1 = 1 - t**2
            a, a1, a2 = t, d1 * a1, -2 * t * d1 * a1**2 + d1 * a2
        elif isinstance(mod, nn.Softplus):
            sg = torch.sigmoid(a)
            a, a1, a2 = F.softplus(a), sg * a1, sg * (1 - sg) * a1**2 + sg * a2
        else:
            raise NotImplementedError(type(mod))
    return a, a1, a2



def _has_storage(t) -> bool:
    """E66：vmap・make_fx（まとめた学習）の中のテンソルは記憶域がない。そのときはキャッシュや autograd.grad を使わない."""
    try:
        t.data_ptr()
        return True
    except RuntimeError:
        return False

class Encoder(nn.Module):
    """過去 n_lag 個の入力と出力から，区間の初期状態を推定する（SUBNET のエンコーダ）."""

    def __init__(self, n_u: int, n_y: int, n_x: int, n_lag: int, width: int = 64) -> None:
        super().__init__()
        self.n_lag = n_lag
        self.net = mlp(n_lag * (n_u + n_y), width, n_x)

    def forward(self, u_past: torch.Tensor, y_past: torch.Tensor) -> torch.Tensor:
        # u_past, y_past: (B, n_lag, ·)
        return self.net(torch.cat([u_past.flatten(1), y_past.flatten(1)], 1))


class BlackBoxSS(nn.Module):
    """x_{k+1} = A x + B u + MLP(x, u)，y = C x + MLP(x)（feedthrough=True なら + D u）."""

    def __init__(self, n_u: int, n_y: int, n_x: int = 4, width: int = 16, feedthrough: bool = False,
                 input_next: bool = False) -> None:
        super().__init__()
        self.n_x = n_x
        self.uses_next_input = input_next                        # True なら x_{k+1} = f(x_k, u_k, u_{k+1})（PHHyst の線形補間と公平に）
        n_in = n_u * (2 if input_next else 1)
        self.D = nn.Linear(n_u, n_y, bias=False) if feedthrough else None
        self.lin_f = nn.Linear(n_x + n_in, n_x, bias=False)
        self.nl_f = mlp(n_x + n_in, width, n_x)
        self.lin_h = nn.Linear(n_x, n_y, bias=False)
        self.nl_h = mlp(n_x, width, n_y)

    def step(self, x, u, u_next=None):
        z = torch.cat([x, u] + ([u_next] if self.uses_next_input else []), 1)
        return self.lin_f(z) + self.nl_f(z)

    def output(self, x, u=None):
        y = self.lin_h(x) + self.nl_h(x)
        return y + self.D(u) if self.D is not None else y


class SSNN(nn.Module):
    """文献の強い比較相手（gR-SS-NN 型，Schoukens 2021）：線形の状態空間モデル＋1 層の tanh の NN.
      x_{k+1} = A x + B u + W_f tanh(V_f [x; u] + b_f)，y = C x + D u + W_h tanh(V_h [x; u] + b_h)
    lin_init=True なら，train.py が data/<データ>/linear_init_n<n_x>.json（scripts/fit_linear_init.py，学習データだけで
    当てはめた線形モデル）で A・B・C・D を初期化する。NN の出力の重みは 0 から始める（最初は線形モデルそのもの）."""

    def __init__(self, n_u: int, n_y: int, n_x: int = 3, width: int = 15, input_next: bool = False,
                 lin_init: bool = True) -> None:
        super().__init__()
        self.n_x, self.lin_init = n_x, lin_init
        self.uses_next_input = input_next
        n_in = n_u * (2 if input_next else 1)
        self.A = nn.Linear(n_x, n_x, bias=False)
        self.B = nn.Linear(n_in, n_x, bias=False)
        self.C = nn.Linear(n_x, n_y, bias=False)
        self.D = nn.Linear(n_u, n_y, bias=False)
        self.nl_f = mlp(n_x + n_in, width, n_x, layers=1)
        self.nl_h = mlp(n_x + n_u, width, n_y, layers=1)
        if lin_init:
            for net in (self.nl_f, self.nl_h):
                nn.init.zeros_(net[-1].weight); nn.init.zeros_(net[-1].bias)

    @torch.no_grad()
    def init_linear(self, A, B, C, D):
        t = lambda v: torch.as_tensor(np.asarray(v), dtype=self.A.weight.dtype)
        self.A.weight.copy_(t(A)); self.C.weight.copy_(t(C)); self.D.weight.copy_(t(D))
        self.B.weight.zero_(); self.B.weight[:, :t(B).shape[1]].copy_(t(B))   # 次の入力の列（input_next）は 0 から

    def step(self, x, u, u_next=None):
        z = torch.cat([x, u] + ([u_next] if self.uses_next_input else []), 1)
        return self.A(x) + self.B(z[:, self.n_x:]) + self.nl_f(z)

    def output(self, x, u=None):
        return self.C(x) + self.D(u) + self.nl_h(torch.cat([x, u], 1))


class PHSplit(nn.Module):
    """提案のモデル（自由度 n_dof，状態 x = (q, p)）.

    H(q, p) = ½|p|² + V(q)
      potential="mlp"      ：V(q) = ½ softplus(κ)|q|² + MLP_V(q)（tanh。範囲の外では V がほぼ 2 次で止まり，硬くなるばねを表せない）
      potential="stiffness"：V(q) = ½ Σ q_i² · k_i(q²)，k(s) = softplus(κ) + MLP_k(s)（softplus 活性化。範囲の外で k が s に
                             ほぼ線形に伸びるので，V は最大で q⁴ 程度まで伸びる。ばね定数の形で学ぶ）
      potential="stiffness_pos"：同じ形で k(s) = softplus(κ + MLP_k(s)) > 0。"stiffness" は初期値の時点で s の大きいところ
                             で k < 0 になる seed があり（10 seed 中 3），V が下に有界でなくなって発散した。k > 0 なら V ≥ 0 で，
                             H が受動性の蓄積関数（下に有界）になる
      potential="backbone"   ：k(s) = softplus(κ + MLP_k(s)) + softplus(κ₁)·s，MLP_k は tanh（出力は有界）。範囲の外の伸び方を
                             「s に線形（力が 3 次）」の骨格 1 本の傾き κ₁ に任せ，MLP は有界な補正だけを受け持つ。stiffness_pos は
                             範囲の外の傾きが softplus の MLP の端の傾きで決まり，Silverbox の最大振幅の窓で共振付近の誤差になった
    減衰：d = 1/τ + f(q, p, u)（f ≥ 0）。damping="input" なら f は u にも依存，"state" なら (q, p) だけ，"const" なら f = 0
    出力：output="general" なら y = C·[q, p] + MLP_h(q, p)，"linear" なら y = C·[q, p]（範囲の外で tanh が飽和しない），
      "collocated" なら y = Bᵀ p（入力と対の出力）
      feedthrough=True なら + D·u_k（入力の直達）。実測の Silverbox では，入力と出力を同じ時刻に標本化し，入力が
      0 次ホールドでないので，y_k が u_k に直接依存する（直達がないと残差の 9 割が −44 mV/V·u_k になった）
    保存の部分：conservative="verlet" はキック・ドリフト・キックを substeps 回（刻み Δt/substeps）。陽的なので，線形化で
      ω·Δt/substeps < 2 のときだけ安定（ばねが硬くなる系で振幅が上がると超える）。
      "dg" は離散勾配法（Gonzalez の中点の離散勾配）：q' = q + Δt·(p + p')/2，p' = p − Δt·∇̄V(q, q')。
      H が刻みによらず厳密に保存されるので（反復が収束すれば），どの Δt でも発散しない。陰的なのでニュートン法で解く。
    """

    def __init__(self, n_u: int, n_y: int, n_dof: int = 1, width: int = 16, dt: float = 0.1,
                 damping: str = "input", output: str = "general", conservative: str = "verlet",
                 potential: str = "mlp", substeps: int = 1, dg_iters: int = 5, feedthrough: bool = False,
                 use_jet: bool = True) -> None:
        super().__init__()
        self.n_dof, self.n_x, self.dt = n_dof, 2 * n_dof, dt
        self.damping, self.output_kind, self.conservative, self.potential_kind = damping, output, conservative, potential
        self.substeps, self.dg_iters = substeps, dg_iters
        self.use_jet = use_jet                                   # 1 自由度なら V', V'' を式で計算（速い。結果は丸め誤差の範囲で同じ）
        self.D = nn.Linear(n_u, n_y, bias=False) if feedthrough else None
        if potential == "mlp":
            self.V = mlp(n_dof, width, 1)
        elif potential in ("stiffness", "stiffness_pos"):
            self.k = mlp(n_dof, width, n_dof, act=nn.Softplus)
        elif potential == "backbone":
            self.k = mlp(n_dof, width, n_dof)                    # tanh：出力は有界
            self.kappa1 = nn.Parameter(torch.tensor(-2.0))       # 骨格の傾き softplus(κ₁) の初期値は約 0.13
        elif potential != "none":                                # none：ばねのない系（EMPS のような位置決め装置）。V = 0
            raise ValueError(potential)
        self.kappa = nn.Parameter(torch.tensor(0.5))
        self.log_tau = nn.Parameter(torch.zeros(n_dof))          # 1/τ の初期値は 1
        n_in_f = 2 * n_dof + (n_u if damping == "input" else 0)
        self.f = mlp(n_in_f, width, n_dof) if damping != "const" else None
        self.B = nn.Linear(n_u, n_dof, bias=False)
        if output in ("general", "linear"):
            self.lin_h = nn.Linear(2 * n_dof, n_y, bias=False)
        if output == "general":
            self.nl_h = mlp(2 * n_dof, width, n_y)

    # --- 部品 ---
    def potential(self, q):
        if self.potential_kind == "none":
            return torch.zeros_like(q[:, :1])
        if self.potential_kind == "stiffness":
            s = q**2
            return 0.5 * (s * (F.softplus(self.kappa) + self.k(s))).sum(1, keepdim=True)
        if self.potential_kind == "stiffness_pos":
            s = q**2
            return 0.5 * (s * F.softplus(self.kappa + self.k(s))).sum(1, keepdim=True)
        if self.potential_kind == "backbone":
            s = q**2
            return 0.5 * (s * (F.softplus(self.kappa + self.k(s)) + F.softplus(self.kappa1) * s)).sum(1, keepdim=True)
        return 0.5 * F.softplus(self.kappa) * (q**2).sum(1, keepdim=True) + self.V(q)

    def _jet(self, q):
        """1 自由度のとき (V, V', V'') を式で計算する。V = ½ s·k(s)，s = q² なら
        V' = q·(k + s·k')，V'' = k + 5 s·k' + 2 s²·k''（k', k'' は s での微分）."""
        if self.potential_kind == "none":
            z = torch.zeros_like(q)
            return z, z, z
        if self.potential_kind == "mlp":
            g, g1, g2 = mlp_jet(self.V, q)
            c = F.softplus(self.kappa)
            return 0.5 * c * q**2 + g, c * q + g1, c + g2
        s = q**2
        g, g1, g2 = mlp_jet(self.k, s)
        if self.potential_kind == "stiffness":
            k, k1, k2 = F.softplus(self.kappa) + g, g1, g2
        else:                                                    # stiffness_pos：k = softplus(κ + g)
            z = self.kappa + g; sg = torch.sigmoid(z)
            k, k1, k2 = F.softplus(z), sg * g1, sg * (1 - sg) * g1**2 + sg * g2
            if self.potential_kind == "backbone":                # ＋ softplus(κ₁)·s
                c1 = F.softplus(self.kappa1)
                k, k1 = k + c1 * s, k1 + c1
        return 0.5 * s * k, q * (k + s * k1), k + 5 * s * k1 + 2 * s**2 * k2

    @property
    def _analytic(self):
        return self.n_dof == 1 and self.use_jet

    def force(self, q):
        """−∇V(q)。学習中は二階微分まで追えるように create_graph=True."""
        if self._analytic:
            return -self._jet(q)[1]
        with torch.enable_grad():
            q = q if q.requires_grad else q.detach().requires_grad_(True)
            V = self.potential(q).sum()
            (g,) = torch.autograd.grad(V, q, create_graph=self.training)
        return -g

    def _grad_and_curv(self, q):
        """∇V(q) と，ヘッセ行列の対角 diag ∇²V(q)（ニュートン法のヤコビアンの近似に使う）."""
        if self._analytic:
            _, g, h = self._jet(q)
            return g, h
        with torch.enable_grad():
            q = q if q.requires_grad else q.detach().requires_grad_(True)
            V = self.potential(q).sum()
            (g,) = torch.autograd.grad(V, q, create_graph=True)
            h = torch.stack([torch.autograd.grad(g[:, i].sum(), q, create_graph=self.training)[0][:, i]
                             for i in range(self.n_dof)], 1)
        return (g if self.training else g.detach()), (h if self.training else h.detach())

    def discrete_gradient(self, q0, q1, eps=1e-8):
        """Gonzalez の中点の離散勾配：∇̄V·(q1 − q0) = V(q1) − V(q0) を厳密に満たす."""
        m, dq = (q0 + q1) / 2, q1 - q0
        g = -self.force(m)
        err = (self.potential(q1) - self.potential(q0)) - (g * dq).sum(1, keepdim=True)
        return g + err * dq / ((dq**2).sum(1, keepdim=True) + eps)

    def _dg_step(self, q, p, dt):
        """離散勾配法の 1 刻み。R(q') = q' − q − Δt·p + (Δt²/2)·∇̄V(q, q') = 0 をニュートン法で解く.
        ヤコビアンは 1 + (Δt²/4)·V''(中点) で近似（1 自由度なら中点の離散勾配の微分の主要項）。"""
        q1 = q + dt * p
        if self._analytic:                                       # 中点の (V', V'') と V(q1) を 1 回ずつで済ませる
            V0 = self._jet(q)[0]
            for _ in range(self.dg_iters):
                m, dq = (q + q1) / 2, q1 - q
                _, g, h = self._jet(m)
                dgr = g + ((self._jet(q1)[0] - V0) - g * dq) * dq / (dq**2 + 1e-8)
                q1 = q1 - (q1 - q - dt * p + dt**2 / 2 * dgr) / torch.clamp(1 + dt**2 / 4 * h, min=0.25)
            return q1, p - dt * self.discrete_gradient(q, q1)
        for _ in range(self.dg_iters):
            R = q1 - q - dt * p + dt**2 / 2 * self.discrete_gradient(q, q1)
            _, h = self._grad_and_curv((q + q1) / 2)
            J = torch.clamp(1 + dt**2 / 4 * h, min=0.25)
            q1 = q1 - R / J
        p1 = p - dt * self.discrete_gradient(q, q1)
        return q1, p1

    def damping_rate(self, q, p, u):
        rate = torch.exp(-self.log_tau).expand_as(p)
        if self.f is None:
            return rate
        z = torch.cat([q, p, u], 1) if self.damping == "input" else torch.cat([q, p], 1)
        return rate + F.softplus(self.f(z))                      # f ≥ 0

    # --- 1 ステップ（Strang 分割） ---
    def step(self, x, u):
        n, dt = self.n_dof, self.dt
        q, p = x[:, :n], x[:, n:]
        d = self.damping_rate(q, p, u)                           # 部分の始めの値で固定（LTC の fused solver と同じ）
        Bu = self.B(u)
        p = p / (1 + dt / 2 * d)                                 # 減衰½（陰的，必ずエネルギーを減らす）
        p = p + dt / 2 * Bu                                      # 入力½
        if self.conservative == "verlet":
            h = dt / self.substeps
            for _ in range(self.substeps):
                p = p + h / 2 * self.force(q); q = q + h * p; p = p + h / 2 * self.force(q)
        elif self.conservative == "dg":
            q, p = self._dg_step(q, p, dt)
        else:
            raise NotImplementedError(self.conservative)
        p = p + dt / 2 * Bu                                      # 入力½
        d = self.damping_rate(q, p, u)
        p = p / (1 + dt / 2 * d)                                 # 減衰½
        return torch.cat([q, p], 1)

    def output(self, x, u=None):
        n = self.n_dof
        if self.output_kind == "collocated":
            y = x[:, n:] @ self.B.weight                             # Bᵀ p
        elif self.output_kind == "linear":
            y = self.lin_h(x)
        else:
            y = self.lin_h(x) + self.nl_h(x)
        return y + self.D(u) if self.D is not None else y

    def energy(self, x):
        n = self.n_dof
        return 0.5 * (x[:, n:]**2).sum(1, keepdim=True) + self.potential(x[:, :n])


class PHNN(nn.Module):
    """比較用：一般の port-Hamiltonian NN（Moradi ら 2023・2025 の OE-pHNN の形）.

    ẋ = (J(x) − R(x))·∇H(x) + G(x)·u
      H(x) = ½ softplus(c)|x|² + MLP_H(x)（下に有界にするため 2 次の項を足す），J = B(x) − B(x)ᵀ，R = A(x)·A(x)ᵀ，
      B・A・G は MLP の出力を行列に並べたもの
    離散化：標本の間で u を一定とし，刻み dt の RK4（構造の保証は連続時間だけ）
    出力：output="collocated" なら y = G(x)ᵀ∇H(x)（2025 の形，受動的な写像に限られる），"general" なら y = C·x + MLP_h(x)（2023 の形）
    """

    def __init__(self, n_u: int, n_y: int, n_x: int = 2, width: int = 16, dt: float = 0.1,
                 output: str = "general", feedthrough: bool = False, input_interp: str = "zoh") -> None:
        super().__init__()
        self.n_x, self.n_u, self.dt, self.output_kind = n_x, n_u, dt, output
        self.uses_next_input = input_interp == "linear"          # RK4 の段で u を u_k と u_{k+1} の線形補間にする
        self.H = mlp(n_x, width, 1)
        self.c = nn.Parameter(torch.tensor(0.5))
        self.Bj = mlp(n_x, width, n_x * n_x)
        self.A = mlp(n_x, width, n_x * n_x)
        self.G = mlp(n_x, width, n_x * n_u)
        self.D = nn.Linear(n_u, n_y, bias=False) if feedthrough else None
        if output == "general":
            self.lin_h = nn.Linear(n_x, n_y, bias=False)
            self.nl_h = mlp(n_x, width, n_y)

    def hamiltonian(self, x):
        return 0.5 * F.softplus(self.c) * (x**2).sum(1, keepdim=True) + self.H(x)

    def grad_H(self, x):
        if not _has_storage(x):                                  # E66：vmap の中は torch.func.grad（同じ ∂H/∂x。外の逆伝播にもつながる）
            return torch.func.grad(lambda z: self.hamiltonian(z).sum())(x)
        with torch.enable_grad():
            x = x if x.requires_grad else x.detach().requires_grad_(True)
            (g,) = torch.autograd.grad(self.hamiltonian(x).sum(), x, create_graph=self.training)
        return g

    def _mats(self, x):
        n = self.n_x
        Bm = self.Bj(x).view(-1, n, n); Am = self.A(x).view(-1, n, n)
        return Bm - Bm.transpose(1, 2), Am @ Am.transpose(1, 2), self.G(x).view(-1, n, self.n_u)

    def vf(self, x, u):
        J, R, G = self._mats(x)
        g = self.grad_H(x)
        return ((J - R) @ g.unsqueeze(-1) + G @ u.unsqueeze(-1)).squeeze(-1)

    def step(self, x, u, u_next=None):
        h = self.dt
        um, u1 = (u, u) if u_next is None or not self.uses_next_input else ((u + u_next) / 2, u_next)
        k1 = self.vf(x, u); k2 = self.vf(x + h / 2 * k1, um); k3 = self.vf(x + h / 2 * k2, um); k4 = self.vf(x + h * k3, u1)
        return x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

    def output(self, x, u=None):
        if self.output_kind == "collocated":
            _, _, G = self._mats(x)
            y = (G.transpose(1, 2) @ self.grad_H(x).unsqueeze(-1)).squeeze(-1)
        else:
            y = self.lin_h(x) + self.nl_h(x)
        return y + self.D(u) if self.D is not None else y

    def energy(self, x):
        return self.hamiltonian(x)


def _path_bias(softplus_arg: float, g_max: float | None) -> float:
    """relax="path" の初期のバイアス b：g_max·sigmoid(b) = softplus(softplus_arg)（relax="input" の初期の κ と同じ値）."""
    if g_max is None or not g_max > 0:
        raise ValueError(f'relax="path" には g_max > 0 が要る（{g_max}）')
    r = float(np.log1p(np.exp(softplus_arg))) / float(g_max)
    if not r < 1:
        raise ValueError(f"g_max = {g_max} は初期値 {r * float(g_max):.3g} より小さい")
    return float(np.log(r / (1 - r)))


class PHHyst(PHSplit):
    """提案（案 1）：PHSplit（1 自由度）に，受動的な Duhem 型の内部変数（ヒステリシス＋LTC 型の緩和）を m 個足す.

    状態 x = (q, p, z_1..z_m)。z_j は振動子にかかるヒステリシスの力。
      エネルギー：H = ½p² + V(q) + Σ_j S_j(z_j)
      振動子：q̇ = p，ṗ = −V'(q) − Σ_j z_j − d·p + B·u
      内部変数：dz_j = φ_j(z, σ_j)·dq − κ_j·z_j·dt，σ_j = sgn(z_j·dq)（+ は負荷＝|z| が増える向き，− は除荷）
        φ_j(z, +) = φ_ref,j(z_j)·a_L,j(z)，φ_j(z, −) = φ_ref,j(z_j)·a_U,j(z)
        hyst="passive"：a_L ∈ (0, 1)，a_U ≥ 1（「負荷 ≤ 基準 ≤ 除荷」の順序。どのパラメータでも受動的）
        hyst="free"   ：a_L, a_U > 0 で順序の制約なし（同じ形で受動性の保証なし。HyPeRNN などに相当する対照）
      蓄積関数：S_j(z) = ∫₀^|z| s/φ_ref,j(s) ds。1/φ_ref = ρ(z) を
        storage="nonquad"：ρ(z) = w₀ + Σ_i w_i/r_i + Σ_i v_i (1 − 1/r_i)，r_i = √(1 + z²/ℓ_i²)，w, v ≥ 0
                           （ρ > 0。w は |z| とともに基準の傾きが増える形，v は減る形。S も割線の傾きも式で書ける）
        storage="quad"   ：ρ = w₀（φ_ref が一定，S = ½w₀z²。2 次の蓄積関数の対照）
      κ_j ≥ 0：relax="none" なら 0（純粋なヒステリシス），"input" なら softplus(MLP(q, p, u))（入力で変わる時定数），
        "path" なら |p|·g(q, p, u)，g = g_max·sigmoid(MLP(q, p, u))（静止（p = 0）で 0 になる緩和。g_max は学習しない定数。
        緩和だけの縮みは 1 刻みで 1/(1 + (h/2)|p|g) ≥ exp(−g_max (h/2)|p|) なので，経路の長さで下から押さえられる）
    離散化（1 標本を substeps 個に分け，入力は u_k と u_{k+1} の線形補間＝各小刻みの両端の値）：
      減衰½ → 緩和½ → 入力½ → 中核 → 入力½ → 緩和½ → 減衰½
      中核：q が q → q' と動く間の z の経路を中点法（n_path 刻み）で解き，割線の力 f̄ = (ΔS + D)/Δq を返す
        （D = Σ z(1 − a)·dq ≥ 0。経路の近似によらず ΔS ≤ f̄·Δq が厳密）
        conservative="dg"：q' = q + h(p + p')/2，p' = p − h(∇̄V + f̄) をニュートン法で解く → ΔK + ΔV + ΔS = −D ≤ 0
        conservative="verlet"：p½ = p − h/2(V'(q) + Σz)，q' = q + h p½，p' = p½ − h/2(V'(q') + f̄)（保証なし）
    出力：output="position" なら y = Bᵀq + b（入力と対の変位。(u, ẏ) について受動的で，他の系とつなげる），
      "linear"・"general" は PHSplit と同じ
    入力：先頭の force_inputs 個（既定はすべて）が力 B·u として働く。残り（可変ダンパの指令など）は減衰 d・緩和 κ の
      MLP の入力にだけ入る（散逸だけを変えるので，どんな指令の系列でも受動的）
    """

    def __init__(self, n_u: int, n_y: int, n_hyst: int = 1, width: int = 16, dt: float = 0.3,
                 damping: str = "input", output: str = "position", conservative: str = "dg",
                 potential: str = "stiffness_pos", substeps: int = 4, input_interp: str = "linear", dg_iters: int = 2,
                 hyst: str = "passive", storage: str = "nonquad", relax: str = "none", n_path: int = 2,
                 n_basis: int = 3, feedthrough: bool = False, damp_init: float = 0.1, force_inputs: int | None = None,
                 dv64: bool = False, energy_fix: bool = False, sym: bool = False, input_bias: bool = False,
                 ref_init: str = "unit", g_max: float | None = None, input_mode: str = "split",
                 switch: str = "step", switch_eps: float = 0.01) -> None:
        super().__init__(n_u, n_y, n_dof=1, width=width, dt=dt, damping=damping,
                         output=output if output != "position" else "none", conservative=conservative,
                         potential=potential, substeps=substeps, dg_iters=dg_iters, feedthrough=feedthrough)
        if damp_init is not None:                                # 減衰の小さい系から始める（PHSplit の初期値 d ≈ 1.7 は過減衰で，
            with torch.no_grad():                                # 減衰比 1% 程度の系まで下げるのに数千回の更新がかかった）
                self.log_tau.fill_(-float(np.log(damp_init / 2)))
                if self.f is not None:
                    self.f[-1].bias.fill_(float(np.log(np.expm1(damp_init / 2))))
        self.output_kind = output
        self.dv64 = dv64 and potential == "stiffness_pos"
        self.sym = sym
        self.energy_fix = energy_fix                                 # 離散勾配型の |p'| をエネルギーの式で決める（反復の打ち切りによらず厳密に受動的）
        self.n_force = n_u if force_inputs is None else force_inputs   # 先頭 n_force 個の入力だけが力として働く。残り（指令など）は
        if self.n_force != n_u:                                      # 減衰・緩和の速さを通してだけ効く（散逸だけを変えるので受動性を保つ）
            self.B = nn.Linear(self.n_force, 1, bias=False)          # （全部が力なら作り直さない：初期値の乱数の並びを E11 と同じに保つ）
        self.m, self.n_x = n_hyst, 2 + n_hyst
        # 入力の一定の偏り（力の次元）。EMPS の指令電圧には摩擦・ケーブルなどによる偏りがある。一定の外力なので受動性は保つ
        self.f0 = nn.Parameter(torch.zeros(1)) if input_bias else None
        self.hyst, self.storage, self.relax, self.n_path = hyst, storage, relax, n_path
        self._set_switch(switch, switch_eps)
        # 標本の間の入力：linear は u_k と u_{k+1} の直線，quadratic は u_{k−1}, u_k, u_{k+1} を通る 2 次式（u_{k−1} を状態の最後に
        # 持ち回る）。Bouc–Wen のベンチマークの入力は帯域制限の補間で作られていて，真の式でも直線なら 7.3 µm，2 次なら 2.1 µm の
        # 誤差が残る（scripts/test_phys.py）。どちらでも，供給は補間した入力がする仕事なので受動性の証明は変わらない
        assert input_interp in ("linear", "quadratic", "zoh"), input_interp
        self.interp = input_interp
        self.uses_next_input = input_interp in ("linear", "quadratic")
        if input_interp == "quadratic":
            self.n_x = 2 + n_hyst + n_u
        # 入力の力の入れ方（E59，11-19）。
        #   "split"   ：中核の前後で半分ずつ運動量に足す（今までの形。供給は 力 × 半ステップの速度で，標本の組の関数にならない）
        #   "core"    ：中核の式に入れる。q' = q + h(p + p')/2，p' = p − h(∇̄V + f̄ − Bu)。energy_fix は入力の仕事も含めて
        #               p'² = p² − 2(ΔV + f̄Δq − Bu·Δq) とする。中核のエネルギーはちょうど Bu·Δq − D だけ変わる。q が動くのは中核だけ
        #               なので，供給は Σ Bu·Δq（小刻みの力 × その小刻みの変位）。Bu は補間した入力の小刻みの両端の平均
        #   "core_mid"：core と同じで，Bu を標本の中で一定の B·(u_k + u_{k+1})/2 にする。供給は ½(u_k + u_{k+1})·B(q_{k+1} − q_k)
        #               ＝標本の値の台形の仕事になり，標本の組 (u, y) について受動的（output="position"，y = Bᵀq + 定数）
        # 減衰と緩和の率が見る入力は，どれでも補間した値のまま（符号は入力によらないので保証に効かない）
        assert input_mode in ("split", "core", "core_mid"), input_mode
        assert input_mode == "split" or conservative == "dg", "入力を中核に入れるのは離散勾配型だけ"
        self.input_mode = input_mode
        if output == "position":
            self.y_bias = nn.Parameter(torch.zeros(n_y))
        if n_hyst > 0:
            m, K = n_hyst, (n_basis if storage == "nonquad" else 0)
            self.g_a = mlp(m, width, 2 * m)                      # a_L, a_U（z の関数）
            # ρ(0) = w₀ + Σ w_i ≈ 1（φ_ref(0) ≈ 1）から始める
            # ref_init="inv_m"：ρ のすべての係数を m 倍にして φ_ref を 1/m 倍から始める（内部変数の力の和の初めの硬さを m によらず
            # 1 個のときと同じにする。10-22：Maxwell-slip で m = 3・6 を既定の初期値で始めると，初めの系が m 倍硬く，出力がほぼ動かない
            # まま学習が止まった）。"unit" は今までどおり（m = 1 ではどちらも同じ）
            assert ref_init in ("unit", "inv_m"), ref_init
            sc = float(m) if ref_init == "inv_m" else 1.0
            isp = (lambda x: x) if sc == 1.0 else (lambda x: float(np.log(np.expm1(sc * np.log1p(np.exp(x))))))   # softplus⁻¹(sc · softplus(x))
            self.rho_w0 = nn.Parameter(torch.full((m,), isp(-1.0 if K else 0.55)))
            if K:
                self.rho_w = nn.Parameter(torch.full((m, K), isp(-1.0)))
                self.rho_v = nn.Parameter(torch.full((m, K), isp(-3.0)))
                self.log_ell = nn.Parameter(torch.log(torch.logspace(-0.3, 0.9, K)).repeat(m, 1))  # ℓ ≈ 0.5, 1.4, 7.9
            if relax in ("input", "path"):
                self.kap = mlp(2 + n_u, width, m)
                with torch.no_grad():
                    self.kap[-1].bias.fill_(-4.0 if relax == "input" else _path_bias(-4.0, g_max))   # κ ≈ 0.02 から（ほぼ純粋なヒステリシス）
                self.g_max = float(g_max) if relax == "path" else None
            elif relax != "none":
                raise ValueError(relax)

    # --- 内部変数の部品 ---
    def _rho_parts(self):
        w0 = F.softplus(self.rho_w0)
        if self.storage != "nonquad":
            return w0, None, None, None
        return w0, F.softplus(self.rho_w), F.softplus(self.rho_v), torch.exp(self.log_ell)

    def phi_ref(self, z):
        """基準の傾き φ_ref(z) = 1/ρ(z) > 0（形 (B, m)）."""
        w0, w, v, ell = self._rho_parts()
        if w is None:
            return (1 / w0).expand_as(z)
        inv_r = 1 / torch.sqrt(1 + (z.unsqueeze(-1) / ell)**2)  # (B, m, K)
        return 1 / (w0 + (w * inv_r).sum(-1) + (v * (1 - inv_r)).sum(-1))

    def storage_fn(self, z):
        """S(z) = ½w₀z² + Σ w ℓ²(r − 1) + Σ v(½z² − ℓ²(r − 1))，ℓ²(r − 1) = z²/(r + 1)（形 (B, m)）."""
        w0, w, v, ell = self._rho_parts()
        S = 0.5 * w0 * z**2
        if w is None:
            return S
        z2 = z.unsqueeze(-1)**2
        t = z2 / (torch.sqrt(1 + z2 / ell**2) + 1)               # ℓ²(r − 1)
        return S + (w * t).sum(-1) + (v * (0.5 * z2 - t)).sum(-1)

    def storage_dd(self, z0, z1):
        """S の割線の傾き (S(z1) − S(z0))/(z1 − z0) を，引き算の桁落ちなしに式で（z1 = z0 なら S'(z0)）."""
        w0, w, v, ell = self._rho_parts()
        sz = z0 + z1
        dd = 0.5 * w0 * sz
        if w is None:
            return dd
        r0 = torch.sqrt(1 + (z0.unsqueeze(-1) / ell)**2); r1 = torch.sqrt(1 + (z1.unsqueeze(-1) / ell)**2)
        c = sz.unsqueeze(-1) / (r0 + r1)
        return dd + (w * c).sum(-1) + (v * (0.5 * sz.unsqueeze(-1) - c)).sum(-1)

    def _a(self, z):
        g = self.g_a(z.abs() if self.sym else z); m = self.m    # sym：a を |z| の関数に（対称なヒステリシス。範囲の外で非対称になって
                                                                 # ラチェットのように片側へ流れるのを防ぐ）
        if self.hyst == "passive":
            return torch.sigmoid(g[:, :m] + 2.0), 1 + F.softplus(g[:, m:] - 2.0)    # a_L ∈ (0, 1)，a_U ≥ 1（初期値は約 0.88, 1.13）
        if self.hyst == "free":
            return F.softplus(g[:, :m] + 0.344), F.softplus(g[:, m:] + 0.740)      # 同じ初期値で順序の制約なし
        if self.hyst == "passive_z":
            # 順序は保ったまま，z = 0 で負荷と除荷の傾きが一致する形（Bouc–Wen・Dahl と同じ）。差は |z| に比例して開く：
            #   a_L = 1/(1 + |z|·softplus(g_L − 2))，a_U = 1 + |z|·softplus(g_U − 2)（|z| = 1 で初期値は約 0.89, 1.13）
            # passive の sigmoid・softplus では a_L = a_U = 1 に近づくのに飽和が要り，学習した版は z ≈ 0 でも 1 割の差が残った
            # （順序なしの free は z の小さい所で a_L ≈ a_U にしていた。10-19 の診断）
            az = z.abs()
            return 1 / (1 + az * F.softplus(g[:, :m] - 2.0)), 1 + az * F.softplus(g[:, m:] - 2.0)
        raise ValueError(self.hyst)

    def _set_switch(self, switch, switch_eps):
        """負荷と除荷の切り替え方.
          "step"（既定）：a = a_L（z·dq ≥ 0），a_U（z·dq < 0）。
          "sq"：成分ごとに ρ_j = z_j²/(z_j² + ε²) として a = 1 − (1 − a_L)ρ（z·dq ≥ 0），1 + (a_U − 1)ρ（z·dq < 0）。
            z = 0 で負荷も除荷も a = 1（傾きも 0）なので，切り替えの前後で a が C¹ につながる。0 < a_L ≤ 1 ≤ a_U なら
            0 < 1 − (1 − a_L)ρ ≤ 1 ≤ 1 + (a_U − 1)ρ で順序は保たれ（z = 0 で等号），経路の散逸の各項 z(1 − a)·dq ≥ 0 も保つ。"""
        assert switch in ("step", "sq"), switch
        assert switch_eps > 0, switch_eps
        self.switch, self.switch_eps = switch, float(switch_eps)

    def _phi(self, z, dq):
        """σ = sgn(z·dq) で負荷・除荷を選び，(φ, a) を返す（z·dq = 0 は負荷）."""
        aL, aU = self._a(z)
        if getattr(self, "switch", "step") == "sq":
            ramp = z**2 / (z**2 + self.switch_eps**2)
            a = torch.where(z * dq >= 0, 1 - (1 - aL) * ramp, 1 + (aU - 1) * ramp)
            return self.phi_ref(z) * a, a
        a = torch.where(z * dq >= 0, aL, aU)
        return self.phi_ref(z) * a, a

    def hyst_path(self, z, dq):
        """q が dq だけ単調に動く間の z の経路（中点法，n_path 刻み）.
        返り値：z'，slope = (z' − z)/dq，dD = D/dq（D = Σ z(1 − a)·dq ≥ 0。passive なら各項が非負）."""
        n = self.n_path
        h = dq / n
        slope, dD = 0.0, 0.0
        for _ in range(n):
            f1, a1 = self._phi(z, h)
            zm = z + 0.5 * h * f1
            f2, a2 = self._phi(zm, h)
            dD = dD + 0.5 * (z * (1 - a1) + zm * (1 - a2)) / n
            slope = slope + f2 / n
            z = z + h * f2
        return z, slope, dD

    def hyst_force(self, z, dq):
        """割線の力 f̄ = (ΔS + D)/Δq（Σ_j）と z'，Σ slope を返す。Δq → 0 で Σz に近づく."""
        z1, slope, dD = self.hyst_path(z, dq)
        fb = (self.storage_dd(z, z1) * slope + dD).sum(1, keepdim=True)
        return fb, z1, slope.sum(1, keepdim=True)

    def relax_rate(self, q, p, u):
        if self.relax == "path":
            return p.abs() * self.g_max * torch.sigmoid(self.kap(torch.cat([q, p, u], 1)))
        return F.softplus(self.kap(torch.cat([q, p, u], 1)))

    # --- 中核 ---
    def _V64(self, q):
        """V(q) を float64 で計算する（stiffness_pos のみ）。V(q') − V(q) の桁落ちを避けるため."""
        a = (q.double())**2; s = a
        for mod in self.k:
            a = F.linear(a, mod.weight.double(), mod.bias.double()) if isinstance(mod, nn.Linear) else F.softplus(a)
        return 0.5 * s * F.softplus(self.kappa.double() + a)

    def _dV(self, q, q1, V0):
        """V(q1) − V(q)。dv64 なら float64 で（離散勾配の桁落ちで学習が遅れた）。返り値は dv64 なら float64."""
        if self.dv64 and q.dtype != torch.float64:
            return self._V64(q1) - self._V64(q)
        return self._jet(q1)[0] - V0

    def _dgV(self, q, q1, V0, g_m, dV=None):
        dq = q1 - q
        dV = self._dV(q, q1, V0) if dV is None else dV
        if dV.dtype != q.dtype:                                  # float64 の差で補正し，元の精度に戻す
            d64 = dq.double()
            r = (dV - g_m.double() * d64) * d64 / (d64**2 + 1e-20)   # 1e-20 は float32 でも表せる
            r = torch.where(torch.isfinite(r), r, torch.zeros_like(r))   # （1e-300 は serverA の torch 2.1 の compile で NaN）
            return g_m + r.to(q.dtype)
        return g_m + (dV - g_m * dq) * dq / (dq**2 + 1e-12)

    def _core(self, q, p, z, h, Bu=None):
        """Bu：中核の式に入れる入力の力（input_mode が core・core_mid のとき。None なら入れない）."""
        V0, g0, _ = self._jet(q)
        sz = z.sum(1, keepdim=True) if self.m else 0.0
        if Bu is not None:
            sz = sz - Bu                                         # 予測子：内部の力から入力の力を引く
        if self.conservative == "verlet":
            ph = p - h / 2 * (g0 + sz)
            q1 = q + h * ph
            fb, z1, _ = self.hyst_force(z, q1 - q) if self.m else (0.0, z, 0.0)
            return q1, ph - h / 2 * (self._jet(q1)[1] + fb), z1
        q1 = q + h * p - h**2 / 2 * (g0 + sz)                    # 予測子（Verlet の位置）
        for _ in range(self.dg_iters):
            _, g_m, h_m = self._jet((q + q1) / 2)
            fb, _, sl = self.hyst_force(z, q1 - q) if self.m else (0.0, z, 0.0)
            R = q1 - q - h * p + h**2 / 2 * (self._dgV(q, q1, V0, g_m) + (fb if Bu is None else fb - Bu))
            q1 = q1 - R / torch.clamp(1 + h**2 / 4 * (h_m + sl), min=0.25)
        _, g_m, _ = self._jet((q + q1) / 2)
        fb, z1, _ = self.hyst_force(z, q1 - q) if self.m else (0.0, z, 0.0)
        dV_fin = self._dV(q, q1, V0)                             # 最後の V の差は 1 回だけ計算して，離散勾配と energy_fix で共有
        fe = fb if Bu is None else fb - Bu                       # 中核で運動量にかかる力（ポテンシャルの分を除く）
        p1 = p - h * (self._dgV(q, q1, V0, g_m, dV_fin) + fe)
        if self.energy_fix:
            # |p'| を厳密なエネルギーの式 p'² = p² − 2(ΔV + W_e)（W_e = f̄·Δq = ΔS + D）から決める。ニュートン法が収束して
            # いれば p − h(∇̄V + f̄) と同じ大きさ。足りなければ（反復が大きく外れた）その小刻みの動きを捨てる（E は変わらない）。
            # これで反復の回数・刻みによらず ΔK + ΔV + ΔS ≤ 0 が厳密に成り立つ
            dq = q1 - q
            rhs = p**2 - 2 * (dV_fin.to(q.dtype) + fe * dq)
            # 被開平数が下限 1e-30 未満なら捨てる（数値安定化のため。以前は前向きの計算でも 1e-30 に切り上げていて，
            # [0, 1e-30) だけ定理の写像と違った（エネルギーを最大 5e-31 増やしうる）。学習済みの 13 本の評価では一度も起きていない）。
            # 下限は平方根の勾配を有限にするためだけに使い，捨てない小刻みでは切り上げは効かない
            ok = rhs >= 1e-30
            p_fix = torch.sign(p1) * torch.sqrt(torch.clamp(rhs, min=1e-30))
            p1 = torch.where(ok, p_fix, p); q1 = torch.where(ok, q1, q); z1 = torch.where(ok, z1, z) if self.m else z1
        return q1, p1, z1

    def _force_in(self, u):
        Bu = self.B(u[:, :self.n_force])
        return Bu + self.f0 if self.f0 is not None else Bu

    # --- 1 標本（substeps 個の Strang 分割）---
    def _u_at(self, x, u, un):
        """標本の間の入力 u(τ)（τ ∈ [0, 1]）を返す関数."""
        if self.interp == "quadratic":
            up = x[:, 2 + self.m:]                               # u_{k−1}
            d1, d2 = (un - up) / 2, (un - 2 * u + up) / 2
            return lambda t: u + t * d1 + t * t * d2
        return lambda t: u + (un - u) * t

    def step(self, x, u, u_next=None, return_supply=False):
        q, p, z = x[:, :1], x[:, 1:2], x[:, 2:2 + self.m]
        un = u_next if (u_next is not None and self.uses_next_input) else u
        uf = self._u_at(x, u, un)
        n = self.substeps; h = self.dt / n
        supply = torch.zeros_like(q)
        for i in range(n):
            ua, ub = uf(i / n), uf((i + 1) / n)
            p = p / (1 + h / 2 * self.damping_rate(q, p, ua))
            if self.m and self.relax != "none":
                z = z / (1 + h / 2 * self.relax_rate(q, p, ua))
            if self.input_mode == "split":
                Bu = self._force_in(ua); p1 = p + h / 2 * Bu; supply = supply + h / 2 * Bu * (p + p1) / 2; p = p1
                q, p, z = self._core(q, p, z, h)
                Bu = self._force_in(ub); p1 = p + h / 2 * Bu; supply = supply + h / 2 * Bu * (p + p1) / 2; p = p1
            else:
                Bu = self._force_in((u + un) / 2 if self.input_mode == "core_mid" else (ua + ub) / 2)
                q0 = q
                q, p, z = self._core(q, p, z, h, Bu)
                supply = supply + Bu * (q - q0)
            if self.m and self.relax != "none":
                z = z / (1 + h / 2 * self.relax_rate(q, p, ub))
            p = p / (1 + h / 2 * self.damping_rate(q, p, ub))
        x1 = torch.cat([q, p, z] + ([u] if self.interp == "quadratic" else []), 1)
        return (x1, supply) if return_supply else x1

    def output(self, x, u=None):
        if self.output_kind == "position":
            y = x[:, :1] @ self.B.weight[:, :self.y_bias.shape[0]] + self.y_bias   # Bᵀq（力の入力と対の変位）
            return y + self.D(u) if self.D is not None else y
        return super().output(x[:, :2], u)

    def energy(self, x):
        E = 0.5 * x[:, 1:2]**2 + self._jet(x[:, :1])[0]
        return E + self.storage_fn(x[:, 2:2 + self.m]).sum(1, keepdim=True) if self.m else E


class PHModal(PHHyst):
    """多自由度の構造（F-16 など）：線形のモード n 個に，接合部の変位 δ = wᵀq に働く受動的な Duhem 型の内部変数を m 個足す.

    状態 x = (q_1..q_n, p_1..p_n, z_1..z_m)。q はモードの座標（質量で正規化），時間の単位は 1 標本（dt = 1）。
      エネルギー：H = ½|p|² + ½ Σ ω_i² q_i² + Σ_j S_j(z_j)
      運動：q̇ = p，ṗ = −Ω² q − 2ζΩ p − w Σ_j z_j + b·u
      内部変数：dz_j = φ_j(z, σ_j)·dδ（PHHyst と同じ。sym・passive・nonquad などもそのまま）
    離散化：減衰½（p_i ← p_i·exp(−ζ_i ω_i h)，線形のモードの減衰は厳密）→ 入力½ → Verlet（δ の経路で割線の力）→ 入力½ → 減衰½
    出力（加速度）：y = cᵀ q̈ + d·u + y_bias，q̈ = −Ω² q − 2ζΩ p − w Σz + b u。collocated なら c = b（加振点の加速度）
    初期値：modal_init（scripts/fit_modal_f16.py の結果の JSON）があれば，ω, ζ, b = √r, d をそこから取る
    """

    def __init__(self, n_u, n_y, n_modes=6, n_hyst=1, width=16, dt=1.0, substeps=2, input_interp="linear",
                 hyst="passive", storage="nonquad", n_path=1, n_basis=3, sym=True, collocated=True,
                 modal_init=None, w_init=0.01, seed_w=0, **kw):
        assert input_interp != "quadratic", "PHModal の step は u_{k−1} を持ち回らない"
        super().__init__(n_u, n_y, n_hyst=n_hyst, width=width, dt=dt, damping="const", output="position",
                         conservative="verlet", potential="none", substeps=substeps, input_interp=input_interp,
                         hyst=hyst, storage=storage, n_path=n_path, n_basis=n_basis, sym=sym, **kw)
        n = n_modes
        self.n_modes, self.n_x, self.collocated = n, 2 * n + n_hyst, collocated
        om = np.geomspace(2 * np.pi * 3 / 400, 2 * np.pi * 14 / 400, n); ze = np.full(n, 0.01)
        b = np.full(n, 0.05); d = 0.0
        if modal_init:
            mi = json.loads(Path(modal_init).read_text())
            k = min(n, len(mi["omega_per_sample"]))
            om[:k], ze[:k] = mi["omega_per_sample"][:k], mi["zeta"][:k]
            b[:k] = np.sqrt(mi["r_norm"][:k]); d = mi["d_norm"]
        self.log_om = nn.Parameter(torch.tensor(np.log(om), dtype=torch.float32))
        self.log_ze = nn.Parameter(torch.tensor(np.log(ze), dtype=torch.float32))
        self.b_vec = nn.Parameter(torch.tensor(b, dtype=torch.float32))
        self.c_vec = None if collocated else nn.Parameter(torch.tensor(b, dtype=torch.float32))
        self.d_ft = nn.Parameter(torch.tensor([d], dtype=torch.float32))
        g = torch.Generator().manual_seed(seed_w)
        self.w_j = nn.Parameter(w_init * torch.randn(n, generator=g)) if n_hyst else None

    def _modal(self):
        return torch.exp(self.log_om), torch.exp(self.log_ze)

    def _acc(self, q, p, z, f):
        om, ze = self._modal()
        a = -om**2 * q - 2 * ze * om * p + self.b_vec * f
        if self.m:
            a = a - self.w_j * z.sum(1, keepdim=True)
        return a

    def step(self, x, u, u_next=None, return_supply=False):
        n = self.n_modes
        q, p, z = x[:, :n], x[:, n:2 * n], x[:, 2 * n:]
        un = u_next if (u_next is not None and self.uses_next_input) else u
        S = self.substeps; h = self.dt / S
        om, ze = self._modal(); dec = torch.exp(-ze * om * h)       # 半刻みの減衰：exp(−2ζω·h/2)
        b = self.b_vec
        for i in range(S):
            fa = (u + (un - u) * (i / S))[:, :1]; fb_in = (u + (un - u) * ((i + 1) / S))[:, :1]
            p = p * dec
            p = p + h / 2 * b * fa
            sz = z.sum(1, keepdim=True) if self.m else 0.0
            ph = p + h / 2 * (-om**2 * q - (self.w_j * sz if self.m else 0.0))
            q1 = q + h * ph
            if self.m:
                fsec, z, _ = self.hyst_force(z, (q1 - q) @ self.w_j[:, None])
                p = ph + h / 2 * (-om**2 * q1 - self.w_j * fsec)
            else:
                p = ph + h / 2 * (-om**2 * q1)
            q = q1
            p = p + h / 2 * b * fb_in
            p = p * dec
        return torch.cat([q, p, z], 1)

    def output(self, x, u=None):
        n = self.n_modes
        q, p, z = x[:, :n], x[:, n:2 * n], x[:, 2 * n:]
        f = u[:, :1]
        a = self._acc(q, p, z, f)
        c = self.b_vec if self.c_vec is None else self.c_vec
        return (a * c).sum(1, keepdim=True) + self.d_ft * f + self.y_bias

    def energy(self, x):
        n = self.n_modes
        q, p, z = x[:, :n], x[:, n:2 * n], x[:, 2 * n:]
        om, _ = self._modal()
        E = 0.5 * (p**2).sum(1, keepdim=True) + 0.5 * (om**2 * q**2).sum(1, keepdim=True)
        return E + self.storage_fn(z).sum(1, keepdim=True) if self.m else E


class HystPort(nn.Module):
    """速度を与えて力を測る向き（MR ダンパなど。振動子なし）の，受動的な Duhem 型の内部変数だけのモデル.

    入力 u = 速度（正規化），出力 y = 力（正規化）。状態 x = (q, z_1..z_m)（q は内部の変位 = 速度の和）。
    1 標本の間の速度は u_k で一定（0 次ホールド）とし，変位の増分を Δq = g·u_k（g > 0）とする。
      力：y_k = s·r·(c·Δq + Σ_j w_j f̄_j(z_k, w_j Δq) + k·(q_k + q_{k+1})/2) + F₀
        f̄_j = (ΔS_j + D_j)/(w_j Δq) は PHHyst と同じ割線の力（Δq → 0 で z_j），w_j > 0 は内部変数ごとの変位の重み，
        c ≥ 0 は粘性（damping="mlp" なら (|u|, |z|) の関数），k ≥ 0 はばね（spring=True のとき）
      内部変数：z_{k+1} = PHHyst と同じ経路（z_k, w_j Δq）。relax="input" なら続けて z ← z/(1 + κ(|u|, |z|))（κ ≥ 0）。
        relax="path" なら κ = |u|·g(|u|, |z|)，g = g_max·sigmoid(MLP)（u = 0 で 0 なので，静止した内部変数は動かない。
        緩和だけの縮みは 1 標本で 1/(1 + |u|g) ≥ exp(−g_max|u|)。物理の 0 を指すよう，速度の中心は 0 で学習する）
      s = ±1 は力と速度の向き（データで決めて固定する符号），r > 0 は出力の大きさ
    受動性：s(y_k − F₀)·Δq_k = r(cΔq² + Σ_j(ΔS_j + D_j) + ΔV) ≥ r(ΔS + ΔV)（緩和は S を減らすだけ）。よって
      Σ_k s(y_k − F₀)·u_k ≥ (r/g)(H(x_N) − H(x_0))，H = Σ_j S_j(z_j) + ½k q²。hyst="passive" ならどのパラメータでも厳密
    内部変数の部品（基準の傾き・蓄積関数・負荷と除荷・経路）は PHHyst のものをそのまま使う。
    """

    _rho_parts, phi_ref, storage_fn, storage_dd = PHHyst._rho_parts, PHHyst.phi_ref, PHHyst.storage_fn, PHHyst.storage_dd
    _a, _phi, hyst_path, hyst_force = PHHyst._a, PHHyst._phi, PHHyst.hyst_path, PHHyst.hyst_force
    _set_switch = PHHyst._set_switch

    def __init__(self, n_u: int, n_y: int, n_hyst: int = 2, width: int = 16, hyst: str = "passive",
                 storage: str = "nonquad", n_path: int = 2, n_basis: int = 3, sym: bool = True, damping: str = "mlp",
                 relax: str = "input", spring: bool = False, sign: float = 1.0, g_init: float = 0.1,
                 g_max: float | None = None, switch: str = "step", switch_eps: float = 0.01) -> None:
        super().__init__()
        assert n_u == 1 and n_y == 1
        m, K = n_hyst, (n_basis if storage == "nonquad" else 0)
        self.m, self.n_x = m, 1 + m
        self.hyst, self.storage, self.n_path, self.sym = hyst, storage, n_path, sym
        self.damping, self.relax, self.sign = damping, relax, float(sign)
        self._set_switch(switch, switch_eps)                     # 負荷と除荷の切り替え方（PHHyst._set_switch。既定 "step" は今までと同じ）
        self.uses_next_input = False
        # PHHyst と同じ名前・同じ初期値の内部変数の部品
        self.g_a = mlp(m, width, 2 * m)
        self.rho_w0 = nn.Parameter(torch.full((m,), -1.0 if K else 0.55))
        if K:
            self.rho_w = nn.Parameter(torch.full((m, K), -1.0))
            self.rho_v = nn.Parameter(torch.full((m, K), -3.0))
            self.log_ell = nn.Parameter(torch.log(torch.logspace(-0.3, 0.9, K)).repeat(m, 1))
        self.log_g = nn.Parameter(torch.tensor([float(np.log(g_init))]))
        self.log_r = nn.Parameter(torch.zeros(1))
        # 内部変数ごとの変位の重み（> 0）。初期値をずらして，同じ形のまま対称に学習が進むのを避ける
        self.log_w = nn.Parameter(torch.linspace(0.0, -1.0, m)) if m > 1 else None
        self.y0 = nn.Parameter(torch.zeros(1))
        self.c_raw = nn.Parameter(torch.tensor([-2.0]))
        self.c_net = mlp(1 + m, width, 1, layers=1) if damping == "mlp" else None
        if self.c_net is not None:
            with torch.no_grad():
                self.c_net[-1].weight.zero_(); self.c_net[-1].bias.zero_()
        self.k_raw = nn.Parameter(torch.tensor([-4.0])) if spring else None
        if relax in ("input", "path"):
            self.kap = mlp(1 + m, width, m, layers=1)
            with torch.no_grad():
                self.kap[-1].weight.zero_()                              # κ ≈ 0.007 から（ほぼ純粋なヒステリシス）
                self.kap[-1].bias.fill_(-5.0 if relax == "input" else _path_bias(-5.0, g_max))
            self.g_max = float(g_max) if relax == "path" else None
        elif relax == "zpath":
            # 11-06（E55 の切り分け）：κ = |u|·g(|z|)，g = g_max·sigmoid(MLP(|z|))。速さ |u| には依らない（静止で 0 になる点は "path" と同じ）。
            # MLP の幅は "path"（入力 1 + m）のパラメータ数にいちばん近い値（m = 4，width 16 なら 18：164 → 166，全体 813 → 815）
            n_path = (1 + m) * width + width + width * m + m
            kw = max(1, int(round((n_path - m) / (2 * m + 1))))
            self.kap = mlp(m, kw, m, layers=1)
            with torch.no_grad():
                self.kap[-1].weight.zero_()
                self.kap[-1].bias.fill_(_path_bias(-5.0, g_max))
            self.g_max = float(g_max)
        elif relax != "none":
            raise ValueError(relax)

    def relax_kappa(self, u, feat):
        """1 標本の緩和 κ ≥ 0。feat = (|u|, |z|)."""
        if self.relax == "path":
            return u[:, :1].abs() * self.g_max * torch.sigmoid(self.kap(feat))
        if self.relax == "zpath":
            return u[:, :1].abs() * self.g_max * torch.sigmoid(self.kap(feat[:, 1:]))
        return F.softplus(self.kap(feat))

    def _parts(self, x, u):
        """1 標本の (y_k, x_{k+1})。output と step はこれを共有する."""
        q, z = x[:, :1], x[:, 1:]
        dq = torch.exp(self.log_g) * u[:, :1]
        w = torch.exp(self.log_w) if self.log_w is not None else None
        z1, slope, dD = self.hyst_path(z, dq * w if w is not None else dq)
        fj = self.storage_dd(z, z1) * slope + dD                 # (B, m)：割線の力（変位の増分 → 0 で z_j）
        fb = (fj * w if w is not None else fj).sum(1, keepdim=True)
        feat = torch.cat([u[:, :1].abs(), z.abs() if self.sym else z], 1)
        c = F.softplus(self.c_raw + (self.c_net(feat) if self.c_net is not None else 0.0))
        f = c * dq + fb
        q1 = q + dq
        if self.k_raw is not None:
            f = f + F.softplus(self.k_raw) * (q + q1) / 2
        y = self.sign * torch.exp(self.log_r) * f + self.y0
        if self.relax != "none":
            z1 = z1 / (1 + self.relax_kappa(u, feat))
        return y, torch.cat([q1, z1], 1)

    def output(self, x, u=None):
        return self._parts(x, u)[0]

    def step(self, x, u, u_next=None):
        return self._parts(x, u)[1]

    def energy(self, x):
        H = self.storage_fn(x[:, 1:]).sum(1, keepdim=True)
        return H + 0.5 * F.softplus(self.k_raw) * x[:, :1]**2 if self.k_raw is not None else H


MODELS = {"blackbox": BlackBoxSS, "ssnn": SSNN, "phsplit": PHSplit, "phnn": PHNN, "phhyst": PHHyst, "phmodal": PHModal,
          "hystport": HystPort}

# 追加の比較相手は別のモジュールに置き，各モジュールの MODELS をここで足す（同じファイルを取り合わないため）
for _m in ("phys", "ren", "greybox", "phnn_dg", "wh", "phnn_mr", "dmlp", "ddm_port", "narx", "rnn_cells", "opnn", "perhyst", "kirch"):
    try:
        MODELS.update(importlib.import_module(f".{_m}", __package__).MODELS)
    except ModuleNotFoundError as _e:
        if _e.name != f"{__package__}.{_m}":                     # モジュールがまだ無いときだけ飛ばす（中の import の失敗は隠さない）
            raise


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
