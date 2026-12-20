"""Kirchgässner（2026，arXiv:2611.02222）の等価回路のヒステリシスモデルを，MR ダンパ（速度 → 力）の向きに移したもの.

もとの論文はフェライトの B–H（磁束密度 → 磁界）。ここでは磁束密度 B を「速度を積分した変位 q」，磁界 H を「力 f」に読み替える。
公式の実装（ferrite-bh-circuit/src の compact_m.py，hyper_m.py，scan.py，scan_tv.py）の 1 標本の式：
    v_i = u + γ_i H_prev                               作用素 i の駆動（平均場のフィードバック）
    z_j ← z_j + β_j (v_j − z_j)                        線形の緩和（R–L の枝）
    p_i ← p_i + α dz_{r_i}(v_i − p_i)                  粘性のある play（dz_r(x) = relu(x − r) − relu(−x − r)）
    H   = a1 u + a3 u³ + h_kn [e^{(u−Bs)/b} − e^{(−u−Bs)/b}] + Σ w_i p_i + Σ c_j z_j
温度の多項式・測定の補正（τ）・測定の遅れ（hlag）・助走の推定器（k0，qest）は B–H の測定に固有なので持たない。

共通（3 つとも）：入力 u = 速度（正規化），出力 y = 力（正規化）。Δq = g·u（g = exp(log_g) > 0），q⁺ = q + Δq，
  y = s·f + y0（s = ±1 はデータで決めた向き，y0 は出力の偏り）。uses_next_input = False。
  飽和の膝：e^t を t > K_MAX = 15 で接線につなぐ（_knee。C¹ で単調。公式は clamp で頭打ちにするが，それだと膝の力が
  単調でなくなるので，ポテンシャルが凸のままになるよう直線で延ばす）。その原始関数が _knee_int（t > K_MAX で 2 次式）

モデル
  kirch_passive（KirchPassivePort）：フィードバックなし。どのパラメータでも 1 標本ごとに受動的（下の不等式）。
    状態 x = (q, p_1..p_M, z_1..z_J)。力は play を stop の形 w_i (q⁺ − p_i⁺)（w_i > 0），緩和を c_j (q⁺ − z_j⁺)（c_j > 0）で書く。
    蓄積 H(x) = V_rev(q) + ½Σ w_i (q − p_i)² + ½Σ c_j (q − z_j)²，V_rev は可逆なばねのポテンシャル（a1, a3, h_kn > 0 で凸）。
    s(y − y0)Δq = f·Δq ≥ H(x⁺) − H(x)：
      可逆なばね：V_rev が凸で力を q⁺ で取るので V_rev(q⁺) − V_rev(q) ≤ V_rev'(q⁺)Δq
      play：e = q − p とすると ½(e⁺² − e²) = e⁺Δq − e⁺Δp − ½(Δq − Δp)²，Δp は e⁺ と同じ符号（0 < α < 1）なので ≤ e⁺Δq
      緩和：同じ式で Δz = β(q⁺ − z)，e⁺ = (1 − β)(q⁺ − z)（0 < β ≤ ½）。粘性：c_v Δq² ≥ 0
  kirch_classical（KirchClassicalPort）：公式の古典の回路（compact_m.py の passive = 1，cubic = 1，fbop = 1）。
    状態 x = (q, p, z, f_prev)。w_i ≤ 0，c_j ≤ 0，β_j ≤ ½，γ = 1e-3·(gam + gop)。a1，a3 の符号は自由。フィードバックがあるので
    上の不等式は保証しない（feedback=False で a1 + Σw + Σc > 0，a3 ≥ 0 なら kirch_passive と同じ写像になる）
  kirch_hyper（KirchHyperPort）：公式のゲインスケジュールの回路（hyper_m.py の FINAL：rgeo，wsmooth，gsmooth，passive，cubic，fbop）。
    状態 x = (q, p, z, f_prev, u_prev)。MLP（3 → h → h → 12 + 2J，tanh）が (q⁺, asinh(u/0.5), asinh((u − u_prev)/0.5)) から
    回路の素子の値のずれを出す。入力の符号を反転した枝との平均で偶関数にする（モデルは u → −u で奇対称のまま）。
    最後の層は 0 から始める（学習の始めは古典の回路と同じ出力）
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .models import _has_storage, mlp

K_MAX = 15.0
_EK = math.exp(K_MAX)


def _knee(t):
    """t ≤ K_MAX で e^t，t > K_MAX で e^K_MAX (1 + (t − K_MAX))（微分が連続で単調に増える）."""
    d = t - K_MAX
    return torch.where(d <= 0, torch.exp(torch.clamp(t, max=K_MAX)), _EK * (1.0 + d))


def _knee_int(t):
    """_knee の原始関数：t ≤ K_MAX で e^t，t > K_MAX で e^K_MAX (1 + (t − K_MAX) + ½(t − K_MAX)²)（厳密に凸）."""
    d = t - K_MAX
    return torch.where(d <= 0, torch.exp(torch.clamp(t, max=K_MAX)), _EK * (1.0 + d + 0.5 * d * d))


def knee_force(q, h_kn, Bs, bw):
    """飽和の膝の力 h_kn (knee((q − Bs)/bw) − knee((−q − Bs)/bw))."""
    return h_kn * (_knee((q - Bs) / bw) - _knee((-q - Bs) / bw))


def knee_potential(q, h_kn, Bs, bw):
    """飽和の膝のポテンシャル h_kn·bw·(K((q − Bs)/bw) + K((−q − Bs)/bw) − 2K(−Bs/bw))，K = _knee_int（q = 0 で 0，非負，厳密に凸）.

    |q|/bw が小さいとき，この式をそのまま計算すると e^{t0}（t0 = −Bs/bw）の大きさの 3 項の引き算で桁が落ちる
    （相対誤差 ε·(bw/q)²）。|q|/bw ≤ 1 の範囲（3 つの引数はどれも負で K_MAX 以下）では，同じ値を 4 e^{t0} sinh²(q/(2bw)) で計算する。"""
    t0 = -Bs / bw
    s = q.abs() / bw                                             # 偶関数なので |q| で計算する（引数は t0 + s と t0 − s）
    direct = _knee_int(t0 + s) + torch.exp(t0 - s) - 2.0 * torch.exp(t0)
    small = 4.0 * torch.exp(t0) * torch.sinh(0.5 * torch.clamp(s, max=1.0)) ** 2
    return h_kn * bw * torch.where(s <= 1.0, small, direct)


class _KirchBase(nn.Module):
    """共通の外側：Δq = g·u，output / step と，直前の output の結果の使い回し（_OpPort と同じ。記憶域のあるテンソルのときだけ）."""

    def __init__(self, n_u: int, n_y: int, n_play: int, n_rel: int, viscous: bool, sign: float, g_init: float) -> None:
        super().__init__()
        assert n_u == 1 and n_y == 1
        assert n_play >= 1 and n_rel >= 0
        self.M, self.J = int(n_play), int(n_rel)
        self.viscous = bool(viscous)
        self.sign = float(sign)
        self.uses_next_input = False
        self.log_g = nn.Parameter(torch.tensor([math.log(g_init)]))
        self.y0 = nn.Parameter(torch.zeros(1))
        self.cv_raw = nn.Parameter(torch.tensor([-2.0])) if self.viscous else None    # c_v ≈ 0.13 から（HystPort と同じ）
        self._last = None

    def _knee_params(self):
        """(h_kn > 0，Bs ≥ 0.15，bw ≥ 1e-4)."""
        return F.softplus(self.hkn_raw), 0.15 + F.softplus(self.bs_raw), torch.exp(self.log_bw).clamp(min=1e-4)

    def _init_knee(self):
        self.hkn_raw = nn.Parameter(torch.tensor([-4.0]))
        self.bs_raw = nn.Parameter(torch.tensor([math.log(math.expm1(0.85))]))       # Bs = 1.0 から
        self.log_bw = nn.Parameter(torch.tensor([math.log(0.2)]))

    def output(self, x, u=None):
        y, x1 = self._parts(x, u)
        self._last = (x, u, x1) if _has_storage(x) else None     # 直後の step(x, u) で同じ計算をしない（vmap の中では使わない）
        return y

    def step(self, x, u, u_next=None):
        c, self._last = self._last, None
        if c is not None and c[0] is x and _has_storage(u) and torch.equal(c[1], u):
            return c[2]
        return self._parts(x, u)[1]


class KirchPassivePort(_KirchBase):
    """kirch_passive：フィードバックのない等価回路。どのパラメータでも s(y − y0)Δq ≥ H(x⁺) − H(x)."""

    def __init__(self, n_u: int, n_y: int, n_play: int = 6, n_rel: int = 2, viscous: bool = False, sign: float = 1.0,
                 g_init: float = 0.1) -> None:
        super().__init__(n_u, n_y, n_play, n_rel, viscous, sign, g_init)
        M, J = self.M, self.J
        self.n_x = 1 + M + J
        self.a1_raw = nn.Parameter(torch.tensor([-2.0]))
        self.a3_raw = nn.Parameter(torch.tensor([-4.0]))
        self._init_knee()
        self.log_r = nn.Parameter(torch.linspace(math.log(0.05), math.log(2.5), M))
        self.alpha_raw = nn.Parameter(torch.zeros(1))
        self.w_raw = nn.Parameter(torch.full((M,), math.log(math.expm1(1.0 / M))))    # Σw = 1 から
        self.beta_raw = nn.Parameter(torch.linspace(-3.0, -0.5, J))
        self.cz_raw = nn.Parameter(torch.full((J,), math.log(math.expm1(0.2 / max(J, 1)))))

    def _coef(self):
        return (F.softplus(self.a1_raw), F.softplus(self.a3_raw), torch.exp(self.log_r), torch.sigmoid(self.alpha_raw),
                F.softplus(self.w_raw), 0.5 * torch.sigmoid(self.beta_raw), F.softplus(self.cz_raw))

    def _parts(self, x, u):
        """1 標本の (y_k, x_{k+1})."""
        M = self.M
        q, p, z = x[:, :1], x[:, 1:1 + M], x[:, 1 + M:]
        a1, a3, r, alpha, w, beta, cz = self._coef()
        h_kn, Bs, bw = self._knee_params()
        dq = torch.exp(self.log_g) * u[:, :1]
        q1 = q + dq
        dp_in = q1 - p
        p1 = p + alpha * (F.relu(dp_in - r) - F.relu(-dp_in - r))
        z1 = z + beta * (q1 - z)
        f = a1 * q1 + a3 * (q1 ** 3) + knee_force(q1, h_kn, Bs, bw)
        f = f + ((q1 - p1) * w).sum(1, keepdim=True) + ((q1 - z1) * cz).sum(1, keepdim=True)
        if self.viscous:
            f = f + F.softplus(self.cv_raw) * dq
        return self.sign * f + self.y0, torch.cat([q1, p1, z1], 1)

    def energy(self, x):
        """蓄積 H(x) = V_rev(q) + ½Σ w (q − p)² + ½Σ c (q − z)²（形 (B, 1)，非負）."""
        M = self.M
        q, p, z = x[:, :1], x[:, 1:1 + M], x[:, 1 + M:]
        a1, a3, _, _, w, _, cz = self._coef()
        h_kn, Bs, bw = self._knee_params()
        V = 0.5 * a1 * q**2 + 0.25 * a3 * q**4 + knee_potential(q, h_kn, Bs, bw)
        return V + 0.5 * ((q - p) ** 2 * w).sum(1, keepdim=True) + 0.5 * ((q - z) ** 2 * cz).sum(1, keepdim=True)


class KirchClassicalPort(_KirchBase):
    """kirch_classical：Kirchgässner の古典の等価回路（compact_m.py：passive，cubic，fbop）。平均場のフィードバックつき."""

    def __init__(self, n_u: int, n_y: int, n_play: int = 6, n_rel: int = 2, viscous: bool = False, feedback: bool = True,
                 sign: float = 1.0, g_init: float = 0.1) -> None:
        super().__init__(n_u, n_y, n_play, n_rel, viscous, sign, g_init)
        M, J = self.M, self.J
        self.n_x = 1 + M + J + 1
        self.feedback = bool(feedback)
        self.a1 = nn.Parameter(torch.tensor([1.3]))               # a1 + Σw + Σc ≈ 0.1（始めの小振幅の傾きが正）
        self.a3 = nn.Parameter(torch.zeros(1))
        self._init_knee()
        self.log_r = nn.Parameter(torch.linspace(math.log(0.05), math.log(2.5), M))
        self.alpha_raw = nn.Parameter(torch.zeros(1))
        self.w_raw = nn.Parameter(torch.full((M,), -math.log(math.expm1(1.0 / M))))   # w = −softplus(−w_raw) = −1/M から
        self.beta_raw = nn.Parameter(torch.linspace(-3.0, -0.5, J))
        self.cz_raw = nn.Parameter(torch.full((J,), math.log(math.expm1(0.2 / max(J, 1)))))   # c = −softplus(cz_raw) = −0.2/J から
        if self.feedback:
            self.gam = nn.Parameter(torch.zeros(1))
            self.gop = nn.Parameter(torch.zeros(M + J))

    def _parts(self, x, u):
        """1 標本の (y_k, x_{k+1})."""
        M, J = self.M, self.J
        q, p, z, fp = x[:, :1], x[:, 1:1 + M], x[:, 1 + M:1 + M + J], x[:, -1:]
        h_kn, Bs, bw = self._knee_params()
        r, alpha = torch.exp(self.log_r), torch.sigmoid(self.alpha_raw)
        w = -F.softplus(-self.w_raw)
        beta, cz = 0.5 * torch.sigmoid(self.beta_raw), -F.softplus(self.cz_raw)
        dq = torch.exp(self.log_g) * u[:, :1]
        q1 = q + dq
        if self.feedback:
            v = q1 + 1e-3 * (self.gam + self.gop) * fp           # (B, M + J)
            vp, vz = v[:, :M], v[:, M:]
        else:
            vp = vz = q1
        p1 = p + alpha * (F.relu(vp - p - r) - F.relu(p - vp - r))
        z1 = z + beta * (vz - z)
        f = self.a1 * q1 + self.a3 * (q1 ** 3) + knee_force(q1, h_kn, Bs, bw)
        f = f + (w * p1).sum(1, keepdim=True) + (cz * z1).sum(1, keepdim=True)
        if self.viscous:
            f = f + F.softplus(self.cv_raw) * dq
        return self.sign * f + self.y0, torch.cat([q1, p1, z1, f], 1)


N_SCHED_IN = 3
SCHED_FIXED = ("a1", "a3", "bs", "bw", "m", "al", "r0", "r1", "d0", "d1")            # このあと be_1..be_J，c_1..c_J，g0，g1


class KirchHyperPort(_KirchBase):
    """kirch_hyper：Kirchgässner のゲインスケジュールの回路（hyper_m.py の FINAL）。MLP が回路の素子の値を標本ごとにずらす."""

    def __init__(self, n_u: int, n_y: int, n_play: int = 6, n_rel: int = 2, hidden: int = 16, viscous: bool = False,
                 sign: float = 1.0, g_init: float = 0.1) -> None:
        super().__init__(n_u, n_y, n_play, n_rel, viscous, sign, g_init)
        M, J = self.M, self.J
        self.n_x = 1 + M + J + 2
        self.hidden = int(hidden)
        self.a1 = nn.Parameter(torch.tensor([1.3]))
        self.a3 = nn.Parameter(torch.zeros(1))
        self._init_knee()
        self.log_r_ends = nn.Parameter(torch.tensor([math.log(0.05), math.log(2.5)]))   # rgeo：両端だけ（間は対数等間隔）
        self.alpha_raw = nn.Parameter(torch.zeros(1))
        self.dw = nn.Parameter(torch.tensor([-math.log(math.expm1(1.0 / M)), 0.0]))     # wsmooth：w = −softplus(−(d0 + d1 χ))
        self.beta_raw = nn.Parameter(torch.linspace(-3.0, -0.5, J))
        self.cz_raw = nn.Parameter(torch.full((J,), math.log(math.expm1(0.2 / max(J, 1)))))
        self.gam = nn.Parameter(torch.zeros(1))
        self.gop_p = nn.Parameter(torch.zeros(1))                                       # gsmooth：play の γ は χ に線形
        self.gop_z = nn.Parameter(torch.zeros(J))
        self.n_sched = len(SCHED_FIXED) + 2 * J + 2                                     # 12 + 2J
        self.sched = mlp(N_SCHED_IN, self.hidden, self.n_sched, layers=2)
        with torch.no_grad():                                                           # 始めは古典の回路と同じ出力
            self.sched[-1].weight.zero_(); self.sched[-1].bias.zero_()

    def log_r(self):
        """play の幅の対数（M 個，対数等間隔）と，その標準化した座標 χ."""
        e = self.log_r_ends
        lr = e[0] + (e[1] - e[0]) * torch.linspace(0, 1, self.M, dtype=e.dtype, device=e.device)
        chi = (lr - lr.mean()) / (lr.std() + 1e-6) if self.M > 1 else torch.zeros_like(lr)
        return lr, chi

    def shifts(self, feat):
        """素子の値のずれ（(B, 12 + 2J)）。feat について偶関数（hyper_m.py の hyper と同じく，符号を反転した枝との平均）."""
        return 0.5 * (self.sched(feat) + self.sched(-feat))

    def _parts(self, x, u):
        """1 標本の (y_k, x_{k+1})."""
        M, J = self.M, self.J
        q, p, z = x[:, :1], x[:, 1:1 + M], x[:, 1 + M:1 + M + J]
        fp, up = x[:, 1 + M + J:2 + M + J], x[:, 2 + M + J:]
        uk = u[:, :1]
        dq = torch.exp(self.log_g) * uk
        q1 = q + dq
        feat = torch.cat([q1, torch.asinh(uk / 0.5), torch.asinh((uk - up) / 0.5)], 1)
        Z = self.shifts(feat)
        zc = lambda i: Z[:, i:i + 1]                                                    # noqa: E731
        ze = lambda i: zc(i).clamp(-5.0, 5.0)                                           # noqa: E731  exp に入るずれ
        z_be, z_c = Z[:, 10:10 + J], Z[:, 10 + J:10 + 2 * J]
        z_g0, z_g1 = Z[:, 10 + 2 * J:11 + 2 * J], Z[:, 11 + 2 * J:12 + 2 * J]
        # 可逆な部分（5 個）
        h_kn, Bs, _ = self._knee_params()
        a1 = self.a1 * torch.exp(ze(0))
        a3 = self.a3 + zc(1)
        Bs_k = (Bs + 0.1 * zc(2)).clamp(min=0.15)
        bw_k = torch.exp(self.log_bw + ze(3)).clamp(min=1e-4)
        mmod = torch.exp(ze(4))
        # 作用素（7 + 2J 個）
        lr, chi = self.log_r()
        alpha_k = torch.sigmoid(self.alpha_raw + zc(5))
        r_k = torch.exp(lr + (zc(6) + zc(7) * chi).clamp(-5.0, 5.0))
        w_k = -F.softplus(-((self.dw[0] + zc(8)) + (self.dw[1] + zc(9)) * chi))
        beta_k = 0.5 * torch.sigmoid(self.beta_raw + z_be)
        cz_k = -F.softplus(self.cz_raw + z_c)
        chi_g = torch.cat([chi, torch.zeros(J, dtype=chi.dtype, device=chi.device)])
        gamma_k = 1e-3 * (self.gam + torch.cat([self.gop_p * chi, self.gop_z])) + 1e-3 * (z_g0 + z_g1 * chi_g)
        v = q1 + gamma_k * fp
        vp, vz = v[:, :M], v[:, M:]
        p1 = p + alpha_k * (F.relu(vp - p - r_k) - F.relu(p - vp - r_k))
        z1 = z + beta_k * (vz - z)
        f = a1 * q1 + a3 * (q1 ** 3) + knee_force(q1, h_kn, Bs_k, bw_k)
        f = f + mmod * ((w_k * p1).sum(1, keepdim=True) + (cz_k * z1).sum(1, keepdim=True))
        if self.viscous:
            f = f + F.softplus(self.cv_raw) * dq
        return self.sign * f + self.y0, torch.cat([q1, p1, z1, f, uk], 1)


MODELS = {"kirch_passive": KirchPassivePort, "kirch_classical": KirchClassicalPort, "kirch_hyper": KirchHyperPort}
