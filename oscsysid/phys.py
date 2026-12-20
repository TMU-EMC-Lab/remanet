"""古典的な物理モデル（現象論モデル）の比較相手：「物理モデルで十分ではないか」という問いに答えるため.

- BoucWenPhys（boucwen_phys）：Bouc–Wen ベンチマークの真の構造そのもの（質量・ばね・粘性＋Bouc–Wen の内部変数）。
  パラメータだけを学習する（真値からは始めない）
- MRBoucWen（mr_boucwen）：MR ダンパの単純な Bouc–Wen モデル（Spencer ら 1997 の simple Bouc–Wen model）
- MRSpencer（mr_spencer）：Spencer ら 1997 の modified Bouc–Wen model（内部の変位 y と直列のダッシュポット c₁）

どれも正規化した単位で書く（入力・出力は学習データの平均と標準偏差で正規化，時間の単位は 1 標本）。物理の単位の
パラメータとは正規化の定数を掛けるだけで 1 対 1 に対応する（式の形は変わらない。physical() で物理の単位に戻せる）。
正の量は exp（対数で学習），1 以上の指数は 1 + θ²（ちょうど 1 にもなれる。打ち切りなし）。
初期値は seed ごとに広い事前分布から引く（torch の乱数。train.py・mrdamper.py はモデルを作る前に
torch.manual_seed(seed) を呼ぶので，seed で決まる）。真値は初期値に使わない。
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn


def _logu(lo: float, hi: float) -> float:
    """[lo, hi] の対数一様乱数（torch の乱数）."""
    return math.exp(math.log(lo) + (math.log(hi) - math.log(lo)) * torch.rand(()).item())


def _unif(lo: float, hi: float) -> float:
    return lo + (hi - lo) * torch.rand(()).item()


def _par(v: float) -> nn.Parameter:
    return nn.Parameter(torch.tensor([float(v)]))


def _abspow(a: torch.Tensor, p) -> torch.Tensor:
    """a ≥ 0 の a^p（p > 0）。a = 0 では 0。log(0) を通らないので，a の勾配も p の勾配も NaN にならない."""
    if isinstance(p, (int, float)) and p == 1:
        return a
    pos = a > 0
    safe = torch.where(pos, a, torch.ones_like(a))
    return torch.where(pos, torch.exp(p * torch.log(safe)), torch.zeros_like(a))


class _Exponent:
    """1 以上の指数（Bouc–Wen の ν・n）：学習するなら 1 + θ²，数を与えれば固定."""

    @staticmethod
    def make(module: nn.Module, name: str, fixed, init: float) -> None:
        if fixed is None:
            setattr(module, f"{name}_raw", _par(math.sqrt(max(init - 1.0, 0.0))))
            setattr(module, f"{name}_fixed", None)
        else:
            assert float(fixed) >= 1.0, f"{name} ≥ 1"
            setattr(module, f"{name}_fixed", float(fixed))

    @staticmethod
    def get(module: nn.Module, name: str):
        f = getattr(module, f"{name}_fixed")
        return f if f is not None else 1.0 + getattr(module, f"{name}_raw")**2


# ----------------------------------------------------------------------------------------------------------------------
class BoucWenPhys(nn.Module):
    """Bouc–Wen ベンチマーク（力 u [N] → 変位 y [m]，750 Hz）の真の構造をそのまま持つ物理モデル.

    物理の単位：m ÿ + c ẏ + k y + z = u，ż = α ẏ − β(γ|ẏ||z|^{ν−1}z + δ ẏ|z|^ν)
    正規化した単位（Y = y/s_y，U = (u − ū)/s_u，Z = z/s_u，時間 τ = t/Ts。′ は τ での微分）で同じ形：
      m' Y'' + c' Y' + k' Y + Z = U + u₀
      Z' = α' Y' − a |Y'| sgn(Z)|Z|^ν − b Y' |Z|^ν
      出力 ŷ = Y + y₀（正規化した変位）
    対応：m' = m s_y/(s_u Ts²)，c' = c s_y/(s_u Ts)，k' = k s_y/s_u，α' = α s_y/s_u，a = βγ s_y s_u^{ν−1}，
      b = βδ s_y s_u^{ν−1}，u₀ = ū/s_u，y₀ = −ȳ/s_y。β は γ・δ との積でしか効かない（冗長）ので，a = βγ と b = βδ を
      直接学習する（ベンチマークの真値なら a ≈ 0.53，b ≈ −0.73，m' ≈ 15，k' = α' ≈ 0.66，c' ≈ 0.1）
    パラメータ：m', c', k', α', a > 0 は exp（対数で学習）。a > 0（γ > 0）は除荷の傾き α' + (a − b)|Z| が負荷の傾き
      α' − (a + b)|Z| より大きい（ループが散逸する）向き。b は符号つき（真値は δ < 0 で，負荷でも硬くなる）。
      ν = 1 + θ² ≥ 1（nu に数を与えると固定。例 nu=1）。u₀・y₀ は input_bias・output_bias で入れる
    状態 x = (Y, Y', Z)（2 次の補間なら＋u_{k−1}）。標本の間は RK4 を substeps 回。標本の間の入力（input_interp）：
      "quadratic"（既定）：u_{k−1}, u_k, u_{k+1} を通る 2 次式。u_{k−1} を状態の 4 つ目に持ち回る（n_x = 4。区間の最初の
                  値はエンコーダが推定する）。ベンチマークの入力は帯域制限された信号なので，線形補間では真のパラメータでも
                  公式の検証の multisine で 7.3 µm の誤差が残る（2 次式なら 2.2 µm。scripts/test_phys.py）
      "linear"：u_k と u_{k+1} の線形補間（PHHyst と同じ），"zoh"：u_k で一定
    初期値（seed ごとに違う。真値は使わない）：
      lin_init=True なら train.py が学習データだけで当てはめた線形モデル（linear_init_n<n_x>.json。2 次の補間なら n4）を
      init_linear に渡す。その周波数応答（帯域 fit_band，既定は 5〜150 Hz）に連続時間の 1/(m s² + c s + k) を重み付き
      最小二乗で当てはめて m'，k_tot = k' + α'，等価な減衰 c_eq を得る（学習データでは m' ≈ 13.8，k_tot ≈ 1.48）。
      seed ごとに m'・k_tot を
      exp(0.2·N(0, 1)) 倍し，k_tot を k' と α' に一様乱数の比 r ∈ [0.2, 0.8] で分け，粘性 c' は c_eq の [0.05, 1] 倍
      （対数一様。c_eq はヒステリシスの散逸も含むので）
      lin_init=False なら ω_n ∈ [0.05, 1] rad/標本，ζ ∈ [0.005, 0.2]，k_tot ∈ [0.3, 3] を対数一様に引く
      ヒステリシス：a は [0.05, 2] で対数一様，b は [−1.5, 1.5] で一様，ν（学習するとき）は [1, 2] で一様
    """

    def __init__(self, n_u: int, n_y: int, substeps: int = 2, input_interp: str = "quadratic", nu=None,
                 lin_init: bool = True, input_bias: bool = True, output_bias: bool = True,
                 fit_band: tuple = (2 * math.pi * 5 / 750, 2 * math.pi * 150 / 750)) -> None:
        super().__init__()
        assert n_u == 1 and n_y == 1
        assert input_interp in ("quadratic", "linear", "zoh"), input_interp
        self.substeps, self.lin_init, self.fit_band, self.interp = substeps, lin_init, tuple(fit_band), input_interp
        self.n_x = 4 if input_interp == "quadratic" else 3
        self.uses_next_input = input_interp != "zoh"
        # 事前分布から引く（引く順番を固定して，lin_init の有無で他の値が変わらないようにする）
        wn, zeta, ktot = _logu(0.05, 1.0), _logu(0.005, 0.2), _logu(0.3, 3.0)
        r = _unif(0.2, 0.8)
        self._draw = {"xi_m": torch.randn(()).item(), "xi_k": torch.randn(()).item(), "c_frac": _logu(0.05, 1.0), "r": r}
        a, b, nu0 = _logu(0.05, 2.0), _unif(-1.5, 1.5), _unif(1.0, 2.0)
        m = ktot / wn**2
        self.log_m, self.log_c = _par(math.log(m)), _par(math.log(2 * zeta * wn * m))
        self.log_k, self.log_al = _par(math.log((1 - r) * ktot)), _par(math.log(r * ktot))
        self.log_a, self.b = _par(math.log(a)), _par(b)
        _Exponent.make(self, "nu", nu, nu0)
        self.u0 = _par(0.0) if input_bias else None
        self.y0 = _par(0.0) if output_bias else None

    @torch.no_grad()
    def init_linear(self, A, B, C, D):
        """学習データの線形モデル（離散時間，正規化した単位）の周波数応答から m'，k_tot，c_eq を取る（クラスの説明を参照）.
        min Σ_j |1 − G(e^{iω_j})·(k − m ω_j² + i c ω_j)|² は (k, m, c) について線形の最小二乗。値が正でなければ事前分布のまま."""
        A, B, C, D = (np.asarray(v, dtype=float) for v in (A, B, C, D))
        n = A.shape[0]
        w = np.linspace(*self.fit_band, 200)
        G = np.array([(C @ np.linalg.solve(np.exp(1j * wj) * np.eye(n) - A, B) + D).item() for wj in w])
        M = np.stack([G, -G * w**2, 1j * G * w], 1)
        k, m, c = np.linalg.lstsq(np.concatenate([M.real, M.imag]), np.concatenate([np.ones_like(w), np.zeros_like(w)]),
                                  rcond=None)[0]
        self.lin_fit = {"k_tot": float(k), "m": float(m), "c_eq": float(c)}
        if not (k > 0 and m > 0 and c > 0 and np.isfinite([k, m, c]).all()):
            return
        d = self._draw
        m, ktot = m * math.exp(0.2 * d["xi_m"]), k * math.exp(0.2 * d["xi_k"])
        self.log_m.fill_(math.log(m)); self.log_c.fill_(math.log(c * d["c_frac"]))
        self.log_k.fill_(math.log((1 - d["r"]) * ktot)); self.log_al.fill_(math.log(d["r"] * ktot))

    def _params(self):
        return (torch.exp(self.log_m), torch.exp(self.log_c), torch.exp(self.log_k), torch.exp(self.log_al),
                torch.exp(self.log_a), self.b, _Exponent.get(self, "nu"))

    def _vf(self, x, u, P):
        m, c, k, al, a, b, nu = P
        Y, V, Z = x[:, :1], x[:, 1:2], x[:, 2:3]
        f = u + self.u0 if self.u0 is not None else u
        dV = (f - c * V - k * Y - Z) / m
        if isinstance(nu, float) and nu == 1.0:
            nl = a * V.abs() * Z + b * V * Z.abs()
        else:
            Pz = _abspow(Z.abs(), nu)
            nl = (a * V.abs() * torch.sign(Z) + b * V) * Pz
        return torch.cat([V, dV, al * V - nl], 1)

    def _u_at(self, x, u, un):
        """標本の間の入力 u(τ)（τ ∈ [0, 1]）を返す関数."""
        if self.interp == "quadratic":
            up = x[:, 3:4]                                       # u_{k−1}
            d1, d2 = (un - up) / 2, (un - 2 * u + up) / 2
            return lambda t: u + t * d1 + t * t * d2
        return lambda t: u + (un - u) * t

    def step(self, x, u, u_next=None):
        un = u_next if (u_next is not None and self.uses_next_input) else u
        uf = self._u_at(x, u, un)
        P = self._params()
        S = self.substeps; h = 1.0 / S
        xp = x[:, :3]
        for i in range(S):
            ua, um, ub = uf(i / S), uf((i + 0.5) / S), uf((i + 1) / S)
            k1 = self._vf(xp, ua, P); k2 = self._vf(xp + h / 2 * k1, um, P)
            k3 = self._vf(xp + h / 2 * k2, um, P); k4 = self._vf(xp + h * k3, ub, P)
            xp = xp + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return torch.cat([xp, u[:, :1]], 1) if self.interp == "quadratic" else xp

    def output(self, x, u=None):
        return x[:, :1] + self.y0 if self.y0 is not None else x[:, :1]

    # --- 物理の単位との対応（報告と試験用）---
    @torch.no_grad()
    def physical(self, u_mean, u_std, y_mean, y_std, Ts):
        m, c, k, al, a, b, nu = (float(v) if not isinstance(v, float) else v for v in self._params())
        s = y_std * u_std**(nu - 1)
        return {"m": m * u_std * Ts**2 / y_std, "c": c * u_std * Ts / y_std, "k": k * u_std / y_std,
                "alpha": al * u_std / y_std, "beta_gamma": a / s, "beta_delta": b / s, "nu": nu,
                "u_offset": (float(self.u0) * u_std - u_mean) if self.u0 is not None else None,
                "y_offset": (float(self.y0) * y_std + y_mean) if self.y0 is not None else None}

    @torch.no_grad()
    def set_physical(self, p, u_mean, u_std, y_mean, y_std, Ts):
        """物理の単位のパラメータ（m, c, k, alpha, beta, gamma, delta, nu）を正規化した単位で入れる（試験専用。学習には使わない）."""
        nu = p.get("nu", 1.0)
        s = y_std * u_std**(nu - 1)
        self.log_m.fill_(math.log(p["m"] * y_std / (u_std * Ts**2))); self.log_c.fill_(math.log(p["c"] * y_std / (u_std * Ts)))
        self.log_k.fill_(math.log(p["k"] * y_std / u_std)); self.log_al.fill_(math.log(p["alpha"] * y_std / u_std))
        self.log_a.fill_(math.log(p["beta"] * p["gamma"] * s)); self.b.fill_(p["beta"] * p["delta"] * s)
        if self.nu_fixed is None:
            self.nu_raw.fill_(math.sqrt(nu - 1))
        else:
            assert self.nu_fixed == nu
        if self.u0 is not None:
            self.u0.fill_(u_mean / u_std)
        if self.y0 is not None:
            self.y0.fill_(-y_mean / y_std)


# ----------------------------------------------------------------------------------------------------------------------
class _MRHyst(nn.Module):
    """MR ダンパの物理モデルの共通部分：正規化した Bouc–Wen の内部変数 h と，その積分法.

    Bouc–Wen（Spencer らの記法）ż = −γ|v|z|z|^{n−1} − βv|z|^n + Av は，z の大きさを変えても（z → s z，A → sA，
    β, γ → β/sⁿ, γ/sⁿ，力の係数 α → α/s）同じ入出力になる（冗長）。そこで Ikhouane & Rodellar の正規化した形
      h = z/z₀（z₀ = (A/(β + γ))^{1/n}），ḣ = ρ(v − σ|v||h|^{n−1}h − (1 − σ)v|h|ⁿ)，ρ = A/z₀，σ = γ/(β + γ)
    で学習する（冗長さがなく，|h| ≤ 1 に収まる）。1/ρ は降伏までの変位，σ は除荷の形（負荷の傾きは ρ(1 − |h|ⁿ)，
    除荷は ρ(1 + (2σ − 1)|h|ⁿ)）。σ ≥ 1/2（γ ≥ β）は除荷が負荷より硬い散逸する形（Erlicher & Point 2004 が熱力学的に
    許容されるとした γ ≥ |β| に当たる。原典で要確認）。Spencer らの値 β = γ はちょうど σ = 1/2。σ < 1/2 は入れない
    （除荷の傾きが 0 に近づき，陰的な解法の一意性も崩れる）。σ = 1/2 + θ²，n = 1 + θ²（n に数を与えると固定），ρ = exp(·)。
    入力の速度は w = u + u₀（u₀ は学習する速度の偏り。正規化した速度の平均 0 が物理の 0 とは限らないため）。
    出力 ŷ = s·F + f₀（s = ±1 はデータの mean(F·V) の符号で，mrdamper.py が渡す。f₀ は x₀ などの一定の力をまとめたもの）
    積分（入力は 1 標本の間で一定。mrdamper.py の 0 次ホールド）：
      integrator="rk4"（既定）：全状態を RK4 で substeps 回（既定 8）。線形化の速さ λ が 8·2.8 ≈ 22/標本 を超えると
                             発散する（降伏がとても速い ρ の大きいところ）。初期値の範囲では λ ≲ 6/標本。学習の途中で除荷が
                             急な形（σ ≈ 13，n ≈ 4）に進んだ例でも，細かい RK4（小刻み 256）との差は小刻み 8 で 0.006 N
                             （小刻み 4 なら 0.17 N）
      integrator="implicit"：h は 2 段の SDIRK（L 安定，2 次。各段をニュートン法 newton_iters 回）で，ρ が大きくても
                             発散しない。他の状態は同じ段の値で進める。誤差は小刻み 2 で 1e-3 程度，計算は RK4 の小刻み 8 と同じくらい
    """

    _G = 1.0 - 1.0 / math.sqrt(2.0)                              # SDIRK2 の係数

    def _init_hyst(self, n, substeps, integrator, newton_iters, sign, rho0, sig0, n0):
        assert integrator in ("rk4", "implicit"), integrator
        self.substeps, self.integrator, self.newton_iters, self.sign = substeps, integrator, newton_iters, float(sign)
        self.uses_next_input = False
        self.log_rho = _par(math.log(rho0))
        self.sig_raw = _par(math.sqrt(sig0 - 0.5))
        _Exponent.make(self, "n", n, n0)
        self.u0, self.f0 = _par(0.0), _par(0.0)

    def _hp(self):
        return torch.exp(self.log_rho), 0.5 + self.sig_raw**2, _Exponent.get(self, "n")

    def _w(self, u):
        return u[:, :1] + self.u0

    @staticmethod
    def _rate(h, r, hp, deriv=False):
        """ḣ = ρ(r − σ|r| sgn(h)|h|ⁿ − (1 − σ) r|h|ⁿ)。deriv なら (∂ḣ/∂h, ∂ḣ/∂r) も返す."""
        rho, sig, n = hp
        a, sg = h.abs(), torch.sign(h)
        P = _abspow(a, n)
        f = rho * (r - sig * r.abs() * sg * P - (1 - sig) * r * P)
        if not deriv:
            return f
        Pp = n * _abspow(a, n - 1) if not (isinstance(n, float) and n == 1.0) else torch.ones_like(a)   # d|h|ⁿ/d|h|
        fh = -rho * Pp * (sig * r.abs() + (1 - sig) * r * sg)
        fr = rho * (1 - sig * torch.sign(r) * sg * P - (1 - sig) * P)
        return f, fh, fr

    def _solve_stage(self, base, r_c, kap, gd, hp):
        """H = base + gd·ḣ(H, r_c − κH) をニュートン法で解く（反復を展開するので勾配も通る）.
        σ ≥ 1/2・|H| ≤ 1 ならヤコビアン 1 − gd(∂ḣ/∂h − κ∂ḣ/∂r) ≥ 1 で解は 1 つ。外れた反復のときだけ下限 1 が効く."""
        H = base
        for _ in range(self.newton_iters):
            f, fh, fr = self._rate(H, r_c - kap * H, hp, deriv=True)
            J = 1 - gd * (fh - kap * fr)
            H = H - (H - base - gd * f) / torch.clamp(J, min=1.0)
        return H

    def _sdirk_h(self, h, r_c, kap, dt, hp):
        """h の 1 小刻み（SDIRK2）。返り値：2 段の値 (H₁, H₂)。H₂ が次の h（stiffly accurate）."""
        g = self._G
        H1 = self._solve_stage(h, r_c, kap, g * dt, hp)
        k1 = (H1 - h) / (g * dt)                                 # = ḣ(H1)（ニュートン法が収束していれば）
        H2 = self._solve_stage(h + (1 - g) * dt * k1, r_c, kap, g * dt, hp)
        return H1, H2


class MRBoucWen(_MRHyst):
    """MR ダンパ（速度 V [cm/s] → 力 F [N]）の単純な Bouc–Wen モデル（Spencer ら 1997 の simple Bouc–Wen model）.

    物理の単位：F = c₀ v + α z + k₀(x − x₀)，ż = −γ|v|z|z|^{n−1} − βv|z|ⁿ + Av，x = ∫v dt
      （β と γ の名前は Spencer らの記法：|v| の項が γ，v の項が β）
    正規化した単位（w = 正規化した速度 + u₀，X = Σw（1 標本 = 単位時間），力は正規化した単位）：
      ŷ = s·(c₀' w + α' h + k₀' X) + f₀，X' = w，h' = ρ(w − σ|w||h|^{n−1}h − (1 − σ)w|h|ⁿ)（_MRHyst を参照）
    状態 x = (X, h)（n_x = 2，t = 0 で 0）。spring=False なら k₀ = 0
    初期値（seed ごとに対数一様。正規化した単位で，力の標準偏差 1・速度の標準偏差 1）：α' ∈ [0.3, 3]，c₀' ∈ [0.01, 0.5]，
      k₀' ∈ [3e-4, 1e-2]（変位は ±50 程度なので力は 0.5 まで），ρ ∈ [0.1, 3]（降伏の変位 0.3〜10），
      σ − 1/2 ∈ [0.02, 1.5]，n（学習するとき）は [1.3, 3] で一様，u₀ = f₀ = 0
    """

    def __init__(self, n_u: int, n_y: int, n=None, spring: bool = True, substeps: int = 8, integrator: str = "rk4",
                 newton_iters: int = 3, sign: float = 1.0) -> None:
        super().__init__()
        assert n_u == 1 and n_y == 1
        self.n_x = 2
        al, c0, k0 = _logu(0.3, 3.0), _logu(0.01, 0.5), _logu(3e-4, 1e-2)
        rho, sig, n0 = _logu(0.1, 3.0), 0.5 + _logu(0.02, 1.5), _unif(1.3, 3.0)
        self.log_al, self.log_c0 = _par(math.log(al)), _par(math.log(c0))
        self.log_k0 = _par(math.log(k0)) if spring else None
        self._init_hyst(n, substeps, integrator, newton_iters, sign, rho, sig, n0)

    def output(self, x, u=None):
        X, h, w = x[:, :1], x[:, 1:2], self._w(u)
        F = torch.exp(self.log_c0) * w + torch.exp(self.log_al) * h
        if self.log_k0 is not None:
            F = F + torch.exp(self.log_k0) * X
        return self.sign * F + self.f0

    def step(self, x, u, u_next=None):
        X, h, w = x[:, :1], x[:, 1:2], self._w(u)
        hp = self._hp(); S = self.substeps; dt = 1.0 / S
        for _ in range(S):
            if self.integrator == "rk4":
                k1 = self._rate(h, w, hp); k2 = self._rate(h + dt / 2 * k1, w, hp)
                k3 = self._rate(h + dt / 2 * k2, w, hp); k4 = self._rate(h + dt * k3, w, hp)
                h = h + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            else:
                h = self._sdirk_h(h, w, 0.0, dt, hp)[1]
        return torch.cat([X + w, h], 1)                           # 速度が一定なので X は厳密

    @torch.no_grad()
    def physical(self, V_mean, V_std, F_mean, F_std, dt):
        """物理の単位（cm, s, N）。z₀ を 1 cm に取った A・β・γ と，降伏の変位 1/ρ も返す（力は s を掛ける前のダンパの向き）."""
        rho, sig, n = (float(v) if not isinstance(v, float) else v for v in self._hp())
        xs = V_std * dt                                          # 正規化した変位 1 の長さ [cm]
        alz = float(torch.exp(self.log_al)) * F_std              # α z₀ [N]
        A = rho / xs                                             # z₀ = 1 cm のときの A（z が cm なので無次元）
        return {"c0": float(torch.exp(self.log_c0)) * F_std / V_std,
                "k0": (float(torch.exp(self.log_k0)) * F_std / xs) if self.log_k0 is not None else 0.0,
                "alpha_z0": alz, "yield_disp_cm": 1 / A, "A": A, "beta": A * (1 - sig), "gamma": A * sig, "n": n,
                "sigma": sig, "v_offset": V_mean - float(self.u0) * V_std, "F_offset": float(self.f0) * F_std + F_mean}


class MRSpencer(_MRHyst):
    """MR ダンパの modified Bouc–Wen モデル（Spencer, Dyke, Sain & Carlson 1997）.

    物理の単位：ẏ = [αz + c₀ẋ + k₀(x − y)]/(c₀ + c₁)，ż = −γ|ẋ − ẏ|z|z|^{n−1} − β(ẋ − ẏ)|z|ⁿ + A(ẋ − ẏ)，
      F = c₁ẏ + k₁(x − x₀)（= αz + c₀(ẋ − ẏ) + k₀(x − y) + k₁(x − x₀)）。入力は速度 ẋ，x = ∫ẋ dt
    正規化した単位（w = 正規化した速度 + u₀，時間は 1 標本）：相対速度 r = w − Y' = [c₁w − α'h − k₀'(X − Y)]/(c₀' + c₁')，
      X' = w，Y' = w − r，h' = ρ(r − σ|r||h|^{n−1}h − (1 − σ)r|h|ⁿ)，ŷ = s·(c₁'Y' + k₁'X) + f₀（k₁x₀ は f₀ に入る）
    状態 x = (X, Y, h)（n_x = 3，t = 0 で 0）
    初期値（seed ごとに対数一様）：α' ∈ [0.3, 3]，c₁' = α'/w_ro（w_ro ∈ [0.1, 2] は力が頭打ちになる手前の「丸み」の
      速度。Spencer らの α/c₁ ≈ 3.4 cm/s をこのデータの正規化に当てはめると約 0.5），c₀' = c₁'/[3, 30]，k₀' ∈ [3e-4, 1e-2]，k₁' ∈ [1e-4, 3e-3]，ρ ∈ [0.1, 3]，
      σ − 1/2 ∈ [0.02, 1.5]，n（学習するとき）∈ [1.3, 3]（一様），u₀ = f₀ = 0。
      h と Y の結合の速さ ρα'/(c₀' + c₁') ≈ ρ·w_ro は 6/標本 以下（RK4 の小刻み 1/8 で十分に安定）
    """

    def __init__(self, n_u: int, n_y: int, n=None, substeps: int = 8, integrator: str = "rk4", newton_iters: int = 3,
                 sign: float = 1.0) -> None:
        super().__init__()
        assert n_u == 1 and n_y == 1
        self.n_x = 3
        al, w_ro, ratio = _logu(0.3, 3.0), _logu(0.1, 2.0), _logu(3.0, 30.0)
        k0, k1 = _logu(3e-4, 1e-2), _logu(1e-4, 3e-3)
        rho, sig, n0 = _logu(0.1, 3.0), 0.5 + _logu(0.02, 1.5), _unif(1.3, 3.0)
        c1 = al / w_ro
        self.log_al, self.log_c0, self.log_c1 = _par(math.log(al)), _par(math.log(c1 / ratio)), _par(math.log(c1))
        self.log_k0, self.log_k1 = _par(math.log(k0)), _par(math.log(k1))
        self._init_hyst(n, substeps, integrator, newton_iters, sign, rho, sig, n0)

    def _mech(self):
        return (torch.exp(self.log_al), torch.exp(self.log_c0), torch.exp(self.log_c1), torch.exp(self.log_k0),
                torch.exp(self.log_k1))

    def _dY(self, X, Y, h, w, mp):
        """Y' = [α'h + c₀'w + k₀'(X − Y)]/(c₀' + c₁')（c₁ が大きくても桁落ちしないよう，w − r ではなくこの形で）."""
        al, c0, c1, k0, _ = mp
        return (al * h + c0 * w + k0 * (X - Y)) / (c0 + c1)

    def output(self, x, u=None):
        X, Y, h, w = x[:, :1], x[:, 1:2], x[:, 2:3], self._w(u)
        mp = self._mech()
        return self.sign * (mp[2] * self._dY(X, Y, h, w, mp) + mp[4] * X) + self.f0

    def step(self, x, u, u_next=None):
        X, Y, h, w = x[:, :1], x[:, 1:2], x[:, 2:3], self._w(u)
        mp, hp = self._mech(), self._hp()
        al, c0, c1, k0, _ = mp
        S = self.substeps; dt = 1.0 / S

        def vf(X_, Y_, h_):
            dY = self._dY(X_, Y_, h_, w, mp)
            return dY, self._rate(h_, w - dY, hp)

        for _ in range(S):
            if self.integrator == "rk4":                         # X は速度が一定なので厳密に X + w·τ
                a1, b1 = vf(X, Y, h)
                a2, b2 = vf(X + dt / 2 * w, Y + dt / 2 * a1, h + dt / 2 * b1)
                a3, b3 = vf(X + dt / 2 * w, Y + dt / 2 * a2, h + dt / 2 * b2)
                a4, b4 = vf(X + dt * w, Y + dt * a3, h + dt * b3)
                Y = Y + dt / 6 * (a1 + 2 * a2 + 2 * a3 + a4); h = h + dt / 6 * (b1 + 2 * b2 + 2 * b3 + b4)
            else:                                                # k₀(X − Y) は小刻みの始めの値で固定（k₀ は小さい）
                kap = al / (c0 + c1)
                r_c = (c1 * w - k0 * (X - Y)) / (c0 + c1)
                H1, H2 = self._sdirk_h(h, r_c, kap, dt, hp)
                g = self._G                                      # Y' = w − r を段の値で（_dY の形で桁落ちなし）
                Y = Y + dt * ((1 - g) * self._dY(X, Y, H1, w, mp) + g * self._dY(X, Y, H2, w, mp))
                h = H2
            X = X + dt * w
        return torch.cat([X, Y, h], 1)

    @torch.no_grad()
    def physical(self, V_mean, V_std, F_mean, F_std, dt):
        """物理の単位（cm, s, N）。z₀ を 1 cm に取った A・β・γ も返す（力は s を掛ける前のダンパの向き）."""
        rho, sig, n = (float(v) if not isinstance(v, float) else v for v in self._hp())
        al, c0, c1, k0, k1 = (float(v) for v in self._mech())
        xs = V_std * dt
        A = rho / xs
        return {"c0": c0 * F_std / V_std, "c1": c1 * F_std / V_std, "k0": k0 * F_std / xs, "k1": k1 * F_std / xs,
                "alpha_z0": al * F_std, "yield_disp_cm": 1 / A, "A": A, "beta": A * (1 - sig), "gamma": A * sig, "n": n,
                "sigma": sig, "v_offset": V_mean - float(self.u0) * V_std, "F_offset": float(self.f0) * F_std + F_mean}


MODELS = {"boucwen_phys": BoucWenPhys, "mr_boucwen": MRBoucWen, "mr_spencer": MRSpencer}
