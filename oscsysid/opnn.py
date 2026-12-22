"""比較相手（E58 の C 群）：古典的なヒステリシスの作用素（Prandtl–Ishlinskii 型・Preisach 型）を学習するモデル.

C 群は「ヒステリシスの構造はもつが，エネルギーの保証はもたない学習モデル」。ここの作用素はどちらも速度によらず（rate-independent），
入力が止まると状態がそのまま残る（除荷の後に残る変形を表せる）。受動性の制約・エネルギーの補正はつけない（重みの符号も自由）。

作用素（状態 z。入力は変位 q。1 小刻みの間 q は q → q' と単調に動くとし，終点の値で状態を進める。単調な区間ではこれが厳密）
  PIOp（Prandtl–Ishlinskii，停止型）：f_h = Σ_j w_j S_{r_j}[q]
    停止（stop）作用素 S_r：z' = clip(z + (q' − q), −r, r)（弾完全塑性の要素）
    Joghataie・Farrokh（2008，J. Eng. Mech.）の Prandtl NN（入力の層と出力の層が線形，隠れ層が stop の neuron）の「型 1」に
    ならう（Farrokh ら 2020，arXiv 2001.01559 の PNN の説明）：入力の重みは 1 に固定し，しきい値 r_j > 0 と出力の重み w_j を
    学習する（作用素 m 個でパラメータ 2m 個）。文献は重みを遺伝的アルゴリズムと最小二乗で解き，符号の制約を書いていないので，
    w_j の符号は自由にする。
    （w_j ≥ 0 なら Iwan（1966）の並列の Jenkin 要素と同じで受動的になるが，既定ではその制約は置かない）
    11-29：nonneg=True で w_j = softplus(·) > 0 にできる（既定は False で今までと同じ）。蓄積 S = Σ w_j z_j²/2 について，
    停止作用素の更新 z⁺ = clip(z + Δq, −r, r) と経路の平均の力 f̄ で ΔS ≤ f̄Δq（要素ごとに ½(z⁺² − z²) ≤ ½(z + z⁺)Δq）。
    力を入力とするとき（pi_osc）は conservative="dg"・energy_fix=True（RemaNet と同じ中心の段階）で定理 1 と同じ収支，
    速度を入力とするとき（pi_port）は今の外側のまま定理 2 と同じ収支（物理の 0 で中心化した速度について）
    play 型 Σ w P_r[q] とは P_r = q − S_r で移りあう（線形の項 (Σw)·q は振動子のばね V(q) の側にある）。
    初期値：r_j は [r_min, r_max] の対数等間隔，w_j = 1/m（振幅が小さいときの傾き Σw = 1。PHHystMLPz の初期値 ż = v と同じ硬さ）
  PreisachOp（離散化した Preisach。三角形の格子のリレー）：f_h = Σ_i μ_i ρ_i
    入力を v = (q − c)/ℓ に写す（中心 c と幅 ℓ > 0 は学習する）。[−1, 1] を n 等分（δ = 2/n）し，上がるしきい値
    α = −1 + (a + ½)δ と下がるしきい値 β = −1 + (b + ½)δ（a ≥ b）のリレーを n(n+1)/2 個置く（n = 16 で 136 個）。
    状態はリレーの状態 ρ_i ∈ [−1, 1]。重み μ_i をリレーごとに学習する（Roussel ら 2022 の式 (7) と同じく格子の点ごとの重み。
    符号は自由にする）。
    微分できるように，リレーの段差を幅 δ の傾き（ramp）に置き換える（Krasnosel'skii–Pokrovskii の要素）：
      ρ' = min(max(ρ, L_α(v')), L_β(v'))，L_s(v) = clip((v − s)/(δ/2), −1, 1)
    これは「半幅 (α − β)/2 の play 作用素の出力の，区分線形で単調な関数」と同じで，密度が対角線 α − β = 一定 の上で区分的に一様な
    Preisach の作用素そのもの（近似ではない）。よって速度によらず，消去（wipe-out）と戻り点の記憶（return-point memory）を厳密に持つ。
    Roussel らは tanh で丸めたリレーを使う（補足資料の式 (8)：上がる刻みで ζ ← min(ζ + tanh((u − β)/|T|), 1)，下がる刻みで
    ζ ← max(ζ − tanh(−(u − α)/|T|), −1)，T = 10⁻²）。刻みごとに tanh の量を足すので，同じ単調な入力でも刻みの細かさで状態が
    変わりうる。ここは区分線形で丸めて，上の性質を厳密に残す（入力についての微分は傾きの区間の中で 2/δ）。
    Roussel らの式 (7) は Preisach の和に入力の 1 次の項 B·u と定数 C を足す。ここでは振動子のばね V（osc）・粘性と F₀（port）がその役。
    α = β（a = b）のリレーは記憶をもたない可逆な部分。格子の外（|v| > 1）ではすべてのリレーが飽和し，力は一定（Bouc–Wen の z と同じく有界）。
    初期値：μ を停止作用素の和 Σ_{d=1}^{n−1} (1/(n−1))·S_{ℓd/n}[q] に一致させる（α = β のリレーは ℓδ/2，ほかは −ℓδ/(2(n−1))。
    |v| ≤ 1 の中で厳密に一致する。tests/test_opnn.py）。PI と同じく，振幅が小さいときの傾き 1 から始まる。
    mu_init="zero" なら μ = 0（力 0）から始める。

ラッパー（作用素は変えずに，入出力の向きをそろえるだけ）
  pi_osc，preisach_osc（力 → 変位。oscsysid/train.py で学習）：greybox.PHHystMLPz と同じ振動子（PHHyst を継承）
    q̇ = p，ṗ = −V'(q) − d·p − f_h + B·u，y = Bᵀq + b。ばね V・入力に依存する減衰 d・入力・出力・入力の補間・減衰½ → 入力½ → 中核 →
    入力½ → 減衰½ の並び・初期値は PHHystMLPz と同じコード。違いは f_h を作用素で作ることだけ。
    中核（Verlet。PHHystMLPz と同じ並び）：p½ = p − h/2·(V'(q) + f_h(z))，q' = q + h·p½，z' = 作用素(z; q → q')，
      p' = p½ − h/2·(V'(q') + f̄)，f̄ = 経路の上の f_h の平均（n_path 等分の節点の台形則。n_path = 1 なら (f_h(z) + f_h(z'))/2。
      PHHystMLPz の f̄ と同じ作り方）
    状態 x = (q, p, z_1..z_m[, u_{k−1}])。energy() は振動子の部分 ½p² + V(q) だけ（作用素の蓄積関数は使わない）
  pi_port，preisach_port（速度 → 力。scripts/mrdamper.py で学習）：HystPort と同じ外側
    Δq_k = g·u_k（g > 0。標本の間の速度は u_k で一定），y_k = s·r·(c·Δq_k + f̄_k [+ k·(q_k + q_{k+1})/2]) + F₀
      f̄_k：q_k → q_{k+1} の経路の上の f_h の平均（HystPort の割線の力と同じく区間の値），s = ±1 はデータで決めた向き（固定），r > 0
      c = softplus(c_raw + MLP(|u|, |f_h(z)|)) ≥ 0（粘性。HystPort の c が (|u|, |z|) によるのに合わせる。damping="const" なら定数）
    状態 x = (q, z_1..z_m)
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .models import PHHyst, mlp


class PIOp(nn.Module):
    """Prandtl–Ishlinskii（停止型）：f_h = Σ_j w_j S_{r_j}[q]。状態 z_j = S_{r_j}（停止作用素の出力，|z_j| ≤ r_j）."""

    def __init__(self, n_ops: int = 16, r_min: float = 0.05, r_max: float = 5.0, learn_r: bool = True,
                 nonneg: bool = False) -> None:
        super().__init__()
        r0 = torch.logspace(math.log10(r_min), math.log10(r_max), n_ops)
        if learn_r:
            self.log_r = nn.Parameter(torch.log(r0))
        else:
            self.register_buffer("log_r", torch.log(r0))
        self.nonneg = bool(nonneg)
        if self.nonneg:                                           # 11-29：w_j = softplus(w_raw_j) > 0（初期値は同じ w = 1/m）
            self.w_raw = nn.Parameter(torch.full((n_ops,), math.log(math.expm1(1.0 / n_ops))))
        else:                                                     # 既定：符号は自由（今までの run と同じ名前 op.w）
            self.w = nn.Parameter(torch.full((n_ops,), 1.0 / n_ops))
        self.n_state = n_ops

    def thresholds(self):
        return torch.exp(self.log_r)

    def weights(self):
        return F.softplus(self.w_raw) if self.nonneg else self.w

    def force(self, z):
        """f_h(z) = Σ w_j z_j（形 (B, 1)）。エンコーダの初期状態が |z| > r でも，許される範囲に切ってから使う."""
        r = self.thresholds()
        return torch.minimum(torch.maximum(z, -r), r) @ self.weights()[:, None]

    def storage(self, z):
        """蓄積関数 S(z) = Σ_j w_j z_j²/2（z は [−r, r] に切ってから。w ≥ 0 のときの受動性の証明に使う。形 (B, 1)）."""
        r = self.thresholds()
        zc = torch.minimum(torch.maximum(z, -r), r)
        return 0.5 * (zc**2) @ self.weights()[:, None]

    def update(self, z, q0, q1):
        """q が q0 → q1 と単調に動いたあとの状態（停止作用素の厳密な更新）.
        nonneg のときは，範囲の外の初期状態（エンコーダの推定）を先に [−r, r] に切る（最初の刻みから ΔS ≤ f̄Δq を保つため）."""
        r = self.thresholds()
        if self.nonneg:
            z = torch.minimum(torch.maximum(z, -r), r)
        return torch.minimum(torch.maximum(z + (q1 - q0), -r), r)


class PreisachOp(nn.Module):
    """離散化した Preisach（三角形の格子のリレー，傾き δ の KP 要素）：f_h = Σ_i μ_i ρ_i。状態 ρ_i ∈ [−1, 1]."""

    def __init__(self, n_levels: int = 16, ell_init: float = 5.0, learn_grid: bool = True, mu_init: str = "stop") -> None:
        super().__init__()
        n = int(n_levels)
        d = 2.0 / n
        a, b = torch.tril_indices(n, n)                          # a ≥ b：上がるしきい値の番号 ≥ 下がるしきい値の番号
        dt = torch.get_default_dtype()
        # 格子は保存する（float32 で作って float64 に直すと，n が 2 の冪でないとき学習の時の値とずれるため）
        self.register_buffer("alpha", (-1 + (a.to(torch.float64) + 0.5) * d).to(dt))
        self.register_buffer("beta", (-1 + (b.to(torch.float64) + 0.5) * d).to(dt))
        self.register_buffer("diag", a - b)                       # 対角線の番号 d（play の半幅 dδ/2）
        self.half, self.n_levels, self.n_state = d / 2, n, int(a.numel())
        if mu_init == "stop":                                     # 停止作用素の和（振幅が小さいときの傾き 1）
            mu0 = torch.full((self.n_state,), -ell_init * d / (2 * (n - 1)))
            mu0[a == b] = ell_init * d / 2
        elif mu_init == "zero":                                   # 力 0 から（可逆な部分と履歴の部分の打ち消しあいを初めに持たない）
            mu0 = torch.zeros(self.n_state)
        else:
            raise ValueError(mu_init)
        self.mu = nn.Parameter(mu0)
        if learn_grid:
            self.log_ell = nn.Parameter(torch.tensor([math.log(ell_init)]))
            self.c = nn.Parameter(torch.zeros(1))
        else:
            self.register_buffer("log_ell", torch.tensor([math.log(ell_init)]))
            self.register_buffer("c", torch.zeros(1))

    def v(self, q):
        return (q - self.c) * torch.exp(-self.log_ell)

    def force(self, z):
        """f_h(z) = Σ μ_i ρ_i（形 (B, 1)）。エンコーダの初期状態が範囲の外でも [−1, 1] に切ってから使う."""
        return torch.clamp(z, -1.0, 1.0) @ self.mu[:, None]

    def update(self, z, q0, q1):
        """q が単調に q1 へ動いたあとのリレーの状態（q0 は使わない。単調な区間なら終点だけで決まる）."""
        v = self.v(q1)
        lo = torch.clamp((v - self.alpha) / self.half, -1.0, 1.0)
        hi = torch.clamp((v - self.beta) / self.half, -1.0, 1.0)
        return torch.minimum(torch.maximum(z, lo), hi)

    def state_from_play(self, p):
        """対角線 d ごとの play の出力 p_d（v の単位，形 (B, n)）と整合するリレーの状態（テストと初期状態の設定用）."""
        cen = (self.alpha + self.beta) / 2
        return torch.clamp((p[:, self.diag] - cen) / self.half, -1.0, 1.0)


def op_path(op, z, f0, q0, q1, n: int = 1):
    """q が q0 → q1 と動く間に作用素を n 等分で進め，(z', 経路の上の f_h の平均（節点の台形則）) を返す。f0 = op.force(z)."""
    if n == 1:
        z1 = op.update(z, q0, q1)
        return z1, 0.5 * (f0 + op.force(z1))
    dq = (q1 - q0) / n
    fs = 0.5 * f0
    for i in range(n):
        z = op.update(z, q0 + i * dq, q0 + (i + 1) * dq)
        f = op.force(z)
        fs = fs + (f if i < n - 1 else 0.5 * f)
    return z, fs / n


class _OpOsc(PHHyst):
    """力 → 変位のラッパー：PHHystMLPz と同じ振動子（PHHyst の Verlet）に，作用素のヒステリシスの力をつなぐ."""

    def __init__(self, n_u: int, n_y: int, n_path: int = 1, conservative: str = "verlet", relax: str = "none",
                 sym: bool = False, **kw) -> None:
        if conservative not in ("verlet", "dg") or relax != "none":
            raise ValueError("作用素のモデルは conservative='verlet' か 'dg'，relax='none' だけに対応する")
        if sym:
            raise ValueError("sym は使わない（PI は構造で点対称，Preisach は重みが自由）")
        super().__init__(n_u, n_y, n_hyst=0, conservative=conservative, relax="none", n_path=n_path, **kw)
        self._n_u = n_u

    def _set_op(self, op):
        self.op = op
        self.m = op.n_state
        self.n_x = 2 + self.m + (self._n_u if self.interp == "quadratic" else 0)   # quadratic は u_{k−1} を最後に持ち回る

    def hyst_force(self, z, dq):
        """(経路の上の f_h の平均 f̄，z'，f̄ の Δq についての傾きの目安)。conservative="dg" の中核で使う.
        傾きはニュートン法の分母にだけ使う（切られない要素の w の和の半分。保証には効かない）."""
        f0 = self.op.force(z)
        z1, fb = op_path(self.op, z, f0, torch.zeros_like(dq), dq, self.n_path)
        if isinstance(self.op, PIOp):
            r = self.op.thresholds()
            zc = torch.minimum(torch.maximum(z, -r), r)
            free = ((zc + dq).abs() < r).to(dq.dtype)
            sl = 0.5 * free @ self.op.weights()[:, None]
        else:
            sl = torch.zeros_like(dq)
        return fb, z1, sl

    def _core(self, q, p, z, h, Bu=None):
        """verlet：PHHyst（verlet）の中核の z.sum を作用素の力に替えたもの（保証なし）.
        dg（11-29）：PHHyst（dg）の中核と同じ式で，ヒステリシスの力を作用素の経路の平均 f̄ に替えたもの。energy_fix なら
        p'² = p² − 2(ΔV + f̄Δq) で |p'| を決める。w ≥ 0（nonneg）なら ΔS ≤ f̄Δq なので ΔK + ΔV + ΔS ≤ 0（定理 1 と同じ収支）."""
        if self.conservative == "verlet":
            assert Bu is None
            f0 = self.op.force(z)
            ph = p - h / 2 * (self._jet(q)[1] + f0)
            q1 = q + h * ph
            z1, fb = op_path(self.op, z, f0, q, q1, self.n_path)
            return q1, ph - h / 2 * (self._jet(q1)[1] + fb), z1
        V0, g0, _ = self._jet(q)
        sz = self.op.force(z)
        if Bu is not None:
            sz = sz - Bu
        q1 = q + h * p - h**2 / 2 * (g0 + sz)                    # 予測子（Verlet の位置）
        for _ in range(self.dg_iters):
            _, g_m, h_m = self._jet((q + q1) / 2)
            fb, _, sl = self.hyst_force(z, q1 - q)
            R = q1 - q - h * p + h**2 / 2 * (self._dgV(q, q1, V0, g_m) + (fb if Bu is None else fb - Bu))
            q1 = q1 - R / torch.clamp(1 + h**2 / 4 * (h_m + sl), min=0.25)
        _, g_m, _ = self._jet((q + q1) / 2)
        fb, z1, _ = self.hyst_force(z, q1 - q)
        dV_fin = self._dV(q, q1, V0)
        fe = fb if Bu is None else fb - Bu
        p1 = p - h * (self._dgV(q, q1, V0, g_m, dV_fin) + fe)
        if self.energy_fix:                                      # PHHyst._core と同じ補正
            dq = q1 - q
            rhs = p**2 - 2 * (dV_fin.to(q.dtype) + fe * dq)
            ok = rhs >= 1e-30
            p_fix = torch.sign(p1) * torch.sqrt(torch.clamp(rhs, min=1e-30))
            p1 = torch.where(ok, p_fix, p); q1 = torch.where(ok, q1, q); z1 = torch.where(ok, z1, z)
        return q1, p1, z1

    def energy(self, x):
        """振動子の部分 ½p² + V(q)。重みを非負にした PI（nonneg）だけは作用素の蓄積関数 Σ w z²/2 も足す（受動性の確認用）."""
        E = 0.5 * x[:, 1:2]**2 + self._jet(x[:, :1])[0]
        if getattr(self.op, "nonneg", False):
            E = E + self.op.storage(x[:, 2:2 + self.m])
        return E


class PIOsc(_OpOsc):
    """pi_osc：振動子＋Prandtl–Ishlinskii（停止型 n_ops 個）."""

    def __init__(self, n_u: int, n_y: int, n_ops: int = 16, r_min: float = 0.05, r_max: float = 5.0,
                 learn_r: bool = True, nonneg: bool = False, **kw) -> None:
        super().__init__(n_u, n_y, **kw)
        self._set_op(PIOp(n_ops, r_min, r_max, learn_r, nonneg))


class PreisachOsc(_OpOsc):
    """preisach_osc：振動子＋離散化した Preisach（n_levels 段，n(n+1)/2 個のリレー）."""

    def __init__(self, n_u: int, n_y: int, n_levels: int = 16, ell_init: float = 5.0, learn_grid: bool = True,
                 mu_init: str = "stop", **kw) -> None:
        super().__init__(n_u, n_y, **kw)
        self._set_op(PreisachOp(n_levels, ell_init, learn_grid, mu_init))


class _OpPort(nn.Module):
    """速度 → 力のラッパー（HystPort と同じ外側）。状態 x = (q, z)，入力 u = 速度（正規化），出力 y = 力（正規化）."""

    def __init__(self, op, width: int = 16, damping: str = "mlp", damp_layers: int = 2, spring: bool = False,
                 sign: float = 1.0, g_init: float = 0.1, n_path: int = 1) -> None:
        super().__init__()
        self.op = op
        self.m, self.n_x, self.n_path = op.n_state, 1 + op.n_state, int(n_path)
        self.sign = float(sign)
        self.uses_next_input = False
        self.log_g = nn.Parameter(torch.tensor([math.log(g_init)]))
        self.log_r = nn.Parameter(torch.zeros(1))
        self.y0 = nn.Parameter(torch.zeros(1))
        self.c_raw = nn.Parameter(torch.tensor([-2.0]))           # c ≈ 0.13 から（HystPort と同じ）
        if damping not in ("mlp", "const"):
            raise ValueError(damping)
        self.c_net = mlp(2, width, 1, layers=damp_layers) if damping == "mlp" else None
        if self.c_net is not None:
            with torch.no_grad():
                self.c_net[-1].weight.zero_(); self.c_net[-1].bias.zero_()
        self.k_raw = nn.Parameter(torch.tensor([-4.0])) if spring else None
        self._last = None

    def _parts(self, x, u):
        """1 標本の (y_k, x_{k+1})."""
        q, z = x[:, :1], x[:, 1:]
        dq = torch.exp(self.log_g) * u[:, :1]
        q1 = q + dq
        f0 = self.op.force(z)
        z1, fb = op_path(self.op, z, f0, q, q1, self.n_path)
        c = self.c_raw if self.c_net is None else self.c_raw + self.c_net(torch.cat([u[:, :1].abs(), f0.abs()], 1))
        f = F.softplus(c) * dq + fb
        if self.k_raw is not None:
            f = f + F.softplus(self.k_raw) * (q + q1) / 2
        return self.sign * torch.exp(self.log_r) * f + self.y0, torch.cat([q1, z1], 1)

    def output(self, x, u=None):
        y, x1 = self._parts(x, u)
        self._last = (x, u, x1)                                  # 直後の step(x, u) で同じ計算をしない（mrdamper.run は output → step の順）
        return y

    def step(self, x, u, u_next=None):
        c, self._last = self._last, None
        if c is not None and c[0] is x and torch.equal(c[1], u):
            return c[2]
        return self._parts(x, u)[1]


class PIPort(_OpPort):
    """pi_port：粘性＋Prandtl–Ishlinskii（停止型 n_ops 個）を，速度を積分した変位にかける."""

    def __init__(self, n_u: int, n_y: int, n_ops: int = 16, r_min: float = 0.05, r_max: float = 5.0,
                 learn_r: bool = True, width: int = 16, damping: str = "mlp", damp_layers: int = 2,
                 spring: bool = False, sign: float = 1.0, g_init: float = 0.1, n_path: int = 1, nonneg: bool = False) -> None:
        assert n_u == 1 and n_y == 1
        super().__init__(PIOp(n_ops, r_min, r_max, learn_r, nonneg), width=width, damping=damping, damp_layers=damp_layers,
                         spring=spring, sign=sign, g_init=g_init, n_path=n_path)

    def energy(self, x):
        """蓄積関数 S = Σ_j w_j z_j²/2（ばねがあれば ½k q² を足す）。重みが非負（nonneg）のときだけ定義する.
        1 標本の不等式：r ΔS ≤ s(y_k − F₀)Δq_k，Δq_k = g u_k。正規化した供給 s(y − F₀)u の和と比べるときは r/g を掛ける（HystPort と同じ）."""
        if not self.op.nonneg:
            raise ValueError("重みの符号に制約のない PI 型には蓄積関数を定義しない")
        S = self.op.storage(x[:, 1:])
        return S if self.k_raw is None else S + 0.5 * F.softplus(self.k_raw) * x[:, :1]**2


class PreisachPort(_OpPort):
    """preisach_port：粘性＋離散化した Preisach（n_levels 段）を，速度を積分した変位にかける."""

    def __init__(self, n_u: int, n_y: int, n_levels: int = 16, ell_init: float = 5.0, learn_grid: bool = True,
                 mu_init: str = "stop", width: int = 16, damping: str = "mlp", damp_layers: int = 2,
                 spring: bool = False, sign: float = 1.0, g_init: float = 0.1, n_path: int = 1) -> None:
        assert n_u == 1 and n_y == 1
        super().__init__(PreisachOp(n_levels, ell_init, learn_grid, mu_init), width=width, damping=damping,
                         damp_layers=damp_layers, spring=spring, sign=sign, g_init=g_init, n_path=n_path)


MODELS = {"pi_osc": PIOsc, "preisach_osc": PreisachOsc, "pi_port": PIPort, "preisach_port": PreisachPort}
