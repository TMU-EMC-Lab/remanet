"""比較用：一般の port-Hamiltonian NN（PHNN）を，RK4 の代わりに離散勾配法で離散化したもの.

PHNN（RK4）は Bouc–Wen で悪く（1 周期の学習で 45.9 µm 対 提案 6.56 µm），他の系とつなぐとエネルギーを生み出した。
それが「RK4 の離散化（構造が連続時間でしか保たれない）」のせいか，「ヒステリシスの内部変数がない」せいかを切り分ける。
出力が general・collocated なら，部品（H，J，R，G，出力の写像）とその初期値は PHNN と同じ（同じ seed なら同じパラメータから
始まる）。変えるのは 1 刻みの解き方だけ。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .models import PHNN, mlp


def _mv(M, v):
    """行列 × ベクトル（バッチ）：(B, a, b) × (B, b) → (B, a)."""
    return (M @ v.unsqueeze(-1)).squeeze(-1)


def _mtv(M, v):
    """転置 × ベクトル（バッチ）：(B, a, b)ᵀ × (B, a) → (B, b)."""
    return (M.transpose(1, 2) @ v.unsqueeze(-1)).squeeze(-1)


class PHNNDG(PHNN):
    """PHNN の 1 刻みを，Gonzalez の中点の離散勾配で解く版.

    x' = x + h·[(J(x̄) − R(x̄))·∇̄H(x, x') + G(x̄)·ū]，x̄ = (x + x')/2，h = dt/substeps
      ∇̄H(x, x') = ∇H(x̄) + [H(x') − H(x) − ∇H(x̄)·Δx]/(|Δx|² + ε)·Δx（Δx = x' − x，ε = 1e-12。Δx → 0 で ∇H(x)）
        どの x' でも ∇̄H(x, x')·Δx = H(x') − H(x)（ε の分と丸めを除いて）
      ū：input_interp="linear" なら小刻みの中点での u_k と u_{k+1} の線形補間（substeps = 1 なら (u_k + u_{k+1})/2），
        "zoh" なら u_k（PHNN の input_interp と同じ意味）
      ∇H は tanh の MLP を手で逆にたどって式で計算する（PHNN の自動微分と同じ値。自動微分を入れ子にしないので速く，
      torch.compile できる。PHNN の RK4 は二重の逆伝播になり compile できない）
    陰的なので不動点反復で解く：x'⁽⁰⁾ = x，x'⁽ⁱ⁺¹⁾ = x + h·[(J − R)(x̄⁽ⁱ⁾)·∇̄H(x, x'⁽ⁱ⁾) + G(x̄⁽ⁱ⁾)·ū] を dg_iters 回
      （1 回目は陽的 Euler。縮小の率はおよそ (h/2)·‖(J − R)∇²H‖。学習済みの PHNN の重み・dt 0.3 で中央値 ≈ 0.17）
    エネルギーの収支：離散の collocated 出力 ȳ = G(x̄)ᵀ∇̄H(x, x') に対して ΔH = H(x') − H(x) = ∇̄Hᵀ·Δx。
      反復が収束していれば Δx = h[(J − R)∇̄H + Gū] なので ΔH = −h·∇̄HᵀR∇̄H + h·ȳᵀū ≤ h·ȳᵀū
      （どの刻み幅でも。R = AAᵀ ⪰ 0，J は歪対称）。反復を打ち切ると，∇̄Hᵀ·(残差) の分だけ破れうる（符号は決まらない）
    energy_fix=True：反復の後，計算した値で ΔH ≤ h·ȳᵀū を確かめ，成り立たない行（と有限でない行）は
      入力だけの陽的な刻み x' = x + h·G(x)·ū に置き換え，その行の出力を ȳ = G(x)ᵀ∇̄H(x, x') とする
      （離散勾配の恒等式から ΔH = ∇̄Hᵀ·hG(x)ū = h·ȳᵀū。等号が丸めの範囲で成り立つ）。
      保証：反復の回数・刻み幅・パラメータによらず，すべての刻みで H(x_{k+1}) − H(x_k) ≤ h·ȳ_kᵀū_k
        （受け入れた行は計算した値のとおり。置き換えた行は ε の分と丸め（相対で float64 は 1e-14，float32 は 1e-7 程度）を
        除いて等号）。H は下に有界（½softplus(c)|x|² ＋ 有界な tanh の MLP）なので (ū, ȳ) について受動的。入力が 0 なら H は
        増えないので，状態は有界（H は |x| → ∞ で ∞）。
      置き換えた刻みでは内部のダイナミクス（J − R）が 1 刻み止まり精度が落ちる（反復が収束していればほぼ起きない）。
      置き換えの割合は反復の回数に単調でない：打ち切りの誤差がエネルギーを増やすか減らすかが回数で変わる（線形の回転 θ = hω
      なら |x'|²/|x|² − 1 は K = 1: +θ²，2: +θ⁴/4，3: −θ⁴/4，4: −θ⁶/16，5: +θ⁶/16）。散逸の小さい系では，増やす向きの回数で
      置き換えが増える（scripts/test_phnn_dg.py）。
      track_reject=True なら置き換えた行の数を n_reject・n_checked に数える（試験用。compile しないとき）
    出力：
      "general"   ：y = C·x + MLP_h(x)（PHNN と同じ。受動性の保証は内部の (ū, ȳ) についてだけ）
      "collocated"：y = G(x)ᵀ∇H(x)（PHNN と同じ。標本の時刻の値で，ȳ とは違う）
      "position"  ：出力の座標 s（n_u 個，y = s + b）を状態に入れ，H もその関数にした pH 系（機械系の「入力 = 力，出力 = 変位」の形）
        状態 X = (x, s)，H(X) = ½softplus(c)|X|² + MLP_H(X)，J, R, G も X の関数（大きさ n_x）。
          ẋ = (J − R)∇ₓH + G·(u − ∇ₛH)，ṡ = Gᵀ∇ₓH
          （全体の構造は J̃ = [[J, −G], [Gᵀ, 0]]，R̃ = diag(R, 0)，G̃ = [G; 0]。∇ₛH は出力の座標にかかるばねの力）
        離散勾配で解けば ΔH = −h∇̄ₓHᵀR∇̄ₓH + ū·Δs ≤ ū·Δy。energy_fix では ΔH ≤ ū·Δs を確かめ，成り立たない行はその刻みで
        状態を動かさない（ΔH = 0 = ū·Δs）。よって substeps = 1，input_interp="linear"，feedthrough=False なら
        H(X_{k+1}) − H(X_k) ≤ ½(u_k + u_{k+1})·(y_{k+1} − y_k) が反復の回数によらず厳密（eval_hyst の供給エネルギー W と
        同じ形。PHHyst の position 出力と同じく（u, ẏ）の対で受動的。他の系とつなぐ試験の意味で受動的になる形）
        H・J・R・G の MLP は入力が n_x + n_u になるので，初期値は PHNN と同じにはならない
    """

    def __init__(self, n_u: int, n_y: int, n_x: int = 2, width: int = 16, dt: float = 0.1,
                 output: str = "general", feedthrough: bool = False, input_interp: str = "zoh",
                 dg_iters: int = 5, energy_fix: bool = False, substeps: int = 1, eps: float = 1e-12,
                 track_reject: bool = False) -> None:
        if output not in ("general", "collocated", "position"):
            raise ValueError(output)
        if dg_iters < 1:
            raise ValueError("dg_iters >= 1")
        super().__init__(n_u, n_y, n_x=n_x, width=width, dt=dt, output=output, feedthrough=feedthrough,
                         input_interp=input_interp)
        self.n_i = n_x                                           # J・R の大きさ（内部の状態の次元）
        self.n_h = n_x                                           # H の引数の次元
        self.dg_iters, self.energy_fix, self.substeps, self.eps = dg_iters, energy_fix, substeps, eps
        self.track_reject = track_reject
        self.n_reject, self.n_checked = 0, 0
        if output == "position":
            if n_y != n_u:
                raise ValueError("output='position' は n_y = n_u のときだけ")
            n_h = n_x + n_u
            self.n_h = self.n_x = n_h                            # エンコーダが推定する状態 X = (x, s)
            self.H = mlp(n_h, width, 1)
            self.Bj = mlp(n_h, width, n_x * n_x)
            self.A = mlp(n_h, width, n_x * n_x)
            self.G = mlp(n_h, width, n_x * n_u)
            self.y_bias = nn.Parameter(torch.zeros(n_y))
        if not all(isinstance(m, (nn.Linear, nn.Tanh)) for m in self.H):
            raise NotImplementedError("H の MLP は Linear と Tanh だけを想定")

    # --- 部品 ---
    def _mats(self, x):
        n = self.n_i
        Bm = self.Bj(x).view(-1, n, n); Am = self.A(x).view(-1, n, n)
        return Bm - Bm.transpose(1, 2), Am @ Am.transpose(1, 2), self.G(x).view(-1, n, self.n_u)

    def _Gm(self, x):
        return self.G(x).view(-1, self.n_i, self.n_u)

    def _H_grad(self, x):
        """(H(x), ∇H(x))。tanh の MLP を前向きに計算し，逆向きに手でたどる（値は hamiltonian(x) と同じ演算）."""
        a, ts = x, []
        for mod in self.H:
            if isinstance(mod, nn.Linear):
                a = mod(a)
            else:
                a = torch.tanh(a); ts.append(a)
        lins = [mod for mod in self.H if isinstance(mod, nn.Linear)]
        g = lins[-1].weight.expand(x.shape[0], -1)              # ∂MLP/∂(最後の隠れ層)（出力は 1 個）
        for lin, t in zip(reversed(lins[:-1]), reversed(ts)):
            g = (g * (1 - t * t)) @ lin.weight
        c = F.softplus(self.c)
        return 0.5 * c * (x**2).sum(1, keepdim=True) + a, c * x + g

    def grad_H(self, x):
        return self._H_grad(x)[1]

    def disc_grad(self, x, x1, H0=None):
        """Gonzalez の中点の離散勾配 ∇̄H(x, x1)。返り値 (∇̄H, H(x1), x̄)."""
        H0 = self.hamiltonian(x) if H0 is None else H0
        xm, dx = 0.5 * (x + x1), x1 - x
        gm = self._H_grad(xm)[1]
        H1 = self.hamiltonian(x1)
        r = (H1 - H0 - (gm * dx).sum(1, keepdim=True)) / ((dx * dx).sum(1, keepdim=True) + self.eps)
        return gm + r * dx, H1, xm

    def _field(self, xm, g, ub):
        """構造の行列を xm で，勾配を g として，(J̃ − R̃)·g + G̃·ū."""
        J, R, G = self._mats(xm)
        if self.output_kind != "position":
            return _mv(J - R, g) + _mv(G, ub)
        n = self.n_i
        gx, gs = g[:, :n], g[:, n:]
        return torch.cat([_mv(J - R, gx) + _mv(G, ub - gs), _mtv(G, gx)], 1)

    def _sub(self, x, ub, h, need_supply: bool):
        """1 小刻み（H の状態 x）。返り値 (x', 供給)（need_supply でも energy_fix でもなければ供給 = None）.
        供給は general・collocated なら h·ȳᵀū，position なら ū·Δs."""
        H0, g0 = self._H_grad(x)
        x1 = x + h * self._field(x, g0, ub)                      # 1 回目（x' = x から：∇̄H(x, x) = ∇H(x)。陽的 Euler）
        for _ in range(self.dg_iters - 1):
            dg, _, xm = self.disc_grad(x, x1, H0)
            x1 = x + h * self._field(xm, dg, ub)
        if not (need_supply or self.energy_fix):
            return x1, None
        fin = torch.isfinite(x1).all(1, keepdim=True)
        if self.output_kind == "position":
            n = self.n_i
            sup = (ub * (x1[:, n:] - x[:, n:])).sum(1, keepdim=True)
            if self.energy_fix:
                ok = (self.hamiltonian(x1) - H0 <= sup) & fin
                x1 = torch.where(ok, x1, x)                      # 置き換え：その刻みは動かさない（ΔH = 0 = ū·Δs）
                sup = torch.where(ok, sup, torch.zeros_like(sup))
        else:
            dg, H1, xm = self.disc_grad(x, x1, H0)
            sup = h * (_mtv(self._Gm(xm), dg) * ub).sum(1, keepdim=True)    # h·ȳᵀū，ȳ = G(x̄)ᵀ∇̄H(x, x')
            if self.energy_fix:
                ok = (H1 - H0 <= sup) & fin
                G0 = self._Gm(x)
                xf = x + h * _mv(G0, ub)                         # 置き換え：入力だけの陽的な刻み
                dgf = self.disc_grad(x, xf, H0)[0]
                x1 = torch.where(ok, x1, xf)
                sup = torch.where(ok, sup, h * (_mtv(G0, dgf) * ub).sum(1, keepdim=True))   # ȳ = G(x)ᵀ∇̄H(x, x')
        if self.energy_fix and self.track_reject:
            self.n_reject += int((~ok).sum()); self.n_checked += ok.numel()
        return x1, sup

    # --- 1 標本 ---
    def step(self, x, u, u_next=None, return_supply=False):
        S = self.substeps
        h = self.dt / S
        un = u_next if (u_next is not None and self.uses_next_input) else u
        supply = torch.zeros_like(x[:, :1])
        for i in range(S):
            ub = u + (un - u) * ((i + 0.5) / S)                  # 小刻みの中点での入力（zoh なら u_k）
            x, sup = self._sub(x, ub, h, return_supply)
            if return_supply:
                supply = supply + sup
        return (x, supply) if return_supply else x

    def output(self, x, u=None):
        if self.output_kind == "position":
            y = x[:, self.n_i:] + self.y_bias
            return y + self.D(u) if self.D is not None else y
        return super().output(x, u)

    def energy(self, x):
        return self.hamiltonian(x)


MODELS = {"phnn_dg": PHNNDG}
