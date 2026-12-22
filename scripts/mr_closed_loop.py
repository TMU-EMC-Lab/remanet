#!/usr/bin/env python3
"""追加検証：学習済みの MR ダンパのモデルを減衰のない 1 自由度の構造につないだ閉ループで，受動性の保証が効く場面を探す（10-24）.

つなぎ方（物理の単位は SI。ダンパの入力の速度だけ cm/s）
  構造：質量 m，ばね k（減衰なし），変位 x [m]，速度 v [m/s]。外力 P（調和の加振のときだけ）
  陰的な中点則：x_{k+1} = x_k + Δt·v̄_k，m(v_{k+1} − v_k) = Δt·(−k(x_k + x_{k+1})/2 + f_k + P_k)，v̄_k = (v_k + v_{k+1})/2
    → 構造のエネルギー E_s = ½mv² + ½kx² は厳密に E_s(k+1) − E_s(k) = Δt·(f_k + P_k)·v̄_k（丸めを除く）
  ダンパ：入力の標本 V_k = 100·v̄_k + c₀ [cm/s]（標本 k の間の平均の速度 = 中点の速度。HystPort の Δq_k = g·u_k と同じ読み方），
    出力の力 F_k [N] を標本 k の間ずっと構造に加える。構造が受ける力 f_k = −s·(F_k − F_rest)
    （s = sign(mean(F·V)) = −1：データの力はダンパが加振機を押し返す向き。s(F − F₀)V がダンパの吸う仕事率）
  よって構造の側の収支は −Δt·s(F_k − F_rest)·v̄_k，ダンパの標本の供給 s(F_k − F₀)(V_k − ū)Δt と符号だけ違う（c₀ = ū，F_rest = F₀ のとき厳密）
  代数ループ（F_k が V_k に直達し，V_k が F_k で決まる）は，スカラーの方程式 g(v̄) = v̄ − a_k − b·f(v̄) = 0 をニュートン法
    （微分は autograd，傾きが小さい・発散しそうなときは不動点の一歩）で解き，収束しない要素だけ二分法に切り替える。残差を記録する
  一定の力の偏り：構造に加える力から F_rest（そのモデルを「速度の 0」の一定の入力で 2000 標本（10 s）回した最後の出力）を引く
    （提案と受動 REN の「モデルの 0」では F_rest = F₀ そのもの。一定の荷重として残す代わりに引いた。引かなくても一定の荷重は
    つり合いの位置をずらすだけで仕事の収支には効かないが，黒箱の偏りは学習の平均の力と同じとは限らないので，各モデルの静止の出力をそろえて引く）
速度の 0（2 通り。どちらも全モデルで回す）
  model：各モデルの速度の 0。提案・順序なし・受動 REN・黒箱は正規化した速度の 0（V = ū，学習の 2000 点の平均 0.086 cm/s。
    提案と受動 REN の保証 Σ s(y − F₀)u ≥ (r/g)ΔH はこの速度について成り立つ）。Spencer・Bouc–Wen は学習した速度の偏り u₀ を
    持つので，その 0（w = 0，V = ū − u₀·σ_V）
  phys：物理の 0（V = 0）。保証の端子と 0.086 cm/s ずれる（感度を見るため）
構造の選び方（配置ごとに m・k・初期条件を決める）
  振動数 f ∈ {1, 3, 10, 20, 26, 30, 35, 40} Hz（学習の速度のパワーの 90 % は 1〜10 Hz。26〜35 Hz は SUBNET（3000 反復）の負の仕事の
    探索が見つけた帯域）。離散時間で構造が f で振動するよう，k = m·ω_c²，ω_c = (2/Δt)·tan(πfΔt) と前もって歪める（中点則の周波数の縮み）
  初速度 v₀ = (0.02, 0.05, 0.1, 0.3, 1.0) × 測った最大の速度 15.5 cm/s
  質量は比 R = m·ω·v₀ / F_ref（初期の振幅でのばねの力と，ダンパの降伏の水準の力 F_ref = 40 N の比。データで |V| < 2 cm/s の
    ときの |F − F̄| の平均は 38 N）で決める：R ∈ {4, 40, 400}。クーロン摩擦 F_ref なら振幅は約 R/4 周期で 0 になる
    （R = 400 は構造がほぼ正弦波で動き続ける，周期入力の試験に近い配置）
  自由振動：20 s（4000 標本）。ダンパは静止状態（上の F_rest をとった状態）から
  調和の加振のあと自由振動：v_ref = 0.3·最大の速度で同じ R の質量，P(t) = P₀ sin(2πft)（t < 4 s），P₀/F_ref ∈ {0.5, 1}（どちらもクーロン摩擦 F_ref の共振の
    しきい値 P₀ = 4F_ref/π ≈ 1.27 F_ref より下。高い振動数の軽い質量では速度が測った範囲を超えるので，範囲の中の配置も別に数える），計 20 s
量
  D(k) = E_s(k) − E_s(0) − W_ext(k)（W_ext = Σ Δt·P_j·v̄_j）= ダンパが構造に渡した正味のエネルギー。静止状態（蓄積が最小）から
    始めた受動的なダンパなら，どの蓄積関数でも D(k) ≤ 0。基準 E_ref = E_s(0) + Σ|Δt P v̄|。自由振動では max E_s/E_s(0) = 1 + max D/E_ref
  提案・順序なし・受動 REN は D_tot(k) = D(k) + C·(H(x_k) − H(x_0)) も（C = 0.01·(r/g)·σ_F·σ_V·Δt [J]（HystPort），
    0.01·σ_F·σ_V·Δt（受動 REN。energy に r/2 を含む））。「model」の 0 の提案と受動 REN では定理により D_tot ≤ 0
  持続：最後の 2 s の速度の RMS が前の 2 s 以上，かつ v_ref の 1 % 以上。発散：有限でないか |v| > 10 × 最大の速度
  ほかに |V| と |F − F_rest| の最大，ループの残差，最後の 4 s の振動数（速度の 0 交差）

  OMP_NUM_THREADS=2 $REMANET_PYTHON scripts/mr_closed_loop.py --model proposed --seed 0 --out <dir>
  OMP_NUM_THREADS=2 $DEEPSI_PYTHON scripts/mr_closed_loop.py --model subnet3k --seed 0 --out <dir>
  $REMANET_PYTHON scripts/mr_closed_loop.py --summarize --out <dir>
結果：<out>/res_<model>_s<seed>.json（配置ごとの量）と traj_<model>_s<seed>.npz（20 標本ごとの E_s・D・D_tot・v）。
11-05 に足した記録（既存の量は変えない）：符号つきのずれの累積 Msig の最大・最小，モデル自身の収支 C·ΔH − 自分の端子の供給 の最大，
  ジュールでの「超過 ＋ ずれの絶対値の累積」と「超過 − 符号つきのずれ」の全標本での最大，ニュートン法が収束しなかった求解の一覧（meta.loop_fail）。
11-06 に足した，代数ループに解がない標本の更新（包含の解。--no-inclusion で前の扱いに戻る）：
  提案の内部変数の経路は負荷と除荷を sgn(z·Δq) で選ぶので，中点の z が 0 をまたぐ所で力 f(v̄) が跳ぶ。直線 v̄ − a = b f(v̄) が
  跳びを横切ると解がない（前は跳びの位置 v* で片側の力を使い，構造とダンパの速度が残差のぶんずれたまま進めていた）。
  二分法で跳びの位置 v*（区間の幅 1e-15 m/s 以下）を挟んだら，両側の極限の力 f⁻, f⁺ の凸結合 θf⁻ + (1−θ)f⁺ をループの式が厳密に
  成り立つよう選び（θ ∈ [0, 1]），次の状態は両側の状態 x⁻, x⁺ のうち蓄積 H の小さいほうにする。両側でそれぞれ
  s(y^± − F₀)Δq ≥ r(H(x^±) − H(x_k)) なので，凸結合の供給 ≥ r(θH(x⁻) + (1−θ)H(x⁺) − H(x_k)) ≥ r(min H(x^±) − H(x_k))。
  よって端子の不等式はこの標本でも成り立ち（Δq の差 1e-15 程度の丸めを除く），ループの残差は 0 になる。蓄積のないモデルは θ の大きい側の状態をとる
モデル自身の 1 標本の残差の記録（既存の量は変えない）：累積の残差 B_k = C·(H(x_{k+1}) − H(x_0)) − Σ_{j≤k} C s(y_j − F₀)u_j に対して
  b_k = B_k − B_{k−1} の最大（own_step_max_*）と，b_k，B_k が 1e-6·E_ref(k) を超えた標本の数。集計は scripts/e67_mr_one_step_residuals.py。
  重みが非負の PI 型（PIPort，nonneg）にも蓄積 Σ w_j z_j²/2 と換算 C = 0.01·(r/g)·σ_F·σ_V·Δt を与える（HystPort と同じ形）。
  results/final の pi_nonneg_tables と kirch_mr_tables は，この換算を入れる前の出力から作ったので，PI 型の D_tot は「–」のままである
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))

# （鍵，表示名，条件，種類）
MODELS = [
    ("proposed", "提案", "hystport_n_hyst-4", "torch"),
    ("free", "順序なし", "hystport_n_hyst-4_hyst-free", "torch"),
    ("subnet3k", "SUBNET（3000 反復）", "subnet_deepsi_it3000", "subnet"),
    ("subnet20k", "SUBNET（2 万反復）", "subnet_deepsi_default", "subnet"),
    ("ssnn", "SS-NN", "ssnn_n_x-4_width-15", "torch"),
    ("gru", "GRU", "gru_n_h-8", "torch"),
    ("lstm", "LSTM", "lstm_n_h-8", "torch"),
    ("dynonet", "dynoNet 型", "wh_nn_n_ch-8_n_mid-4_f2-True", "torch"),
    ("gpnarx", "GP-NARX", "gp_narx_valsel", "gp"),
    ("ren", "受動 REN", "ren_passive_n_x-4_n_v-16", "torch"),
    ("spencer", "Spencer ら", "mr_spencer", "torch"),
    ("bw", "Bouc–Wen＋粘性", "mr_boucwen", "torch"),
    # 速度の中心を物理の 0 にして学習し直した版（mrdamper.py --vel-center zero，10-24）。正規化した速度の 0 = 物理の 0 なので
    # 「model」と「phys」の 0 は同じ（どちらの行も回す）
    ("proposed_vzero", "提案（物理の 0）", "hystport_n_hyst-4_vzero", "torch"),
    ("free_vzero", "順序なし（物理の 0）", "hystport_n_hyst-4_hyst-free_vzero", "torch"),
    # 11-05（E55，課題 B・C）：MR ダンパの pH NN（RK4・離散勾配）と DMLP（物理の 0 点）。条件は --cond で差し替えられる（大きさを検証で選ぶため）
    ("phnn_rk4", "pH NN（RK4）", "phnn_port_n_x-3_dt-0.3_vzero", "torch"),
    ("phnn_dg", "pH NN（離散勾配）", "phnn_dg_port_n_x-3_dt-0.3_dg_iters-5_energy_fix-True_vzero", "torch"),
    ("dmlp", "DMLP", "dmlp_n_x-4_width-32_layers-2_vzero", "torch"),
    # 11-06（E55，課題 I）：Okamoto & Kojima の公式のモデル（oscsysid/ddm_port.py，前進 Euler）。専用の venv で回す
    ("ddm", "散逸的な neural ODE（公式のモデル）", "ddm_port_n_x-3_dt-0.3_eps_P-1.0_vzero", "torch"),
    # 11-06（E55，課題 J）：提案の緩和なし（今の版。物理の 0）
    ("relax_none_vzero", "提案の緩和なし（物理の 0）", "hystport_n_hyst-4_relax-none_vzero", "torch"),
    # 11-06（E55，課題 M）：静止で 0 になる緩和（物理の 0）
    ("relax_path_vzero", "提案の静止で 0 の緩和（物理の 0）", "hystport_n_hyst-4_relax-path_g_max-100_vzero", "torch"),
    # 11-06（E55 の切り分け）：順序の制約なし × 静止で 0 の緩和，緩和の速さが |z| だけに依る型
    ("free_path_vzero", "順序なし × 静止で 0 の緩和（物理の 0）", "hystport_n_hyst-4_hyst-free_relax-path_g_max-100_vzero", "torch"),
    ("relax_zpath_vzero", "緩和の速さが |z| だけに依る型（物理の 0）", "hystport_n_hyst-4_relax-zpath_g_max-100_vzero", "torch"),
]
MODEL_BY_KEY = {m[0]: m for m in MODELS}

DT = 0.005
N_STEPS = 4000                  # 20 s
N_SETTLE = 2000                 # 静止の出力をとるための助走（10 s）
F_REF = 40.0                    # N
FREQS = [1.0, 3.0, 10.0, 20.0, 26.0, 30.0, 35.0, 40.0]
V0_FRACS = [0.02, 0.05, 0.1, 0.3, 1.0]
RATIOS = [4.0, 40.0, 400.0]
EXC_V_FRAC, EXC_T, EXC_P = 0.3, 4.0, [0.5, 1.0]
ZEROS = ["model", "phys"]
DEC = 20                        # 軌道を残す間隔（標本）
TOL_G = 1e-13                   # ループの残差の許容（m/s）
INCLUSION = True                # 解がない標本で包含の解を使う（11-06。--no-inclusion で前の扱い）
THRS = [1e-6, 1e-5, 1e-4]       # 集計：エネルギーの超過 D / E_ref のしきい値（10-24 夜に追加）


# ---------------------------------------------------------------------------------------------------------------- データ
def mr_stats():
    d = np.load(ROOT / "data" / "mrdamper" / "data.npz"); V, Fo = d["V"].astype(float), d["F"].astype(float)
    cfg = json.loads((ROOT / "data" / "mrdamper" / "config.json").read_text())
    n = 2000
    return {"um": float(V[:n].mean()), "us": float(V[:n].std()), "ym": float(Fo[:n].mean()), "ys": float(Fo[:n].std()),
            "sign": float(np.sign(cfg["mean_FV_train"])), "dt": float(cfg["Ts"]),
            "vmax": float(np.abs(V).max()), "fmax": float(np.abs(Fo - Fo[:n].mean()).max()),
            "f_lowv": float(np.abs(Fo[:n][np.abs(V[:n]) < 2] - Fo[:n].mean()).mean())}


# ---------------------------------------------------------------------------------------------------------------- 配置
def configs(st):
    vmax = st["vmax"] / 100.0                                   # m/s
    cf = []
    for zero in ZEROS:
        for f in FREQS:
            wd = 2 * math.pi * f
            wc = (2 / DT) * math.tan(wd * DT / 2)
            for R in RATIOS:
                for fr in V0_FRACS:
                    v0 = fr * vmax
                    m = R * F_REF / (wd * v0)
                    cf.append({"zero": zero, "kind": "free", "f": f, "R": R, "v0_frac": fr, "v0": v0, "m": m, "k": m * wc**2,
                               "P0": 0.0, "T_exc": 0.0})
                for pr in EXC_P:
                    v0 = EXC_V_FRAC * vmax
                    m = R * F_REF / (wd * v0)
                    cf.append({"zero": zero, "kind": "exc", "f": f, "R": R, "v0_frac": 0.0, "v0": 0.0, "m": m, "k": m * wc**2,
                               "P0": pr * F_REF, "T_exc": EXC_T, "v_ref_frac": EXC_V_FRAC})
    return cf


# ---------------------------------------------------------------------------------------------------------------- モデル
def find_run(roots, cond, seed, files=("best.pt", "best_state.pt", "gp.pt")):
    for r in roots:
        d = Path(r) / "mrdamper" / cond / f"s{seed}"
        if (d / "result.json").exists() and any((d / f).exists() for f in files):
            return d
    return None


class TorchWrap:
    """mrdamper.py で学習した torch のモデル（output(x, u)，step(x, u)）。正規化した単位."""

    def __init__(self, run: Path, st):
        import mrdamper as MD
        r = json.loads((run / "result.json").read_text())
        a = argparse.Namespace(**r["args"])
        if not hasattr(a, "sign"):
            a.sign = st["sign"]
        torch.set_default_dtype(torch.float64)
        torch.manual_seed(0)
        d = np.load(ROOT / "data" / "mrdamper" / "data.npz")
        un, yn = (d["V"] - st["um"]) / st["us"], (d["F"] - st["ym"]) / st["ys"]
        if a.model == "ssnn":                                   # 線形の初期化（scipy が要る）は重みを読めば上書きされるので飛ばす
            MD.linear_init = lambda u, y, n: (np.eye(n), np.zeros((n, 1)), np.zeros((1, n)), np.zeros((1, 1)))
        model = MD.build(a, un[:a.n_fit], yn[:a.n_fit])
        model.load_state_dict(torch.load(run / "best.pt", map_location="cpu"))
        self.m = model.double().eval()
        for p in self.m.parameters():
            p.requires_grad_(False)
        self.cls = self.m.__class__.__name__
        self.feedthrough = True
        self.dtype = torch.float64
        # 蓄積関数の換算（J）と F₀（正規化）
        self.C = None; self.y0 = None
        if self.cls == "HystPort" or (self.cls == "PIPort" and self.m.op.nonneg):   # 重みが非負の PI 型も同じ換算（蓄積は PIPort.energy）
            g, rr = float(torch.exp(self.m.log_g)), float(torch.exp(self.m.log_r))
            self.C = 0.01 * (rr / g) * st["ys"] * st["us"] * DT
            self.y0 = float(self.m.y0)
        elif self.cls in ("RENPassive", "PHNNPort", "PHNNDGPort", "DMLP", "DDMPort"):   # energy は r（や r/Δt）込みで正規化した供給と同じ単位
            self.C = 0.01 * st["ys"] * st["us"] * DT
            self.y0 = float(self.m.y0) if self.m.y0 is not None else 0.0
        self.u_own0 = 0.0                                       # モデルの速度の 0（正規化）
        if self.cls in ("MRBoucWen", "MRSpencer"):
            self.u_own0 = -float(self.m.u0)

    def init(self, B, uz=None):
        return torch.zeros(B, self.m.n_x, dtype=torch.float64)

    def out(self, x, u):
        return self.m.output(x, u[:, None])[:, 0]

    def step(self, x, u):
        return self.m.step(x, u[:, None])

    def energy(self, x):
        if self.C is None:
            return None
        return self.m.energy(x)[:, 0]


class SubnetWrap:
    """deepSI の SUBNET（h に直達なし：y_k = h(x_k)，x_{k+1} = f(x_k, u_k)）。float32."""

    def __init__(self, run: Path, st):
        import deepsi_subnet as D
        r = json.loads((run / "result.json").read_text())
        a = argparse.Namespace(**{**{"lookahead": False, "feedthrough": False, "layers": 2, "hidden": 64}, **r["args"]})
        assert not a.lookahead and not a.feedthrough
        D.LOOKAHEAD = False
        model = D.build(a)
        model.load_state_dict(torch.load(run / "best_state.pt", map_location="cpu"))
        self.m = model.eval()
        for p in self.m.parameters():
            p.requires_grad_(False)
        self.cls = "SUBNET"; self.feedthrough = False; self.C = None; self.y0 = None; self.u_own0 = 0.0
        self.dtype = torch.float32

    def init(self, B, uz):
        up = uz.float()[:, None].expand(B, self.m.nb).contiguous()
        yp = torch.zeros(B, self.m.na, dtype=torch.float32)
        with torch.no_grad():
            return self.m.encoder(up, yp)

    def out(self, x, u):
        return self.m.h(x).double()

    def step(self, x, u):
        return self.m.f(x, u.float())

    def energy(self, x):
        return None


class GPWrap:
    """GP-NARX：y_k = m(y_{k−1..k−na}, u_k..u_{k−nb})（正規化）。状態は (y の履歴, u の履歴) をつないだもの."""

    def __init__(self, run: Path, st):
        import gp_narx as G
        ck = torch.load(run / "gp.pt", map_location="cpu")
        sel = ck["selected"]
        task = G.MRTask()
        X, y = task.train_set(sel["na"], sel["nb"], np.asarray(ck["subset"]))
        self.pred = G.Predictor(G.GP(X.shape[1], sel["kernel"]), ck["params"], X, y)
        self.na, self.nb = sel["na"], sel["nb"]
        self.cls = "GPNARX"; self.feedthrough = True; self.C = None; self.y0 = None; self.u_own0 = 0.0
        self.dtype = torch.float64

    def init(self, B, uz):
        return torch.cat([torch.zeros(B, self.na, dtype=torch.float64),
                          uz.double()[:, None].expand(B, self.nb)], 1)   # [y_{k−1..k−na}, u_{k−1..k−nb}]

    def out(self, x, u):
        phi = torch.cat([x[:, :self.na], u[:, None], x[:, self.na:]], 1)
        return self.pred.mean(phi)

    def step(self, x, u):
        y = self.out(x, u)
        return torch.cat([y[:, None], x[:, :self.na - 1], u[:, None], x[:, self.na:self.na + self.nb - 1]], 1)

    def energy(self, x):
        return None


def load_model(kind, run, st):
    return {"torch": TorchWrap, "subnet": SubnetWrap, "gp": GPWrap}[kind](run, st)


# ---------------------------------------------------------------------------------------------------------------- 閉ループ
def simulate(W, cf, st, log=print):
    B = len(cf)
    T = lambda key: torch.tensor([c[key] for c in cf], dtype=torch.float64)
    m, k, v0, P0, Texc, fr = T("m"), T("k"), T("v0"), T("P0"), T("T_exc"), T("f")
    um, us, ym, ys, s = st["um"], st["us"], st["ym"], st["ys"], st["sign"]
    vmax = st["vmax"] / 100.0
    # 速度の 0：入力 V = 100·v̄ + c0，正規化 un = (V − um)/us = 100 v̄/us + uz
    uz = torch.tensor([(W.u_own0 if c["zero"] == "model" else -um / us) for c in cf], dtype=torch.float64)
    # 助走：一定の入力 uz で N_SETTLE 標本
    x = W.init(B, uz)                                           # SUBNET・GP-NARX はエンコーダ・遅れの入力の履歴も速度の 0 の一定値に
    ux = uz.to(W.dtype)
    Fh = []
    with torch.no_grad():
        for i in range(N_SETTLE):
            y = W.out(x, ux)
            Fh.append(y.double())
            x = W.step(x, ux)
    Fh = torch.stack(Fh)                                        # (N_SETTLE, B)，正規化
    F_rest_n = Fh[-1].clone()
    settle_drift = (Fh[-200:] - Fh[-1]).abs().amax(0) * ys      # N
    F_rest = ym + ys * F_rest_n                                 # N
    H0 = W.energy(x) if W.C is not None else None
    # 構造
    wc2 = k / m
    den = 1 + wc2 * DT**2 / 4
    bcoef = (DT / (2 * m)) / den
    xs = torch.zeros(B, dtype=torch.float64); vs = v0.clone()
    Es0 = 0.5 * m * vs**2 + 0.5 * k * xs**2
    Wext = torch.zeros(B, dtype=torch.float64); Wabs = torch.zeros(B, dtype=torch.float64)
    Dmax = torch.full((B,), -float("inf"), dtype=torch.float64); Dtot_max = Dmax.clone()
    t_Dmax = torch.zeros(B, dtype=torch.float64)
    Vmax_seen = torch.zeros(B, dtype=torch.float64); Fdev_max = torch.zeros(B, dtype=torch.float64)
    vabs_max = v0.abs().clone(); vbar_max = torch.zeros(B, dtype=torch.float64)
    res_max = torch.zeros(B, dtype=torch.float64); mism = torch.zeros(B, dtype=torch.float64)
    mism_step = torch.zeros(B, dtype=torch.float64)                 # 1 標本の仕事のずれの最大 |Δt·f·(v̄_構造 − v̄_ダンパ)| [J]
    n_bisect = 0; n_newton_max = 0
    alive = torch.ones(B, dtype=torch.bool)
    # 11-05 に足した記録（既存の量は変えない）：符号つきのずれの累積，モデル自身の収支，ジュールでの超過 ± ずれ
    ninf = lambda: torch.full((B,), -float("inf"), dtype=torch.float64)
    msig = torch.zeros(B, dtype=torch.float64)                      # Σ Δt·f·(v̄_構造 − v̄_ダンパ) [J]（生きている間だけ足す）
    mabs_alive = torch.zeros(B, dtype=torch.float64)                # Σ |Δt·f·(v̄_構造 − v̄_ダンパ)| [J]（同上）
    Msig_maxJ, Msig_maxn = ninf(), ninf(); Msig_minJ, Msig_minn = -ninf(), -ninf()
    D_maxJ, DpM_maxJ, DpM_maxn, Dd_maxJ, Dd_maxn = ninf(), ninf(), ninf(), ninf(), ninf()
    S_own = torch.zeros(B, dtype=torch.float64)                     # モデル自身の端子の供給 Σ s(y − F₀)(u − u の 0) [J]
    B_maxJ, B_maxn = ninf(), ninf()
    # 1 標本の残差 b_k = B_k − B_{k−1}（モデル自身の 1 標本の不等式。正なら破れ）。集計は scripts/e67_mr_one_step_residuals.py
    B_prev = torch.zeros(B, dtype=torch.float64)
    b_maxJ, b_maxn, b_incl_maxJ, b_incl_maxn = ninf(), ninf(), ninf(), ninf()
    n_b_over, n_B_over, n_incl_cfg = (torch.zeros(B, dtype=torch.float64) for _ in range(3))
    c_sup = 0.01 * ys * us * DT                                     # 正規化した s(y − y₀)·u の和を J に直す係数
    fails = []                                                      # ニュートン法が収束しなかった求解（二分法に回した要素）
    n_incl = 0; n_nobracket = 0                                     # 包含の解（跳びを挟んだ）の数，区間が見つからなかった数
    t_div = torch.full((B,), float("nan"), dtype=torch.float64)
    win = int(2.0 / DT)
    vsq_prev = torch.zeros(B, dtype=torch.float64); vsq_end = torch.zeros(B, dtype=torch.float64)
    Es_end = torch.zeros(B, dtype=torch.float64)
    zc = torch.zeros(B, dtype=torch.float64); v_last = None
    trajE, trajD, trajDt, trajV = [], [], [], []
    Hk = H0
    t0 = time.time()

    def force_struct(xx, vbar):
        un = 100.0 * vbar / us + uz
        yn = W.out(xx, un.to(W.dtype)).double()
        return -s * (ym + ys * yn - F_rest), yn

    for kk in range(N_STEPS):
        tm = (kk + 0.5) * DT
        P = torch.where(tm < Texc, P0 * torch.sin(2 * math.pi * fr * tm), torch.zeros_like(P0))
        a = (vs + (DT / (2 * m)) * (-k * xs + P)) / den
        # 予測子：前の力
        with torch.no_grad():
            f_pred, _ = force_struct(x, a)
        vb = a + bcoef * f_pred
        incl = {}                                                   # 包含の解の要素：i → (yn_i, xn_i)
        if W.feedthrough:
            conv = torch.zeros(B, dtype=torch.bool)
            for it in range(40):
                vv = vb.detach().clone().requires_grad_(True)
                with torch.enable_grad():
                    ff, _ = force_struct(x, vv)
                    g = vv - a - bcoef * ff
                    dg, = torch.autograd.grad(g.sum(), vv)
                g = g.detach()
                conv = (g.abs() <= TOL_G) | ~alive
                if bool(conv.all()):
                    break
                bad = ~torch.isfinite(dg) | (dg < 0.05)
                dg = torch.where(bad, torch.ones_like(dg), dg)
                step = (g / dg).clamp(-0.5 * vmax, 0.5 * vmax)
                vb = torch.where(conv, vb, vb - step)
            n_newton_max = max(n_newton_max, it + 1)
            if not bool(conv.all()):                            # 二分法に切り替える要素
                idx = (~conv).nonzero()[:, 0]
                n_bisect += int(idx.numel())
                vb = vb.clone()
                with torch.no_grad():
                    for i in idx.tolist():
                        info = {}
                        v_newton = float(vb[i])
                        vb[i] = bisect_one(W, x, i, a[i], bcoef[i], uz[i], F_rest[i], st, vb[i], info)
                        if not info.get("bracket", False):
                            n_nobracket += 1
                        elif INCLUSION and max(abs(info["g_lo"]), abs(info["g_hi"])) > TOL_G:
                            v_s, yi, xi_, ii = inclusion_one(W, x, i, a[i], bcoef[i], uz[i], F_rest[i], st, info["lo"], info["hi"])
                            vb[i] = v_s; incl[i] = (yi, xi_); info.update(ii); n_incl += 1
                        if len(fails) < 20000:
                            fails.append({"k": kk, "cfg": i, "a": float(a[i]), "b": float(bcoef[i]), "uz": float(uz[i]),
                                          "F_rest": float(F_rest[i]), "x": [float(t) for t in x[i].reshape(-1)],
                                          "v_newton": v_newton, "g_newton_prev": float(g[i]), "v": float(vb[i]), **info})
        with torch.no_grad():
            ff, yn = force_struct(x, vb)
            if incl:                                            # 包含の解：力を両側の凸結合に差し替える
                yn = yn.clone(); ff = ff.clone()
                for i, (yi, _) in incl.items():
                    yn[i] = yi; ff[i] = -s * (ym + ys * yi - F_rest[i])
            vstruct = a + bcoef * ff                            # 構造はこの力で厳密に進める
            resid = (vstruct - vb).abs()
            res_max = torch.maximum(res_max, torch.nan_to_num(resid, nan=0.0))
            mstep = torch.nan_to_num((DT * ff * (vstruct - vb)).abs(), nan=0.0)
            mism = mism + mstep
            mism_step = torch.where(alive, torch.maximum(mism_step, mstep), mism_step)
            xn = W.step(x, (100.0 * vb / us + uz).to(W.dtype))
            if incl:                                            # 包含の解：次の状態は両側のうち蓄積の小さいほう
                xn = xn.clone()
                for i, (_, xi_) in incl.items():
                    xn[i] = xi_.to(xn.dtype)
            xs_new = xs + DT * vstruct
            vs_new = 2 * vstruct - vs
            Wk = DT * P * vstruct
            Wext = Wext + Wk; Wabs = Wabs + Wk.abs()
            Fdev = (ym + ys * yn - F_rest).abs()
            Vin = (100.0 * vb + (uz * us + um)).abs()
            # 発散の判定
            fin = torch.isfinite(vs_new) & torch.isfinite(xs_new) & (vs_new.abs() < 10 * vmax)
            newly = alive & ~fin
            t_div = torch.where(newly, torch.full_like(t_div, (kk + 1) * DT), t_div)
            alive = alive & fin
            xs = torch.where(alive, xs_new, xs); vs = torch.where(alive, vs_new, vs)
            if xn.dtype != x.dtype:
                xn = xn.to(x.dtype)
            x = torch.where(alive.view(-1, *([1] * (x.dim() - 1))).to(x.device), xn, x)
            Vmax_seen = torch.where(alive, torch.maximum(Vmax_seen, Vin), Vmax_seen)
            Fdev_max = torch.where(alive, torch.maximum(Fdev_max, torch.nan_to_num(Fdev, nan=0.0)), Fdev_max)
            vabs_max = torch.where(alive, torch.maximum(vabs_max, vs.abs()), vabs_max)
            vbar_max = torch.where(alive, torch.maximum(vbar_max, torch.nan_to_num(vb.abs(), nan=0.0)), vbar_max)
            Es = 0.5 * m * vs**2 + 0.5 * k * xs**2
            D = Es - Es0 - Wext
            Eref = Es0 + Wabs
            Dn = D / Eref
            upd = alive & (Dn > Dmax)
            t_Dmax = torch.where(upd, torch.full_like(t_Dmax, (kk + 1) * DT), t_Dmax)
            Dmax = torch.where(alive, torch.maximum(Dmax, Dn), Dmax)
            if W.C is not None:
                Hk = W.energy(x)
                Dt = (D + W.C * (Hk - H0)) / Eref
                Dtot_max = torch.where(alive, torch.maximum(Dtot_max, Dt), Dtot_max)
            else:
                Dt = torch.full_like(D, float("nan"))
            # 11-05 に足した記録
            zero_ = torch.zeros_like(D)
            ms_sig = torch.where(alive, torch.nan_to_num(DT * ff * (vstruct - vb), nan=0.0, posinf=0.0, neginf=0.0), zero_)
            msig = msig + ms_sig; mabs_alive = mabs_alive + ms_sig.abs()
            umax = lambda cur, val: torch.where(alive, torch.maximum(cur, val), cur)
            umin = lambda cur, val: torch.where(alive, torch.minimum(cur, val), cur)
            Msig_maxJ, Msig_maxn = umax(Msig_maxJ, msig), umax(Msig_maxn, msig / Eref)
            Msig_minJ, Msig_minn = umin(Msig_minJ, msig), umin(Msig_minn, msig / Eref)
            D_maxJ = umax(D_maxJ, D)
            DpM_maxJ, DpM_maxn = umax(DpM_maxJ, D + mabs_alive), umax(DpM_maxn, (D + mabs_alive) / Eref)
            Dd_maxJ, Dd_maxn = umax(Dd_maxJ, D - msig), umax(Dd_maxn, (D - msig) / Eref)    # ダンパが見た速度での仕事（ずれを引いた超過）
            if W.C is not None:
                sup = c_sup * s * (yn - W.y0) * (100.0 * vb / us + uz)
                S_own = S_own + torch.where(alive, torch.nan_to_num(sup, nan=0.0, posinf=0.0, neginf=0.0), zero_)
                Bk = W.C * (Hk - H0) - S_own
                B_maxJ, B_maxn = umax(B_maxJ, Bk), umax(B_maxn, Bk / Eref)
                bk = torch.where(alive, torch.nan_to_num(Bk - B_prev, nan=0.0), zero_); B_prev = Bk
                b_maxJ, b_maxn = umax(b_maxJ, bk), umax(b_maxn, bk / Eref)
                n_b_over = n_b_over + (alive & (bk / Eref > TOL_D)).double(); n_B_over = n_B_over + (alive & (Bk / Eref > TOL_D)).double()
                if incl:                                        # 跳びの処理を使った標本だけの最大
                    im = torch.zeros(B, dtype=torch.bool); im[list(incl)] = True
                    n_incl_cfg = n_incl_cfg + im.double()
                    b_incl_maxJ = torch.where(im, umax(b_incl_maxJ, bk), b_incl_maxJ)
                    b_incl_maxn = torch.where(im, umax(b_incl_maxn, bk / Eref), b_incl_maxn)
            if kk >= N_STEPS - 2 * win:
                if kk < N_STEPS - win:
                    vsq_prev += vs**2
                else:
                    vsq_end += vs**2; Es_end += Es
            if kk >= N_STEPS - 2 * win:                         # 最後の 4 s の 0 交差
                if v_last is not None:
                    zc += ((v_last * vs) < 0).double()
                v_last = vs.clone()
            if (kk + 1) % DEC == 0:
                trajE.append(Es.float()); trajD.append(Dn.float()); trajDt.append(Dt.float()); trajV.append(vs.float())
        if kk % 1000 == 999:
            log(f"  {kk + 1} 標本 {time.time() - t0:.0f} s，生きている {int(alive.sum())}/{B}，ニュートンの最大 {n_newton_max}，二分法 {n_bisect}")
    v_rms_prev = torch.sqrt(vsq_prev / win); v_rms_end = torch.sqrt(vsq_end / win)
    v_ref = torch.where(v0 > 0, v0, vabs_max)
    sustained = alive & (v_rms_end >= v_rms_prev) & (v_rms_end >= 0.01 * v_ref)
    f_late = zc / 2 / (2 * win * DT)
    E_ref_fin = Es0 + Wabs
    out = []
    L = lambda t: [None if not math.isfinite(float(v)) else float(v) for v in t]
    cols = {"F_rest": F_rest, "settle_drift_N": settle_drift, "D_max_norm": Dmax, "Dtot_max_norm": Dtot_max, "t_Dmax": t_Dmax,
            "E_ratio_max": 1 + Dmax * E_ref_fin / torch.where(Es0 > 0, Es0, torch.full_like(Es0, float("nan"))),
            "E_end_norm": (Es_end / win) / E_ref_fin, "v_rms_prev": v_rms_prev, "v_rms_end": v_rms_end,
            "Vin_max_cm_s": Vmax_seen, "Vrel_max_cm_s": 100 * vbar_max, "Fdev_max_N": Fdev_max, "v_abs_max": vabs_max, "loop_resid_max": res_max,
            "loop_mismatch_J_norm": mism / E_ref_fin, "loop_mismatch_step_J_norm": mism_step / E_ref_fin, "f_late_Hz": f_late, "t_div": t_div, "W_ext_abs": Wabs, "E_s0": Es0,
            # 11-05 に足した列。_J はジュール，_norm はその時刻の E_ref(k) で割った値の，全標本での最大（最小）
            "Msig_max_J": Msig_maxJ, "Msig_min_J": Msig_minJ, "Msig_max_norm": Msig_maxn, "Msig_min_norm": Msig_minn,
            "Mabs_alive_J": mabs_alive, "D_max_J": D_maxJ, "DplusM_max_J": DpM_maxJ, "DplusM_max_norm": DpM_maxn,
            "Ddamper_max_J": Dd_maxJ, "Ddamper_max_norm": Dd_maxn, "own_balance_max_J": B_maxJ, "own_balance_max_norm": B_maxn,
            # モデル自身の 1 標本の残差 b_k の最大と，b_k・B_k が TOL_D を超えた標本の数（蓄積関数の換算 C のないモデルでは None と 0）
            "own_step_max_J": b_maxJ, "own_step_max_norm": b_maxn, "n_own_step_over": n_b_over, "n_own_balance_over": n_B_over,
            "own_step_incl_max_J": b_incl_maxJ, "own_step_incl_max_norm": b_incl_maxn, "n_incl_steps": n_incl_cfg}
    vals = {kk_: L(v) for kk_, v in cols.items()}
    for i, c in enumerate(cf):
        r = dict(c)
        for kk_ in cols:
            r[kk_] = vals[kk_][i]
        r["alive"] = bool(alive[i]); r["sustained"] = bool(sustained[i])
        out.append(r)
    meta = {"n_bisect": n_bisect, "n_newton_max": n_newton_max, "time_s": time.time() - t0, "loop_fail": fails,
            "inclusion": INCLUSION, "n_inclusion": n_incl, "n_nobracket": n_nobracket}
    traj = {"E_s": torch.stack(trajE).numpy(), "D_norm": torch.stack(trajD).numpy(), "Dtot_norm": torch.stack(trajDt).numpy(),
            "v": torch.stack(trajV).numpy()}
    return out, meta, traj


def bisect_one(W, x, i, a, b, uz, F_rest, st, v_init, info=None):
    """ニュートン法が収束しなかった 1 要素：g(v) = v − a − b f(v) の符号が変わる区間を広げて探し，二分法で解く."""
    us, ym, ys, s = st["us"], st["ym"], st["ys"], st["sign"]
    xi = x[i:i + 1]

    def g(v):
        un = torch.tensor([100.0 * v / us + float(uz)], dtype=W.dtype)
        F = ym + ys * float(W.out(xi, un)[0])
        return v - float(a) - float(b) * (-s * (F - float(F_rest)))

    v0 = float(v_init) if math.isfinite(float(v_init)) else float(a)
    d = max(abs(v0), 1e-4)
    lo, hi = v0 - d, v0 + d
    glo, ghi = g(lo), g(hi)
    for _ in range(60):
        if glo <= 0 <= ghi or ghi <= 0 <= glo:
            break
        d *= 2; lo, hi = v0 - d, v0 + d; glo, ghi = g(lo), g(hi)
    else:
        if info is not None:
            info.update(bracket=False, lo=lo, hi=hi, g_lo=glo, g_hi=ghi)
        return torch.tensor(float(a))
    for _ in range(100):
        mid = 0.5 * (lo + hi); gm = g(mid)
        if (gm <= 0) == (glo <= 0):
            lo, glo = mid, gm
        else:
            hi, ghi = mid, gm
        if hi - lo < 1e-15:
            break
    if info is not None:                                        # 区間の両端の g：連続なら両方ほぼ 0，跳びがあれば符号の違う有限の値が残る
        info.update(bracket=True, lo=lo, hi=hi, g_lo=glo, g_hi=ghi)
    return torch.tensor(0.5 * (lo + hi))


def inclusion_one(W, x, i, a, b, uz, F_rest, st, lo, hi):
    """跳びを挟んだ区間 [lo, hi] での包含の解（冒頭の説明）。返り値：(v*, 正規化した力, 次の状態, 記録)."""
    us, ym, ys, s = st["us"], st["ym"], st["ys"], st["sign"]
    xi = x[i:i + 1]
    v_s = 0.5 * (lo + hi)
    un = lambda v: torch.tensor([100.0 * v / us + float(uz)], dtype=W.dtype)
    y_lo, y_hi = float(W.out(xi, un(lo))[0]), float(W.out(xi, un(hi))[0])
    x_lo, x_hi = W.step(xi, un(lo))[0], W.step(xi, un(hi))[0]
    f = lambda y: -s * (ym + ys * y - float(F_rest))
    f_lo, f_hi = f(y_lo), f(y_hi)
    # v* − a − b(θ f_lo + (1 − θ) f_hi) = 0
    th = (v_s - float(a) - float(b) * f_hi) / (float(b) * (f_lo - f_hi)) if f_lo != f_hi else 0.5
    th_raw = th; th = min(1.0, max(0.0, th))
    y = th * y_lo + (1 - th) * y_hi
    rec = {"theta": th_raw, "y_lo": y_lo, "y_hi": y_hi, "F_jump_N": ys * (y_hi - y_lo)}
    H0 = W.energy(xi)
    if H0 is not None:
        H_lo, H_hi = float(W.energy(x_lo[None])[0]), float(W.energy(x_hi[None])[0])
        side = "lo" if H_lo <= H_hi else "hi"
        rec.update(H_k=float(H0[0]), H_lo=H_lo, H_hi=H_hi)
    else:
        side = "lo" if th >= 0.5 else "hi"
    rec["side"] = side
    rec["resid_after"] = abs(v_s - float(a) - float(b) * f(y))
    return torch.tensor(v_s), torch.tensor(y, dtype=torch.float64), (x_lo if side == "lo" else x_hi), rec


# ---------------------------------------------------------------------------------------------------------------- まとめ
TOL_D = 1e-6                    # エネルギーを生んだとみなす D の正規化した最大（SUBNET の float32 の丸めより十分大きく）


def summarize(out: Path, dest: Path = None):
    """res_*.json をまとめて summary.json と tables.md を書く（dest があればそこへ）。死んだ（発散した）配置は残差の集計から除く."""
    dest = dest or out
    dest.mkdir(parents=True, exist_ok=True)
    rows = {}
    for p in sorted(out.glob("res_*.json")):
        d = json.loads(p.read_text())
        rows.setdefault(d["model"], {})[d["seed"]] = d
    summ = {"tol_D": TOL_D, "models": {}}
    md = []
    for key, label, cond, kind in MODELS:
        if key not in rows:
            continue
        ent = {"label": label, "cond": cond, "n_seeds": len(rows[key])}
        for zero in ZEROS:
            for kindc in ("free", "exc"):
                acc = {"n_rows": 0, "rows_created": 0, "rows_created_inrange": 0, "rows_sustained": 0, "rows_diverged": 0,
                       "seeds_created": 0, "seeds_created_inrange": 0, "seeds_sustained": 0, "seeds_diverged": 0,
                       "seeds_any": 0, "worst_D": None, "worst_Dtot": None, "worst_E_ratio": None, "worst_cfg": None,
                       "loop_resid_max": 0.0, "mismatch_max": 0.0, "freqs_created": {}, "R_created": {}, "v0_created": {},
                       "f_late_sustained": [], "rows_inrange": 0, "seeds_Dtot_pos": 0,
                       "rows_end_above": 0, "seeds_end_above": 0, "worst_D_inrange": None, "f_late_end_above": [],
                       "rows_sus_created": 0, "seeds_sus_created": 0, "rows_R400": 0, "seeds_R400": 0, "n_rows_R400": 0,
                       "rows_selfexc": 0, "seeds_selfexc": 0, "worst_D_R400": None}
                for sd, d in sorted(rows[key].items()):
                    vmax = d["stats"]["vmax"]
                    rr = [r for r in d["rows"] if r["zero"] == zero and r["kind"] == kindc]
                    cre = [r for r in rr if r["D_max_norm"] is not None and r["D_max_norm"] > TOL_D]
                    inr = lambda r: r["Vrel_max_cm_s"] is not None and r["Vrel_max_cm_s"] <= 1.01 * vmax and r["alive"]
                    cre_in = [r for r in cre if inr(r)]
                    sus = [r for r in rr if r["sustained"]]
                    div = [r for r in rr if not r["alive"]]
                    above = [r for r in rr if r["alive"] and r["E_end_norm"] is not None and r["E_end_norm"] > 1.0]
                    sus_cre = [r for r in sus if r in cre]
                    acc["rows_end_above"] += len(above); acc["seeds_end_above"] += bool(above)
                    acc["rows_sus_created"] += len(sus_cre); acc["seeds_sus_created"] += bool(sus_cre)
                    acc["f_late_end_above"] += [(r["f"], r["f_late_Hz"]) for r in above]
                    # 頑健な判定。(B) R = 400 の配置で D > 0.1 %（一定の力の偏りのずれが作る見かけの増加は (ΔF/(R·F_ref))² ≲ 1e-4）
                    # (C) 自励：最後の 2 s の振動のエネルギー m·v_rms² が E_ref を超え，かつ前の 2 s より減っていない
                    r400 = [r for r in rr if r["R"] == 400.0]
                    b400 = [r for r in r400 if r["D_max_norm"] is not None and r["D_max_norm"] > 1e-3]
                    selfexc = [r for r in rr if r["alive"] and r["v_rms_end"] is not None and r["v_rms_end"] >= r["v_rms_prev"]
                               and r["m"] * r["v_rms_end"]**2 > r["E_s0"] + (r["W_ext_abs"] or 0.0)]
                    acc["n_rows_R400"] += len(r400); acc["rows_R400"] += len(b400); acc["seeds_R400"] += bool(b400)
                    acc["rows_selfexc"] += len(selfexc); acc["seeds_selfexc"] += bool(selfexc)
                    for r in r400:
                        if r["D_max_norm"] is not None and (acc["worst_D_R400"] is None or r["D_max_norm"] > acc["worst_D_R400"]):
                            acc["worst_D_R400"] = r["D_max_norm"]
                    for r in rr:
                        if inr(r) and r["D_max_norm"] is not None and (acc["worst_D_inrange"] is None or r["D_max_norm"] > acc["worst_D_inrange"]):
                            acc["worst_D_inrange"] = r["D_max_norm"]
                    acc["n_rows"] += len(rr); acc["rows_created"] += len(cre); acc["rows_created_inrange"] += len(cre_in)
                    acc["rows_sustained"] += len(sus); acc["rows_diverged"] += len(div); acc["rows_inrange"] += sum(inr(r) for r in rr)
                    acc["seeds_created"] += bool(cre); acc["seeds_created_inrange"] += bool(cre_in)
                    acc["seeds_sustained"] += bool(sus); acc["seeds_diverged"] += bool(div)
                    acc["seeds_any"] += bool(cre or sus or div)
                    dt_pos = False
                    for r in rr:
                        if r["D_max_norm"] is not None and (acc["worst_D"] is None or r["D_max_norm"] > acc["worst_D"]):
                            acc["worst_D"] = r["D_max_norm"]
                            acc["worst_cfg"] = {kk: r.get(kk) for kk in ("f", "R", "v0_frac", "P0", "m", "t_Dmax", "Vrel_max_cm_s",
                                                                         "f_late_Hz", "sustained", "alive")} | {"seed": sd}
                        if r["Dtot_max_norm"] is not None:
                            acc["worst_Dtot"] = r["Dtot_max_norm"] if acc["worst_Dtot"] is None else max(acc["worst_Dtot"], r["Dtot_max_norm"])
                            dt_pos |= r["Dtot_max_norm"] > TOL_D
                        if r["E_ratio_max"] is not None:
                            acc["worst_E_ratio"] = r["E_ratio_max"] if acc["worst_E_ratio"] is None else max(acc["worst_E_ratio"], r["E_ratio_max"])
                        if r["alive"]:
                            acc["loop_resid_max"] = max(acc["loop_resid_max"], r["loop_resid_max"] or 0.0)
                            acc["mismatch_max"] = max(acc["mismatch_max"], r["loop_mismatch_J_norm"] or 0.0)
                    acc["seeds_Dtot_pos"] += dt_pos
                    for r in cre:
                        for nm, kk in (("freqs_created", "f"), ("R_created", "R"), ("v0_created", "v0_frac")):
                            acc[nm][str(r[kk])] = acc[nm].get(str(r[kk]), 0) + 1
                    acc["f_late_sustained"] += [r["f_late_Hz"] for r in sus if r["f_late_Hz"] is not None]
                fe = acc.pop("f_late_end_above")
                acc["f_late_over_f_end_above_median"] = float(np.median([b / a for a, b in fe])) if fe else None
                fl = acc.pop("f_late_sustained")
                acc["f_late_sustained_median"] = float(np.median(fl)) if fl else None
                acc["f_late_sustained_range"] = [float(np.min(fl)), float(np.max(fl))] if fl else None
                ent[f"{zero}_{kindc}"] = acc
        summ["models"][key] = ent
    # 速度の 0 ごとに，自由振動と加振を合わせた seed の数（報告の表）
    for key, ent in summ["models"].items():
        for zero in ZEROS:
            u = {"A": set(), "B": set(), "C": set(), "div": set()}
            for sd, d in rows[key].items():
                for r in d["rows"]:
                    if r["zero"] != zero:
                        continue
                    a_ = r["D_max_norm"] is not None and r["D_max_norm"] > TOL_D
                    if a_:
                        u["A"].add(sd)
                    if a_ and r["R"] == 400.0 and r["D_max_norm"] > 1e-3:
                        u["B"].add(sd)
                    if (r["alive"] and r["v_rms_end"] is not None and r["v_rms_end"] >= r["v_rms_prev"]
                            and r["m"] * r["v_rms_end"]**2 > r["E_s0"] + (r["W_ext_abs"] or 0.0)):
                        u["C"].add(sd)
                    if not r["alive"]:
                        u["div"].add(sd)
            ent[f"{zero}_union_seeds"] = {k_: len(v_) for k_, v_ in u.items()}
    # 10-24 夜：しきい値ごとの超過の seed の数，仕事のずれ（1 標本の最大・累積の最大，E_ref に対する比），配置の数，F_rest と F₀
    for key, ent in summ["models"].items():
        for zero in ZEROS:
            ex = {}
            for kindc in ("free", "exc", "all"):
                e = {"n_configs_per_seed": None, "thr": {}}
                for thr in THRS:
                    sd_D, sd_Dt, n_D, n_Dt = set(), set(), 0, 0
                    for sd, d in rows[key].items():
                        rr = [r for r in d["rows"] if r["zero"] == zero and (kindc == "all" or r["kind"] == kindc)]
                        e["n_configs_per_seed"] = len(rr)
                        a_ = [r for r in rr if r["D_max_norm"] is not None and r["D_max_norm"] > thr]
                        b_ = [r for r in rr if r["Dtot_max_norm"] is not None and r["Dtot_max_norm"] > thr]
                        n_D += len(a_); n_Dt += len(b_)
                        if a_:
                            sd_D.add(sd)
                        if b_:
                            sd_Dt.add(sd)
                    e["thr"][f"{thr:g}"] = {"seeds_D": len(sd_D), "rows_D": n_D, "seeds_Dtot": len(sd_Dt), "rows_Dtot": n_Dt}
                alive_rows = [r for d in rows[key].values() for r in d["rows"]
                              if r["zero"] == zero and (kindc == "all" or r["kind"] == kindc) and r["alive"]]
                cum = [r["loop_mismatch_J_norm"] for r in alive_rows if r.get("loop_mismatch_J_norm") is not None]
                stp = [r["loop_mismatch_step_J_norm"] for r in alive_rows if r.get("loop_mismatch_step_J_norm") is not None]
                e["mismatch_cum_max"] = max(cum) if cum else None
                e["mismatch_step_max"] = max(stp) if stp else None          # 古い出力には無い（None）
                dmx = [r["D_max_norm"] for d in rows[key].values() for r in d["rows"]
                       if r["zero"] == zero and (kindc == "all" or r["kind"] == kindc) and r["D_max_norm"] is not None]
                e["D_max_norm_max"] = max(dmx) if dmx else None
                ex[kindc] = e
            ent[f"{zero}_extra"] = ex
        # F_rest と F₀（= ȳ + σ_F·y₀，提案・順序なし・受動 REN）の差の最大 [N]
        fr = []
        for sd, d in rows[key].items():
            if d.get("y0") is None:
                continue
            F0 = d["stats"]["ym"] + d["stats"]["ys"] * d["y0"]
            for zero in ZEROS:
                rz = [r for r in d["rows"] if r["zero"] == zero]
                if zero == "model" or d["stats"]["um"] == 0.0:
                    fr.append(max(abs(r["F_rest"] - F0) for r in rz))
        ent["F_rest_minus_F0_absmax_N"] = max(fr) if fr else None
        ent["stats_um"] = sorted({d["stats"]["um"] for d in rows[key].values()})
    summ["n_configs"] = {"free": len(FREQS) * len(RATIOS) * len(V0_FRACS), "exc": len(FREQS) * len(RATIOS) * len(EXC_P)}
    summ["thresholds"] = THRS
    (dest / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1))
    # 表（Markdown）
    g = lambda v, f="{:.3g}": "–" if v is None else f.format(v)
    for zero in ZEROS:
        for kindc in ("free", "exc"):
            md.append(f"\n### 速度の 0 = {zero}，{'自由振動' if kindc == 'free' else '調和の加振（4 s）→ 自由振動'}\n")
            md.append("| モデル | seed | (A) 初期を超えた seed（配置 / 全体） | (B) R = 400 で 0.1 % 超の seed（配置 / 全体） | (C) 自励した seed（配置） | 発散した seed（配置） | "
                      + ("最大の比 E_s/E_s(0)（範囲の中）" if kindc == "free" else "D の最大 / Σ|外力の仕事|（範囲の中）") + " | 超えた構造の振動数 [Hz] |")
            md.append("|---|---|---|---|---|---|---|---|")
            for key, ent in summ["models"].items():
                a = ent[f"{zero}_{kindc}"]
                off = 1.0 if kindc == "free" else 0.0
                w1 = None if a["worst_D"] is None else a["worst_D"] + off
                w2 = None if a["worst_D_inrange"] is None else a["worst_D_inrange"] + off
                fq = ", ".join(f"{float(k):g}" for k in sorted(a["freqs_created"], key=float)) or "–"
                md.append(f"| {ent['label']} | {ent['n_seeds']} | {a['seeds_created']}（{a['rows_created']} / {a['n_rows']}） | "
                          f"{a['seeds_R400']}（{a['rows_R400']} / {a['n_rows_R400']}） | {a['seeds_selfexc']}（{a['rows_selfexc']}） | {a['seeds_diverged']}（{a['rows_diverged']}） | "
                          f"{g(w1)}（{g(w2)}） | {fq} |")
    md.append("\n### 自由振動と加振を合わせた seed の数（(A)/(B)/(C)/発散）\n")
    md.append("| モデル | model | phys |")
    md.append("|---|---|---|")
    for key, ent in summ["models"].items():
        md.append(f"| {ent['label']} | " + " | ".join("{A}/{B}/{C}/{div}".format(**ent[f'{z}_union_seeds']) for z in ZEROS) + " |")
    md.append("\n### 自分の蓄積関数を含めた収支（D_tot の最大，正規化）\n")
    md.append("| モデル | model・自由 | model・加振 | phys・自由 | phys・加振 | ループの残差の最大 [m/s] |")
    md.append("|---|---|---|---|---|---|")
    for key, ent in summ["models"].items():
        if ent["model_free"]["worst_Dtot"] is None:
            continue
        md.append(f"| {ent['label']} | " + " | ".join(g(ent[f'{z}_{k}']['worst_Dtot']) for z in ZEROS for k in ('free', 'exc'))
                  + f" | {g(max(ent[f'{z}_{k}']['loop_resid_max'] for z in ZEROS for k in ('free', 'exc')))} |")
    md.append("\n### しきい値ごとの超過の seed の数（D / E_ref > しきい値。自由振動と加振を合わせる，括弧は配置の数）と仕事のずれ\n")
    md.append("| モデル | 速度の 0 | " + " | ".join(f"{t:g}" for t in THRS) + " | D_tot > 1e-6 | ずれ（1 標本の最大） | ずれ（累積の最大） |")
    md.append("|---|---|" + "---|" * (len(THRS) + 3))
    for key, ent in summ["models"].items():
        for zero in ZEROS:
            e = ent[f"{zero}_extra"]["all"]
            md.append(f"| {ent['label']} | {zero} | " + " | ".join(f"{e['thr'][f'{t:g}']['seeds_D']}（{e['thr'][f'{t:g}']['rows_D']}）" for t in THRS)
                      + f" | {e['thr']['1e-06']['seeds_Dtot']} | {g(e['mismatch_step_max'])} | {g(e['mismatch_cum_max'])} |")
    (dest / "tables.md").write_text("\n".join(md) + "\n")
    return summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--roots", nargs="*", default=None)
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--summary-out", default=None, help="--summarize の書き出し先（既定は --out。古い結果を上書きしないとき）")
    ap.add_argument("--cond", default=None, help="--model の条件（runs/mrdamper/<cond>）を差し替える（E55 の pH NN・DMLP の大きさ違い）")
    ap.add_argument("--limit", type=int, default=0, help="試験用：配置の数を絞る")
    ap.add_argument("--steps", type=int, default=0, help="試験用：標本の数を変える")
    ap.add_argument("--no-inclusion", action="store_true", help="解がない標本で前の扱い（跳びの片側の力，残差を残す）に戻す")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.summarize:
        dest = Path(a.summary_out) if a.summary_out else out
        summarize(out, dest); print((dest / "tables.md").read_text()); return
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    global N_STEPS, INCLUSION
    if a.no_inclusion:
        INCLUSION = False
    if a.steps:
        N_STEPS = a.steps
    st = mr_stats()
    key, label, cond, kind = MODEL_BY_KEY[a.model]
    if a.cond:
        cond = a.cond
    roots = a.roots or [str(out / "runs"), str(ROOT / "runs")]
    run = find_run(roots, cond, a.seed)
    if run is None:
        print("見つからない：", cond, a.seed); sys.exit(1)
    if kind == "torch":                                         # その run の速度の中心（--vel-center zero なら ū = 0）
        import mrdamper as MD
        if MD.run_vel_center(run) == "zero":
            st = {**st, "um_data": st["um"], "um": 0.0}
    W = load_model(kind, run, st)
    cf = configs(st)
    if a.limit:
        cf = cf[:a.limit]
    print(f"{label} s{a.seed}：{run}，{W.cls}，配置 {len(cf)}，u_own0 = {W.u_own0:.4g}", flush=True)
    rows, meta, traj = simulate(W, cf, st, log=lambda m: print(m, flush=True))
    res = {"model": key, "label": label, "cond": cond, "seed": a.seed, "run": str(run), "cls": W.cls, "u_own0": W.u_own0,
           "C_J": W.C, "y0": W.y0, "stats": st, "meta": meta, "rows": rows,
           "settings": {"DT": DT, "N_STEPS": N_STEPS, "N_SETTLE": N_SETTLE, "F_REF": F_REF, "FREQS": FREQS, "V0_FRACS": V0_FRACS,
                        "RATIOS": RATIOS, "EXC_V_FRAC": EXC_V_FRAC, "EXC_T": EXC_T, "EXC_P": EXC_P, "ZEROS": ZEROS}}
    (out / f"res_{key}_s{a.seed}.json").write_text(json.dumps(res, ensure_ascii=False))
    np.savez_compressed(out / f"traj_{key}_s{a.seed}.npz", **traj)
    print(f"終わり：{meta}", flush=True)


if __name__ == "__main__":
    main()
