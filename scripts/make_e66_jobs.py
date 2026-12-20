#!/usr/bin/env python3
"""E66（11-24）：比較モデルの調整をそろえる再実験の，探索の表（全モデル 24 通り）とジョブの生成.

設計（jobs/E66_README.md）：全モデルに同じ探索をかける。1 モデル × 1 データあたり 24 通り＝規模 4 段階 × 学習率 3 段階 ×
モデルごとの項目 2 段階。1 段目は探索用の seed 100〜102 で今の手順の前半だけ学習し，検証誤差の seed の中央値で設定を選ぶ
（端なら 1 段階だけ広げる。scripts/e66_select.py）。2 段目は選んだ設定を本番の seed で今の手順どおり最後まで学習する。

  python scripts/make_e66_jobs.py table                 # 探索の表（Markdown）を出す
  python scripts/make_e66_jobs.py stage1 [--dry]        # 1 段目のジョブを待ち行列に入れ，runs_e66/manifest_stage1.json を書く
  python scripts/make_e66_jobs.py ext <選択の json>     # 端の延長のジョブ（e66_select.py が呼ぶ）
  python scripts/make_e66_jobs.py stage2 <選択の json>  # 2 段目のジョブ（e66_select.py の最終の選択から）

出力の置き場（runs/ と runs_gpu/ には書かない）：
  1 段目   runs_e66/<データ>/<条件>_lr<学習率>_E66s1/s<seed>          （seed 100〜102）
  2 段目   Bouc–Wen 系：runs_e66/<データ>/<条件>_lr<学習率>_E66/s<seed> → ..._E66cont/s<seed>（E58 の _E55 → _E55cont と同じ形）
           MR：runs_e66/mrdamper/<条件>_lr<学習率>_E66/s<seed>，SUBNET：runs_e66/<データ>/subnet_deepsi_<cfg>_E66/s<seed>
"""
from __future__ import annotations

import os  # noqa: E401
import argparse
import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
REPO = os.environ.get("REMANET_ROOT", ".")
PY = os.environ.get("REMANET_PYTHON", "python")
DSI = os.environ.get("DEEPSI_PYTHON", "python")
DDM = os.environ.get("DDM_PYTHON", "python")
ENV_TORCH = ("export PYTHONPATH=$COMPILE_PYTHONPATH PATH=${GXX_BIN_DIR:-/usr/bin}:/sbin:$PATH "
             "CXX=${CXX:-g++} TORCHINDUCTOR_COMPILE_THREADS=1")
OUT = "runs_e66"
BW = ["boucwen_v1_1p", "boucwen_mem_v1"]
MR = ["mrdamper"]
LIT = ("boucwen_v1_1p",)
SEEDS1 = [100, 101, 102]
LR_BW, LR_MR = [3e-4, 1e-3, 3e-3], [1e-3, 3e-3, 1e-2]
LR_EXT = {tuple(LR_BW): (1e-4, 1e-2), tuple(LR_MR): (3e-4, 3e-2)}
REMA = {"n_path": 2, "dg_iters": 2, "energy_fix": True, "sym": True, "input_interp": "quadratic", "relax": "path", "g_max": 10}


def S(label, kw=None, extra="", est=1.0, mem=1.0):
    """規模の 1 段階：（札，model-kw に足すもの，コマンドに足す引数，1 段目の 1 本の時間の目安 [h]（CPU 1 スレッド，
    GPU の群は 1 群），GPU の群のメモリの目安 [GB]）."""
    return {"label": label, "kw": kw or {}, "extra": extra, "est": est, "mem": mem}


def I(label, kw=None, extra="", tag=""):
    """項目の 1 段階：（札，model-kw に足すもの，コマンドに足す引数，名前に足す札）."""
    return {"label": label, "kw": kw or {}, "extra": extra, "tag": tag}


# ---- モデルごとの探索の表 -------------------------------------------------------------------------------
# runner：train（oscsysid.train を CPU で 1 本ずつ），stacked（train_stacked.py で学習率 × seed を 1 枚の GPU にまとめる），
#         mr（scripts/mrdamper.py を CPU で），subnet（scripts/deepsi_subnet.py を CPU で）
# sizes は小さい順の 4 段階，ext は延長用の（下，上）。cur は今の原稿の設定の（規模，学習率，項目）の番号。
M = []


def model(key, name, data, runner, mdl, base, sizes, ext, item_name, items, cur, why, lrs=None, extra="", py=PY,
          seeds2=None, vel=None, compile_=False, var=None):
    """var：項目が数の属性 1 つ（例 g_max）で計算の形を変えないなら，その名前。GPU の群で項目の 2 段階も 1 つにまとめる
    （train_stacked.py --var）。"""
    M.append(dict(key=key, name=name, data=data, runner=runner, model=mdl, base=base, sizes=sizes, ext=ext,
                  item_name=item_name, items=items, cur=cur, why=why, lrs=lrs or (LR_MR if data == MR else LR_BW),
                  extra=extra, py=py, seeds2=seeds2, vel=vel, compile=compile_, var=var))


# Bouc–Wen 系（1 周期と記憶の系）。学習率の中心は今の 1e-3
model("rema", "RemaNet", BW, "stacked", "phhyst", REMA,
      [S("(1, 8)", {"n_hyst": 1, "width": 8}, est=2.9, mem=6), S("(1, 16)", {"n_hyst": 1, "width": 16}, est=3.1, mem=6),
       S("(2, 16)", {"n_hyst": 2, "width": 16}, est=3.6, mem=7), S("(4, 16)", {"n_hyst": 4, "width": 16}, est=4.4, mem=7)],
      (S("(1, 4)", {"n_hyst": 1, "width": 4}, est=2.5, mem=5), S("(8, 16)", {"n_hyst": 8, "width": 16}, est=10.0, mem=28)),
      "緩和率の上限 g_max", [I("10", {"g_max": 10}), I("100", {"g_max": 100})], (1, 1, 0),
      "規模は（内部変数の数，MLP の幅）。項目の g_max は緩和の速さの上限（MR では 1・10・100 から選んでいた）。どの値でも定理の仮定（順序の制約，"
      "静止で 0 の緩和）は保たれる", extra="--compile", var="g_max")
model("ren_c", "縮小 REN", BW, "train", "ren_contract", {},
      [S("(4, 16)", {"n_x": 4, "n_v": 16}, est=0.3), S("(8, 32)", {"n_x": 8, "n_v": 32}, est=0.5),
       S("(16, 64)", {"n_x": 16, "n_v": 64}, est=1.6), S("(32, 128)", {"n_x": 32, "n_v": 128}, est=5.5)],
      (S("(2, 8)", {"n_x": 2, "n_v": 8}, est=0.25), S("(48, 192)", {"n_x": 48, "n_v": 192}, est=12.0)),
      "縮小率の上限 ᾱ", [I("1.0", {}), I("0.99", {"abar": 0.99}, tag="")], (1, 1, 0),
      "規模は（状態，平衡層のニューロン）。今の候補は 8/32 と 16/64。ᾱ < 1 は縮小の速さの下限を課す（REN の縮小率）")
model("ren_p", "受動 REN", BW, "train", "ren_passive_vel", {},
      [S("(4, 16)", {"n_x": 4, "n_v": 16}, est=0.3), S("(8, 32)", {"n_x": 8, "n_v": 32}, est=0.5),
       S("(16, 64)", {"n_x": 16, "n_v": 64}, est=1.6), S("(32, 128)", {"n_x": 32, "n_v": 128}, est=5.5)],
      (S("(2, 8)", {"n_x": 2, "n_v": 8}, est=0.25), S("(48, 192)", {"n_x": 48, "n_v": 192}, est=12.0)),
      "活性化関数", [I("relu", {}), I("tanh", {"act": "tanh"})], (1, 1, 0),
      "受動 REN は ν ≥ 0 しか保証を保てず ν > 0 は制約を強めるだけなので，項目は平衡層の活性化（relu・tanh。どちらも傾き [0, 1] で保証を保つ）")
model("phnn", "pH NN（RK4）", BW, "stacked", "phnn", {"input_interp": "linear"},   # 11-24：∂H/∂x を vmap の中で torch.func.grad にして GPU でまとめた
      [S("(2, 8)", {"n_x": 2, "width": 8}, est=1.0, mem=4), S("(3, 16)", {"n_x": 3, "width": 16}, est=1.2, mem=5),
       S("(4, 24)", {"n_x": 4, "width": 24}, est=1.5, mem=7), S("(6, 32)", {"n_x": 6, "width": 32}, est=2.0, mem=10)],
      (S("(2, 4)", {"n_x": 2, "width": 4}, est=1.0, mem=4), S("(8, 48)", {"n_x": 8, "width": 48}, est=3.0, mem=16)),
      "内部の刻み dt", [I("0.3", {"dt": 0.3}), I("1.0", {"dt": 1.0})], (1, 1, 0),
      "規模は（状態，MLP の幅）。dt は 1 標本あたりの内部の時間の尺度（MR では 0.3・1.0 を候補にしていた）")
model("phnn_dg", "pH NN（離散勾配＋補正）", BW, "stacked", "phnn_dg", {"input_interp": "linear", "dg_iters": 5, "energy_fix": True},
      [S("(2, 8)", {"n_x": 2, "width": 8}, est=1.0, mem=4), S("(3, 16)", {"n_x": 3, "width": 16}, est=1.2, mem=5),
       S("(4, 24)", {"n_x": 4, "width": 24}, est=1.5, mem=7), S("(6, 32)", {"n_x": 6, "width": 32}, est=2.0, mem=10)],
      (S("(2, 4)", {"n_x": 2, "width": 4}, est=1.0, mem=4), S("(8, 48)", {"n_x": 8, "width": 48}, est=3.0, mem=16)),
      "内部の刻み dt", [I("0.3", {"dt": 0.3}), I("1.0", {"dt": 1.0})], (1, 1, 0),
      "RK4 の pH NN と同じ（速度の出力，エネルギーの補正つき）", extra="--compile")
model("pi", "PI 型", BW, "stacked", "pi_osc", {"input_interp": "quadratic"},
      [S("8", {"n_ops": 8}, est=0.55, mem=4), S("16", {"n_ops": 16}, est=0.6, mem=5), S("32", {"n_ops": 32}, est=0.65, mem=6),
       S("64", {"n_ops": 64}, est=0.7, mem=8)],
      (S("4", {"n_ops": 4}, est=0.55, mem=4), S("128", {"n_ops": 128}, est=0.9, mem=12)),
      "経路の分割 n_path", [I("1", {}), I("2", {"n_path": 2})], (1, 1, 0),
      "規模は停止作用素の数。項目は 1 刻みの間の作用素の経路の分割の数（RemaNet は 2）", extra="--compile")
model("preisach", "Preisach 型", BW, "stacked", "preisach_osc", {"input_interp": "quadratic"},
      [S("8", {"n_levels": 8}, est=0.5, mem=4), S("16", {"n_levels": 16}, est=0.55, mem=5), S("24", {"n_levels": 24}, est=0.6, mem=6),
       S("32", {"n_levels": 32}, est=0.65, mem=8)],
      (S("4", {"n_levels": 4}, est=0.5, mem=4), S("48", {"n_levels": 48}, est=0.8, mem=12)),
      "経路の分割 n_path", [I("1", {}), I("2", {"n_path": 2})], (1, 1, 0),
      "規模はしきい値の格子の段数（リレーは n(n+1)/2 個：36，136，300，528）。項目は PI 型と同じ", extra="--compile")
model("mlpz", "内部変数の発展則を学習する型", BW, "stacked", "phhyst_mlpz",
      {"n_path": 1, "conservative": "verlet", "sym": True, "input_interp": "quadratic"},
      [S("8", {"width": 8}, est=0.6, mem=4), S("16", {"width": 16}, est=0.7, mem=5), S("32", {"width": 32}, est=0.8, mem=6),
       S("64", {"width": 64}, est=1.0, mem=8)],
      (S("4", {"width": 4}, est=0.6, mem=4), S("128", {"width": 128}, est=1.3, mem=12)),
      "経路の分割 n_path", [I("1", {}), I("2", {"n_path": 2})], (1, 1, 0),
      "規模は発展則の MLP の幅。項目は RemaNet と同じ経路の分割", extra="--compile")
model("subnet", "SUBNET", BW, "subnet", None, {},
      [S("(4, 16)", {"nx": 4, "hidden": 16}, est=0.6), S("(6, 32)", {"nx": 6, "hidden": 32}, est=0.7),
       S("(10, 64)", {"nx": 10, "hidden": 64}, est=1.0), S("(16, 128)", {"nx": 16, "hidden": 128}, est=1.8)],
      (S("(2, 8)", {"nx": 2, "hidden": 8}, est=0.5), S("(24, 256)", {"nx": 24, "hidden": 256}, est=4.0)),
      "エンコーダの遅れ na = nb", [I("20", {"na": 20, "nb": 20}), I("50", {"na": 50, "nb": 50})], (2, 1, 0),
      "参照実装（deepSI）の既定の設定一式＝状態 10・2 層 × 64・na = nb = 20・区間 50・バッチ 256・Adam 1e-3 を 24 通りの 1 つとして含む。"
      "規模は（状態，隠れ層の幅），2 層は固定。1 段目は 60,000 反復（今の 150,000 反復の 4 割。他のモデルの 100/250 エポックに合わせた）")
model("ssnn", "状態空間ネットワーク", BW, "stacked", "ssnn", {},
      [S("(3, 8)", {"width": 8}, "--n-x 3", est=0.15), S("(3, 15)", {"width": 15}, "--n-x 3", est=0.15),
       S("(4, 64)", {"width": 64}, "--n-x 4", est=0.15), S("(4, 128)", {"width": 128}, "--n-x 4", est=0.15)],
      (S("(3, 4)", {"width": 4}, "--n-x 3", est=0.15), S("(4, 256)", {"width": 256}, "--n-x 4", est=0.15)),
      "線形モデルからの初期化", [I("あり", {}), I("なし", {"lin_init": False})], (1, 1, 0),
      "規模は（状態，NN の幅）。今の候補は 3/15 と 4/64。状態は線形の初期値のファイルがある 3・4 に限った。項目は学習データで当てはめた線形モデルから始めるか")
model("gru", "GRU", BW, "stacked", "gru", {},
      [S("8", {"n_h": 8}, est=0.15), S("16", {"n_h": 16}, est=0.15), S("32", {"n_h": 32}, est=0.15), S("64", {"n_h": 64}, est=0.15)],
      (S("4", {"n_h": 4}, est=0.15), S("128", {"n_h": 128}, est=0.15)),
      "重みの減衰（AdamW）", [I("0", {}), I("1e-2", {}, "--wd 0.01", "_wd1e-02")], (1, 1, 0),
      "規模は状態の数（今の候補は 8・16 で 16 が良い）。項目は分離した重みの減衰（係数 1e-2。0 は今の Adam）")
model("lstm", "LSTM", BW, "stacked", "lstm", {},
      [S("8", {"n_h": 8}, est=0.15), S("16", {"n_h": 16}, est=0.15), S("32", {"n_h": 32}, est=0.15), S("64", {"n_h": 64}, est=0.15)],
      (S("4", {"n_h": 4}, est=0.15), S("128", {"n_h": 128}, est=0.15)),
      "重みの減衰（AdamW）", [I("0", {}), I("1e-2", {}, "--wd 0.01", "_wd1e-02")], (1, 1, 0), "GRU と同じ")
model("narx", "NARX", BW, "stacked", "narx", {},
      [S("5", {"width": 5}, est=0.15), S("10", {"width": 10}, est=0.15), S("30", {"width": 30}, est=0.15), S("60", {"width": 60}, est=0.15)],
      (S("3", {"width": 3}, est=0.15), S("120", {"width": 120}, est=0.15)),
      "遅れの数 na = nb", [I("3", {}), I("10", {"na": 10, "nb": 10})], (1, 1, 0),
      "規模はシグモイドの網の幅（今の候補は 10・30）。項目は出力と入力の遅れの数")

# MR ダンパ。学習率の中心は今の 3e-3。Adam 3000 反復（＋2 段目は L-BFGS）
model("rema_mr", "RemaNet", MR, "mr", "hystport", {"relax": "path"},
      [S("2", {"n_hyst": 2}, est=0.3), S("4", {"n_hyst": 4}, est=0.4), S("6", {"n_hyst": 6}, est=0.5), S("8", {"n_hyst": 8}, est=0.6)],
      (S("1", {"n_hyst": 1}, est=0.25), S("12", {"n_hyst": 12}, est=0.9)),
      "緩和率の上限 g_max", [I("10", {"g_max": 10}), I("100", {"g_max": 100})], (1, 1, 1),
      "規模は内部変数の数（MLP の幅 16 は固定）。g_max は今 1・10・100 から 100 を選んでいる。どの値でも定理の仮定は保たれる",
      vel="zero", compile_=True)
model("ren_p_mr", "受動 REN", MR, "mr", "ren_passive", {},
      [S("(2, 8)", {"n_x": 2, "n_v": 8}, est=0.2), S("(4, 16)", {"n_x": 4, "n_v": 16}, est=0.25),
       S("(8, 32)", {"n_x": 8, "n_v": 32}, est=0.4), S("(16, 64)", {"n_x": 16, "n_v": 64}, est=0.9)],
      (S("(1, 4)", {"n_x": 1, "n_v": 4}, est=0.2), S("(32, 128)", {"n_x": 32, "n_v": 128}, est=2.5)),
      "活性化関数", [I("relu", {}), I("tanh", {"act": "tanh"})], (1, 1, 0), "Bouc–Wen 系と同じ", seeds2=range(10))
model("phnn_mr", "pH NN（RK4）", MR, "mr", "phnn_port", {},
      [S("(3, 10)", {"n_x": 3, "width": 10}, est=2.0), S("(3, 16)", {"n_x": 3, "width": 16}, est=2.2),
       S("(4, 16)", {"n_x": 4, "width": 16}, est=2.0), S("(6, 32)", {"n_x": 6, "width": 32}, est=3.5)],
      (S("(2, 8)", {"n_x": 2, "width": 8}, est=1.8), S("(8, 48)", {"n_x": 8, "width": 48}, est=6.0)),
      "内部の刻み dt", [I("0.3", {"dt": 0.3}), I("1.0", {"dt": 1.0})], (1, 1, 0),
      "今の候補（状態 3・Δt 0.3，状態 3・Δt 1.0，状態 4・Δt 0.3，幅 10）をすべて含む", vel="zero")
model("phnn_dg_mr", "pH NN（離散勾配＋補正）", MR, "mr", "phnn_dg_port", {"dg_iters": 5, "energy_fix": True},
      [S("(3, 10)", {"n_x": 3, "width": 10}, est=2.6), S("(3, 16)", {"n_x": 3, "width": 16}, est=3.3),
       S("(4, 16)", {"n_x": 4, "width": 16}, est=3.0), S("(6, 32)", {"n_x": 6, "width": 32}, est=5.0)],
      (S("(2, 8)", {"n_x": 2, "width": 8}, est=2.4), S("(8, 48)", {"n_x": 8, "width": 48}, est=8.0)),
      "内部の刻み dt", [I("0.3", {"dt": 0.3}), I("1.0", {"dt": 1.0})], (1, 1, 0), "RK4 の pH NN と同じ", vel="zero")
model("dmlp", "DMLP", MR, "mr", "dmlp", {"layers": 2},
      [S("(2, 16)", {"n_x": 2, "width": 16}, est=0.1), S("(4, 32)", {"n_x": 4, "width": 32}, est=0.1),
       S("(8, 32)", {"n_x": 8, "width": 32}, est=0.12), S("(16, 64)", {"n_x": 16, "width": 64}, est=0.3)],
      (S("(1, 8)", {"n_x": 1, "width": 8}, est=0.1), S("(32, 64)", {"n_x": 32, "width": 64}, est=0.6)),
      "X の初期値の倍率", [I("1.0", {}), I("0.3", {"x_scale": 0.3})], (1, 1, 0),
      "規模は（状態，幅），2 層は固定。今の候補は 4/32 と 8/32。項目は構成の行列 X の初期値の倍率（11-05 の切り分けで検証の誤差が動いた）",
      vel="zero")
model("ddm", "Okamoto らのモデル", MR, "mr", "ddm_port", {"dt": 0.3, "eps_P": 1.0},
      [S("(2, 16)", {"n_x": 2, "width": 16}, est=0.5), S("(3, 32)", {"n_x": 3, "width": 32}, est=0.7),
       S("(4, 32)", {"n_x": 4, "width": 32}, est=0.8), S("(6, 64)", {"n_x": 6, "width": 64}, est=1.5)],
      (S("(1, 8)", {"n_x": 1, "width": 8}, est=0.5), S("(8, 128)", {"n_x": 8, "width": 128}, est=3.0)),
      "射影の正則化の重み", [I("1e-3", {"reg": 0.001}), I("1e-2", {"reg": 0.01})], (1, 1, 0),
      "公式の実装（前進 Euler，dt 0.3，ε_P 1）。規模は（状態，隠れ層の幅）。項目は公式の実装の正則化の重み（今は 9 通りから 1e-3 を選んだ）",
      py=DDM, vel="zero", seeds2=range(10))
model("pi_mr", "PI 型", MR, "mr", "pi_port", {},
      [S("8", {"n_ops": 8}, est=0.3), S("16", {"n_ops": 16}, est=0.4), S("32", {"n_ops": 32}, est=0.5), S("64", {"n_ops": 64}, est=0.7)],
      (S("4", {"n_ops": 4}, est=0.3), S("128", {"n_ops": 128}, est=1.0)),
      "速度の中心", [I("学習の平均", {}, "", "_vmean"), I("物理の 0", {}, "--vel-center zero", "_vzero")], (1, 1, 1),
      "今は 2 通りの中心化で学習して検証誤差で選んでいるので，それを項目にした")
model("preisach_mr", "Preisach 型", MR, "mr", "preisach_port", {},
      [S("8", {"n_levels": 8}, est=0.3), S("16", {"n_levels": 16}, est=0.4), S("24", {"n_levels": 24}, est=0.5), S("32", {"n_levels": 32}, est=0.7)],
      (S("4", {"n_levels": 4}, est=0.3), S("48", {"n_levels": 48}, est=1.0)),
      "速度の中心", [I("学習の平均", {}, "", "_vmean"), I("物理の 0", {}, "--vel-center zero", "_vzero")], (1, 1, 0),
      "PI 型と同じ")
model("subnet_mr", "SUBNET", MR, "subnet", None, {},
      [S("(3, 20)", {"nx": 3, "hidden": 20}, est=0.03), S("(6, 32)", {"nx": 6, "hidden": 32}, est=0.04),
       S("(10, 64)", {"nx": 10, "hidden": 64}, est=0.06), S("(16, 128)", {"nx": 16, "hidden": 128}, est=0.12)],
      (S("(2, 8)", {"nx": 2, "hidden": 8}, est=0.03), S("(24, 256)", {"nx": 24, "hidden": 256}, est=0.3)),
      "エンコーダの遅れ na = nb", [I("20", {"na": 20, "nb": 20}), I("50", {"na": 50, "nb": 50})], (2, 1, 0),
      "参照実装の既定の一式（状態 10・2 層 × 64・na = nb = 20・区間 50・バッチ 256・Adam 1e-3・3000 反復，検証は 100 反復ごと）を含む。"
      "1 段目も 3000 反復（全部）", lrs=LR_BW)
model("ssnn_mr", "状態空間ネットワーク", MR, "mr", "ssnn", {},
      [S("(2, 15)", {"n_x": 2, "width": 15}, est=0.2), S("(4, 15)", {"n_x": 4, "width": 15}, est=0.2),
       S("(4, 32)", {"n_x": 4, "width": 32}, est=0.25), S("(6, 64)", {"n_x": 6, "width": 64}, est=0.35)],
      (S("(2, 8)", {"n_x": 2, "width": 8}, est=0.2), S("(8, 128)", {"n_x": 8, "width": 128}, est=0.6)),
      "線形モデルからの初期化", [I("あり", {}), I("なし", {"lin_init": False})], (1, 1, 0), "Bouc–Wen 系と同じ",
      py=DDM)   # 11-24 18:40：「あり」は線形の初期化に scipy を使うが，venv には scipy がない。scipy のある ddm の環境で回す
                # （torch 2.1.2・numpy 1.26.4 は同じ。jobs/E66_verify_env.sh で検証誤差が 2 つの環境で一致することを確かめた）
model("gru_mr", "GRU", MR, "mr", "gru", {},
      [S("4", {"n_h": 4}, est=0.1), S("8", {"n_h": 8}, est=0.12), S("16", {"n_h": 16}, est=0.15), S("32", {"n_h": 32}, est=0.25)],
      (S("2", {"n_h": 2}, est=0.1), S("64", {"n_h": 64}, est=0.5)),
      "重みの減衰（AdamW）", [I("0", {}), I("1e-2", {}, "--wd 0.01", "_wd1e-02")], (1, 1, 0), "今の候補は 8 のみ")
model("lstm_mr", "LSTM", MR, "mr", "lstm", {},
      [S("4", {"n_h": 4}, est=0.12), S("8", {"n_h": 8}, est=0.14), S("16", {"n_h": 16}, est=0.18), S("32", {"n_h": 32}, est=0.3)],
      (S("2", {"n_h": 2}, est=0.12), S("64", {"n_h": 64}, est=0.6)),
      "重みの減衰（AdamW）", [I("0", {}), I("1e-2", {}, "--wd 0.01", "_wd1e-02")], (1, 1, 0), "今の候補は 8 のみ")
model("narx_mr", "NARX", MR, "mr", "narx", {},
      [S("5", {"width": 5}, est=0.3), S("10", {"width": 10}, est=0.35), S("30", {"width": 30}, est=0.35), S("60", {"width": 60}, est=0.4)],
      (S("3", {"width": 3}, est=0.3), S("120", {"width": 120}, est=0.5)),
      "遅れの数 na = nb", [I("3", {}), I("10", {"na": 10, "nb": 10})], (1, 1, 0), "今の候補は幅 10・30")

BYKEY = {m["key"]: m for m in M}


def lr_tag(lr):
    return f"{lr:.0e}" if float(f"{lr:.0e}") == lr else repr(lr)


def kwname(model_, kw):
    return model_ + ("_" + "_".join(f"{k}-{v}" for k, v in kw.items()) if kw else "")


def config(m, size, lr, item):
    """1 つの設定（size，item は S・I の辞書）の，コマンドを作るための情報と名前."""
    kw = dict(m["base"]); kw.update(size["kw"]); kw.update(item["kw"])
    extra = " ".join(x for x in (m["extra"], size["extra"], item["extra"]) if x)
    if m["runner"] == "subnet":
        cfg = f"nx{kw['nx']}_h{kw['hidden']}_na{kw['na']}_lr{lr_tag(lr)}"
        return {"kw": kw, "extra": extra, "lr": lr, "cond": f"subnet_deepsi_{cfg}", "cfg": cfg}
    pre = ""
    if m["model"] == "ssnn" and m["data"] == BW:
        pre = "_nx" + size["extra"].split()[-1]
    if m["runner"] == "mr":
        vt = item["tag"] if item["tag"] in ("_vmean", "_vzero") else ("_vzero" if m["vel"] == "zero" else "")
        tag = (item["tag"] if item["tag"] not in ("_vmean", "_vzero") else "") + vt + f"_lr{lr_tag(lr)}"
        if m["vel"] == "zero":
            extra = (extra + " --vel-center zero").strip()
        if m["compile"]:
            extra = (extra + " --compile").strip()
        return {"kw": kw, "extra": extra, "lr": lr, "cond": kwname(m["model"], kw) + tag, "tag": tag}
    return {"kw": kw, "extra": extra, "lr": lr, "cond": kwname(m["model"], kw) + pre + item["tag"] + f"_lr{lr_tag(lr)}"}


def grid(m):
    """24 通り：(規模の番号，学習率の番号，項目の番号) → 設定."""
    out = []
    for si, li, ii in itertools.product(range(len(m["sizes"])), range(len(m["lrs"])), range(len(m["items"]))):
        out.append(((si, li, ii), m["sizes"][si], m["lrs"][li], m["items"][ii]))
    return out


def cmd_one(m, data, c, seed, stage):
    """CPU の 1 本（1 seed）のコマンド。stage：s1（1 段目），final（2 段目）。返り値（本体，できる run のフォルダの列）."""
    kwj = json.dumps(c["kw"], separators=(",", ":"))
    py = m["py"]
    if m["runner"] == "train":
        base = (f"{py} -m oscsysid.train --data {data} --model {m['model']} --model-kw '{kwj}' {c['extra']} --n-lag 50 --T 100 "
                f"--double --seed {seed} --lr {c['lr']}")
        if stage == "s1":
            r = f"{OUT}/{data}/{c['cond']}_E66s1/s{seed}"
            return f"{base} --epochs 100 --out {r}", [r]
        r1, r2 = f"{OUT}/{data}/{c['cond']}_E66/s{seed}", f"{OUT}/{data}/{c['cond']}_E66cont/s{seed}"
        body = f"{base} --epochs 100 --out {r1} && {base} --epochs 150 --init {r1} --out {r2}"
        if data in LIT:
            body += f" && {py} scripts/eval_lit.py '{r2}' -P 1"
        return body, [r1, r2]
    if m["runner"] == "mr":
        tag = c["tag"] + ("_E66s1" if stage == "s1" else "_E66")
        body = (f"{py} -u scripts/mrdamper.py --model {m['model']} --model-kw '{kwj}' {c['extra']} --seed {seed} --lr {c['lr']} "
                f"--tag {tag} --out-root {OUT}" + (" --rounds 0" if stage == "s1" else ""))
        return body, [f"{OUT}/{data}/{kwname(m['model'], c['kw'])}{tag}/s{seed}"]
    if m["runner"] == "subnet":
        kw = c["kw"]
        if data == "mrdamper":
            n_its, vf = 3000, " --val-freq 100"
        else:
            n_its, vf = (60000 if stage == "s1" else 150000), ""
        cfg = c["cfg"] + ("_E66s1" if stage == "s1" else "_E66")
        body = (f"{DSI} scripts/deepsi_subnet.py --data {data} --seed {seed} --cfg {cfg} --nx {kw['nx']} --layers 2 --hidden {kw['hidden']} "
                f"--na {kw['na']} --nb {kw['nb']} --n-its {n_its}{vf} --lr {c['lr']} --threads 1 --out-root {OUT}")
        return body, [f"{OUT}/{data}/subnet_deepsi_{cfg}/s{seed}"]
    raise ValueError(m["runner"])


def cmd_group(m, data, size, items, lrs, seeds, stage):
    """GPU の 1 群（同じ規模で，学習率 × [項目（--var のとき）] × seed をまとめる）。返り値（本体，run のフォルダの列）."""
    item = items[0]
    c0 = config(m, size, lrs[0], item)
    kwj = json.dumps(c0["kw"], separators=(",", ":"))
    tmpl_cond = c0["cond"].rsplit("_lr", 1)[0] + "_lr{lr}"
    var = ""
    if len(items) > 1:                                           # 項目の値をメンバーごとに（--var）
        v = m["var"]
        vals = [it["kw"][v] for it in items]
        tmpl_cond = tmpl_cond.replace(f"{v}-{c0['kw'][v]}", f"{v}-{{var}}", 1)
        var = f" --var {v}=" + ",".join(json.dumps(x) for x in vals)
    seeds_s = ",".join(str(s) for s in seeds)
    lrs_s = ",".join(lr_tag(l) for l in lrs)
    base = (f"{m['py']} scripts/train_stacked.py --data {data} --model {m['model']} --model-kw '{kwj}' {c0['extra']} --n-lag 50 --T 100 "
            f"--double --seeds {seeds_s} --lrs {lrs_s}{var} --device cuda:0 --fuse")
    runs = [f"{OUT}/{data}/{config(m, size, l, it)['cond']}" for l in lrs for it in items]
    if stage == "s1":
        return (f"{base} --epochs 100 --out-tmpl '{OUT}/{data}/{tmpl_cond}_E66s1/s{{seed}}'",
                [f"{r}_E66s1/s{s}" for r in runs for s in seeds])
    t1, t2 = f"{OUT}/{data}/{tmpl_cond}_E66/s{{seed}}", f"{OUT}/{data}/{tmpl_cond}_E66cont/s{{seed}}"
    body = f"{base} --epochs 100 --out-tmpl '{t1}' && {base} --epochs 150 --init '{t1}' --out-tmpl '{t2}'"
    out = [f"{r}_E66/s{s}" for r in runs for s in seeds] + [f"{r}_E66cont/s{s}" for r in runs for s in seeds]
    if data in LIT:
        body += " && " + " && ".join(f"{m['py']} scripts/eval_lit.py '{r}_E66cont/s{s}' -P 1" for r in runs for s in seeds)
    return body, out


def wrap(body, runs, py):
    """ジョブの本体：リポジトリへ移り，環境を整え，結果がそろっていれば何もしない（流し直しても続きから）."""
    env = ENV_TORCH if py == PY else "export PYTHONPATH="
    chk = " && ".join(f"[ -f {r}/result.json ]" for r in runs)
    return (f"cd {REPO} || exit 1\n{env}\n"
            f"if {chk}; then echo 'already done'; exit 0; fi\n"
            f"set -o pipefail\n{body}\n")


def jobs_for(m, data, configs, seeds, stage, gpu_ok=True):
    """configs：[(idx, size, lr, item)]。返り値：[(id, kind, cost, mem, timeout, 本体, runs, 設定の札)]."""
    out = []
    stg = {"s1": "s1", "ext": "s1", "final": "final"}[stage]
    if m["runner"] == "stacked" and gpu_ok:
        groups = {}
        for idx, size, lr, item in configs:
            gk = (size["label"],) if m["var"] else (size["label"], item["label"])
            g = groups.setdefault(gk, (size, [], []))
            if lr not in g[1]:
                g[1].append(lr)
            if item not in g[2]:
                g[2].append(item)
        for gk, (size, lrs, items) in groups.items():
            if len(items) > 1 and len(lrs) * len(items) != sum(1 for c in configs if c[1]["label"] == size["label"]):
                raise SystemExit(f"{m['key']} {gk}：学習率 × 項目が全部の組になっていない")
            sl, il = size["label"], "+".join(it["label"] for it in items)
            body, runs = cmd_group(m, data, size, items, lrs, seeds, stg)
            est = size["est"] * (2.5 if stg == "final" else 1.0)
            mem = size["mem"] * len(lrs) * len(items) * len(seeds) / 9.0 + 2
            jid = f"{stage}_{m['key']}__{data}__{sl}_{il}".replace(" ", "").replace(",", "x").replace("(", "").replace(")", "")
            kind = "gpus" if size["est"] < 0.5 else "gpu"           # 小さい群は，大きい群と同じ GPU に相乗りする走らせ役（種類 gpus）へ
            out.append((jid, kind, est, mem, int(3600 * (8 * est + 2)), wrap(body, runs, m["py"]), runs))
        return out
    for idx, size, lr, item in configs:
        c = config(m, size, lr, item)
        for s in seeds:
            body, runs = cmd_one(m, data, c, s, stg)
            if m["runner"] == "train" and stage in ("ext", "final") and size["est"] >= 1.5:
                # 11-24 の計測：REN (32, 128) の 1 エポックが 1 スレッド 278 s，4 スレッド 174〜181 s（serverA，負荷 150 前後）。
                # 延長と 2 段目の重い REN だけ 4 スレッドにして，全体の終わりを早める（スレッドの数は result.json の threads に残る）
                body = "export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 OSC_THREADS=4\n" + body
            est = size["est"] * (2.5 if stg == "final" and m["runner"] == "train" else 1.6 if stg == "final" and m["runner"] == "mr" else
                                 2.5 if stg == "final" and m["runner"] == "subnet" and data != "mrdamper" else 1.0)
            jid = f"{stage}_{m['key']}__{data}__{c['cond']}__s{s}"
            out.append((jid, "cpu", est, 0.0, int(3600 * (8 * est + 2)), wrap(body, runs, m["py"]), runs))
    return out


def manifest_entry(m, data, configs):
    rows = []
    for idx, size, lr, item in configs:
        c = config(m, size, lr, item)
        rows.append({"idx": list(idx), "size": size["label"], "lr": lr, "item": item["label"], "cond": c["cond"],
                     "dir_s1": f"{OUT}/{data}/{c['cond']}_E66s1" if m["runner"] != "subnet" else f"{OUT}/{data}/subnet_deepsi_{c['cfg']}_E66s1",
                     "current": tuple(idx) == tuple(m["cur"])})
    return rows


def table_md():
    L = ["| データ | モデル | 実行 | 規模（4 段階，＊は今の設定） | 延長（下／上） | 学習率 | 項目（2 段階） | 理由 |", "|---|---|---|---|---|---|---|---|"]
    for m in M:
        si, li, ii = m["cur"]
        sz = "，".join(("＊" if i == si else "") + s["label"] for i, s in enumerate(m["sizes"]))
        lr = "，".join(("＊" if i == li else "") + f"{l:g}" for i, l in enumerate(m["lrs"]))
        it = m["item_name"] + "：" + "，".join(("＊" if i == ii else "") + x["label"] for i, x in enumerate(m["items"]))
        run = {"stacked": "GPU（まとめる）", "train": "CPU", "mr": "CPU", "subnet": "CPU（deepSI）"}[m["runner"]]
        L.append(f"| {'MR' if m['data'] == MR else 'BW 2 つ'} | {m['name']} | {run} | {sz} | {m['ext'][0]['label']}／{m['ext'][1]['label']} | {lr} | {it} | {m['why']} |")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["table", "stage1", "ext", "stage2"])
    ap.add_argument("sel", nargs="?")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--only", default=None, help="モデルの key をカンマ区切りで（試し用）")
    ap.add_argument("--cpu-only", default="", help="GPU の代わりに CPU で回すモデルの key（カンマ区切り）")
    args = ap.parse_args()
    if args.what == "table":
        print(table_md()); return
    import e66_queue as q
    only = set(args.only.split(",")) if args.only else None
    cpu_only = set(x for x in args.cpu_only.split(",") if x)
    allj, manifest = [], {}
    if args.what == "stage1":
        for m in M:
            if only and m["key"] not in only:
                continue
            for data in m["data"]:
                cf = grid(m)
                manifest[f"{data}|{m['key']}"] = {"model": m["key"], "name": m["name"], "data": data, "runner": m["runner"],
                                                   "configs": manifest_entry(m, data, cf)}
                allj += jobs_for(m, data, cf, SEEDS1, "s1", gpu_ok=m["key"] not in cpu_only)
        mf = ROOT / OUT / "manifest_stage1.json"
    else:
        sel = json.loads(Path(args.sel).read_text())
        for key, s in sel.items():
            m = BYKEY[s["model"]]; data = s["data"]
            cf = []
            for c in (s["ext_configs"] if args.what == "ext" else ([s["chosen"]] if s.get("chosen") else [])):   # 全設定が失敗した組は積まない
                si, li, ii = c["idx"]
                size = m["ext"][0] if si < 0 else m["ext"][1] if si >= len(m["sizes"]) else m["sizes"][si]
                lr = (LR_EXT[tuple(m["lrs"])][0] if li < 0 else LR_EXT[tuple(m["lrs"])][1] if li >= len(m["lrs"]) else m["lrs"][li])
                cf.append((tuple(c["idx"]), size, lr, m["items"][ii]))
            if not cf:
                continue
            seeds = SEEDS1 if args.what == "ext" else list(m["seeds2"] or (range(30) if data == "mrdamper" else range(10)))
            allj += jobs_for(m, data, cf, seeds, "ext" if args.what == "ext" else "final", gpu_ok=m["key"] not in cpu_only)
            manifest[key] = {"model": m["key"], "data": data, "configs": manifest_entry(m, data, cf)}
        mf = ROOT / OUT / f"manifest_{args.what}.json"
    n_cpu = sum(1 for j in allj if j[1] == "cpu"); n_gpu = sum(1 for j in allj if j[1] != "cpu")
    h_cpu = sum(j[2] for j in allj if j[1] == "cpu"); h_gpu = sum(j[2] for j in allj if j[1] != "cpu")
    print(f"{args.what}：ジョブ {len(allj)}（CPU {n_cpu} 本 {h_cpu:.0f} コア時間の目安，GPU {n_gpu} 群 {h_gpu:.0f} GPU 時間の目安）")
    if args.dry:
        for j in allj[:3] + [x for x in allj if x[1] == "gpu"][:2]:
            print("---", j[0], j[1], j[2], j[3], j[4]); print(j[5])
        return
    (ROOT / OUT).mkdir(exist_ok=True)
    if manifest:
        if (only or args.what != "stage1") and mf.exists():      # --only のときと，延長・2 段目（組ごとに積む，e66_chain2.py）は今の manifest に足す
            old = json.loads(mf.read_text()); old.update(manifest); manifest = old
        mf.write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
    added = 0
    for jid, kind, cost, mem, to, body, runs in allj:
        added += q.add(jid, kind, cost, mem, to, body)
        (q.Q / "jobs" / f"{jid}.runs").write_text("\n".join(runs) + "\n")
    print(f"待ち行列に {added} 本（{q.Q}），manifest {mf}")


if __name__ == "__main__":
    main()
