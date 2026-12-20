#!/usr/bin/env python3
"""公式の SUBNET（deepSI，pip の deepSI 0.4.4）を，こちらのデータと評価の手順で回す比較相手.

目的：こちらの最強の黒箱（SUBNET 風の状態空間 NN を自前で実装し，L-BFGS で仕上げたもの）が，公式の実装と同じ水準かを
確かめる。モデル・学習・早期終了は deepSI の関数（dsi.SUBNET，dsi.fit）をそのまま使い，手を入れるのはデータの
受け渡しと評価だけにする。

deepSI の推奨（README・examples/1. Overview deepSI.ipynb・関数の既定値。Bouc–Wen の例はない）：
  SUBNET(nx=10, nb=na=20)，f・h・エンコーダは MLP_res_net（隠れ 2 層 × 64，tanh，線形のバイパスつき，h は直達なし）
  fit(T=50, batch_size=256, Adam（学習率 1e-3，torch の既定），val_freq=250)。検証の NRMS が最良のモデルを残す
  正規化はデータを前もって平均 0・分散 1 にし，モデルは Norm(0, 1, 0, 1)（ノートブックの「方針 1」）
  n_its（反復の回数）には既定値がないので，ここで決めて記録する

Bouc–Wen（data/boucwen_v1_1p，_L4096，_L2048，_L1024）：
  学習 ds["train"]，検証 ds["val"]（deepSI の既定どおり，各記録の先頭 na 点の実測でエンコーダが初期状態を推定し，
  残りを入力だけで回した NRMS で早期終了）。正規化は学習データの平均・標準偏差（oscsysid.train.Normalizer と同じ）
  試験は文献の手順（scripts/eval_lit.py と同じ）：エンコーダに「入力 0・出力 0（物理単位）」の履歴を渡した静止状態から
    multisine：試験の入力を 2 周期続けて回し，2 周期目（8192 点）の RMSE
    sinesweep：先頭 2000 点を除いた RMSE
  参考として，deepSI の simulate と同じ「試験の先頭 na 点の実測でエンコーダが初期状態を推定」した multisine の RMSE も残す

外挿・記憶のデータ（data/boucwen_extrap_v1，boucwen_mem_v1。学習 8 本 × 8192 点，検証 2 本）：
  学習・検証・正規化は上と同じ。試験は oscsysid/train.py の simulate・evaluate（n_lag = 50）と同じ点を測る：
    実測の [50 − nb, 50)・[50 − na, 50) でエンコーダが初期状態を推定し，50 点目から先を入力だけで回す
    "test" で始まるすべての区間について，ref[:, 50:]（ref は x[..., :1] があればそれ，なければ y）との RMSE を
    train.py と同じ名前（test_interp_rmse など，矢は arrow_parts の外挿の区間も）で残す。検証の best_val_rmse も
    同じ手順で ds["val"] の y（雑音を含む実測。train.py と同じ）と比べる
  予測は <split>_yhat.npy（形 (B, L − 50, 1)，m。train.py の保存と同じ形）

MR ダンパ（data/mrdamper，速度 V [cm/s] → 力 F [N]。データは再配布しない）：scripts/mrdamper.py と同じ手順
  正規化は先頭 2000 点の統計。学習は [0, 1600)（エンコーダの履歴も含めてこの区間の実測だけを使う）
  早期終了は deepSI の fit に検証の関数を渡して行う：t = 0 で「入力 0・出力 0（物理単位）」の履歴をエンコーダに渡し，
  [0, 2000) を入力だけで回した [1600, 2000) の誤差
  最後に同じ静止状態から [0, 3499) を途切れずに自由走行し，当てはめ [50, 1600)・検証 [1600, 2000)・試験 [2000, 3499) の
  RMSE [N] と fit% = 100(1 − ‖y − ŷ‖/‖y − ȳ‖) を出す（試験の出力の実測は一切使わない）

  .venv_deepsi/bin/python scripts/deepsi_subnet.py --data boucwen_v1_1p --seed 0 --n-its 50000
  .venv_deepsi/bin/python scripts/deepsi_subnet.py --data boucwen_mem_v1 --seed 0 --n-its 50000
  .venv_deepsi/bin/python scripts/deepsi_subnet.py --data mrdamper --seed 0 --n-its 20000

結果は runs/<data>/subnet_deepsi_<cfg>/s<seed>/（result.json，history.json，best_state.pt，予測の .npy）。

入力の情報をそろえる版（同時刻入力の比較版）：既定の SUBNET は h に直達がないので，y_k は u_{k−1} までしか見ない。
提案（直線・2 次の補間）は x_{k+1} = F(x_k, …, u_k, u_{k+1}) なので，y_k は u_k まで見る。
  --lookahead：入力を (u_k, u_{k+1}) の 2 チャンネルにする（x_{k+1} = f(x_k, u_k, u_{k+1})。系列の最後は u_{k+1} = u_k）。
    y_{k+1} = h(x_{k+1}) が u_{k+1} まで見るので，提案と同じ情報になる。エンコーダの履歴も同じ 2 チャンネル
  --feedthrough：deepSI の直達（y_k = h(x_k, u_k)）

正則化した版（10-24，追加検証：既定の SUBNET は重みの減衰も学習率の減衰もない）：
  --wd：AdamW（torch.optim.AdamW，分離した重みの減衰。すべてのパラメータ＝f・h・エンコーダの重みと偏りにかける）の減衰の係数。
    0 で学習率の減衰もなければ，今までどおり deepSI の fit の既定の Adam（optimizer を渡さない）
  --lr：初めの学習率（既定 1e-3 = torch の Adam・AdamW の既定で，deepSI の既定と同じ）
  --lr-sched：none（一定），cosine（1 反復ごとに lr0 から lr0 × lr_final へ余弦で下げる，n_its で lr0 × lr_final），
    step（n_its × lr_step_at の反復で lr0 × lr_final に一段で下げる）。--lr-final の既定は 0.1（1/10 まで）
  学習率は deepSI の fit が optimizer.step を呼ぶたびに，その直後に次の反復の値へ書き換える（fit には手を入れない）。
  ほかは今までどおり（エンコーダ，検証の NRMS が最良のモデルを残すこと，データの分け方，評価の手順）
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TQDM_DISABLE", "1")   # fit の進捗バーを消す（検証のたびの 1 行の表示は残る）

import numpy as np
import torch

import deepSI as dsi
import deepSI.fitting as dsi_fitting

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from oscsysid.data import load_dataset  # noqa: E402

SKIP_SWEEP = 2000            # sinesweep の誤差から除く先頭の点数（文献の手順）
N_EST, SKIP = 2000, 50       # MR ダンパ：文献の学習の点数，当てはめの誤差から除く先頭の点数（scripts/mrdamper.py と同じ）
WARMUP = 300                 # oscsysid.train.WARMUP と同じ（*_rmse_after_warmup で除く点数）
STOP_TAIL = 2048             # test_stop の残留変位：予測の最後の 2048 点の平均と標準偏差


def io(u, y):
    return dsi.Input_output_data(u=np.asarray(u, dtype=float), y=np.asarray(y, dtype=float))


LOOKAHEAD = False            # main で --lookahead なら True（入力を (u_k, u_{k+1}) の 2 チャンネルにする）
N_U = 1                      # 入力のチャンネルの数（11-06 夜：Maxwell 系の (力, 指令) のような 2 チャンネルの入力。それまでは先頭のチャンネルしか渡していなかった）


def la(u):
    """正規化した入力の系列（形 (..., L)，N_U > 1 なら (..., L, N_U)）を，--lookahead なら (u_k, u_{k+1}) を並べた
    (..., L, 2) か (..., L, 2 N_U) にする（最後は u_{k+1} = u_k）."""
    u = np.asarray(u, dtype=float)
    if not LOOKAHEAD:
        return u
    if N_U > 1:
        return np.concatenate([u, np.concatenate([u[..., 1:, :], u[..., -1:, :]], -2)], -1)
    return np.stack([u, np.concatenate([u[..., 1:], u[..., -1:]], -1)], -1)


def build(a):
    """deepSI の SUBNET を作る。隠れ層の大きさが既定（2 層 × 64）なら，deepSI の既定の網をそのまま使う."""
    torch.manual_seed(a.seed)
    norm = dsi.Norm(0.0, 1.0, 0.0, 1.0)                      # データは前もって正規化してある
    nu = (2 * N_U if a.lookahead else N_U) if N_U > 1 else (2 if a.lookahead else "scalar")
    if (a.layers, a.hidden) == (2, 64):
        return dsi.SUBNET(nu, "scalar", norm, nx=a.nx, nb=a.nb, na=a.na, feedthrough=a.feedthrough)
    mk = lambda i, o: dsi.MLP_res_net(input_size=i, output_size=o, n_hidden_layers=a.layers, n_hidden_nodes=a.hidden)
    return dsi.SUBNET(nu, "scalar", norm, nx=a.nx, nb=a.nb, na=a.na, feedthrough=a.feedthrough,
                      f=norm.f(mk([a.nx, nu], a.nx)), h=norm.h(mk([a.nx, nu], "scalar") if a.feedthrough else mk(a.nx, "scalar")),
                      encoder=norm.encoder(mk([(a.nb, nu), (a.na, "scalar")], a.nx)))


class ScheduledAdamW(torch.optim.AdamW):
    """AdamW の step のあとに学習率を次の反復の値へ書き換える（deepSI の fit は optimizer.step(closure) だけを呼ぶので，
    fit を変えずに学習率の減衰を入れられる）。lr_fn(k) は k 回の更新を終えた後の学習率."""

    def __init__(self, params, lr_fn, **kw):
        super().__init__(params, lr=lr_fn(0), **kw)
        self.lr_fn, self.n_steps = lr_fn, 0

    def step(self, closure=None):
        loss = super().step(closure)
        self.n_steps += 1
        for g in self.param_groups:
            g["lr"] = self.lr_fn(self.n_steps)
        return loss


def lr_schedule(a):
    """k 回の更新の後の学習率を返す関数."""
    lr0, f, n = a.lr, a.lr_final, a.n_its
    if a.lr_sched == "cosine":
        return lambda k: lr0 * (f + (1 - f) * 0.5 * (1 + np.cos(np.pi * min(k, n) / n)))
    if a.lr_sched == "step":
        return lambda k: lr0 * (f if k >= int(round(a.lr_step_at * n)) else 1.0)
    return lambda k: lr0


def regularized(a):
    """既定（--wd 0，--lr-sched none，--lr 1e-3）から変えたか."""
    return not (a.wd == 0 and a.lr_sched == "none" and a.lr == 1e-3)


def make_optimizer(a, model):
    """既定の設定では None を返し，deepSI の fit の既定の Adam をそのまま使う."""
    if not regularized(a):
        return None
    return ScheduledAdamW(model.parameters(), lr_schedule(a), weight_decay=a.wd)


def n_params(m):
    return sum(p.numel() for p in m.parameters())


@torch.no_grad()
def free_run(model, u_n, u0_n, y0_n):
    """静止状態から回す。エンコーダには一定値 u0_n・y0_n（物理単位の 0 を正規化した値）の履歴を渡し，
    正規化した入力 u_n（長さ L）だけで回した正規化した出力（長さ L）を返す."""
    full = la(np.r_[np.full(model.nb, float(u0_n)), np.asarray(u_n, dtype=float)])
    upast = torch.as_tensor(full[:model.nb], dtype=torch.float32)[None]
    ypast = torch.full((1, model.na), float(y0_n))
    uf = torch.as_tensor(full[model.nb:], dtype=torch.float32)[None]
    return model(upast, ypast, uf)[0].numpy().astype(float)


@torch.no_grad()
def encoder_run(model, u_n, y_n):
    """deepSI の simulate と同じ：先頭 max(na, nb) 点の実測でエンコーダが初期状態を推定し，残りを入力だけで回す."""
    n = max(model.na, model.nb)
    u2 = la(u_n)
    up = torch.as_tensor(u2[n - model.nb:n], dtype=torch.float32)[None]
    yp = torch.as_tensor(np.asarray(y_n[n - model.na:n]), dtype=torch.float32)[None]
    uf = torch.as_tensor(u2[n:], dtype=torch.float32)[None]
    return model(up, yp, uf)[0].numpy().astype(float)


@torch.no_grad()
def encoder_run_at(model, u_n, y_n, n_lag):
    """oscsysid/train.py の simulate と同じ点を測る：実測の [n_lag − nb, n_lag)・[n_lag − na, n_lag) でエンコーダが
    初期状態を推定し，n_lag 点目から先を入力だけで回す。u_n, y_n：正規化した (B, L)。返り値は正規化した (B, L − n_lag)."""
    u2 = la(u_n)
    up = torch.as_tensor(u2[:, n_lag - model.nb:n_lag], dtype=torch.float32)
    yp = torch.as_tensor(np.asarray(y_n[:, n_lag - model.na:n_lag]), dtype=torch.float32)
    uf = torch.as_tensor(u2[:, n_lag:], dtype=torch.float32)
    return model(up, yp, uf).numpy().astype(float)


def rmse(e):
    e = np.asarray(e)
    return float(np.sqrt(np.mean(e**2))) if np.isfinite(e).all() else float("inf")


def history_of(d):
    it = np.asarray(d["it_counter"]).tolist()
    h = {"it": it, "nrms_train": np.asarray(d["NRMS_train"], float).tolist(),
         "nrms_val": np.asarray(d["NRMS_val"], float).tolist()}
    if "lr_last" in d:                                                    # 正則化した版：最後の学習率と更新の回数（確認用）
        h["lr_last"], h["n_steps"] = float(d["lr_last"]), int(d["n_steps"])
    return h


def best_it(h):
    v = np.asarray(h["nrms_val"])
    i = int(np.flatnonzero(v == np.nanmin(v))[-1])            # fit は「<=」で更新するので，最小値の最後の点が残る
    return h["it"][i], float(v[i])


def train(a, model, tr, va, out, **kw):
    """deepSI の fit をそのまま呼ぶ。途中経過の cloudpickle は run の中に書かせ，終わったら消す."""
    dsi_fitting.get_checkpoint_dir = lambda: str(out) + os.sep
    t0 = time.time()
    if a.device != "cpu":                                                 # E66：GPU で学習する（deepSI の fit の device。モデルを先に移してから optimizer を作る）
        model.to(a.device); kw["device"] = a.device
    opt = make_optimizer(a, model)
    if opt is not None:
        kw["optimizer"] = opt
    d = dsi.fit(model, tr, va, n_its=a.n_its, T=a.T, batch_size=a.batch, val_freq=a.val_freq, **kw)
    model.cpu()                                                           # 評価は今までどおり CPU で
    if opt is not None:
        d["lr_last"] = opt.param_groups[0]["lr"]; d["n_steps"] = opt.n_steps
    t = time.time() - t0
    torch.save(model.state_dict(), out / "best_state.pt")             # fit は終わりに検証で最良のモデルを読み戻している
    for p in out.glob("SUBNET-*.pth"):
        p.unlink()
    return d, t


def settings(a):
    return {"impl": f"deepSI {dsi_version()}（pip，GerbenBeintema/deepSI = MaartenSchoukens/deepSI の 3851ebd と同じ中身）",
            "model": "dsi.SUBNET（f, h, エンコーダ = MLP_res_net，tanh，線形のバイパスつき，h は直達なし）",
            "nx": a.nx, "na": a.na, "nb": a.nb, "hidden_layers": a.layers, "hidden_nodes": a.hidden,
            "fit": ("dsi.fit（Adam，torch の既定の学習率 1e-3，損失は長さ T の区間の NMSE，検証の NRMS が最良のモデルを残す）"
                    if not regularized(a) else
                    f"dsi.fit（AdamW，weight_decay = {a.wd}，学習率 {a.lr} から {a.lr_sched}"
                    + ("" if a.lr_sched == "none" else f" で {a.lr_final} 倍まで") +
                    "，損失は長さ T の区間の NMSE，検証の NRMS が最良のモデルを残す）"),
            "optimizer": "adamw" if regularized(a) else "adam(deepSI default)",
            "weight_decay": a.wd, "lr": a.lr, "lr_sched": a.lr_sched, "lr_final": a.lr_final, "lr_step_at": a.lr_step_at,
            "T": a.T, "batch_size": a.batch, "n_its": a.n_its, "val_freq": a.val_freq,
            "dtype": "float32（deepSI の既定）", "threads": a.threads,
            "lookahead": bool(a.lookahead), "feedthrough": bool(a.feedthrough),
            "seed_note": "torch.manual_seed(seed) で初期値だけが変わる。deepSI の data_batcher はミニバッチの順番の乱数を seed=0 に固定している"}


def dsi_version():
    from importlib.metadata import version
    return version("deepSI")


def run_boucwen(a, out):
    cfg, ds = load_dataset(ROOT / "data", a.data)
    global N_U
    N_U = int(ds["train"]["u"].shape[-1])
    uin = (lambda u: u[..., 0]) if N_U == 1 else (lambda u: u)             # 入力：1 チャンネルなら (R, N)，複数なら (R, N, N_U) のまま
    tu, ty = uin(ds["train"]["u"]), ds["train"]["y"][..., 0]              # (R, N[, N_U])
    if N_U == 1:
        um, us = tu.mean(), tu.std()                                       # 学習データの統計（Normalizer と同じ）
    else:
        um, us = tu.reshape(-1, N_U).mean(0), tu.reshape(-1, N_U).std(0)  # チャンネルごと（oscsysid.train.Normalizer と同じ）
    ym, ys = ty.mean(), ty.std()
    U = lambda u: (u - um) / us
    Y = lambda y: (y - ym) / ys
    tr = [io(la(U(u)), Y(y)) for u, y in zip(tu, ty)]
    va = [io(la(U(u)), Y(y)) for u, y in zip(uin(ds["val"]["u"]), ds["val"]["y"][..., 0])]
    model = build(a)
    d, t_train = train(a, model, tr[0] if len(tr) == 1 else tr, va, out)
    model.eval()
    hist = history_of(d); it_b, v_b = best_it(hist)
    proto = a.protocol if a.protocol != "auto" else ("lit" if "test_sinesweep" in ds else "trainpy")
    if proto == "trainpy":
        res = eval_trainpy(a, model, cfg, ds, U, Y, float(ym), float(ys), float(np.std(ty)), out)
        res = {"args": vars(a), "settings": settings(a), "n_params_model": n_params(model.f) + n_params(model.h),
               "n_params_enc": n_params(model.encoder), "n_params": n_params(model),
               "best_it": it_b, "best_val_nrms_deepsi": v_b, **res, "train_time_s": t_train,
               "norm": {"umean": np.asarray(um, float).tolist() if N_U > 1 else float(um), "ustd": np.asarray(us, float).tolist() if N_U > 1 else float(us),
                        "ymean": float(ym), "ystd": float(ys), "n_u": N_U}}
        return res, hist
    assert N_U == 1, "文献の手順（lit）は入力 1 チャンネルだけ"

    u0, y0 = U(0.0), Y(0.0)                                                # 物理単位の 0（静止）
    t0 = time.time()
    u, y = ds["test_interp"]["u"][0, :, 0], ds["test_interp"]["y"][0, :, 0]
    yh_ms = free_run(model, U(np.concatenate([u, u])), u0, y0)[len(u):] * ys + ym
    us_, ysw = ds["test_sinesweep"]["u"][0, :, 0], ds["test_sinesweep"]["y"][0, :, 0]
    yh_sw = free_run(model, U(us_), u0, y0) * ys + ym
    n = max(a.na, a.nb)
    yh_enc = encoder_run(model, U(u), Y(y)) * ys + ym                     # 参考：試験の先頭 n 点の実測で初期化
    t_eval = time.time() - t0

    res = {"args": vars(a), "settings": settings(a), "n_params_model": n_params(model.f) + n_params(model.h),
           "n_params_enc": n_params(model.encoder), "n_params": n_params(model),
           "best_it": it_b, "best_val_nrms": v_b,
           "best_val_rmse": v_b * float(ys),                              # 検証 2 本をまとめた RMSE（元の単位，m）
           "multisine_rmse": rmse(yh_ms - y), "sinesweep_rmse": rmse(yh_sw[SKIP_SWEEP:] - ysw[SKIP_SWEEP:]),
           "multisine_rmse_um": rmse(yh_ms - y) * 1e6,
           "sinesweep_rmse_um": rmse(yh_sw[SKIP_SWEEP:] - ysw[SKIP_SWEEP:]) * 1e6,
           "multisine_rmse_encoder_um": rmse(yh_enc - y[n:]) * 1e6,
           "train_time_s": t_train, "eval_time_s": t_eval,
           "norm": {"umean": float(um), "ustd": float(us), "ymean": float(ym), "ystd": float(ys)},
           "protocol": "文献の手順（scripts/eval_lit.py と同じ）。エンコーダに入力 0・出力 0（物理単位）の履歴を渡した静止状態から，"
                       "multisine は 2 周期回して 2 周期目の 8192 点，sinesweep は先頭 2000 点を除く。"
                       "multisine_rmse_encoder_um は参考（試験の先頭 max(na, nb) 点の実測で初期化，残り全部）"}
    np.save(out / "yhat_multisine.npy", yh_ms.astype(np.float32))
    np.save(out / "yhat_sinesweep.npy", yh_sw.astype(np.float32))
    return res, hist


def eval_trainpy(a, model, cfg, ds, U, Y, ym, ys, y_std, out):
    """oscsysid/train.py（main の試験の部分）と同じ名前・同じ点で測る。n_lag = a.n_lag（既定 50）.
    y_std は学習の y の標準偏差（train.py の *_nrmse の分母と同じ）."""
    sys.path.append(str(ROOT / "scripts"))
    from finetune_lbfgs import arrow_parts                                 # train.py と同じ矢の区間の分け方
    n_lag = a.n_lag
    t0 = time.time()

    def sim(split):                                                        # (B, L − n_lag, 1)，m（train.py の evaluate と同じ形）
        u, y = (ds[split]["u"][..., 0] if N_U == 1 else ds[split]["u"]), ds[split]["y"][..., 0]
        return (encoder_run_at(model, U(u), Y(y), n_lag) * ys + ym)[..., None]

    r = {}
    yv = sim("val")
    r["best_val_rmse"] = rmse(yv - ds["val"]["y"][:, n_lag:])            # train.py と同じく雑音を含む実測と比べる
    if "x" in ds["val"]:
        r["best_val_rmse_vs_x"] = rmse(yv - ds["val"]["x"][:, n_lag:, :1])  # 参考：雑音のない真の変位と比べたもの
    for split in sorted(k for k in ds if k.startswith("test")):
        ref = ds[split]["x"][..., :1] if "x" in ds[split] else ds[split]["y"]   # 真の変位（実測なら測定値）
        yh = sim(split)
        e = yh - ref[:, n_lag:]
        r[f"{split}_rmse"] = rmse(e)
        r[f"{split}_nrmse"] = r[f"{split}_rmse"] / y_std
        r[f"{split}_rmse_after_warmup"] = rmse(e[:, WARMUP:])
        if split == "test_arrow":
            r.update(arrow_parts(yh, ref, cfg, n_lag))
        if split == "test_stop":                                           # 入力を止めた後の残留変位（最後の 2048 点）
            tail, tref = yh[:, -STOP_TAIL:, 0], ref[:, -STOP_TAIL:, 0]
            r["test_stop_residual_mean_um"] = float(tail.mean()) * 1e6
            r["test_stop_residual_std_um"] = float(tail.std()) * 1e6
            r["test_stop_true_residual_mean_um"] = float(tref.mean()) * 1e6
            r["test_stop_true_residual_std_um"] = float(tref.std()) * 1e6
        np.save(out / f"{split}_yhat.npy", yh)
    r["eval_time_s"] = time.time() - t0
    r["protocol"] = (f"oscsysid/train.py と同じ（n_lag = {n_lag}）：実測の [n_lag − max(na, nb), n_lag) でエンコーダが初期状態を推定し，"
                     "n_lag 点目から先を入力だけで回す。試験は ref[:, n_lag:]（x[..., :1]，なければ y）と比べる。"
                     "best_val_rmse は ds['val'] の y（雑音あり）と比べる（train.py と同じ）。早期終了そのものは deepSI の既定"
                     "（検証の各記録の先頭 max(na, nb) 点で初期化した NRMS，best_val_nrms_deepsi）")
    return r


def run_mrdamper(a, out):
    d = np.load(ROOT / "data" / a.data / "data.npz"); V, Fo = d["V"], d["F"]
    um, us, ym, ys = V[:N_EST].mean(), V[:N_EST].std(), Fo[:N_EST].mean(), Fo[:N_EST].std()
    un, yn = (V - um) / us, (Fo - ym) / ys
    u0, y0 = -um / us, -ym / ys                                            # 物理単位の 0（静止）を正規化した値
    n = max(a.na, a.nb)
    tr = io(un[a.fit_start:a.n_fit], yn[a.fit_start:a.n_fit])            # 短い記録の試験では [fit_start, n_fit) だけ（10-22）
    # 検証：先頭に静止の履歴 n 点を足した [0, 2000)。deepSI は T='sim' でこれを「履歴 n 点 → 2000 点の自由走行」に切る
    va = io(np.r_[np.full(n, u0), un[:N_EST]], np.r_[np.full(n, y0), yn[:N_EST]])
    n_fit = a.n_fit
    lo = max(SKIP, a.fit_start)
    tlog = []                                                             # E67：検証の時点ごとの当てはめ・試験の誤差（記録だけ）

    def val_fun(model, upast, ypast, ufuture, yfuture):                   # [1600, 2000) の誤差の 2 乗平均（正規化した単位）
        yh = model(upast, ypast, ufuture)
        if a.select == "last":                                            # E67 形 2：検証の区間がない。選ばないので当てはめの区間の誤差を見るだけ
            v = torch.mean((yh[:, lo:N_EST] - yfuture[:, lo:N_EST])**2)
        else:
            v = torch.mean((yh[:, n_fit:N_EST] - yfuture[:, n_fit:N_EST])**2)
        if a.device == "cpu":                                             # E67：同じ時点の試験誤差を記録だけする（学習にも選択にも使わない。乱数も使わない）
            yt = free_run(model, un, u0, y0) * ys + ym
            tlog.append({"fit_rmse": rmse(yt[lo:n_fit] - Fo[lo:n_fit]), "test_rmse": rmse(yt[N_EST:] - Fo[N_EST:])})
        return v

    def scores_of(m):
        yh_ = free_run(m, un, u0, y0) * ys + ym
        r_ = {}
        for nm, sl in (("fit", slice(lo, n_fit)), ("val", slice(n_fit, N_EST)), ("test", slice(N_EST, len(V)))):
            if sl.start >= sl.stop:                                       # E67 形 2：検証の区間がない
                continue
            e = yh_[sl] - Fo[sl]
            r_[f"{nm}_rmse"] = rmse(e)
            r_[f"{nm}_fitpct"] = float(100 * (1 - np.linalg.norm(e) / np.linalg.norm(Fo[sl] - Fo[sl].mean())))
        return r_, yh_

    model = build(a)
    dd, t_train = train(a, model, tr, va, out, val_fun=val_fun)
    model.eval()
    hist = history_of(dd); it_b, v_b = best_it(hist)
    if tlog:
        hist["fit_rmse_at_val"] = [x["fit_rmse"] for x in tlog]
        hist["test_rmse_at_val"] = [x["test_rmse"] for x in tlog]
    last_m = dd["last_model"]; last_m.eval()                              # deepSI の fit が返す最後のモデル（n_its 回の更新の後）
    torch.save(last_m.state_dict(), out / "last_state.pt")
    rl, _ = scores_of(last_m)
    if a.select == "last":                                                # E67 形 2：最後の重みを使う
        model.load_state_dict(last_m.state_dict())
        torch.save(model.state_dict(), out / "best_state.pt")
    r, yh = scores_of(model)
    res = {"args": vars(a), "settings": settings(a), "n_params": n_params(model.f) + n_params(model.h),
           "n_params_enc": n_params(model.encoder), "n_params_total": n_params(model),
           "selected": {"stage": "adam", "it": it_b} if a.select == "val" else {"stage": "last", "it": a.n_its},
           "best_val_nrms": v_b, **r, "train_time_s": t_train,
           "select_rule": a.select, "kept_test_rmse": r.get("test_rmse"), "last": {"it": a.n_its, **rl}, "last_test_rmse": rl.get("test_rmse"),
           "protocol": "学習 [0, 2000) のうち [0, 1600) で当てはめ（エンコーダの履歴もこの区間の実測）・[1600, 2000) で選択。"
                       "t = 0 でエンコーダに入力 0・出力 0（物理単位）の履歴を渡し，[0, 3499) を途切れずに自由走行。"
                       "fit_rmse は [50, 1600)"}
    if a.select == "last":
        res["protocol"] = (f"E67 形 2：[{a.fit_start}, {n_fit}) で当てはめ（エンコーダの履歴もこの区間の実測），検証で選ばず deepSI の fit の最後のモデル。"
                           "t = 0 でエンコーダに入力 0・出力 0（物理単位）の履歴を渡し，[0, 3499) を途切れずに自由走行。fit_rmse は [50, n_fit)")
    np.save(out / "yhat.npy", yh)
    return res, hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="boucwen_v1_1p など，または mrdamper")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cfg", default="default", help="出力の名前 runs/<data>/subnet_deepsi_<cfg>/")
    ap.add_argument("--nx", type=int, default=10)                      # 以下は deepSI の既定値
    ap.add_argument("--na", type=int, default=20)
    ap.add_argument("--nb", type=int, default=20)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--T", type=int, default=50)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--val-freq", type=int, default=250)
    ap.add_argument("--n-its", type=int, required=True)
    ap.add_argument("--n-fit", type=int, default=1600, help="MR ダンパ：当てはめに使う点数（残りの学習の点は検証）")
    ap.add_argument("--select", default="val", choices=["val", "last"],
                    help="E67（MR ダンパだけ）：val＝deepSI の既定（検証が最良のモデル。形 1），last＝最後のモデル（--n-fit 2000 と組で。形 2）")
    ap.add_argument("--fit-start", type=int, default=0, help="MR ダンパ：学習の記録の始まり（短い記録の試験，10-22）")
    ap.add_argument("--protocol", default="auto", choices=["auto", "lit", "trainpy"],
                    help="Bouc–Wen の試験の手順。auto は test_sinesweep があれば lit（文献），なければ trainpy（train.py と同じ）")
    ap.add_argument("--n-lag", type=int, default=50, help="trainpy の手順で，エンコーダの履歴の終わり（この点から先を測る）")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--device", default="cpu", help="E66：学習の装置（cuda:0 など。評価は CPU）")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--lookahead", action="store_true", help="入力を (u_k, u_{k+1}) の 2 チャンネルにする（提案と同じ入力の情報）")
    ap.add_argument("--feedthrough", action="store_true", help="deepSI の直達 y_k = h(x_k, u_k)")
    ap.add_argument("--out-root", default=None, help="E66：出力の根（既定 runs）。<根>/<data>/subnet_deepsi_<cfg>/s<seed>")
    ap.add_argument("--wd", type=float, default=0.0, help="AdamW の重みの減衰（0 で学習率の減衰もなければ deepSI の既定の Adam）")
    ap.add_argument("--lr", type=float, default=1e-3, help="初めの学習率（deepSI・torch の既定 1e-3）")
    ap.add_argument("--lr-sched", default="none", choices=["none", "cosine", "step"], help="学習率の減衰")
    ap.add_argument("--lr-final", type=float, default=0.1, help="減衰の終わりの学習率の倍率（既定 1/10）")
    ap.add_argument("--lr-step-at", type=float, default=0.5, help="step：n_its のこの割合の反復で下げる")
    a = ap.parse_args()
    global LOOKAHEAD
    LOOKAHEAD = a.lookahead
    if a.data.startswith("mrdamper") and a.lookahead:                   # 11-30：MR の直達（--feedthrough）は通す（E67 の _ft）
        raise SystemExit("--lookahead は Bouc–Wen のデータだけに対応する")
    torch.set_num_threads(a.threads)
    np.random.seed(a.seed)
    out = (Path(a.out_root) if a.out_root else ROOT / "runs") / a.data / f"subnet_deepsi_{a.cfg}" / f"s{a.seed}"
    if not out.is_absolute():
        out = ROOT / out
    if (out / "result.json").exists() and not a.force:
        print("skip (done):", out); return
    out.mkdir(parents=True, exist_ok=True)
    res, hist = (run_mrdamper if a.data.startswith("mrdamper") else run_boucwen)(a, out)
    (out / "history.json").write_text(json.dumps(hist))
    res.update(host=os.uname().nodename.split(".")[0], threads=torch.get_num_threads(),
               device_name="cpu" if a.device == "cpu" else torch.cuda.get_device_name(a.device))
    (out / "result.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in res.items() if k not in ("args", "settings", "protocol")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
