"""SUBNET の作法で学習・評価する：エンコーダ＋長さ T の区間のシミュレーション誤差.

  .venv/bin/python -m oscsysid.train --data duffing_A_v1 --model phsplit --epochs 50 --seed 0
"""
from __future__ import annotations

import argparse
import os
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from .data import load_dataset
from .models import MODELS, Encoder, n_params

ROOT = Path(__file__).resolve().parents[1]


class Normalizer:
    def __init__(self, u, y):                                    # 長さの違う記録は後ろを NaN で埋めてある（F-16）ので nan* で
        self.um, self.us = np.nanmean(u.reshape(-1, u.shape[-1]), 0), np.nanstd(u.reshape(-1, u.shape[-1]), 0)
        self.ym, self.ys = np.nanmean(y.reshape(-1, y.shape[-1]), 0), np.nanstd(y.reshape(-1, y.shape[-1]), 0)

    def u(self, u): return (u - self.um) / self.us
    def y(self, y): return (y - self.ym) / self.ys
    def y_inv(self, y): return y * self.ys + self.ym


def simulate(model, enc, u, y, n_lag):
    """u, y: (B, L, ·)。最初の n_lag 点でエンコーダが初期状態を推定し，残りを入力だけで回す. 返り値 (B, L − n_lag, n_y)."""
    x = enc(u[:, :n_lag], y[:, :n_lag])
    out, L = [], u.shape[1]
    nxt = getattr(model, "uses_next_input", False)               # 刻みの間の入力を u_k と u_{k+1} の線形補間にするモデル
    for k in range(n_lag, L):
        out.append(model.output(x, u[:, k]))
        x = model.step(x, u[:, k], u[:, min(k + 1, L - 1)]) if nxt else model.step(x, u[:, k])
    return torch.stack(out, 1)


def batches(u, y, n_lag, T, batch, rng, lengths=None):
    """学習データ（R 本 × 長さ N）から，長さ n_lag + T の区間を batch 個ランダムに切り出す.
    lengths（記録ごとの有効な長さ）があれば，NaN で埋めた後ろの部分にかからないように切り出す。記録は区間の数に比例して選ぶ."""
    R, N = u.shape[:2]
    if lengths is None:
        r = rng.integers(0, R, batch)
        s = rng.integers(0, N - n_lag - T, batch)
    else:
        n_win = np.asarray(lengths) - n_lag - T
        r = rng.choice(R, batch, p=n_win / n_win.sum())
        s = (rng.random(batch) * n_win[r]).astype(int)
    idx = s[:, None] + np.arange(n_lag + T)[None]
    return u[r[:, None], idx], y[r[:, None], idx]


WARMUP = 300  # 立ち上がり（エンコーダの推定誤差が消えるまで）として，別に除いて測る点数


def evaluate(model, enc, norm, u, y, n_lag, warmup: int = 0):
    """全長をシミュレーションし，最初の n_lag 点（＋warmup 点）を除いた RMSE（元の単位）と予測を返す."""
    model.eval(); enc.eval()
    dev = next(model.parameters()).device
    with torch.no_grad():
        dt_ = next(model.parameters()).dtype
        yh = simulate(model, enc, torch.tensor(norm.u(u)).to(dt_).to(dev), torch.tensor(norm.y(y)).to(dt_).to(dev), n_lag)
    yh = norm.y_inv(yh.cpu().numpy())
    err = (yh - y[:, n_lag:])[:, warmup:]
    return float(np.sqrt((err**2).mean())), yh


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="phsplit", choices=list(MODELS))
    ap.add_argument("--model-kw", default="{}", help='JSON。例: {"damping": "state", "width": 16}')
    ap.add_argument("--n-x", type=int, default=2, help="blackbox の状態次元（phsplit は 2·n_dof）")
    ap.add_argument("--n-lag", type=int, default=20)
    ap.add_argument("--T", type=int, default=100)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--device", default="cpu", help="cpu または cuda（cuda:N）")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--iters-per-epoch", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--tag", default="", help="run 名に付ける（T などの条件を区別する）")
    ap.add_argument("--force", action="store_true", help="result.json があっても学習し直す")
    ap.add_argument("--double", action="store_true", help="float64 で学習する（離散勾配の桁落ちの影響を見る）")
    ap.add_argument("--compile", action="store_true", help="model.step を torch.compile する（小さな演算が多い PHHyst で約 2.5 倍速い）")
    ap.add_argument("--chunks", type=int, default=1, help="バッチを等分して Python のスレッドで前向き・逆伝播を回す（勾配は等分の平均で，バッチ全体の勾配と丸めの範囲で同じ。11-06）")
    ap.add_argument("--wd", type=float, default=0.0, help="E66：> 0 なら AdamW（分離した重みの減衰，係数 wd）。0 は今までどおり Adam")
    ap.add_argument("--init", default=None, help="学習済みの run（runs/<data>/<cond>/s<seed>）の best.pt から続けて学習する（Adam の状態は引き継がない）")
    args = ap.parse_args(argv)

    torch.set_num_threads(int(os.environ.get("OSC_THREADS", "2")))
    if args.double:
        torch.set_default_dtype(torch.float64)
    fdt = np.float64 if args.double else np.float32
    torch.manual_seed(args.seed); rng = np.random.default_rng([args.seed, 1] if args.init else args.seed)  # 続きは別の区間の並びで
    cfg, ds = load_dataset(ROOT / "data", args.data)
    norm = Normalizer(ds["train"]["u"], ds["train"]["y"])
    u_tr, y_tr = norm.u(ds["train"]["u"]).astype(fdt), norm.y(ds["train"]["y"]).astype(fdt)
    fin = np.isfinite(u_tr[..., 0])
    lengths = None if fin.all() else fin.sum(1)                  # NaN で埋めた記録（F-16）の有効な長さ
    n_u, n_y = u_tr.shape[-1], y_tr.shape[-1]
    kw = json.loads(args.model_kw)
    model = MODELS[args.model](n_u, n_y, **({"n_x": args.n_x} if args.model in ("blackbox", "ssnn") else {}), **kw)
    if getattr(model, "lin_init", False):                        # SSNN：学習データだけで当てはめた線形モデルから始める
        li = json.loads((ROOT / "data" / args.data / f"linear_init_n{model.n_x}.json").read_text())
        model.init_linear(li["A"], li["B"], li["C"], li["D"])
    enc = Encoder(n_u, n_y, model.n_x, args.n_lag)
    if args.init:                                                # 打ち切った学習の続き（比較相手と反復の回数をそろえる）
        ck = torch.load(ROOT / args.init / "best.pt", map_location="cpu")
        model.load_state_dict(ck["model"]); enc.load_state_dict(ck["enc"])
    model.to(args.device); enc.to(args.device)
    if args.compile:
        model.step = torch.compile(model.step, dynamic=False)
    # foreach=False：CPU での既定（1 テンソルずつの更新）を GPU でも使う。torch 2.1 では既定の型を float64 にすると Adam の step の
    # カウンタが CPU の float64 になり，GPU の foreach 版がそれを受け付けない（CPU の計算は今までと同じ）
    if args.wd > 0:                                              # E66（11-24）：重みの減衰を探索の項目にするモデルだけ
        opt = torch.optim.AdamW(list(model.parameters()) + list(enc.parameters()), lr=args.lr, weight_decay=args.wd, foreach=False)
    else:
        opt = torch.optim.Adam(list(model.parameters()) + list(enc.parameters()), lr=args.lr, foreach=False)

    out = Path(args.out or ROOT / "runs" / args.data / f"{args.model}{'_' + '_'.join(f'{k}-{v}' for k, v in kw.items()) if kw else ''}{args.tag}" / f"s{args.seed}")
    if (out / "result.json").exists() and not args.force:
        print(f"skip (done): {out}")
        return
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), ensure_ascii=False))      # 途中の重みを評価するため（学習には関係しない）
    best, hist, t0, n_bad = np.inf, [], time.time(), 0
    params = list(model.parameters()) + list(enc.parameters())
    pool = None
    if args.chunks > 1:
        if args.batch % args.chunks:
            raise ValueError("--chunks は --batch を割り切る数にする")
        from concurrent.futures import ThreadPoolExecutor
        pool = ThreadPoolExecutor(args.chunks)

    def part_grad(ub, yb):
        yh = simulate(model, enc, ub, yb, args.n_lag)
        l = ((yh - yb[:, args.n_lag:])**2).mean()
        return l.detach(), torch.autograd.grad(l, params, allow_unused=True)
    if args.init:                                                # 続きの出発点を最良の候補にしておく（悪化したら元の重みが残る）
        best, _ = evaluate(model, enc, norm, ds["val"]["u"], ds["val"]["y"], args.n_lag)
        hist.append({"epoch": -1, "train": None, "val_rmse": best, "n_bad": 0})
        torch.save({"model": model.state_dict(), "enc": enc.state_dict()}, out / "best.pt")
    for ep in range(args.epochs):
        model.train(); enc.train()
        tl = 0.0
        for _ in range(args.iters_per_epoch):
            ub, yb = batches(u_tr, y_tr, args.n_lag, args.T, args.batch, rng, lengths)
            ub, yb = torch.tensor(ub).to(args.device), torch.tensor(yb).to(args.device)
            if pool is None:
                yh = simulate(model, enc, ub, yb, args.n_lag)
                loss = ((yh - yb[:, args.n_lag:])**2).mean()
            else:                                                # 等分の平均＝バッチ全体の平均（丸めの範囲で同じ）
                rs = list(pool.map(part_grad, ub.chunk(args.chunks), yb.chunk(args.chunks)))
                loss = sum(r[0] for r in rs) / args.chunks
            if not torch.isfinite(loss):                         # 発散した区間は更新しない（数えて記録する）
                n_bad += 1
                continue
            opt.zero_grad()
            if pool is None:
                loss.backward()
            else:
                for i, p_ in enumerate(params):
                    gs = [r[1][i] for r in rs if r[1][i] is not None]
                    p_.grad = (sum(gs) / args.chunks) if gs else None
            opt.step()
            tl += loss.item()
        val, _ = evaluate(model, enc, norm, ds["val"]["u"], ds["val"]["y"], args.n_lag)
        hist.append({"epoch": ep, "train": tl / args.iters_per_epoch, "val_rmse": val, "n_bad": n_bad})
        if val < best:
            best = val
            torch.save({"model": model.state_dict(), "enc": enc.state_dict()}, out / "best.pt")
        print(f"ep {ep:4d} train {tl / args.iters_per_epoch:.4e} val_rmse {val:.4e} ({time.time() - t0:.0f}s)", flush=True)
        if ep + 1 in (25, 50, 100, 150) and (out / "best.pt").exists():   # 途中の最良を残す（暫定の値のため。学習は変えない）
            shutil.copyfile(out / "best.pt", out / f"best_ep{ep + 1}.pt")
            (out / "history_partial.json").write_text(json.dumps(hist))

    if not (out / "best.pt").exists():                           # 検証の誤差が一度も有限にならなかった
        (out / "result.json").write_text(json.dumps({"args": vars(args), "failed": "val never finite", "n_bad": n_bad}))
        print("failed: val never finite"); return
    ck = torch.load(out / "best.pt", map_location=args.device); model.load_state_dict(ck["model"]); enc.load_state_dict(ck["enc"])
    res = {"args": vars(args), "n_params_model": n_params(model), "n_params_enc": n_params(enc), "best_val_rmse": best,
           "train_time_s": time.time() - t0, "n_bad_batches": n_bad,
           "host": os.uname().nodename.split(".")[0], "threads": torch.get_num_threads(),
           "device_name": torch.cuda.get_device_name(args.device) if str(args.device).startswith("cuda") else "cpu"}
    y_std = float(np.nanstd(ds["train"]["y"]))
    for split in sorted(k for k in ds if k.startswith("test")):
        rmse, yh = evaluate(model, enc, norm, ds[split]["u"], ds[split]["y"], args.n_lag)
        res[f"{split}_rmse"], res[f"{split}_nrmse"] = rmse, rmse / y_std
        ref = ds[split]["x"][..., :1] if "x" in ds[split] else ds[split]["y"]  # 真の変位（実測なら測定値）
        e = yh - ref[:, args.n_lag:]
        res[f"{split}_rmse_after_warmup"] = float(np.sqrt((e[:, WARMUP:]**2).mean()))
        if split == "test_arrow":
            # 外挿の区間：Silverbox は標準の 32000 点以降，合成データは最後の 1/4
            start = cfg.get("arrow_extrap_start", None) if isinstance(cfg, dict) else None
            start = (start or int(ref.shape[1] * 0.75)) - args.n_lag
            res["test_arrow_extrap_rmse"] = float(np.sqrt((e[:, start:]**2).mean()))
            res["test_arrow_noextrap_part_rmse"] = float(np.sqrt((e[:, :start]**2).mean()))
        np.save(out / f"{split}_yhat.npy", yh)
    (out / "result.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    (out / "history.json").write_text(json.dumps(hist))
    print(json.dumps({k: v for k, v in res.items() if k != "args"}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
