#!/usr/bin/env python3
"""MR ダンパ（実測，速度 → 力）で，受動的な内部変数のモデルと比較相手を同じ手順で学習・評価する.

文献の分割：先頭 2000 点で学習，残り 1499 点で試験（自由走行の RMSE [N] と fit%）。ここではさらに，学習の 2000 点の
末尾 400 点を検証（打ち切りとモデルの選択）に使い，当てはめは先頭 1600 点だけで行う（試験は選択に一切使わない）。
状態は t = 0 で 0 とし，学習 → 検証 → 試験と途切れずに入力だけで回す（試験の出力の実測は初期状態の推定にも使わない）。
文献の多くは試験の区間の初期状態を試験のデータで推定する（Bemporad は PSO）ので，ここの手順はそれより厳しい。

どのモデルにも同じ手順：
  1. Adam：長さ T の区間を batch 個。区間の初期状態は，いまのモデルで全長を回した状態（勾配なし，refresh 回ごとに更新）
  2. L-BFGS：当てはめの全長（先頭 SKIP 点を除く）のシミュレーション誤差。rounds 回 × max_iter
  各段で検証の RMSE が最良のものを残す。
モデル：hystport（提案。models.HystPort），gru，lstm（y = W[h; u] + b），ssnn（学習データの線形モデルから始める）

  .venv/bin/python scripts/mrdamper.py --model hystport --model-kw '{"n_hyst": 2}' --seed 0

速度の中心（--vel-center，10-24）：mean（既定，これまでの run）は u = (V − ū)/σ_V（ū = 学習の 2000 点の平均 0.086 cm/s），
zero は u = V/σ_V（物理の 0 が正規化した速度の 0）。hystport の保証 Σ s(y − F₀)u ≥ (r/g)ΔH は正規化した速度 u について
成り立つので，zero なら端子の速度が物理の速度と一致する。力の正規化（ȳ, σ_F）はどちらも同じ。下流のスクリプトは
run の result.json の args.vel_center（無ければ mean）から norm_stats で正規化を作り直す。
"""
from __future__ import annotations

import argparse
import copy
import inspect
import re
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from oscsysid.models import MODELS, n_params  # noqa: E402

N_EST, SKIP = 2000, 50   # 文献の学習の点数，損失から除く先頭の点数（t = 0 の状態 0 が正しくない区間。最初の速度の反転は 16 点目）


from oscsysid.models import _has_storage as _hs  # noqa: E402  E66
from oscsysid.rnn_cells import lstm_cell_eq as _lstm_eq  # noqa: E402  E66


class RNN(nn.Module):
    """比較相手：GRU / LSTM のセル。状態 h（LSTM は (h, c) をつないだもの），出力 y = W[h; u] + b."""

    def __init__(self, n_u, n_y, kind="gru", n_h=16):
        super().__init__()
        self.kind, self.n_h = kind, n_h
        self.cell = (nn.GRUCell if kind == "gru" else nn.LSTMCell)(n_u, n_h)
        self.n_x = n_h * (1 if kind == "gru" else 2)
        self.out = nn.Linear(n_h + n_u, n_y)
        self.uses_next_input = False

    def step(self, x, u, u_next=None):
        if self.kind == "gru":
            return self.cell(u, x)
        if not _hs(x):                                  # E66：vmap の中
            h, c = _lstm_eq(self.cell, u, x[:, :self.n_h], x[:, self.n_h:])
        else:
            h, c = self.cell(u, (x[:, :self.n_h], x[:, self.n_h:]))
        return torch.cat([h, c], 1)

    def output(self, x, u=None):
        return self.out(torch.cat([x[:, :self.n_h], u], 1))


def linear_init(u, y, n):
    """SSNN の初期値：当てはめの区間だけで ARX → 極の安定化 → 出力誤差 → 状態空間（状態の共分散で白色化）."""
    from fit_linear_init import arx, oe, stabilize
    from scipy.signal import tf2ss
    recs = [(u, y)]
    a0, b0 = arx(recs, n); a0 = stabilize(a0)
    a1, b1 = oe(recs, a0, b0, n)
    if np.abs(np.roots(a1)).max() >= 1.0:
        a1, b1 = a0, b0
    A, B, C, D = tf2ss(b1, a1)
    x = np.zeros(n); X = np.empty((len(u), n))
    for k in range(len(u)):
        X[k] = x; x = A @ x + B[:, 0] * u[k]
    L = np.linalg.cholesky(np.cov(X[SKIP:].T) + 1e-9 * np.eye(n)); Li = np.linalg.inv(L)
    return Li @ A @ L, Li @ B, C @ L, D


def build(a, u_fit, y_fit):
    kw = json.loads(a.model_kw)
    if a.model in ("gru", "lstm"):
        return RNN(1, 1, kind=a.model, **kw)
    if "sign" in inspect.signature(MODELS[a.model]).parameters:    # 力と速度の向き（データで決めた符号）を使うモデルに渡す
        kw.setdefault("sign", a.sign)
    model = MODELS[a.model](1, 1, **kw)
    if getattr(model, "lin_init", False):
        model.init_linear(*[m.tolist() for m in linear_init(u_fit, y_fit, model.n_x)])
    return model


def norm_stats(V, Fo, vel_center="mean"):
    """学習の 2000 点からの正規化 (ū, σ_V, ȳ, σ_F)。vel_center="zero" なら ū = 0（u = V/σ_V）。力の正規化は同じ."""
    if vel_center not in ("mean", "zero"):
        raise ValueError(vel_center)
    um = float(V[:N_EST].mean()) if vel_center == "mean" else 0.0
    return um, float(V[:N_EST].std()), float(Fo[:N_EST].mean()), float(Fo[:N_EST].std())


def run_vel_center(run) -> str:
    """学習済みの run（フォルダ）の速度の中心。args に vel_center が無い（これまでの）run は mean."""
    r = json.loads((Path(run) / "result.json").read_text())
    return r.get("args", {}).get("vel_center", "mean")


def run(model, u, x0=None, keep_states=False):
    """u: (B, L, 1)。初期状態 x0（なければ 0）から回し，(y (B, L, 1), 各時刻の状態 (B, L + 1, n_x) または None) を返す."""
    B, L = u.shape[:2]
    x = torch.zeros(B, model.n_x, dtype=u.dtype) if x0 is None else x0
    ys, xs = [], [x] if keep_states else None
    # HystPort は output と step が同じ _parts を 2 回計算していたので 1 回にまとめる（11-06。結果は丸めの範囲で同じ：jobs/E55_README.md の課題 M）。
    # OSC_RUN_SLOW=1 で前の回し方（比較の確認用）
    merged = model.__class__.__name__ == "HystPort" and not os.environ.get("OSC_RUN_SLOW")
    for k in range(L):
        if merged:
            y, x = model._parts(x, u[:, k])
            ys.append(y)
        else:
            ys.append(model.output(x, u[:, k]))
            x = model.step(x, u[:, k])
        if keep_states:
            xs.append(x)
    return torch.stack(ys, 1), (torch.stack(xs, 1) if keep_states else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="mrdamper")
    ap.add_argument("--model", required=True, choices=["gru", "lstm"] + list(MODELS))
    ap.add_argument("--model-kw", default="{}")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-fit", type=int, default=1600, help="当てはめに使う点数（残りの学習の点は検証）")
    ap.add_argument("--fit-start", type=int, default=SKIP, help="当てはめの区間の始まり。短い記録の試験では [fit_start, n_fit) だけで当てはめ，それより前は損失に入れずに入力だけで回す（検証・試験は同じ。10-22）")
    ap.add_argument("--T", type=int, default=200)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--refresh", type=int, default=25, help="区間の初期状態を回し直す間隔（反復）")
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--max-iter", type=int, default=20)
    ap.add_argument("--vel-center", default="mean", choices=["mean", "zero"],
                    help="速度の正規化の中心：mean = 学習の平均 ū（これまで），zero = 物理の 0（u = V/σ_V。端子の速度 = 物理の速度）")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out-root", default=None, help="E66：出力の根（既定 runs）。<根>/<data>/<名前>/s<seed>")
    ap.add_argument("--wd", type=float, default=0.0, help="E66：> 0 なら AdamW（分離した重みの減衰）。0 は今までどおり Adam")
    ap.add_argument("--compile", action="store_true", help="HystPort の 1 標本を torch.compile する（11-06。結果への影響は jobs/E55_README.md の課題 M）")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--resume", action="store_true",
                    help="best.pt があれば Adam を飛ばし，そこから L-BFGS だけ回す（L-BFGS で落ちた run の続き）")
    # E67（11-24）：以下の 3 つ。どれも既定のままなら学習の計算は今までと同じ（記録が増えるだけ）
    ap.add_argument("--select", default="val", choices=["val", "last"],
                    help="E67：val＝検証誤差が最小の重みを残す（今まで。形 1）。last＝検証で選ばず，最後の重みを使う（--n-fit 2000 と組で。形 2）。"
                         "last では L-BFGS も Adam の最後の重みから始める")
    ap.add_argument("--resume-from", default=None,
                    help="E67：別の run（--rounds 0 で Adam の段だけ終えたもの）の best.pt から L-BFGS だけ回す（--resume と同じ計算。出力は --tag の場所）。"
                         "その run の history.json（Adam の段）を前に足す")
    ap.add_argument("--resume-log", default=None,
                    help="E67：--resume-from の run の出力のログ。adam の行の test の値を，前に足した Adam の段の history に入れる（記録だけ）")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OSC_THREADS", "1")))
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    cfg = json.loads((ROOT / "data" / a.data / "config.json").read_text())
    d = np.load(ROOT / "data" / a.data / "data.npz"); V, Fo = d["V"], d["F"]
    um, us, ym, ys_ = norm_stats(V, Fo, a.vel_center)
    a.sign = float(np.sign(cfg["mean_FV_train"]))
    un, yn = (V - um) / us, (Fo - ym) / ys_
    model = build(a, un[a.fit_start:a.n_fit], yn[a.fit_start:a.n_fit])   # 線形の初期化も当てはめの区間だけから
    kw = json.loads(a.model_kw)
    name = a.model + ("_" + "_".join(f"{k}-{v}" for k, v in kw.items()) if kw else "") + a.tag
    out = (Path(a.out_root) if a.out_root else ROOT / "runs") / a.data / name / f"s{a.seed}"
    if not out.is_absolute():
        out = ROOT / out
    if (out / "result.json").exists() and not a.force:
        print("skip (done):", out); return
    out.mkdir(parents=True, exist_ok=True)
    if a.compile:
        model._parts = torch.compile(model._parts, dynamic=False)
    U = torch.tensor(un)[None, :, None]; Y = torch.tensor(yn)[None, :, None]
    fit_sl, val_sl, test_sl = slice(a.fit_start, a.n_fit), slice(a.n_fit, N_EST), slice(N_EST, len(V))

    def scores():
        with torch.no_grad():
            yh = run(model, U)[0][0, :, 0].numpy() * ys_ + ym
        r = {}
        for nm, sl in (("fit", fit_sl), ("val", val_sl), ("test", test_sl)):
            if nm == "val" and a.n_fit >= N_EST:                     # E67 形 2：検証の区間がない
                continue
            e = yh[sl] - Fo[sl]
            r[f"{nm}_rmse"] = float(np.sqrt(np.mean(e**2)))
            r[f"{nm}_fitpct"] = float(100 * (1 - np.linalg.norm(e) / np.linalg.norm(Fo[sl] - Fo[sl].mean())))
        return r, yh

    t0 = time.time()
    best = {"val_rmse": np.inf}; hist = []
    if a.select == "last" and (a.resume or a.resume_from):
        raise SystemExit("--select last は --resume・--resume-from と組めない")
    rdir = Path(a.resume_from) if a.resume_from else (out if a.resume else None)
    if rdir is not None and not rdir.is_absolute():
        rdir = ROOT / rdir
    resume = rdir is not None and (rdir / "best.pt").exists()
    if a.resume_from and not resume:
        raise SystemExit(f"--resume-from {rdir}：best.pt がない")
    last_ok = None                                               # E67：最後に測った時点の健全な重み（当てはめの誤差が有限）。記録だけ

    def check(stage, it):
        nonlocal best, last_ok
        r, _ = scores()
        hist.append({"stage": stage, "it": it, **{k: r[k] for k in ("fit_rmse", "val_rmse", "test_rmse") if k in r}})   # E67：test も残す（記録だけ）
        if np.isfinite(r["fit_rmse"]):
            last_ok = {"stage": stage, "it": it, "state": copy.deepcopy(model.state_dict())}
        if a.select == "val" and np.isfinite(r["val_rmse"]) and r["val_rmse"] < best["val_rmse"]:
            best = {"stage": stage, "it": it, **r}
            torch.save(model.state_dict(), out / "best.pt")
        return r

    # 1. Adam（区間＋初期状態の持ち越し）。--resume なら前の process の best.pt から始め，Adam は飛ばす
    params = list(model.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd) if a.wd > 0 else torch.optim.Adam(params, lr=a.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(i, a.iters) / a.iters)))
    n_bad = 0
    src_adam = None
    if resume:
        model.load_state_dict(torch.load(rdir / "best.pt"))
        if a.resume_from:                                        # E67：前の run の Adam の段の記録を前に足す（学習には使わない）
            try:
                h0 = json.loads((rdir / "history.json").read_text())
            except (OSError, ValueError):
                h0 = []
            tst = {}
            if a.resume_log and Path(a.resume_log).exists():
                for l in Path(a.resume_log).read_text(errors="replace").splitlines():
                    m_ = re.match(r"adam\s+(\d+) loss \S+ fit \S+ val \S+ test (\S+) N", l)
                    if m_:
                        tst[int(m_.group(1))] = float(m_.group(2))
            for e in h0:
                if e.get("stage") == "adam":
                    e = dict(e, src="resume_from")
                    if e.get("it") in tst:
                        e["test_rmse"] = tst[e["it"]]
                    hist.append(e)
            try:
                src_adam = json.loads((rdir / "result.json").read_text()).get("adam_time_s")
            except (OSError, ValueError):
                src_adam = None
        check("resume", 0)
    for it in range(0 if resume else a.iters):
        if it % a.refresh == 0:
            with torch.no_grad():
                Xs = run(model, U[:, :a.n_fit], keep_states=True)[1][0]
        s = rng.integers(a.fit_start, a.n_fit - a.T, a.batch)
        ub = torch.stack([U[0, i:i + a.T] for i in s]); yb = torch.stack([Y[0, i:i + a.T] for i in s])
        yh, _ = run(model, ub, x0=Xs[s].clone())
        loss = ((yh - yb)**2).mean()
        reg = model.reg_loss() if hasattr(model, "reg_loss") else None      # ddm_port の射影の大きさの正則化（reg > 0 のときだけ。11-06）
        if reg is not None:
            loss = loss + reg
        if not torch.isfinite(loss):
            n_bad += 1; continue
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(params, 10.0); opt.step(); sched.step()
        if (it + 1) % a.eval_every == 0:
            r = check("adam", it + 1)
            print(f"adam {it + 1:5d} loss {loss.item():.4e} fit {r['fit_rmse']:.2f} val {r.get('val_rmse', float('nan')):.2f} test {r['test_rmse']:.2f} N ({time.time() - t0:.0f}s)", flush=True)
    t_adam = time.time() - t0
    # 2. L-BFGS（当てはめの全長）。Adam の最良から始める（E67 形 2 の --select last では Adam の最後の重みから）
    if a.select == "last":
        torch.save(model.state_dict(), out / "adam_last.pt")
        (out / "result_adam.json").write_text(json.dumps({"adam_time_s": t_adam, "n_bad": n_bad, "hist": hist}, ensure_ascii=False))
    elif (out / "best.pt").exists():
        model.load_state_dict(torch.load(out / "best.pt"))
        # Adam の段の最良を残す（暫定の値を早めに見るため。11-06。乱数も学習も変えない）
        torch.save(model.state_dict(), out / "best_adam.pt")
        (out / "result_adam.json").write_text(json.dumps({"adam_time_s": t_adam, "n_bad": n_bad, "best": best, "hist": hist}, ensure_ascii=False))
    lb = torch.optim.LBFGS(params, lr=1.0, max_iter=a.max_iter, history_size=50, line_search_fn="strong_wolfe")

    def closure():
        lb.zero_grad()
        yh, _ = run(model, U[:, :a.n_fit])
        l = ((yh[:, fit_sl] - Y[:, fit_sl])**2).mean()
        reg = model.reg_loss(fixed=True) if hasattr(model, "reg_loss") else None
        if reg is not None:
            l = l + reg
        if torch.isfinite(l):
            l.backward()
        return l

    for rd in range(1, a.rounds + 1):
        try:
            l = float(lb.step(closure).detach())
        except (RuntimeError, IndexError) as e:                  # IndexError：strong Wolfe の区間が空になる torch の不具合（損失が NaN のとき）
            hist.append({"stage": "lbfgs", "it": rd, "error": f"{type(e).__name__}: {str(e)[:200]}"}); break
        if not np.isfinite(l):
            break
        r = check("lbfgs", rd)
        print(f"lbfgs {rd:3d} loss {l:.4e} fit {r['fit_rmse']:.2f} val {r.get('val_rmse', float('nan')):.2f} test {r['test_rmse']:.2f} N ({time.time() - t0:.0f}s)", flush=True)
    if a.select == "last":                                       # E67 形 2：最後の重み（最後に測った時点の健全な重み）を残す
        if last_ok is not None:
            torch.save(last_ok["state"], out / "best.pt")            # 下流のスクリプトが読む名前。形 2 では「最後の重み」
            torch.save(last_ok["state"], out / "last.pt")
            best = {"stage": last_ok["stage"], "it": last_ok["it"]}
    if not (out / "best.pt").exists():
        # E66（11-24）：検証誤差が一度も有限にならなかった（大きい学習率で発散など）。train.py と同じく "failed" の result.json を書いて
        # 正常に終える（今までは best.pt がなく落ちていた。選ぶ規則ではどちらも +∞ で同じ。落ちるとやり直しで同じ計算を繰り返すため）
        (out / "result.json").write_text(json.dumps({"args": vars(a), "failed": "val never finite", "n_bad": n_bad,
                                                     "train_time_s": time.time() - t0, "hist": hist,
                                                     "host": os.uname().nodename.split(".")[0], "device_name": "cpu"}))
        print("failed: val never finite", flush=True)
        return
    # E67：最後の重み（最後に測った時点の健全な重み）でも測る（記録だけ。形 1 では残した重みと別の値になる）
    rl = None
    if last_ok is not None:
        model.load_state_dict(last_ok["state"])
        rl, _ = scores()
        rl = {"stage": last_ok["stage"], "it": last_ok["it"], **rl}
        if a.select == "val":
            torch.save(last_ok["state"], out / "last.pt")
    model.load_state_dict(torch.load(out / "best.pt"))
    r, yh = scores()
    res = {"args": vars(a), "n_params": n_params(model), "selected": {k: best[k] for k in ("stage", "it")}, **r,
           "select_rule": a.select, "kept_test_rmse": r["test_rmse"], "last": rl,
           "last_test_rmse": (rl or {}).get("test_rmse"), "resumed_from": str(rdir) if a.resume_from else None,
           "adam_time_s_source": src_adam,
           "norm": {"um": um, "us": us, "ym": ym, "ys": ys_, "vel_center": a.vel_center},
           "train_time_s": time.time() - t0, "adam_time_s": t_adam, "n_bad": n_bad, "resumed": resume,
           "host": os.uname().nodename.split(".")[0], "threads": torch.get_num_threads(), "device_name": "cpu",
           "protocol": ("学習 [0, 2000) のうち [50, 1600) で当てはめ・[1600, 2000) で選択。試験 [2000, 3499) は t = 0 の状態 0 から続けて自由走行"
                        if a.select == "val" else
                        f"E67 形 2：[{a.fit_start}, {a.n_fit}) で当てはめ，検証で選ばず最後の重み（最後に測った時点の健全な重み）。"
                        "試験 [2000, 3499) は t = 0 の状態 0 から続けて自由走行")}
    if a.model == "hystport":                                    # 受動性の確認：Σ s(y − F₀)Δq ≥ (H_N − H_0)·r（正規化した単位）
        with torch.no_grad():
            _, Xs = run(model, U, keep_states=True)
            yy = run(model, U)[0][0, :, 0]
            dq = torch.exp(model.log_g) * U[0, :, 0]
            supply = torch.cumsum(model.sign * (yy - model.y0) * dq, 0) / torch.exp(model.log_r)
            H = model.energy(Xs[0])[:, 0]
            res["passivity_min_margin"] = float((supply - (H[1:] - H[0])).min())
    np.save(out / "yhat.npy", yh)
    (out / "history.json").write_text(json.dumps(hist))
    (out / "result.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in res.items() if k != "args"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
