#!/usr/bin/env python3
"""学習済みの run を読み込み，精度以外の観点（受動性・停止後・他の系との結合）を測る.

  .venv/bin/python scripts/eval_hyst.py runs/boucwen_extrap_v1/<run>/s0 [...]   # 結果は <run>/s*/eval_hyst.json

測るもの（試験データごと）
  rmse            ：シミュレーション誤差（元の単位）
  W_min, W_min_true：入出力だけから計算した累積の供給エネルギー W(t) = Σ ½(u_k + u_{k+1})(ŷ_{k+1} − ŷ_k) [J] の最小値。
                    n_lag 点目から数える。受動的な系では W(t) ≥ −E(n_lag)（真の系の値も並べる。ステップの試験は
                    n_lag 点目ですでに荷重がかかっているので負になりうる）
  viol_max, viol_frac：PHHyst の内部のエネルギーの収支「E_{k+1} − E_k − 供給_k」の最大（正規化した単位）と，
                    1e-6·(E の典型値) を超えた刻みの割合
  stop：入力を止めた後（最後の 2048 点）の平均（残留変位）と，平均まわりの RMS（残る振動）。真の値と並べる
結合の試験（reconnect）：同定したモデルの出力 y（正規化した単位）に，減衰のない質量・ばね（学習に使っていない系）を
  （k2 ∈ {0.1, 0.3, 1}，m2 ∈ {3, 10, 30, 100}，A ∈ {1, 4}。u_{k+1} を自己無撞着に反復し，外の系は力の台形則）
  ばね k2 でつなぎ，外の質量を x2(0) = A だけずらして 12000 刻み回す。u = k2 (x2 − y)。
  外の系のエネルギー E2 = ½ m2 v2² + ½ k2 (x2 − y)² の最大 / 初期値（受動的なモデルなら，つなぎ目の誤差を除いて 1 以下）と発散の有無
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from oscsysid.data import load_dataset  # noqa: E402
from oscsysid.models import MODELS, Encoder  # noqa: E402
from oscsysid.train import Normalizer  # noqa: E402


def load_run(run: Path):
    res = json.loads((run / "result.json").read_text())
    a = res["args"]
    cfg, ds = load_dataset(ROOT / "data", a["data"])
    norm = Normalizer(ds["train"]["u"], ds["train"]["y"])
    kw = json.loads(a["model_kw"])
    n_u = ds["train"]["u"].shape[-1]
    # Construct in float64 before loading so saved double weights are not rounded.
    model = MODELS[a["model"]](n_u, 1, **({"n_x": a["n_x"]} if a["model"] in ("blackbox", "ssnn") else {}), **kw).double()
    enc = Encoder(n_u, 1, model.n_x, a["n_lag"]).double()
    ck = torch.load(run / "best.pt", map_location="cpu")
    model.load_state_dict(ck["model"]); enc.load_state_dict(ck["enc"])
    return a, cfg, ds, norm, model.double().eval(), enc.double().eval()


@torch.no_grad()
def rollout(model, enc, un, yn, n_lag):
    """正規化した入出力（形 (B, L, n_u)・(B, L, 1)，同じ長さの試験をまとめて）で回し，
    ŷ（正規化，(B, L − n_lag)）と，PHHyst なら内部のエネルギーの収支の破れ・エネルギー（(B, L − n_lag)）を返す."""
    u = torch.as_tensor(un); y = torch.as_tensor(yn)
    x = enc(u[:, :n_lag], y[:, :n_lag])
    L = u.shape[1]; nxt = getattr(model, "uses_next_input", False)
    has_E = model.__class__.__name__ == "PHHyst"
    out, viol, Es = [], [], []
    for k in range(n_lag, L):
        out.append(model.output(x, u[:, k])[:, 0])
        un_ = u[:, min(k + 1, L - 1)]
        if has_E:
            E0 = model.energy(x)
            x, s_ = model.step(x, u[:, k], un_, return_supply=True)
            viol.append((model.energy(x) - E0 - s_)[:, 0]); Es.append(E0[:, 0])
        else:
            x = model.step(x, u[:, k], un_) if nxt else model.step(x, u[:, k])
    out = torch.stack(out, 1).numpy()
    return out, ((torch.stack(viol, 1).numpy(), torch.stack(Es, 1).numpy()) if has_E else None)


def supplied_energy(u, y):
    """W(t) = Σ ½(u_k + u_{k+1})(y_{k+1} − y_k)（元の単位，J。台形則。左端の和 Σ u_k Δy_k は，入力が標本の間で
    変わると Ts/2·∫u̇ẏ dt だけ偏り，低い周波数の大振幅の試験で受動的なモデルでも大きく負になった）."""
    return np.concatenate([[0.0], np.cumsum(0.5 * (u[:-1] + u[1:]) * np.diff(y))])


@torch.no_grad()
def reconnect(model, enc, n_lag, k2, m2, A, n=12000, settle=2000, extra=None, iters=50, tol=1e-9, return_traj=False):
    """出力 y に質量・ばね（減衰なし）をつなぐ。k2, m2, A はスカラーか同じ長さの列（設定ごとに 1 行のバッチで回す）。
    返り値（行ごと）：E2 の最大 / 初期値，発散したか，最後の 1/4 の E2 / 初期値，つなぎ目の反復の残差の最大（k2·A に対する比）
    （return_traj なら E2(t)/E2(0)，形 (B, n)）。
    つなぎ方：u_{k+1} を予測した y_{k+1} と自己無撞着になるまで反復する（残差 ≤ tol·k2·A まで，最大 iters 回）。
      次の刻みの u_k には，この刻みで実際に使った u_{k+1} を渡す（力の列がモデルと外の系で一致する）。
      10-14 までの版は 3 回で打ち切り，最後に更新した（状態の計算に使っていない）値を次の u_k にしていた。柔らかい系（mem）の
      k2 = 1 では反復が収束せず，力の列がずれて，受動的なモデルでも E2 が最大 5 倍に増えた（試験の側の誤り）。外の系は力の台形則
      v2' = v2 − (u_k + u_{k+1})/(2 m2)，x2' = x2 + (v2 + v2')/2（線形のばねなのでエネルギーと整合）。
      次の時刻の入力を使うモデル（線形補間・input_next）にも，学習と同じ形で u_{k+1} を渡せる。
    extra：力以外の入力（指令など，正規化した値）を一定にして与える."""
    k2, m2, A = (torch.as_tensor(np.atleast_1d(v), dtype=torch.float64)[:, None] for v in (k2, m2, A))
    B = max(len(k2), len(m2), len(A)); k2, m2, A = (v.expand(B, 1) for v in (k2, m2, A))
    ex = torch.tensor([list(extra or [])], dtype=torch.float64).reshape(1, -1).expand(B, -1)
    n_u = 1 + ex.shape[1]
    x = enc(torch.zeros(B, n_lag, n_u, dtype=torch.float64), torch.zeros(B, n_lag, 1, dtype=torch.float64))
    nxt = getattr(model, "uses_next_input", False)
    U = lambda f: torch.cat([f, ex], 1)
    u0 = U(torch.zeros(B, 1, dtype=torch.float64))
    for _ in range(settle):                                      # 入力 0 で落ち着かせる
        x = model.step(x, u0, u0) if nxt else model.step(x, u0)
    y = model.output(x, u0)[:, :1]
    x2, v2 = y + A, torch.zeros_like(y)
    E2 = lambda x2, v2, y: 0.5 * m2 * v2**2 + 0.5 * k2 * (x2 - y)**2
    e0 = E2(x2, v2, y); es = []
    fk = k2 * (x2 - y)
    dead = torch.zeros(B, 1, dtype=torch.bool)
    res_max = torch.zeros(B, 1, dtype=torch.float64); scale = k2 * A
    for _ in range(n):
        f1 = fk
        for it in range(iters):
            x1 = model.step(x, U(fk), U(f1)) if nxt else model.step(x, U(fk))
            y1 = model.output(x1, U(f1))[:, :1]
            v21 = v2 - (fk + f1) / (2 * m2); x21 = x2 + (v2 + v21) / 2
            f_new = k2 * (x21 - y1)
            r = torch.where(dead | ~torch.isfinite(f_new), torch.zeros_like(f_new), (f_new - f1).abs())
            if bool((r <= tol * scale).all()) or it == iters - 1:
                break
            f1 = f_new
        # 次の刻みの u_k は，この刻みでモデルと外の系の両方が使った f1（反復の途中の値で状態とずれないように）
        res_max = torch.maximum(res_max, r / scale)
        bad = ~torch.isfinite(y1) | (y1.abs() > 1e6)
        dead = dead | bad
        x = torch.where(dead, torch.zeros_like(x1), x1)         # 発散した行は 0 にして止める（他の行に影響しない）
        y = torch.where(dead, torch.zeros_like(y1), y1)
        x2 = torch.where(dead, torch.zeros_like(x21), x21); v2 = torch.where(dead, torch.zeros_like(v21), v21)
        fk = torch.where(dead, torch.zeros_like(f1), f1)
        es.append(torch.where(dead, torch.full_like(y, float("inf")), E2(x2, v2, y)))
    es = (torch.cat(es, 1) / e0).numpy()
    if return_traj:
        return es
    dead = dead[:, 0].numpy(); res_max = res_max[:, 0].numpy()
    return [(float("inf"), True, float("inf"), float(res_max[i])) if dead[i]
            else (float(es[i].max()), False, float(es[i, -n // 4:].mean()), float(res_max[i])) for i in range(B)]


def evaluate_run(run: Path, do_reconnect=True, reconnect_only=False):
    """reconnect_only なら結合の試験だけを回し，<run>/eval_reconnect2.json に書く（10-14 に直した結合の試験）."""
    a, cfg, ds, norm, model, enc = load_run(run)
    n_lag = a["n_lag"]; out = {}
    splits = [] if reconnect_only else sorted(k for k in ds if k.startswith("test") and k != "test_sinesweep")
    groups: dict[int, list] = {}
    for sp in splits:
        groups.setdefault(ds[sp]["u"].shape[1], []).append(sp)
    for L, sps in groups.items():                               # 同じ長さの試験はまとめて 1 回のバッチで
        un = np.concatenate([norm.u(ds[sp]["u"][:1]) for sp in sps]); yn = np.concatenate([norm.y(ds[sp]["y"][:1]) for sp in sps])
        yh_n, ev = rollout(model, enc, un, yn, n_lag)
        for i, split in enumerate(sps):
            u, y = ds[split]["u"][0], ds[split]["y"][0]
            ref = ds[split]["x"][0, :, :1] if "x" in ds[split] else y
            yh = norm.y_inv(yh_n[i][:, None])[:, 0]
            r = ref[n_lag:, 0]; uu = u[n_lag:, 0]                # 供給は力（1 番目の入力）について
            fin = np.isfinite(yh).all()
            d = {"rmse": float(np.sqrt(np.mean((yh - r)**2))) if fin else float("inf")}
            if fin:
                d["W_min"] = float(supplied_energy(uu, yh).min()); d["W_min_true"] = float(supplied_energy(uu, r).min())
            if ev is not None:
                v, E = ev[0][i], ev[1][i]
                if np.isfinite(v).all():
                    d["viol_max"] = float(v.max()); d["viol_frac"] = float((v > 1e-6 * max(np.median(np.abs(E)), 1e-12)).mean())
            if split == "test_stop" and fin:
                d["stop_mean"], d["stop_mean_true"] = float(yh[-2048:].mean()), float(r[-2048:].mean())
                d["stop_osc"], d["stop_osc_true"] = float(yh[-2048:].std()), float(r[-2048:].std())
            out[split] = d
    if do_reconnect:
        cfgs = [(k2, m2, A) for k2 in (0.1, 0.3, 1.0) for m2 in (3.0, 10.0, 30.0, 100.0) for A in (1.0, 4.0)]
        # k2 = 3 は，自己無撞着の反復が受動的なモデルでも発散するので外す（検討 3）
        extra = list(norm.u(np.r_[0.0, ds["train"]["u"][..., 1:].reshape(-1, ds["train"]["u"].shape[-1] - 1).mean(0)])[1:]) \
            if ds["train"]["u"].shape[-1] > 1 else None          # 指令は学習データの平均で一定
        res = reconnect(model, enc, n_lag, [c[0] for c in cfgs], [c[1] for c in cfgs], [c[2] for c in cfgs], extra=extra)
        out["reconnect"] = [{"k2": k2, "m2": m2, "A": A, "E2_max_ratio": mx, "diverged": div, "E2_last_ratio": last, "resid_max": rs}
                            for (k2, m2, A), (mx, div, last, rs) in zip(cfgs, res)]
    (run / ("eval_reconnect2.json" if reconnect_only else "eval_hyst.json")).write_text(json.dumps(out, indent=1, ensure_ascii=False))
    return out


if __name__ == "__main__":
    torch.set_num_threads(2)
    only = "--reconnect-only" in sys.argv
    for p in [x for x in sys.argv[1:] if not x.startswith("--")]:
        o = evaluate_run(Path(p), reconnect_only=only)
        rec = o.get("reconnect", [])
        print(p, {k: {kk: (round(vv, 7) if isinstance(vv, float) else vv) for kk, vv in v.items()} for k, v in o.items() if k != "reconnect"})
        print("  reconnect: max E2 ratio", [round(r["E2_max_ratio"], 3) for r in rec], "diverged", sum(r["diverged"] for r in rec))
