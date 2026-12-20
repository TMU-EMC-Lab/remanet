#!/usr/bin/env python3
"""学習済みの run を，学習の記録の全長のシミュレーション誤差で L-BFGS により仕上げる（どのモデルにも同じ手順）.

文献の強い手法は，区間の Adam のあとに全長の 2 次の最適化で仕上げる（gR-SS-NN・NL-LFR は Levenberg–Marquardt，
Forgione ら 2025 は AdamW のあと BFGS）。比較相手（SSNN，ブラックボックス）にも提案（PHHyst）にも同じ仕上げを掛けて，
最適化の差で優劣がつかないようにする。
  - 損失：学習の各記録について，先頭 n_lag 点からエンコーダで初期状態を推定し，残りを入力だけで回した二乗誤差の平均
  - L-BFGS（strong Wolfe の直線探索）を max_iter 回ずつ rounds 回。各回のあとに検証の誤差を測り，最良を保存する
  - 結果は <cond>_lbfgs/<seed>/ に，train.py と同じ形式の result.json・best.pt・試験の予測で書く（float64）

  python scripts/finetune_lbfgs.py 'runs/boucwen_v1_1p/ssnn_*_E25/s*' [-P 16] [--rounds 10 --max-iter 20] [--loop]
"""
import argparse
import glob
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SUFFIX = "_lbfgs"


def arrow_parts(yh, ref, cfg, n_lag):
    """train.py と同じ，矢の形の入力の外挿の区間と，それより前の区間の RMSE."""
    e = yh - ref[:, n_lag:]
    start = cfg.get("arrow_extrap_start", None) if isinstance(cfg, dict) else None
    start = (start or int(ref.shape[1] * 0.75)) - n_lag
    return {"test_arrow_extrap_rmse": float(np.sqrt((e[:, start:]**2).mean())),
            "test_arrow_noextrap_part_rmse": float(np.sqrt((e[:, :start]**2).mean()))}


def backfill(run):
    """矢の外挿の値がない仕上げ済みの result.json に，保存した予測から足す（10-16 より前の版の出力向け）."""
    sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
    from eval_hyst import load_run
    run = Path(run); f = run / "result.json"
    r = json.loads(f.read_text())
    if "test_arrow_extrap_rmse" in r or not (run / "test_arrow_yhat.npy").exists():
        return
    a, cfg, ds, *_ = load_run(run)
    ref = ds["test_arrow"]["x"][..., :1] if "x" in ds["test_arrow"] else ds["test_arrow"]["y"]
    r.update(arrow_parts(np.load(run / "test_arrow_yhat.npy"), ref, cfg, a["n_lag"]))
    f.write_text(json.dumps(r, indent=2, ensure_ascii=False))
    print(run, r["test_arrow_extrap_rmse"])


def one(run, rounds, max_iter, compile_=False):
    import torch
    torch.set_num_threads(1)
    sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
    from eval_hyst import load_run
    from oscsysid.models import n_params
    from oscsysid.train import WARMUP, evaluate, simulate
    run = Path(run)
    out = run.parent.parent / (run.parent.name + SUFFIX) / run.name
    if (out / "result.json").exists():
        return str(out.relative_to(ROOT)), "skip"
    a, cfg, ds, norm, model, enc = load_run(run)
    torch.set_default_dtype(torch.float64)
    if compile_:                                                 # 1 刻みの更新だけをコンパイル（train.py の --compile と同じ。離散勾配型の
        model.step = torch.compile(model.step, dynamic=False)   # 提案は eager だと全長の 1 回の評価に数分かかる）
    n_lag = a["n_lag"]
    U, Y = norm.u(ds["train"]["u"]), norm.y(ds["train"]["y"])
    if np.isfinite(U).all() and np.isfinite(Y).all():                # 欠けのない同じ長さの記録はまとめて回す（目的関数は同じで 6〜7 倍速い）
        recs = [(torch.tensor(U), torch.tensor(Y))]
    else:
        recs = []
        for u, y in zip(U, Y):
            m = np.isfinite(u[:, 0]) & np.isfinite(y[:, 0])
            recs.append((torch.tensor(u[m][None]), torch.tensor(y[m][None])))
    params = list(model.parameters()) + list(enc.parameters())

    def loss_fn():
        tot, n = 0.0, 0
        for u, y in recs:
            yh = simulate(model, enc, u, y, n_lag)
            e = yh - y[:, n_lag:]
            tot = tot + (e**2).sum(); n += e.numel()
        return tot / n

    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    best, _ = evaluate(model, enc, norm, ds["val"]["u"], ds["val"]["y"], n_lag)
    val0 = best
    torch.save({"model": model.state_dict(), "enc": enc.state_dict()}, out / "best.pt")
    hist = [{"round": 0, "val_rmse": best}]
    opt = torch.optim.LBFGS(params, lr=1.0, max_iter=max_iter, history_size=50, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        l = loss_fn()
        if torch.isfinite(l):
            l.backward()
        return l

    for r in range(1, rounds + 1):
        model.train(); enc.train()
        try:
            l = float(opt.step(closure).detach())
        except (RuntimeError, IndexError) as e:                 # 数値が壊れたら打ち切る（最良は保存済み）。IndexError は strong Wolfe の
            hist.append({"round": r, "error": f"{type(e).__name__}: {str(e)[:200]}"}); break   # 区間が空になる torch の不具合
        val, _ = evaluate(model, enc, norm, ds["val"]["u"], ds["val"]["y"], n_lag)
        hist.append({"round": r, "train_loss": l, "val_rmse": val})
        if not np.isfinite(l) or not np.isfinite(val):
            break
        if val < best:
            best = val
            torch.save({"model": model.state_dict(), "enc": enc.state_dict()}, out / "best.pt")
    ck = torch.load(out / "best.pt"); model.load_state_dict(ck["model"]); enc.load_state_dict(ck["enc"])
    res = {"args": dict(a, finetune={"method": "lbfgs_full_sequence", "rounds": rounds, "max_iter": max_iter, "compile": compile_,
                                     "source": str(run.relative_to(ROOT)), "val_before": val0}),
           "n_params_model": n_params(model), "n_params_enc": n_params(enc), "best_val_rmse": best,
           "train_time_s": time.time() - t0, "n_bad_batches": 0}
    y_std = float(np.nanstd(ds["train"]["y"]))
    for split in sorted(k for k in ds if k.startswith("test")):
        rmse, yh = evaluate(model, enc, norm, ds[split]["u"], ds[split]["y"], n_lag)
        res[f"{split}_rmse"], res[f"{split}_nrmse"] = rmse, rmse / y_std
        ref = ds[split]["x"][..., :1] if "x" in ds[split] else ds[split]["y"]
        res[f"{split}_rmse_after_warmup"] = float(np.sqrt(((yh - ref[:, n_lag:])[:, WARMUP:]**2).mean()))
        if split == "test_arrow":
            res.update(arrow_parts(yh, ref, cfg, n_lag))
        np.save(out / f"{split}_yhat.npy", yh)
    (out / "history.json").write_text(json.dumps(hist))
    (out / "result.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    return str(out.relative_to(ROOT)), f"val {val0 * 1e6:.2f} -> {best * 1e6:.2f} µm ({time.time() - t0:.0f}s)"


def todo(patterns):
    out = []
    for p in patterns:
        for d in sorted(glob.glob(str(ROOT / p))):
            d = Path(d)
            if d.parent.name.endswith(SUFFIX) or not (d / "result.json").exists() or not (d / "best.pt").exists():
                continue
            if "failed" in json.loads((d / "result.json").read_text()):
                continue
            if not (d.parent.parent / (d.parent.name + SUFFIX) / d.name / "result.json").exists():
                out.append(str(d))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("patterns", nargs="+")
    ap.add_argument("-P", type=int, default=8)
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--max-iter", type=int, default=20)
    ap.add_argument("--loop", action="store_true", help="元の run が終わるのを待ちながら 10 分ごとに繰り返す")
    ap.add_argument("--backfill", action="store_true", help="仕上げ済みの run（patterns は *_lbfgs/s*）に矢の外挿の値を足すだけ")
    ap.add_argument("--compile", action="store_true", help="model.step を torch.compile する（serverA では torch.compile の環境を整える包み（公開物には含めない） から）")
    a = ap.parse_args()
    if a.backfill:
        for p in a.patterns:
            for d in sorted(glob.glob(str(ROOT / p))):
                if (Path(d) / "result.json").exists():
                    backfill(d)
        return
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    while True:
        runs = todo(a.patterns)
        if runs:
            with ProcessPoolExecutor(a.P) as ex:
                for name, msg in ex.map(one, runs, [a.rounds] * len(runs), [a.max_iter] * len(runs), [a.compile] * len(runs)):
                    print(name, msg, flush=True)
        if not a.loop:
            break
        time.sleep(600)


if __name__ == "__main__":
    main()
