#!/usr/bin/env python3
"""E67：MR ダンパの公式の SUBNET（deepSI，3000 反復）に，ほかの MR のモデルと同じ L-BFGS の段を足す.

ほかの MR のモデル（scripts/mrdamper.py の 2. L-BFGS）と同じ手順：
  損失：t = 0 の静止（エンコーダに入力 0・出力 0（物理単位）の履歴）から当てはめの区間 [0, 1600) を入力だけで回し，
        [50, 1600) の正規化した出力の二乗誤差の平均（mrdamper.py の closure と同じ区間。正則化はない）。float64。
  L-BFGS（lr 1，history 50，strong Wolfe）を max_iter 反復ずつ rounds 巡（既定 20 × 20，許容値は torch の既定）。
  各巡のあとに [1600, 2000) の誤差（検証）を測り，最小の巡の重みを残す（0 巡目 = deepSI の重みも候補。mrdamper.py の check と同じ）。
誤差（当てはめ・検証・試験）は deepsi_subnet.py の run_mrdamper の scores_of と同じ定義（静止から [0, 3499) を途切れずに自由走行，N）。
測るときは float32（deepSI の学習のときの評価と閉ループ scripts/mr_closed_loop.py の SubnetWrap と同じ精度）。重みは float64 で続ける.
元の run は読むだけ。出力は <元の置き場>_lbfgs/<seed>/（result.json（元の args を含む。閉ループと周期入力の台本がそのまま読む），
best_state.pt（float64），yhat.npy，history.json，pilot.json）.
  $DEEPSI_PYTHON scripts/e67_lbfgs_subnet_mr.py <run> [--rounds 20 --max-iter 20]
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import deepsi_subnet as D                                          # noqa: E402

SUFFIX = "_lbfgs"
FIT_START = 50                                                     # mrdamper.py の fit_start（損失の区間の始め）


def setup(run):
    src = json.loads((run / "result.json").read_text())
    a = SimpleNamespace(**{**{"lookahead": False, "feedthrough": False, "layers": 2, "hidden": 64}, **src["args"]})
    assert a.data.startswith("mrdamper") and not a.lookahead           # 11-30：直達（feedthrough，y_k = h(x_k, u_k)）も通す（E67 の _ft）
    D.N_U, D.LOOKAHEAD = 1, False
    model = D.build(a)
    model.load_state_dict(torch.load(run / "best_state.pt", map_location="cpu"))
    d = np.load(ROOT / "data" / a.data / "data.npz"); V, Fo = d["V"], d["F"]
    N = D.N_EST
    nm = {"um": float(V[:N].mean()), "us": float(V[:N].std()), "ym": float(Fo[:N].mean()), "ys": float(Fo[:N].std())}
    return a, src, model, V, Fo, nm


def scores(model, a, V, Fo, nm):
    """deepsi_subnet.run_mrdamper の scores_of と同じ（float32）."""
    sd = {k: v.clone() for k, v in model.state_dict().items()}
    model.float(); model.eval()
    un = (V - nm["um"]) / nm["us"]
    yh = D.free_run(model, un, -nm["um"] / nm["us"], -nm["ym"] / nm["ys"]) * nm["ys"] + nm["ym"]
    model.double(); model.load_state_dict(sd)
    lo, n_fit, N = max(D.SKIP, a.fit_start), a.n_fit, D.N_EST
    r = {}
    for k, sl in (("fit", slice(lo, n_fit)), ("val", slice(n_fit, N)), ("test", slice(N, len(V)))):
        e = yh[sl] - Fo[sl]
        r[f"{k}_rmse"] = D.rmse(e)
        r[f"{k}_fitpct"] = float(100 * (1 - np.linalg.norm(e) / np.linalg.norm(Fo[sl] - Fo[sl].mean()))) if np.isfinite(e).all() else float("-inf")
    return r, yh


def finetune(run, out, rounds, max_iter, tol_grad, tol_change, nan_safe):
    torch.set_num_threads(1)
    a, src, model, V, Fo, nm = setup(run)
    model.double()
    n_fit = a.n_fit
    un = torch.tensor((V - nm["um"]) / nm["us"], dtype=torch.float64)
    yn = torch.tensor((Fo - nm["ym"]) / nm["ys"], dtype=torch.float64)
    u0, y0 = -nm["um"] / nm["us"], -nm["ym"] / nm["ys"]
    nb, na = model.nb, model.na
    upast = torch.full((1, nb), u0, dtype=torch.float64)
    ypast = torch.full((1, na), y0, dtype=torch.float64)
    uf = un[None, :n_fit]
    yt = yn[FIT_START:n_fit]
    n_eval, n_nonfinite = [0], [0]

    def loss_fn():
        yh = model(upast, ypast, uf)[0]
        n_eval[0] += 1
        return ((yh[FIT_START:n_fit] - yt)**2).mean()

    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    r0, _ = scores(model, a, V, Fo, nm)
    best, best_round = r0["val_rmse"], 0
    torch.save(model.state_dict(), out / "best_state.pt")
    hist = [{"round": 0, **r0, "t": time.time() - t0}]
    opt = torch.optim.LBFGS(list(model.parameters()), lr=1.0, max_iter=max_iter, history_size=50, line_search_fn="strong_wolfe",
                            tolerance_grad=tol_grad, tolerance_change=tol_change)
    f_ok = [None]

    def closure():
        opt.zero_grad()
        l = loss_fn()
        if torch.isfinite(l):
            l.backward()
            if f_ok[0] is None:
                f_ok[0] = float(l.detach())
            return l
        if nan_safe and f_ok[0] is not None:                       # e67_lbfgs_subnet.py と同じ：直線探索の試しの刻みの発散に大きな有限の値
            n_nonfinite[0] += 1
            return torch.tensor(f_ok[0] * 1e6, dtype=l.dtype)
        return l

    for rd in range(1, rounds + 1):
        model.double(); model.train()
        try:
            l = float(opt.step(closure).detach())
        except (RuntimeError, IndexError) as e:
            hist.append({"round": rd, "error": f"{type(e).__name__}: {str(e)[:200]}", "t": time.time() - t0}); break
        sd = {k: v.clone() for k, v in model.state_dict().items()}
        r, _ = scores(model, a, V, Fo, nm)
        hist.append({"round": rd, "train_loss": l, **r, "n_eval": n_eval[0], "n_nonfinite": n_nonfinite[0], "t": time.time() - t0})
        (out / "history_partial.json").write_text(json.dumps(hist))
        if not np.isfinite(l) or not np.isfinite(r["val_rmse"]):
            break
        if r["val_rmse"] < best:
            best, best_round = r["val_rmse"], rd
            torch.save(sd, out / "best_state.pt")
    model.double(); model.load_state_dict(torch.load(out / "best_state.pt"))
    r, yh = scores(model, a, V, Fo, nm)
    t_ft = time.time() - t0
    res = {"args": vars(a), "settings": src.get("settings"),
           "finetune": {"method": "lbfgs_free_run_fit", "rounds": rounds, "max_iter": max_iter, "history_size": 50, "line_search": "strong_wolfe",
                        "tolerance_grad": tol_grad, "tolerance_change": tol_change, "nan_safe": nan_safe, "loss_slice": [FIT_START, n_fit],
                        "select": f"[{n_fit}, {D.N_EST}) の RMSE が最小の巡（0 巡目を含む）", "dtype_train": "float64", "dtype_eval": "float32",
                        "source": str(run.relative_to(ROOT)), "best_round": best_round, "n_rounds_run": len(hist) - 1,
                        "errors": [h["error"] for h in hist if "error" in h]},
           "n_params": src.get("n_params"), "n_params_enc": src.get("n_params_enc"), "n_params_total": src.get("n_params_total"),
           **r, "select_rule": "val", "kept_test_rmse": r["test_rmse"],
           "adam_test_rmse": src.get("test_rmse"), "adam_val_rmse": src.get("val_rmse"), "adam_time_s": src.get("train_time_s"),
           "finetune_time_s": t_ft, "train_time_s": (src.get("train_time_s") or 0.0) + t_ft,
           "protocol": src.get("protocol", "") + "。そのあと mrdamper.py と同じ L-BFGS の段（当てはめ [50, 1600)，[1600, 2000) で巡を選ぶ）",
           "host": __import__("os").uname().nodename.split(".")[0], "threads": 1, "device_name": "cpu"}
    np.save(out / "yhat.npy", yh)
    (out / "history.json").write_text(json.dumps(hist))
    (out / "result.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    b = out / "before"; b.mkdir(exist_ok=True)
    for f in ("result.json", "best_state.pt"):
        shutil.copy2(run / f, b / f)
    pilot = {"source": str(run.relative_to(ROOT)), "before": r0, "after": r, "best_round": best_round, "n_rounds_run": len(hist) - 1,
             "before_result_json": {k: src.get(k) for k in ("fit_rmse", "val_rmse", "test_rmse")}, "time_finetune_s": t_ft}
    (out / "pilot.json").write_text(json.dumps(pilot, indent=1, ensure_ascii=False))
    print(json.dumps({"before": {k: r0[k] for k in ("val_rmse", "test_rmse")}, "after": {k: r[k] for k in ("val_rmse", "test_rmse")},
                      "best_round": best_round, "t": round(t_ft)}, ensure_ascii=False), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--max-iter", type=int, default=20)
    ap.add_argument("--suffix", default=SUFFIX)
    ap.add_argument("--tol-grad", type=float, default=1e-7)
    ap.add_argument("--tol-change", type=float, default=1e-9)
    ap.add_argument("--nan-safe", action="store_true")
    a = ap.parse_args()
    run = (ROOT / a.run).resolve() if not Path(a.run).is_absolute() else Path(a.run)
    out = run.parent.parent / (run.parent.name + a.suffix) / run.name
    if (out / "pilot.json").exists():
        print("skip (done):", out); return
    finetune(run, out, a.rounds, a.max_iter, a.tol_grad, a.tol_change, a.nan_safe)


if __name__ == "__main__":
    main()
