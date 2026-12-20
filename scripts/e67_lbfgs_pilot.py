#!/usr/bin/env python3
"""E67 の試し：Bouc–Wen の RemaNet（なめらかにつなぐ形 sq と，比べるための今の型 step）に，
全長の L-BFGS の仕上げを掛け，誤差が下がるかを見る。手順は scripts/finetune_lbfgs.py の one() と同じ（学習の記録の全長の
シミュレーション誤差，L-BFGS（lr 1，history 50，strong Wolfe）を max_iter 反復ずつ rounds 巡，各巡のあとに検証の誤差を測り
最良を残す，float64）。違いは，巡ごとの記録を途中でも history_partial.json に書くことと，仕上げの前後の比べ（pilot.json）を足したこと.

鎖の選択・絞り込み・報告には入れない。仕上げた重みと結果は元の run の隣の <元の置き場>_lbfgs_pilot/<seed>/ に書き，
元の run は読むだけ。待ち行列のジョブ（e67l_，serverA の CPU 1 スレッド，torch.compile は torch.compile の環境を整える包み（公開物には含めない） から）で回す.
  python scripts/e67_lbfgs_pilot.py <run> [--rounds 50 --max-iter 20 --compile]
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
SUFFIX = "_lbfgs_pilot"


def energy(run):
    """eval_hyst の精度以外の評価（結合の試験は除く）：試験ごとの RMSE と，内部のエネルギーの収支の破れ（viol_max・viol_frac），
    入出力から計算した供給エネルギーの最小（W_min）."""
    from eval_hyst import evaluate_run
    try:                                                        # 11-26 午後：比較モデル（第 2 段）で eval_hyst が使えないときも仕上げの結果は残す
        out = evaluate_run(Path(run), do_reconnect=False)
    except Exception as ex:                                     # noqa: BLE001
        return {"error": f"{type(ex).__name__}: {str(ex)[:200]}"}
    return {k: {x: v.get(x) for x in ("rmse", "viol_max", "viol_frac", "W_min", "W_min_true")} for k, v in out.items()}


def finetune(run, out, rounds, max_iter, compile_, save_rounds=False, tol_grad=1e-7, tol_change=1e-9, snaps=(), nan_safe=False,
             init=None, offset=0):
    import torch
    torch.set_num_threads(1)
    from eval_hyst import load_run
    from finetune_lbfgs import arrow_parts
    from oscsysid.models import n_params
    from oscsysid.train import WARMUP, evaluate, simulate
    a, cfg, ds, norm, model, enc = load_run(run)
    if init is not None:                                        # 11-26 夜：別の重み（仕上げの続きなど）から始める
        ck = torch.load(init, map_location="cpu"); model.load_state_dict(ck["model"]); enc.load_state_dict(ck["enc"])
    torch.set_default_dtype(torch.float64)
    if compile_ and hasattr(model, "step"):
        model.step = torch.compile(model.step, dynamic=False)
    n_lag = a["n_lag"]
    U, Y = norm.u(ds["train"]["u"]), norm.y(ds["train"]["y"])
    if np.isfinite(U).all() and np.isfinite(Y).all():
        recs = [(torch.tensor(U), torch.tensor(Y))]
    else:
        recs = []
        for u, y in zip(U, Y):
            m = np.isfinite(u[:, 0]) & np.isfinite(y[:, 0])
            recs.append((torch.tensor(u[m][None]), torch.tensor(y[m][None])))
    params = list(model.parameters()) + list(enc.parameters())
    n_eval = [0]; n_nonfinite = [0]

    def loss_fn():
        tot, n = 0.0, 0
        for u, y in recs:
            yh = simulate(model, enc, u, y, n_lag)
            e = yh - y[:, n_lag:]
            tot = tot + (e**2).sum(); n += e.numel()
        n_eval[0] += 1
        return tot / n

    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    best, _ = evaluate(model, enc, norm, ds["val"]["u"], ds["val"]["y"], n_lag)
    val0 = best
    torch.save({"model": model.state_dict(), "enc": enc.state_dict()}, out / "best.pt")
    hist = [{"round": 0, "val_rmse": best, "t": time.time() - t0}]
    # 11-26 夕：止める判定の許容値を選べるようにした（既定は torch の既定のまま）。損失が 1e-4 台の型は既定の tolerance_change（1e-9）で
    # 1〜3 巡のうちに止まる（scripts/e67_lbfgs_diag.py の診断）。0 にすると毎巡 max_iter 反復を使い切る
    opt = torch.optim.LBFGS(params, lr=1.0, max_iter=max_iter, history_size=50, line_search_fn="strong_wolfe",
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
        if nan_safe and f_ok[0] is not None:                    # 11-26 夕：直線探索の試しの刻みで自由走行が発散して損失が NaN・inf になると，
            n_nonfinite[0] += 1                                 # torch の strong Wolfe が IndexError で落ちる。大きな有限の値（最初の損失の 1e6 倍）
            return torch.tensor(f_ok[0] * 1e6, dtype=l.dtype)   # と勾配 0 を返し，刻みを縮めさせる。発散しない run では今までと同じ
        return l

    for r in range(1, rounds + 1):
        model.train(); enc.train()
        try:
            l = float(opt.step(closure).detach())
        except (RuntimeError, IndexError) as e:
            hist.append({"round": r, "error": f"{type(e).__name__}: {str(e)[:200]}", "t": time.time() - t0}); break
        val, _ = evaluate(model, enc, norm, ds["val"]["u"], ds["val"]["y"], n_lag)
        hist.append({"round": r, "train_loss": l, "val_rmse": val, "n_eval": n_eval[0], "n_nonfinite": n_nonfinite[0], "t": time.time() - t0})
        (out / "history_partial.json").write_text(json.dumps(hist))
        if save_rounds:                                         # 11-26：巡ごとの重み（途中の試験誤差を別のプロセスで測るため）
            torch.save({"model": model.state_dict(), "enc": enc.state_dict()}, out / f"round_{r:02d}.pt")
        if not np.isfinite(l) or not np.isfinite(val):
            break
        if val < best:
            best = val
            torch.save({"model": model.state_dict(), "enc": enc.state_dict()}, out / "best.pt")
        if r in snaps:                                          # 11-26 夕：その巡までで検証が最良の重み（巡の数を読み替えるため）。札は offset を足した巡
            shutil.copy2(out / "best.pt", out / f"best_r{r + offset}.pt")
    for sr in snaps:
        if not (out / f"best_r{sr + offset}.pt").exists():     # その巡より前に終わった：最良はそこまでと同じ
            shutil.copy2(out / "best.pt", out / f"best_r{sr + offset}.pt")
    y_std = float(np.nanstd(ds["train"]["y"]))
    snap = {}
    for sr in snaps:                                            # 各巡までの最良の重みの試験誤差（最後の最良より先に測る）
        ck = torch.load(out / f"best_r{sr + offset}.pt"); model.load_state_dict(ck["model"]); enc.load_state_dict(ck["enc"])
        snap[f"r{sr + offset}"] = {f"{split}_rmse": evaluate(model, enc, norm, ds[split]["u"], ds[split]["y"], n_lag)[0]
                                   for split in sorted(k for k in ds if k.startswith("test"))}
    ck = torch.load(out / "best.pt"); model.load_state_dict(ck["model"]); enc.load_state_dict(ck["enc"])
    res = {"args": dict(a, finetune={"method": "lbfgs_full_sequence", "rounds": rounds, "max_iter": max_iter, "compile": compile_,
                                     "tolerance_grad": tol_grad, "tolerance_change": tol_change, "nan_safe": nan_safe,
                                     "source": str(run.relative_to(ROOT)), "val_before": val0, "pilot": "e67_lbfgs_pilot",
                                     "init": None if init is None else str(init), "round_offset": offset}),
           "n_params_model": n_params(model), "n_params_enc": n_params(enc), "best_val_rmse": best,
           "train_time_s": time.time() - t0, "n_bad_batches": 0}
    res.update(snap)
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
    return res, hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--rounds", type=int, default=50)
    ap.add_argument("--max-iter", type=int, default=20)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--save-rounds", action="store_true", help="巡ごとの重みを round_XX.pt に書く（11-26）")
    ap.add_argument("--suffix", default=SUFFIX, help="出力の置き場の札（既定 _lbfgs_pilot）")
    ap.add_argument("--tol-grad", type=float, default=1e-7, help="LBFGS の tolerance_grad（既定は torch の既定）")
    ap.add_argument("--tol-change", type=float, default=1e-9, help="LBFGS の tolerance_change（既定は torch の既定）")
    ap.add_argument("--nan-safe", action="store_true", help="損失が NaN・inf の試しの刻みに大きな有限の値を返す（直線探索が落ちないように）")
    ap.add_argument("--snap-round", default="", help="この巡（カンマ区切りで複数可）までで検証が最良の重みを best_r<巡>.pt に残し，試験誤差も測る")
    ap.add_argument("--init", default=None, help="始める重み（ROOT からの相対か絶対。既定は元の run の best.pt）")
    ap.add_argument("--round-offset", type=int, default=0, help="巡の札に足す数（仕上げの続きで，通算の巡で札を付ける）")
    a = ap.parse_args()
    snaps = [int(x) for x in str(a.snap_round).split(",") if x.strip() and int(x) > 0]
    run = (ROOT / a.run).resolve() if not Path(a.run).is_absolute() else Path(a.run)
    out = run.parent.parent / (run.parent.name + a.suffix) / run.name
    if (out / "pilot.json").exists():
        print("skip (done):", out); return
    src = json.loads((run / "result.json").read_text())
    t0 = time.time()
    if (out / "result.json").exists():                      # 仕上げは済んで，比べの段で落ちていた
        res, hist = json.loads((out / "result.json").read_text()), json.loads((out / "history.json").read_text())
    else:
        init = None if a.init is None else (ROOT / a.init if not Path(a.init).is_absolute() else Path(a.init))
        res, hist = finetune(run, out, a.rounds, a.max_iter, a.compile, a.save_rounds, a.tol_grad, a.tol_change, snaps, a.nan_safe,
                             init, a.round_offset)
    t_ft = res.get("train_time_s", time.time() - t0)
    b = out / "before"; b.mkdir(exist_ok=True)
    for f in ("result.json", "best.pt"):
        shutil.copy2(run / f, b / f)
    e_before, e_after = energy(b), energy(out)
    ok = [(h["round"], h["val_rmse"]) for h in hist if isinstance(h.get("val_rmse"), float) and np.isfinite(h["val_rmse"])]
    tests = sorted(k[:-5] for k in res if k.startswith("test") and k.endswith("_rmse"))
    pilot = {
        "source": str(run.relative_to(ROOT)), "rounds": a.rounds, "max_iter": a.max_iter, "compile": a.compile,
        "val_before": res["args"]["finetune"]["val_before"], "val_after": res["best_val_rmse"],
        "test_before": {t: src.get(f"{t}_rmse") for t in tests}, "test_after": {t: res.get(f"{t}_rmse") for t in tests},
        "best_round": min(ok, key=lambda x: x[1])[0] if ok else None, "n_rounds_run": len(hist) - 1,
        "errors": [h["error"] for h in hist if "error" in h],
        "nonfinite": any(not np.isfinite(h[k]) for h in hist for k in ("train_loss", "val_rmse") if isinstance(h.get(k), float)),
        "history": hist, "time_finetune_s": t_ft, "energy_before": e_before, "energy_after": e_after,
    }
    pilot["init"], pilot["round_offset"] = a.init, a.round_offset
    for sr in snaps:                                            # 11-26 夕：その巡で打ち切ったときの値（読み替え用。札は通算の巡）
        n = sr + a.round_offset; okn = [x for x in ok if x[0] <= sr]
        pilot.update({f"best_round_r{n}": (min(okn, key=lambda x: x[1])[0] + a.round_offset) if okn else None,
                      f"val_after_r{n}": min(okn, key=lambda x: x[1])[1] if okn else None,
                      f"test_after_r{n}": {t: res.get(f"r{n}", {}).get(f"{t}_rmse") for t in tests}})
    (out / "pilot.json").write_text(json.dumps(pilot, indent=1, ensure_ascii=False))
    print("pilot", json.dumps({k: pilot[k] for k in ("val_before", "val_after", "best_round", "n_rounds_run", "time_finetune_s")}), flush=True)


if __name__ == "__main__":
    main()
