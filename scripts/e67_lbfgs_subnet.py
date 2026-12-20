#!/usr/bin/env python3
"""E67 の L-BFGS の第 2 段のうち，公式の SUBNET（deepSI）の分.

ほかのモデル（scripts/e67_lbfgs_pilot.py）と同じ手順：学習の記録の全長のシミュレーション誤差（各記録の [n_lag − nb, n_lag) の入力と
[n_lag − na, n_lag) の出力でエンコーダが初期状態を推定し，n_lag 点目から先を入力だけで回した正規化した出力の二乗誤差の平均。
oscsysid/train.py の simulate と同じ点），L-BFGS（lr 1，history 50，strong Wolfe）を max_iter 反復ずつ rounds 巡，float64。
各巡のあとに検証の誤差を測り最良を残す。巡ごとの重みを round_XX.pt に書く.

検証の誤差は SUBNET の学習のときと同じ定義（deepSI の simulate と同じく，検証の各記録の先頭 max(na, nb) 点の実測でエンコーダが
初期状態を推定し，残りを入力だけで回した RMSE，元の単位）。試験は学習のときと同じ文献の手順（scripts/deepsi_subnet.py の
run_boucwen：静止状態から，multisine は 2 周期回して 2 周期目，sinesweep は先頭 2000 点を除く）.
元の run は読むだけ。出力は <元の置き場>_lbfgs_pilot/<seed>/（result.json，best_state.pt，round_XX.pt，history.json，pilot.json）.
  $DEEPSI_PYTHON scripts/e67_lbfgs_subnet.py <run> [--rounds 50 --max-iter 20]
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
from oscsysid.data import load_dataset                              # noqa: E402

SUFFIX = "_lbfgs_pilot"


def setup(run):
    src = json.loads((run / "result.json").read_text())
    a = SimpleNamespace(**{"lookahead": False, "feedthrough": False, **src["args"]})   # 11-29：古い run（1 周期の既定の s0〜s4）の args にはこの 2 つがない（既定はどちらも偽）
    cfg, ds = load_dataset(ROOT / "data", a.data)
    assert ds["train"]["u"].shape[-1] == 1 and not a.lookahead
    D.N_U, D.LOOKAHEAD = 1, False
    model = D.build(a)
    model.load_state_dict(torch.load(run / "best_state.pt", map_location="cpu"))
    nm = src["norm"]
    N_LAG[0] = a.n_lag
    return a, src, cfg, ds, model, nm


N_LAG = [50]


def tests(model, ds, nm):
    """学習のときと同じ試験。sinesweep のあるデータ（1 周期）は run_boucwen と同じ文献の手順（静止状態から），
    ないデータ（記憶の系）は eval_trainpy と同じ（n_lag 点の実測でエンコーダが初期化，真の変位と比べる）。元の単位の RMSE と予測."""
    um, us, ym, ys = nm["umean"], nm["ustd"], nm["ymean"], nm["ystd"]
    U = lambda u: (u - um) / us
    Y = lambda y: (y - ym) / ys
    m32 = model.float()
    if "test_sinesweep" not in ds:
        n_lag, te, pr = N_LAG[0], {}, {}
        for split in sorted(k for k in ds if k.startswith("test")):
            u, y = ds[split]["u"][..., 0], ds[split]["y"][..., 0]
            yh = (D.encoder_run_at(m32, U(u), Y(y), n_lag) * ys + ym)[..., None]
            ref = ds[split]["x"][..., :1] if "x" in ds[split] else ds[split]["y"]
            te[f"{split}_rmse"] = D.rmse(yh - ref[:, n_lag:]); pr[split] = yh
        return te, pr
    u0, y0 = U(0.0), Y(0.0)
    u, y = ds["test_interp"]["u"][0, :, 0], ds["test_interp"]["y"][0, :, 0]
    yh_ms = D.free_run(m32, U(np.concatenate([u, u])), u0, y0)[len(u):] * ys + ym
    us_, ysw = ds["test_sinesweep"]["u"][0, :, 0], ds["test_sinesweep"]["y"][0, :, 0]
    yh_sw = D.free_run(m32, U(us_), u0, y0) * ys + ym
    n = max(model.na, model.nb)
    yh_enc = D.encoder_run(m32, U(u), Y(y)) * ys + ym
    k = D.SKIP_SWEEP
    return ({"multisine_rmse": D.rmse(yh_ms - y), "sinesweep_rmse": D.rmse(yh_sw[k:] - ysw[k:]),
             "multisine_rmse_encoder": D.rmse(yh_enc - y[n:])}, {"multisine": yh_ms, "sinesweep": yh_sw})


def val_rmse(model, ds, nm):
    """検証の各記録の先頭 max(na, nb) 点で初期化した RMSE（元の単位。全記録をまとめる）."""
    um, us, ym, ys = nm["umean"], nm["ustd"], nm["ymean"], nm["ystd"]
    m32 = model.float()
    if "test_sinesweep" not in ds:                                    # 記憶の系：eval_trainpy の best_val_rmse と同じ（雑音を含む実測と比べる）
        u, y = ds["val"]["u"][..., 0], ds["val"]["y"][..., 0]
        return D.rmse(D.encoder_run_at(m32, (u - um) / us, (y - ym) / ys, N_LAG[0]) * ys + ym - y[:, N_LAG[0]:])
    n = max(model.na, model.nb)
    es = []
    for u, y in zip(ds["val"]["u"][..., 0], ds["val"]["y"][..., 0]):
        f = np.isfinite(u) & np.isfinite(y)
        u, y = u[f], y[f]
        es.append(D.encoder_run(m32, (u - um) / us, (y - ym) / ys) * ys + ym - y[n:])
    return D.rmse(np.concatenate(es))


def finetune(run, out, rounds, max_iter, tol_grad=1e-7, tol_change=1e-9, snaps=(), save_rounds=True, nan_safe=False, init=None, offset=0):
    torch.set_num_threads(1)
    a, src, cfg, ds, model, nm = setup(run)
    if init is not None:                                              # 11-26 夜：別の重み（仕上げの続きなど，float64）から始める
        model.double(); model.load_state_dict(torch.load(init, map_location="cpu"))
    um, us, ym, ys = nm["umean"], nm["ustd"], nm["ymean"], nm["ystd"]
    n_lag = a.n_lag
    recs = []
    for u, y in zip(ds["train"]["u"][..., 0], ds["train"]["y"][..., 0]):
        f = np.isfinite(u) & np.isfinite(y)
        recs.append((torch.tensor((u[f] - um) / us, dtype=torch.float64)[None], torch.tensor((y[f] - ym) / ys, dtype=torch.float64)[None]))
    nb, na = model.nb, model.na
    n_eval = [0]; n_nonfinite = [0]

    def loss_fn():
        tot, n = 0.0, 0
        for u, y in recs:
            yh = model(u[:, n_lag - nb:n_lag], y[:, n_lag - na:n_lag], u[:, n_lag:])
            e = yh - y[:, n_lag:]
            tot = tot + (e**2).sum(); n += e.numel()
        n_eval[0] += 1
        return tot / n

    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    sd0 = {k: v.clone() for k, v in model.state_dict().items()}
    best = val0 = val_rmse(model, ds, nm)                             # float32 にして測る
    model.double(); model.load_state_dict(sd0)                        # 始める重みを float32 に丸めない（init が float64 のとき）
    torch.save(model.state_dict(), out / "best_state.pt")
    hist = [{"round": 0, "val_rmse": best, "t": time.time() - t0}]
    params = list(model.parameters())
    opt = torch.optim.LBFGS(params, lr=1.0, max_iter=max_iter, history_size=50, line_search_fn="strong_wolfe",
                            tolerance_grad=tol_grad, tolerance_change=tol_change)  # 11-26 夕：許容値を選べるように（既定は torch の既定）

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
        model.double(); model.train()
        try:
            l = float(opt.step(closure).detach())
        except (RuntimeError, IndexError) as e:
            hist.append({"round": r, "error": f"{type(e).__name__}: {str(e)[:200]}", "t": time.time() - t0}); break
        sd = {k: v.clone() for k, v in model.state_dict().items()}
        model.eval()
        val = val_rmse(model, ds, nm)                                 # float32 にして測る（学習のときの評価と同じ精度）
        model.double(); model.load_state_dict(sd)                     # float64 の重みに戻して続ける（float32 に丸めない）
        hist.append({"round": r, "train_loss": l, "val_rmse": val, "n_eval": n_eval[0], "n_nonfinite": n_nonfinite[0], "t": time.time() - t0})
        (out / "history_partial.json").write_text(json.dumps(hist))
        if save_rounds:
            torch.save(sd, out / f"round_{r:02d}.pt")
        if not np.isfinite(l) or not np.isfinite(val):
            break
        if val < best:
            best = val
            torch.save(sd, out / "best_state.pt")
        if r in snaps:                                                # 11-26 夕：その巡までで検証が最良の重み（巡の数を読み替えるため）。札は offset を足した巡
            shutil.copy2(out / "best_state.pt", out / f"best_state_r{r + offset}.pt")
    snap = {}
    for sr in snaps:
        f = out / f"best_state_r{sr + offset}.pt"
        if not f.exists():                                            # その巡より前に終わった：最良はそこまでと同じ
            shutil.copy2(out / "best_state.pt", f)
        model.double(); model.load_state_dict(torch.load(f)); model.eval()
        snap[f"r{sr + offset}"] = tests(model, ds, nm)[0]
    model.double(); model.load_state_dict(torch.load(out / "best_state.pt"))
    model.eval()
    te, preds = tests(model, ds, nm)
    res = {"args": {**vars(a), "finetune": {"method": "lbfgs_full_sequence", "rounds": rounds, "max_iter": max_iter,
                                            "tolerance_grad": tol_grad, "tolerance_change": tol_change, "nan_safe": nan_safe,
                                            "source": str(run.relative_to(ROOT)), "val_before": val0, "pilot": "e67_lbfgs_subnet",
                                            "init": None if init is None else str(init), "round_offset": offset}},
           "settings": src.get("settings"), "norm": nm, "best_val_rmse": best, **te, "train_time_s": time.time() - t0,
           "protocol": "検証：各記録の先頭 max(na, nb) 点で初期化。試験：scripts/deepsi_subnet.py の run_boucwen と同じ文献の手順"}
    res.update(snap)
    for k, v in preds.items():
        np.save(out / f"yhat_{k}.npy", np.asarray(v, dtype=np.float32))
    (out / "history.json").write_text(json.dumps(hist))
    (out / "result.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    return res, hist, val0


def peek_one(out, f):
    """仕上げの途中の重み（round_XX.pt）の検証誤差と試験誤差を測り，<out>/peek/round_XX.json に書く（11-26 午後）."""
    dst = out / "peek" / f"{f.stem}.json"
    if dst.exists():
        return str(dst), "skip"
    torch.set_num_threads(1)
    run = out.parent.parent / out.parent.name[:out.parent.name.index("_lbfgs_pilot")] / out.name
    _, _, _, ds, model, nm = setup(run)
    model.double(); model.load_state_dict(torch.load(f, map_location="cpu")); model.eval()
    res = {"tag": f.stem, "weights": str(f.relative_to(ROOT)), "val_rmse": val_rmse(model, ds, nm)}
    model.double(); model.load_state_dict(torch.load(f, map_location="cpu"))
    te, _ = tests(model, ds, nm)
    res.update(te)
    dst.parent.mkdir(exist_ok=True)
    dst.write_text(json.dumps(res, indent=1))
    return str(dst), "ok"


def peek(patterns, n_proc):
    import glob
    from concurrent.futures import ProcessPoolExecutor
    todo = []
    for p in patterns:
        for d in sorted(glob.glob(str(ROOT / p))):
            d = Path(d)
            todo += [(d, f) for f in sorted(d.glob("round_*.pt")) if not (d / "peek" / f"{f.stem}.json").exists()]
    with ProcessPoolExecutor(n_proc) as ex:
        for r in ex.map(_peek_safe, todo):
            print(*r, flush=True)


def _peek_safe(x):
    try:
        return peek_one(*x)
    except Exception as e:                                          # noqa: BLE001
        return str(x[1]), f"error {type(e).__name__}: {str(e)[:150]}"


def main():
    if "--peek" in sys.argv:                                        # 巡ごとの重みを測る：--peek [-P n] <仕上げの置き場の glob>...
        args = [x for x in sys.argv[1:] if x != "--peek"]
        n = 4
        if "-P" in args:
            i = args.index("-P"); n = int(args[i + 1]); del args[i:i + 2]
        peek(args, n); return
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--rounds", type=int, default=50)
    ap.add_argument("--max-iter", type=int, default=20)
    ap.add_argument("--suffix", default=SUFFIX)
    ap.add_argument("--tol-grad", type=float, default=1e-7, help="LBFGS の tolerance_grad（既定は torch の既定）")
    ap.add_argument("--tol-change", type=float, default=1e-9, help="LBFGS の tolerance_change（既定は torch の既定）")
    ap.add_argument("--nan-safe", action="store_true", help="損失が NaN・inf の試しの刻みに大きな有限の値を返す（直線探索が落ちないように）")
    ap.add_argument("--snap-round", default="", help="この巡（カンマ区切りで複数可）までで検証が最良の重みを best_state_r<巡>.pt に残し，試験誤差も測る")
    ap.add_argument("--init", default=None, help="始める重み（ROOT からの相対か絶対。既定は元の run の best_state.pt）")
    ap.add_argument("--round-offset", type=int, default=0, help="巡の札に足す数（仕上げの続きで，通算の巡で札を付ける）")
    ap.add_argument("--no-save-rounds", action="store_true", help="巡ごとの重み（round_XX.pt）を書かない（仕上げの本番）")
    a = ap.parse_args()
    snaps = [int(x) for x in str(a.snap_round).split(",") if x.strip() and int(x) > 0]
    run = (ROOT / a.run).resolve() if not Path(a.run).is_absolute() else Path(a.run)
    out = run.parent.parent / (run.parent.name + a.suffix) / run.name
    if (out / "pilot.json").exists():
        print("skip (done):", out); return
    init = None if a.init is None else (ROOT / a.init if not Path(a.init).is_absolute() else Path(a.init))
    res, hist, val0 = finetune(run, out, a.rounds, a.max_iter, a.tol_grad, a.tol_change, snaps, not a.no_save_rounds, a.nan_safe,
                               init, a.round_offset)
    b = out / "before"; b.mkdir(exist_ok=True)
    for f in ("result.json", "best_state.pt"):
        shutil.copy2(run / f, b / f)
    _, src, _, ds, model, nm = setup(run)                              # 仕上げの前の重みを同じ定義で測り直す
    te0, _ = tests(model, ds, nm)
    ok = [(h["round"], h["val_rmse"]) for h in hist if isinstance(h.get("val_rmse"), float) and np.isfinite(h["val_rmse"])]
    pilot = {"source": str(run.relative_to(ROOT)), "rounds": a.rounds, "max_iter": a.max_iter,
             "val_before": val0, "val_after": res["best_val_rmse"], "val_before_deepsi": src.get("best_val_rmse"),
             "test_before": te0, "test_before_result_json": {k: src.get(k) for k in te0}, "test_after": {k: res[k] for k in te0},
             "best_round": min(ok, key=lambda x: x[1])[0] if ok else None, "n_rounds_run": len(hist) - 1,
             "errors": [h["error"] for h in hist if "error" in h],
             "nonfinite": any(not np.isfinite(h[k]) for h in hist for k in ("train_loss", "val_rmse") if isinstance(h.get(k), float)),
             "history": hist, "time_finetune_s": res["train_time_s"]}
    pilot["init"], pilot["round_offset"] = a.init, a.round_offset
    for sr in snaps:                                                  # 11-26 夕：その巡で打ち切ったときの値（読み替え用。札は通算の巡）
        n = sr + a.round_offset; okn = [x for x in ok if x[0] <= sr]
        pilot.update({f"best_round_r{n}": (min(okn, key=lambda x: x[1])[0] + a.round_offset) if okn else None,
                      f"val_after_r{n}": min(okn, key=lambda x: x[1])[1] if okn else None,
                      f"test_after_r{n}": {k: (res.get(f"r{n}") or {}).get(k) for k in te0}})
    (out / "pilot.json").write_text(json.dumps(pilot, indent=1, ensure_ascii=False))
    print(json.dumps({k: pilot[k] for k in ("val_before", "val_after", "test_before", "test_after", "best_round")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
