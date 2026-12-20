#!/usr/bin/env python3
"""E67：Bouc–Wen ベンチマークの試験誤差を，先頭を除かない全点で再集計する（学習はしない）.

採点の手順は scripts/eval_lit.py の free_run をそのまま使う（エンコーダに入力 0・出力 0 の履歴を渡した静止状態から回す。実測の出力は使わない）。
  sinesweep：静止から 153 000 点を回し，全点の RMSE（eval_lit.py は先頭 2000 点を除く。その値も同じ予測から出して照合する）
  multisine：静止から 2 周期回す。1 周期目の全 8192 点（静止から）と，2 周期目の全 8192 点（eval_lit.py と同じ。照合用）
SUBNET は保存済みの予測（yhat_sinesweep.npy は静止からの全点，yhat_multisine.npy は 2 周期目）から出す。1 周期目は deepSI の venv で
  scripts/e67_eval_lit_full.py subnet <run> で別に出す.
対象：runs_e67/_final/e67_final_tables.json の表 a の「後」の行（13 モデル，seed 0〜9）。出力は <run>/eval_lit_full.json（新しい名前。既存のものは変えない）.
  python scripts/e67_eval_lit_full.py torch [-P 24]
  python scripts/e67_eval_lit_full.py subnet       （deepSI の venv）
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
SKIP = 2000


def rmse(e):
    return float(np.sqrt(np.mean(e**2))) if np.isfinite(e).all() else float("inf")


def runs():
    F = json.loads((ROOT / "runs_e67/_final/e67_final_tables.json").read_text())
    out = []
    for r in F["a"]:
        if r.get("stage") != "後":
            continue
        for s in range(10):
            d = ROOT / r["dir"] / f"s{s}"
            if (d / "result.json").exists():
                out.append((r["model"], str(d)))
    return out


def one(item):
    import torch
    torch.set_num_threads(1)
    import eval_lit as E
    from eval_hyst import load_run
    model_name, run = item
    run = Path(run)
    if (run / "eval_lit_full.json").exists():
        return model_name, str(run.relative_to(ROOT)), json.loads((run / "eval_lit_full.json").read_text())
    a, cfg, ds, norm, model, enc = load_run(run)
    n_lag = a["n_lag"]; out = {"n_lag_encoder_zero_history": n_lag}
    u, y = ds["test_interp"]["u"][0], ds["test_interp"]["y"][0, :, 0]
    yh = E.free_run(model, enc, norm, n_lag, np.concatenate([u, u]))
    out["multisine_p1_all"] = rmse(yh[:len(u)] - y); out["multisine_p2_all"] = rmse(yh[len(u):] - y)
    u, y = ds["test_sinesweep"]["u"][0], ds["test_sinesweep"]["y"][0, :, 0]
    yh = E.free_run(model, enc, norm, n_lag, u)
    out["sinesweep_all"] = rmse(yh - y); out["sinesweep_skip2000"] = rmse(yh[SKIP:] - y[SKIP:])
    out["sinesweep_first2000"] = rmse(yh[:SKIP] - y[:SKIP])
    (run / "eval_lit_full.json").write_text(json.dumps(out, indent=1))
    return model_name, str(run.relative_to(ROOT)), out


def cmd_torch(P):
    items = [it for it in runs() if not it[0].startswith("SUBNET")]
    with ProcessPoolExecutor(P) as ex:
        for m, r, o in ex.map(one, items):
            print(m, r, {k: round(v * 1e6, 3) for k, v in o.items() if isinstance(v, float)}, flush=True)


def cmd_subnet():
    import torch
    import deepsi_subnet as D
    torch.set_num_threads(1)
    d = np.load(ROOT / "data/boucwen_v1_1p/data.npz")
    for m, run in runs():
        if not m.startswith("SUBNET"):
            continue
        run = Path(run)
        r = json.loads((run / "result.json").read_text())
        out = {}
        ysw = d["test_sinesweep_y"][0, :, 0]; yh = np.load(run / "yhat_sinesweep.npy").astype(float)
        out["sinesweep_all"] = rmse(yh - ysw); out["sinesweep_skip2000"] = rmse(yh[SKIP:] - ysw[SKIP:])
        out["sinesweep_first2000"] = rmse(yh[:SKIP] - ysw[:SKIP])
        y = d["test_interp_y"][0, :, 0]; yh2 = np.load(run / "yhat_multisine.npy").astype(float)
        out["multisine_p2_all"] = rmse(yh2 - y)
        # 1 周期目（静止から）：run_boucwen と同じ正規化と静止の履歴で，2 周期を回して 1 周期目を取る
        import argparse as ap_
        a = ap_.Namespace(**{**{"lookahead": False, "feedthrough": False, "layers": 2, "hidden": 64}, **r["args"]})
        D.LOOKAHEAD = bool(a.lookahead); D.N_U = 1
        mdl = D.build(a); mdl.load_state_dict(torch.load(run / "best_state.pt", map_location="cpu")); mdl.eval()
        nm = r["norm"]
        u = d["test_interp_u"][0, :, 0]
        un = (np.concatenate([u, u]) - nm["umean"]) / nm["ustd"]
        yn = D.free_run(mdl, un, -nm["umean"] / nm["ustd"], -nm["ymean"] / nm["ystd"])
        yy = yn * nm["ystd"] + nm["ymean"]
        out["multisine_p1_all"] = rmse(yy[:len(u)] - y)
        out["multisine_p2_check"] = rmse(yy[len(u):] - y)
        (run / "eval_lit_full.json").write_text(json.dumps(out, indent=1))
        print(m, run.relative_to(ROOT), {k: round(v * 1e6, 3) for k, v in out.items()}, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["torch", "subnet"])
    ap.add_argument("-P", type=int, default=24)
    a = ap.parse_args()
    cmd_torch(a.P) if a.kind == "torch" else cmd_subnet()
