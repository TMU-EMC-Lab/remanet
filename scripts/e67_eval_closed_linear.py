#!/usr/bin/env python3
"""閉ループ評価：Bouc–Wen 系の「サンプルでの接続」の閉ループの評価を，モデルの中の標本の間の入力の補間を
2 次から 1 次にした形（e67_check_connection_factors.py の Sl と同じやり方）で，関係する全モデルについてやり直す（推論だけ，学習しない）.

  python scripts/e67_eval_closed_linear.py inspect                 # _closed の全条件の s0 を読み，標本の間の入力の扱いを調べる
  python scripts/e67_eval_closed_linear.py jobs <repro|lin> > f    # ジョブの一覧（1 行 1 コマンド）
  python scripts/e67_eval_closed_linear.py drive <f> --workers 40  # 一覧を並列に回して終わる（済んだ出力は飛ばす）
  python scripts/e67_eval_closed_linear.py e58 <run> <quad|lin>    # 1 本：e58_eval_closed.evaluate（70 条件）
  python scripts/e67_eval_closed_linear.py mem <run> <quad|lin>    # 1 本：check_memory_baselines.run_one（単体と構造つき）
  python scripts/e67_eval_closed_linear.py figconn <quad|lin>      # 図 8 の 1 seed のエネルギー（e55_fig_data.cmd_connect のサンプルの部分）
  python scripts/e67_eval_closed_linear.py repro                   # 再現の照合（quad の出力と既存の結果）
  python scripts/e67_eval_closed_linear.py table                   # runs_e67/_final/sample_linear_tables.{md,json}
  python scripts/e67_eval_closed_linear.py figtex                  # 図 8 の 1 次の補間のデータ（runs_e67/_final/figdata_linear/）

既存のスクリプトと結果は書き換えない。e58_eval_closed・check_memory_baselines・e55_fig_data の関数をそのまま呼び，
モデルの step だけを包む（呼ばれた回数を数え，落ち着かせ（と単体の試験）が済んだところで model.interp を "linear" に替える）。
  e58（サンプルでの接続，70 条件）：EC.couple の落ち着かせ（sim.step を SETTLE 回）のあとに替える（1 次補間版（Sl） と同じ位置）
  mem（check_memory_baselines.run_one）：落ち着かせ（CPM.SETTLE 回）と単体の試験（N_STEPS 回）は 2 次のまま，構造つきの接続の
       前に替える（単体の行は既存と同じになるはずなので，照合に使う）
  quad：包まない（既存と同じ計算。再現の確認）
出力：runs_e67/_closed_linear/<data>/<cond>/<seed>/e58_closed.json（quad は runs_e67/_closed_linear/_repro_quadratic/...），
      runs_e67/_memconn_linear/runs/<cond>/<seed>.json（quad は runs_e67/_memconn_linear/_repro_quadratic/runs/...）
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import shutil
import statistics as stt
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))

R67 = ROOT / "runs_e67"
FIN = R67 / "_final"
CLOSED = R67 / "_closed"
LIN = R67 / "_closed_linear"
LINQ = LIN / "_repro_quadratic"
MEMC = R67 / "_memconn"
MEML = R67 / "_memconn_linear"
MEMLQ = MEML / "_repro_quadratic"
REF = "runs/_e58_ref"
PY = os.environ.get("REMANET_PYTHON", "python")
PP = "$EXTRA_PYTHONPATH:$SCIPY_PYTHONPATH"
SQ = "phhyst_n_path-2_dg_iters-2_energy_fix-True_sym-True_input_interp-quadratic_relax-{r}_switch-sq_switch_eps-0.01_n_hyst-1_width-{w}{x}_lr3e-03_{t}"


def rema(g, w, x="", t="E67cont_lbfgs", relax=None):
    return SQ.format(r=relax or f"path_g_max-{g}", w=w, x=x, t=t)


# (鍵, 表の名前, データ, 条件)。仕上げのあと（_lbfgs），原稿の表と同じ置き場
TARGETS = []
for data, g, w, mlpz, pi, pinn, pre, phys in (
        ("boucwen_v1_1p", 10, 8, "phhyst_mlpz_n_path-2_conservative-verlet_sym-True_input_interp-quadratic_width-64_lr3e-03_E67cont_lbfgs",
         "pi_osc_input_interp-quadratic_n_ops-32_lr3e-03_E67cont_lbfgs",
         "pi_osc_nonneg-True_conservative-dg_dg_iters-2_energy_fix-True_input_interp-quadratic_n_ops-32_lr3e-03_E67cont_lbfgs",
         "preisach_osc_input_interp-quadratic_n_levels-16_lr1e-02_E67cont_lbfgs", "boucwen_phys_lin_init-False_lr1e-03_E67cont_lbfgs"),
        ("boucwen_mem_v1", 100, 16, "phhyst_mlpz_n_path-2_conservative-verlet_sym-True_input_interp-quadratic_width-64_lr1e-03_E67cont_lbfgs",
         "pi_osc_input_interp-quadratic_n_ops-64_lr3e-03_E67cont_lbfgs",
         "pi_osc_nonneg-True_conservative-dg_dg_iters-2_energy_fix-True_input_interp-quadratic_n_ops-64_n_path-2_lr3e-04_E67cont_lbfgs",
         "preisach_osc_input_interp-quadratic_n_levels-32_lr3e-03_E67cont_lbfgs", "boucwen_phys_lr3e-04_E67cont_lbfgs")):
    d = "1p" if data.endswith("1p") else "mem"
    TARGETS += [(f"rema_{d}", "RemaNet", data, rema(g, w)),
                (f"relaxnone_{d}", "緩和なし（relax-none）", data, rema(None, w, t="E67ablcont_lbfgs", relax="none")),
                (f"relaxinput_{d}", "静止でも正の緩和率（relax-input）", data, rema(None, w, t="E67ablcont_lbfgs", relax="input")),
                (f"hystfree_{d}", "順序なし（hyst-free）", data, rema(g, w, x="_hyst-free", t="E67ablcont_lbfgs")),
                (f"storagequad_{d}", "2 次の蓄積関数（storage-quad）", data, rema(g, w, x="_storage-quad", t="E67ablcont_lbfgs")),
                (f"mlpz_{d}", "内部変数の発展則を学習する型", data, mlpz),
                (f"pi_{d}", "PI 型", data, pi),
                (f"pinn_{d}", "PI 型，重みが非負", data, pinn),
                (f"preisach_{d}", "Preisach 型", data, pre),
                (f"phys_{d}", "物理モデル（真の系と同じ形）", data, phys)]
TARGETS.append(("rema_5p", "RemaNet（5 周期）", "boucwen_v1_5p", rema(10, 8)))
MEM_TARGETS = ["rema_mem", "phys_mem", "pinn_mem"]          # _memconn（表 IV のサンプルの行の系統）に既存の結果があるもの
TD = {k: (lab, d, c) for k, lab, d, c in TARGETS}


def seeds_of(cdir):
    return sorted([p for p in Path(cdir).glob("s[0-9]*") if p.is_dir() and p.name[1:].isdigit()], key=lambda p: int(p.name[1:]))


def rj(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


# ---------------------------------------------------------------------------------------------------------------- 包み
def install_switch(obj, model, after):
    """obj.step を包み，after 回呼ばれたあとに model.interp を 'linear' に替える。記録の辞書を返す."""
    if getattr(model, "interp", None) != "quadratic":
        raise SystemExit(f"標本の間を 2 次の補間で作るモデルではない：{type(model).__name__} interp={getattr(model, 'interp', None)}")
    orig = obj.step
    st = {"calls": 0, "switched_at_call": None, "after": after, "model_class": type(model).__name__}

    def step(*a, **k):
        if st["calls"] == after and st["switched_at_call"] is None:
            model.interp = "linear"
            st["switched_at_call"] = st["calls"]
        st["calls"] += 1
        return orig(*a, **k)
    obj.step = step
    return st


def cmd_e58(run, mode):
    import e58_common as C
    import e58_eval_closed as EC
    C.set_threads()
    run = Path(run)
    out = LIN if mode == "lin" else LINQ
    rec = {}
    orig_load = EC.load_sim

    def load(r):
        sim = orig_load(r)
        if mode == "lin":
            rec["st"] = install_switch(sim, sim.model, EC.SETTLE)
        return sim
    EC.load_sim = load
    t0 = time.time()
    dst, msg = EC.evaluate(run, str(out), REF, False, EC.GROUPS, "secant", EC.SETTLE, save_traj=(mode == "lin"))
    print(run, "->", dst, msg, flush=True)
    j = json.loads(dst.read_text())
    if "sample_input_interp" not in j:
        if mode == "lin":
            info = dict(rec.get("st") or {})
            if not info:
                j["sample_input_interp"] = {"note": "既存の出力を飛ばした（評価していない）"}
            else:
                assert info["switched_at_call"] == EC.SETTLE, info
                j["sample_input_interp"] = {"model": "linear（落ち着かせの 2000 標本のあとに model.interp を替えた）", **info}
        else:
            j["sample_input_interp"] = {"model": "quadratic（既存と同じ。再現の確認）"}
        j["script"] = "scripts/e67_eval_closed_linear.py e58"
        C.dump(dst, j)
    print(f"{time.time() - t0:.0f} s", flush=True)


def cmd_mem(run, mode):
    import torch
    import eval_hyst
    import check_memory_baselines as CMB
    import check_port_memory as CPM
    torch.set_num_threads(1)
    run = Path(run)
    out = MEML if mode == "lin" else MEMLQ
    out.mkdir(parents=True, exist_ok=True)
    for f in ("reference_baselines.npz", "reference_checks.json"):
        if not (out / f).exists():
            shutil.copy2(MEMC / f, out / f".{f}.tmp{os.getpid()}"); (out / f".{f}.tmp{os.getpid()}").replace(out / f)
    dst = out / "runs" / run.parent.name / f"{run.name}.json"
    if dst.exists():
        print("済み", dst); return
    rec = {}
    orig = eval_hyst.load_run

    def load(r):
        res = orig(r)
        if mode == "lin":
            rec["st"] = install_switch(res[4], res[4], CPM.SETTLE + CMB.N_STEPS)
        return res
    eval_hyst.load_run = load
    CMB.run_one(argparse.Namespace(run=str(run), out=str(out)))
    j = json.loads(dst.read_text())
    if mode == "lin":
        info = dict(rec["st"])
        assert info.get("switched_at_call") == CPM.SETTLE + CMB.N_STEPS, info
        j["sample_input_interp"] = {"model": "linear（落ち着かせ 2000 標本と単体の試験は 2 次のまま，構造つきの接続の前に model.interp を替えた）", **info}
    else:
        j["sample_input_interp"] = {"model": "quadratic（既存と同じ。再現の確認）"}
    j["script"] = "scripts/e67_eval_closed_linear.py mem"
    tmp = dst.with_suffix(f".tmp{os.getpid()}"); tmp.write_text(json.dumps(j, indent=1)); tmp.replace(dst)


# ---------------------------------------------------------------------------------------------------------------- 図 8
FIGL = FIN / "figdata_linear"


def cmd_figconn(mode):
    """e55_fig_data.cmd_connect の「標本値の接続」の部分と同じ計算（1 seed，硬い構造 (3, 3)，A = 4）。lin は落ち着かせのあとに替える."""
    import torch
    import e67_fig_data as FD
    F = FD.fd()
    seed = json.loads((FIN / "figdata" / "summary.json").read_text())["seed"]
    F64 = torch.float64
    args, cfg, ds, norm, model, enc = F.setup(seed)
    ts = float(cfg["Ts"])
    with torch.no_grad():
        x0, u0, um, us, ym, ys = F.settled(model, enc, norm, args["n_lag"])
        if mode == "lin":
            assert model.interp == "quadratic"
            model.interp = "linear"
        k2 = torch.tensor([[3.0]], dtype=F64); m2 = torch.tensor([[3.0]], dtype=F64); A = 4.0
        N = F.N
        shp = torch.as_tensor(F.CPM.load_shape(np.arange(N + 1) * ts, ts, F.RAMP, F.HOLD), dtype=F64)
        Fe = A * shp[None, :]
        x = x0.clone(); y = model.output(x, u0)[:, :1]
        x2, v2 = y.clone(), torch.zeros_like(y); fk = k2 * (x2 - y)
        E2g = lambda x2, v2, y: 0.5 * m2 * v2**2 + 0.5 * k2 * (x2 - y)**2   # noqa: E731
        Em0 = model.energy(x); E20 = E2g(x2, v2, y); W = torch.zeros_like(y)
        Y, X2, Et, Bd, Es, Bs = [y[0, 0].item()], [x2[0, 0].item()], [(Em0 + E20)[0, 0].item()], [(Em0 + E20)[0, 0].item()], [E20[0, 0].item()], [E20[0, 0].item()]
        nit = 0
        for k in range(N):
            Fa = 0.5 * (Fe[:, k:k + 1] + Fe[:, k + 1:k + 2])
            f1 = fk
            for it in range(50):
                x1 = model.step(x, fk + u0, f1 + u0); y1 = model.output(x1, f1 + u0)[:, :1]
                v21 = v2 + (Fa - 0.5 * (fk + f1)) / m2; x21 = x2 + 0.5 * (v2 + v21)
                f_new = k2 * (x21 - y1)
                if float((f_new - f1).abs().max() / A) <= 1e-9:
                    break
                if it == 49:
                    nit += 1; break
                f1 = f_new
            W = W + Fa * (x21 - x2)
            x, y, x2, v2, fk = x1, y1, x21, v21, f1
            E2 = E2g(x2, v2, y)
            Y.append(y[0, 0].item()); X2.append(x2[0, 0].item()); Et.append((model.energy(x) + E2)[0, 0].item()); Bd.append((Em0 + E20 + W)[0, 0].item())
            Es.append(E2[0, 0].item()); Bs.append((E20 + W)[0, 0].item())
    o = {"samp_y_um": np.array(Y) * ys * 1e6 + ym * 1e6, "samp_x2_um": np.array(X2) * ys * 1e6 + ym * 1e6, "samp_E": np.array(Et), "samp_B": np.array(Bd),
         "samp_E2": np.array(Es), "samp_B2": np.array(Bs), "ts": ts, "E_unit_J": us * ys, "notconv": nit, "seed": seed, "interp": "linear" if mode == "lin" else "quadratic"}
    (FIGL / "raw").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(FIGL / "raw" / f"connect_samp_{'linear' if mode == 'lin' else 'quadratic_repro'}_k3.0_m3.0_A4.0_{seed}.npz", **o)
    print(seed, mode, "最大 E/B", float(np.max(o["samp_E"] / o["samp_B"])), "残る振動 [µm]", float(o["samp_x2_um"][-2048:].std()), "未収束", nit, flush=True)


# ---------------------------------------------------------------------------------------------------------------- ジョブ
def env_prefix():
    return ("cd ${REMANET_ROOT:-.} && export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "
            f"OSC_THREADS=1 TQDM_DISABLE=1 CUDA_VISIBLE_DEVICES= PYTHONPATH={PP} && nice -n 10 {PY} scripts/e67_eval_closed_linear.py")


def cmd_jobs(kind):
    L = []
    if kind == "repro":
        for key, lab, data, cond in TARGETS:
            ss = seeds_of(CLOSED / data / cond)
            if not ss:
                raise SystemExit(f"既存の結果がない：{data}/{cond}")
            j = rj(ss[0] / "e58_closed.json")
            L.append((1, f"{env_prefix()} e58 {j['run']} quad"))
        for key in MEM_TARGETS:
            _, data, cond = TD[key]
            L.append((0, f"{env_prefix()} mem runs_e67/{data}/{cond}/s0 quad"))
        L.append((2, f"{env_prefix()} figconn quad"))
    else:
        for key in MEM_TARGETS:
            _, data, cond = TD[key]
            for s in seeds_of(R67 / data / cond):
                if (MEMC / "runs" / cond / f"{s.name}.json").exists():
                    L.append((0, f"{env_prefix()} mem runs_e67/{data}/{cond}/{s.name} lin"))
        for key, lab, data, cond in TARGETS:
            for s in seeds_of(CLOSED / data / cond):
                j = rj(s / "e58_closed.json")
                if j and "run" in j and "failed" not in j:
                    L.append((1 if key.startswith(("rema", "relax", "hyst", "storage", "pinn")) else 2, f"{env_prefix()} e58 {j['run']} lin"))
        L.append((2, f"{env_prefix()} figconn lin"))
    for _, c in sorted(L, key=lambda t: t[0]):          # 長いもの（記憶の試験・RemaNet 系）を先に
        print(c)


def cmd_drive(jobfile, workers):
    """一覧を並列に回し，全部済んだら終わる（常駐しない）。ログは <jobfile>.logs/。済んだら <jobfile>.DONE."""
    jobs = [l.strip() for l in Path(jobfile).read_text().splitlines() if l.strip()]
    logd = Path(str(jobfile) + ".logs"); logd.mkdir(exist_ok=True)
    lock = threading.Lock(); res = {}

    def one(i, c):
        t = time.time()
        with open(logd / f"{i:04d}.log", "w") as f:
            f.write(c + "\n"); f.flush()
            r = subprocess.run(["bash", "-c", c], stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        with lock:
            res[i] = r.returncode
            print(time.strftime("%H:%M:%S"), f"{len(res)}/{len(jobs)}", i, "rc", r.returncode, f"{time.time() - t:.0f} s", flush=True)
    with ThreadPoolExecutor(workers) as ex:
        for i, c in enumerate(jobs):
            ex.submit(one, i, c)
    bad = [i for i, rc in res.items() if rc != 0]
    Path(str(jobfile) + ".DONE").write_text(json.dumps({"n": len(jobs), "failed": bad, "time": time.strftime("%F %T")}))
    print("済み", len(jobs), "失敗", bad, flush=True)


# ---------------------------------------------------------------------------------------------------------------- 再現の照合
def cmp_rows(a, b, keys=("rel_rms_x2_cont", "rel_rms_x2", "rest_std_y", "residual_ratio", "final_y")):
    """全指標の相対差の最大（どの指標・行か）と，表に使う rel_rms_x2_cont だけの相対差の最大."""
    mx = 0.0; flags_ok = True; n = 0; where = None; mx_err = 0.0
    for x, y in zip(a, b):
        assert (x["group"], x["k2"], x["m2"], x["A"]) == (y["group"], y["k2"], y["m2"], y["A"])
        n += 1
        for f in ("finite", "diverged", "iter_fail"):
            flags_ok &= bool(x.get(f)) == bool(y.get(f))
        for k in keys:
            if k in x and k in y and np.isfinite(x[k]) and np.isfinite(y[k]):
                d = abs(x[k] - y[k]) / max(abs(y[k]), 1e-300)
                if k == "rel_rms_x2_cont":
                    mx_err = max(mx_err, d)
                if d > mx:
                    mx, where = d, {"key": k, "group": x["group"], "k2": x["k2"], "m2": x["m2"], "A": x["A"], "existing": y[k], "new": x[k]}
    return n, mx, flags_ok, where, mx_err


def cmd_repro():
    out = []
    for key, lab, data, cond in TARGETS:
        for s in seeds_of(LINQ / data / cond):
            a, b = rj(s / "e58_closed.json"), rj(CLOSED / data / cond / s.name / "e58_closed.json")
            n, mx, ok, where, mx_err = cmp_rows(a["rows"], b["rows"])
            out.append({"kind": "e58", "key": key, "data": data, "cond": cond, "seed": s.name, "rows": n, "max_rel_diff": mx, "flags_equal": ok,
                        "max_rel_diff_where": where, "max_rel_diff_rel_rms_x2_cont": mx_err,
                        "existing": str((CLOSED / data / cond / s.name / "e58_closed.json").relative_to(ROOT))})
    for key in MEM_TARGETS:
        _, data, cond = TD[key]
        for f in sorted((MEMLQ / "runs" / cond).glob("s*.json")):
            a, b = rj(f), rj(MEMC / "runs" / cond / f.name)
            mx = 0.0; ok = True; n = 0
            for part in ("alone", "coupled"):
                for x, y in zip(a[part], b[part]):
                    n += 1
                    ok &= bool(x.get("diverged")) == bool(y.get("diverged")) and x["finite"] == y["finite"]
                    for k in ("residual_ratio", "rest_std_pred_um", "model_rmse_um", "struct_excess_over_S"):
                        if k in x and x[k] is not None and np.isfinite(x[k]) and np.isfinite(y[k]):
                            mx = max(mx, abs(x[k] - y[k]) / max(abs(y[k]), 1e-300))
            out.append({"kind": "mem", "key": key, "data": data, "cond": cond, "seed": f.stem, "rows": n, "max_rel_diff": mx, "flags_equal": ok,
                        "existing": str((MEMC / "runs" / cond / f.name).relative_to(ROOT))})
    for f in sorted((MEML / "runs").glob("*/s*.json")):          # 1 次の補間の出力の単体の行（2 次のまま）も既存と同じか
        b = rj(MEMC / "runs" / f.parent.name / f.name)
        if b is None:
            continue
        a = rj(f)
        mx = max((abs(x[k] - y[k]) / max(abs(y[k]), 1e-300) for x, y in zip(a["alone"], b["alone"])
                  for k in ("residual_ratio", "rest_std_pred_um", "model_rmse_um") if np.isfinite(y[k])), default=0.0)
        out.append({"kind": "mem_alone_in_lin_run", "cond": f.parent.name, "seed": f.stem, "rows": len(a["alone"]), "max_rel_diff": mx, "flags_equal": True})
    fq = list((FIGL / "raw").glob("connect_samp_quadratic_repro_*.npz"))
    if fq:
        q = np.load(fq[0]); seed = str(q["seed"])
        e = np.load(FIN / "figdata" / "raw" / f"connect_k3.0_m3.0_A4.0_{seed}.npz")
        out.append({"kind": "figconn", "seed": seed, "max_abs_diff_x2_um": float(np.max(np.abs(q["samp_x2_um"] - e["samp_x2_um"]))),
                    "max_abs_diff_E_rel": float(np.max(np.abs(q["samp_E"] - e["samp_E"])) / np.max(np.abs(e["samp_E"])))})
    (FIN / "sample_linear_repro.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    for r in out:
        print(r)


# ---------------------------------------------------------------------------------------------------------------- 表
GR = {"forced": 24, "forced_k3": 8, "pulse": 6}
INF = float("inf")


def e58_trials(cdir):
    """seed ごとの e58 の行（サンプルでの接続）."""
    out = {}
    for s in seeds_of(cdir):
        j = rj(s / "e58_closed.json")
        if j and "rows" in j:
            out[s.name] = j["rows"]
    return out


def okrow(r):
    return r["finite"] and not r["diverged"] and not r["iter_fail"]


def col(by_seed, g):
    """各試行の失敗判定と同じ数え方（seed ごとに有効な条件の中央値 → seed の中央値。最悪は失敗を +∞）."""
    seed_med, seed_worst, per = [], [], {}
    n_tot = n_ok = 0
    for s, rows in by_seed.items():
        rr = [r for r in rows if r["group"] == g]
        ok = [abs(r["rel_rms_x2_cont"]) for r in rr if okrow(r)]
        n_tot += len(rr); n_ok += len(ok)
        if ok:
            seed_med.append(float(np.median(ok)))
        if rr:
            seed_worst.append(float(np.median(ok + [INF] * (len(rr) - len(ok)))))
        per[s] = {"n": len(rr), "n_ok": len(ok), "median": float(np.median(ok)) if ok else None,
                  "rows": [{"k2": r["k2"], "m2": r["m2"], "A": r["A"], "rel_rms_x2_cont": r.get("rel_rms_x2_cont"), "ok": okrow(r),
                            "diverged": bool(r["diverged"]), "iter_fail": bool(r["iter_fail"]), "finite": bool(r["finite"])} for r in rr]}
    return {"n_ok": n_ok, "n_total": n_tot,
            "median_pct": 100 * float(np.median(seed_med)) if seed_med else None,
            "min_pct": 100 * min(seed_med) if seed_med else None, "max_pct": 100 * max(seed_med) if seed_med else None,
            "worst_median_pct": 100 * float(np.median(seed_worst)) if seed_worst else None, "per_seed": per}


def pulse_extra(by_seed):
    rows = [(s, r) for s, rr in by_seed.items() for r in rr if r["group"] == "pulse"]
    ok = [r for _, r in rows if okrow(r)]
    k3 = [(s, r) for s, r in rows if r["k2"] == 3.0 and r["m2"] == 3.0]
    osc = lambda r: (not okrow(r)) or r["rest_std_y"] > max(3 * r["rest_std_y_true"], 1e-6)   # noqa: E731
    return {"n_rows": len(rows), "n_rested": sum(bool(r.get("rested")) and okrow(r) for _, r in rows),
            "ratio": [r["residual_ratio"] for r in ok],
            "k3_rest_std_um": [1e6 * r["rest_std_y"] for _, r in k3 if okrow(r)], "k3_rest_std_true_um": [1e6 * r["rest_std_y_true"] for _, r in k3 if okrow(r)],
            "k3_osc_seeds": sorted({s for s, r in k3 if osc(r)}, key=lambda x: int(x[1:])), "n_seeds": len(by_seed)}


def bad_all(by_seed):
    """発散か反復の失敗（70 条件 × seed）."""
    return {"n": sum(1 for rr in by_seed.values() for r in rr if r["diverged"] or r["iter_fail"]),
            "n_div": sum(1 for rr in by_seed.values() for r in rr if r["diverged"]),
            "n_iter_fail": sum(1 for rr in by_seed.values() for r in rr if r["iter_fail"] and not r["diverged"]),
            "n_total": sum(len(rr) for rr in by_seed.values()),
            "by_group": {g: sum(1 for rr in by_seed.values() for r in rr if r["group"] == g and (r["diverged"] or r["iter_fail"]))
                         for g in ("free", "free_k3", "forced", "forced_k3", "pulse")}}


def mem_summary(root, cond):
    import e67_paper_aggregates as PA
    by = {}
    for f in sorted(glob.glob(str(root / "runs" / cond / "s*.json"))):
        r = json.loads(Path(f).read_text())
        if "failed" in r or "coupled" not in r:
            continue
        by[int(str(r["seed"]).lstrip("s"))] = r["coupled"]
    if not by:
        return None
    d = PA.summarize_sampled(by, "sample", "sampled")
    d["n_total_exc_seeds"] = sum(1 for s in by if any((x.get("total_excess_over_S") or 0) > PA.EXC for x in by[s]))
    d["has_total"] = any(x.get("total_excess_over_S") is not None for s in by for x in by[s])
    d["per_seed"] = {f"s{s}": [{k: x.get(k) for k in ("k2", "m2", "A", "finite", "diverged", "n_iter_not_converged", "residual_ratio", "rest_std_pred_um",
                                                     "rest_std_true_um", "drift_pred_um", "struct_excess_over_S", "total_excess_over_S", "outer_rmse_over_peak_true")}
                               | {"rested": PA.rested(x), "osc": PA.osc(x)} for x in by[s]] for s in sorted(by)}
    return d


def f3(x):
    if x is None:
        return "–"
    if isinstance(x, float) and math.isinf(x):
        return "∞"
    return f"{x:.3g}"


def mr(v):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return f"{f3(float(np.median(v)))}（{f3(min(v))}〜{f3(max(v))}）" if v else "–"


def cell(c):
    if c["median_pct"] is None:
        return "–"
    s = f"{f3(c['median_pct'])}（{f3(c['min_pct'])}〜{f3(c['max_pct'])}）"
    if c["n_ok"] < c["n_total"]:
        s += f" [{c['n_total'] - c['n_ok']} 除外，最悪 {f3(c['worst_median_pct'])}]"
    return s


def cmd_table():
    J = {"made": time.strftime("%F %T"), "script": "scripts/e67_eval_closed_linear.py table", "models": [], "memory": []}
    for key, lab, data, cond in TARGETS:
        E = {"key": key, "label": lab, "data": data, "cond": cond}
        for nm, root in (("quadratic", CLOSED), ("linear", LIN)):
            by = e58_trials(root / data / cond)
            if not by:
                E[nm] = None; continue
            E[nm] = {"n_seeds": len(by), "seeds": sorted(by, key=lambda x: int(x[1:])), "dir": str((root / data / cond).relative_to(ROOT)),
                     **{g: col(by, g) for g in GR}, "bad": bad_all(by), "pulse_rest": pulse_extra(by)}
        J["models"].append(E)
    for key in MEM_TARGETS:
        lab, data, cond = TD[key]
        J["memory"].append({"key": key, "label": lab, "cond": cond, "quadratic": mem_summary(MEMC, cond), "linear": mem_summary(MEML, cond)})
    rep = rj(FIN / "sample_linear_repro.json")
    J["repro"] = rep
    # ---- md
    L = ["# サンプルでの接続：モデルの中の入力の補間を 1 次にした閉ループの評価（自動生成：scripts/e67_eval_closed_linear.py table）", "",
         f"作成 {J['made']}。学習はしていない。学習済みの重み（仕上げのあと，_lbfgs）を，既存の評価と同じ構造・外力・正解・判定でつなぎ直した。",
         "変えたのはモデルの中の標本の間の入力の補間だけである（2 次 → 1 次。落ち着かせの 2000 標本のあとに model.interp を替える。1 次補間版（Sl） と同じ）。",
         "サンプルでの接続の既定は 1 次の補間に替えた。主の値は「1 次（主）」の行。「2 次（照合）」は既存の値で，照合のために並べた。",
         "2 次＝既存の結果（runs_e67/_closed，_memconn），1 次＝runs_e67/_closed_linear，_memconn_linear。", "",
         "強制応答・硬い構造・荷重と除荷：構造の変位の RMS 誤差 / 正解の RMS [%]（正解は連続時間でつないだ真の系）。seed ごとに発散も不収束もなかった条件の中央値 → seed の中央値（最小〜最大）。",
         "[n 除外，最悪 x]：発散か不収束で除いた試行の数と，それを +∞ として数えたときの中央値（各試行の失敗判定と同じ数え方）。",
         "発散・不収束：70 条件 × seed のうち，発散か反復の不収束の試行の数（内訳は自由振動 24＋硬い構造の自由振動 8＋強制 24＋硬い構造の強制 8＋荷重と除荷 6）。", ""]
    for dset, title in (("boucwen_v1_1p", "ベンチマークの 1 周期で学習"), ("boucwen_mem_v1", "記憶の系で学習"), ("boucwen_v1_5p", "ベンチマークの 5 周期で学習")):
        L += [f"## {title}（{dset}）", "",
              "| モデル | 補間 | seed | 強制応答 24 条件 [%] | 硬い構造 8 条件 [%] | 荷重と除荷 6 条件 [%] | 発散・不収束（自由 / 硬い自由 / 強制 / 硬い強制 / 荷重）|",
              "|---|---|---|---|---|---|---|"]
        for E in J["models"]:
            if E["data"] != dset:
                continue
            for nm, lab2 in (("linear", "1 次（主）"), ("quadratic", "2 次（照合）")):
                x = E[nm]
                if x is None:
                    L.append(f"| {E['label']} | {lab2} | – | – | – | – | – |"); continue
                b = x["bad"]; bg = b["by_group"]
                L.append(f"| {E['label']} | {lab2} | {x['n_seeds']} | {cell(x['forced'])} | {cell(x['forced_k3'])} | {cell(x['pulse'])} | "
                         f"{b['n']}/{b['n_total']}（{bg['free']} / {bg['free_k3']} / {bg['forced']} / {bg['forced_k3']} / {bg['pulse']}） |")
        L.append("")
        L += [f"### 荷重と除荷の静止（{dset}，e58 の pulse の 6 条件：(k2, m2) ∈ {{(0.1, 30), (1, 10), (3, 3)}} × A ∈ {{2, 4}}）", "",
              "静止＝e58_eval_closed.rested（残る振動と漂いが max(真の 3 倍, 1 µm) 以下。発散・不収束の行は静止に数えない）。残る振動＝最後の 2048 標本の y の標準偏差。"
              "振動 (3, 3)：静止の区間の振動が max(真の 3 倍, 1 µm) を超えるか発散・不収束した行のある seed。", "",
              "| モデル | 補間 | 静止 | 残留変位の比（有効な行） | (3, 3) の残る振動 y [µm]（真） | 振動 (3, 3) の seed |", "|---|---|---|---|---|---|"]
        for E in J["models"]:
            if E["data"] != dset:
                continue
            for nm, lab2 in (("linear", "1 次（主）"), ("quadratic", "2 次（照合）")):
                x = E[nm]
                if x is None:
                    continue
                p = x["pulse_rest"]
                L.append(f"| {E['label']} | {lab2} | {p['n_rested']}/{p['n_rows']} | {mr(p['ratio'])} | {mr(p['k3_rest_std_um'])}（{f3(float(np.median(p['k3_rest_std_true_um']))) if p['k3_rest_std_true_um'] else '–'}） | "
                         f"{len(p['k3_osc_seeds'])}/{p['n_seeds']} |")
        L.append("")
    L += ["## 記憶の試験の接続（check_memory_baselines の構造つき・サンプルでの接続。表 IV の「サンプル」の行の系統）", "",
          "3 つの構造 × 振幅 2 の 6 条件 × 10 seed。正解は DOP853 の真の系（既存と同じ参照解）。残留変位の比は有限で発散しなかった行の中央値（最小〜最大）。"
          "静止＝check_memory_baselines.rested。超過＝構造のエネルギーの超過（> 1e-6）のある seed。全体＝モデルの蓄積を足した超過（RemaNet だけ）。"
          "残る振動 (3, 3)：最後の 2048 標本の y の標準偏差の中央値（真）。振動 (3, 3)：e67_paper_aggregates.osc の seed。", "",
          "| モデル | 補間 | 残留変位の比 | 静止 | 超過（構造） | 超過（全体） | 発散・未収束 | (3, 3) 残る振動 [µm]（真） | 振動 (3, 3) |", "|---|---|---|---|---|---|---|---|---|"]
    for M in J["memory"]:
        for nm, lab2 in (("linear", "1 次（主）"), ("quadratic", "2 次（照合）")):
            d = M[nm]
            if d is None:
                L.append(f"| {M['label']} | {lab2} | – | – | – | – | – | – | – |"); continue
            b3 = d["by_struct"]["3,3"]
            L.append(f"| {M['label']} | {lab2} | {mr(d['ratio'])} | {d['n_rested']}/{d['n_rows']} | {d['n_exc_seeds']}/{d['n_seeds']}（最大 {f3(d['max_exc'])}） | "
                     f"{(str(d['n_total_exc_seeds']) + '/' + str(d['n_seeds'])) if d['has_total'] else '–'} | {d['n_div']}・{d['n_notconv']} | "
                     f"{mr(b3['rest_std_pred_um'])}（{f3(float(np.median(b3['rest_std_true_um']))) if b3['rest_std_true_um'] else '–'}） | {b3['n_osc_seeds']}/{d['n_seeds']} |")
    L.append("")
    if rep:
        L += ["## 再現の確認（2 次のまま回した出力と既存の結果）", "",
              "相対差の最大は rel_rms_x2_cont・rel_rms_x2・rest_std_y・residual_ratio・final_y のうち最大のもの（括弧内はその指標と既存の値）。誤差の列は表に使う rel_rms_x2_cont だけの相対差の最大。",
              "rest_std_y が 1e-13 m 程度の行では丸めの差が相対差として大きく見える。", "",
              "| 種類 | モデル | seed | 行 | 相対差の最大 | 誤差の相対差の最大 | 発散・不収束・有限の印 | 既存のファイル |", "|---|---|---|---|---|---|---|---|"]
        for r in rep:
            if r["kind"] == "figconn":
                L.append(f"| 図 8 のエネルギー | RemaNet（記憶の系） | {r['seed']} | – | x2 の差の最大 {r['max_abs_diff_x2_um']:.2e} µm，E の相対差 {r['max_abs_diff_E_rel']:.2e} | – | runs_e67/_final/figdata/raw |")
            elif r["kind"] == "mem_alone_in_lin_run":
                continue
            else:
                w = r.get("max_rel_diff_where")
                ws = f"（{w['key']}，既存 {w['existing']:.3g}）" if w else ""
                me = r.get("max_rel_diff_rel_rms_x2_cont")
                L.append(f"| {r['kind']} | {TD[r['key']][0]}（{r['data'].replace('boucwen_', '')}） | {r['seed']} | {r['rows']} | {r['max_rel_diff']:.2e}{ws} | "
                         f"{(f'{me:.2e}') if me is not None else '–'} | {'一致' if r['flags_equal'] else '不一致'} | {r['existing']} |")
        al = [r for r in rep if r["kind"] == "mem_alone_in_lin_run"]
        if al:
            L += ["", f"1 次の補間の記憶の試験の出力のうち，2 次のままの単体の行（{len(al)} 本）と既存の単体の行の相対差の最大：{max(r['max_rel_diff'] for r in al):.2e}"]
        L.append("")
    (FIN / "sample_linear_tables.md").write_text("\n".join(L) + "\n")
    (FIN / "sample_linear_tables.json").write_text(json.dumps(J, ensure_ascii=False, indent=1, default=float))
    print("\n".join(L))


# ---------------------------------------------------------------------------------------------------------------- 図 8 のデータ
def cmd_figtex():
    import e67_fig_data as FD
    seed = json.loads((FIN / "figdata" / "summary.json").read_text())["seed"]
    X = FD.fx(seed)
    cond = FD.COND
    ref = np.load(MEMC / "reference_baselines.npz")
    ts = float(ref["ts"]); I33 = FD.I33; TAIL = FD.TAIL
    tx = ref["coupled_x2"][I33] * 1e3
    t = np.arange(len(tx)) * ts
    T = FIGL / "tex"; T.mkdir(parents=True, exist_ok=True)
    S = {"seed_energy": seed, "cond": cond, "interp": "linear（モデルの中の標本の間の入力。落ち着かせのあとに替えた）", "samp": []}
    with open(T / "cn_samp_linear.tex", "w") as f2:
        for s in range(10):
            xs = np.load(MEML / "runs" / cond / f"s{s}_coupled.npz")["x2"][I33].astype(float) * 1e3
            X.add(f2, "ovseed", *X.simplify(t, np.clip(xs, -10, 10), 0.02, 0.006, nb=500))
            S["samp"].append({"seed": s, "residual_mm": float(xs[-TAIL:].mean()), "rest_std_um": float(xs[-TAIL:].std() * 1e3), "max_abs_mm": float(np.abs(xs).max())})
    e = np.load(FIGL / "raw" / f"connect_samp_linear_k3.0_m3.0_A4.0_{seed}.npz")
    xs = np.load(MEML / "runs" / cond / f"{seed}_coupled.npz")["x2"][I33].astype(float) * 1e6
    S["check_recomputed_vs_record_um"] = {"samp_max_abs_diff": float(np.max(np.abs(e["samp_x2_um"] - xs))),
                                          "samp_max_abs_diff_first_2000": float(np.max(np.abs(e["samp_x2_um"][:2000] - xs[:2000])))}
    u = float(e["E_unit_J"]) * 1e3
    with open(T / "cn_energy_samp_linear.tex", "w") as f:
        X.add(f, "enB", *X.simplify(t, e["samp_B"] * u, 0.02, 0.01))
        X.add(f, "enE", *X.simplify(t, e["samp_E"] * u, 0.02, 0.01, nb=500))
    S["energy_seed"] = {"seed": seed, "E_unit_mJ": u, "samp_E_max_mJ": float(e["samp_E"].max() * u), "samp_B_max_mJ": float(e["samp_B"].max() * u),
                        "samp_max_E_over_B": float(np.max(e["samp_E"] / e["samp_B"])), "samp_E_end_mJ": float(e["samp_E"][-1] * u),
                        "samp_B_end_mJ": float(e["samp_B"][-1] * u), "notconv": int(e["notconv"])}
    (FIGL / "summary_linear.json").write_text(json.dumps(S, ensure_ascii=False, indent=1))
    print(json.dumps(S, ensure_ascii=False, indent=1))


# ---------------------------------------------------------------------------------------------------------------- 調べる
def cmd_inspect():
    """_closed の全条件（data/cond）の s0 の run を読み，モデルの型と標本の間の入力の扱いを書く."""
    from oscsysid.simiface import load_sim
    out = []
    for cdir in sorted(glob.glob(str(CLOSED / "*" / "*"))):
        cdir = Path(cdir)
        ss = seeds_of(cdir)
        if not ss:
            continue
        j = rj(ss[0] / "e58_closed.json")
        if not j or "run" not in j:
            continue
        try:
            sim = load_sim(ROOT / j["run"])
            m = getattr(sim, "model", None)
            out.append({"data": cdir.parent.name, "cond": cdir.name, "sim": type(sim).__name__, "model": type(m).__name__ if m is not None else None,
                        "interp": getattr(m, "interp", None), "uses_next_input": bool(getattr(sim, "uses_next_input", False)),
                        "model_uses_next_input": getattr(m, "uses_next_input", None), "has_u_at": hasattr(m, "_u_at"),
                        "input_mode": getattr(m, "input_mode", None), "args_input_interp": (sim.args.get("input_interp") if hasattr(sim, "args") else None)})
        except Exception as e:  # noqa: BLE001
            out.append({"data": cdir.parent.name, "cond": cdir.name, "error": repr(e)[:200]})
        print(out[-1], flush=True)
    (FIN / "sample_linear_inspect.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("args", nargs="*")
    ap.add_argument("--workers", type=int, default=40)
    a = ap.parse_args()
    if a.cmd == "e58":
        cmd_e58(a.args[0], a.args[1])
    elif a.cmd == "mem":
        cmd_mem(a.args[0], a.args[1])
    elif a.cmd == "figconn":
        cmd_figconn(a.args[0])
    elif a.cmd == "jobs":
        cmd_jobs(a.args[0])
    elif a.cmd == "drive":
        cmd_drive(a.args[0], a.workers)
    elif a.cmd == "repro":
        cmd_repro()
    elif a.cmd == "table":
        cmd_table()
    elif a.cmd == "figtex":
        cmd_figtex()
    elif a.cmd == "inspect":
        cmd_inspect()
    else:
        raise SystemExit(a.cmd)


if __name__ == "__main__":
    main()
