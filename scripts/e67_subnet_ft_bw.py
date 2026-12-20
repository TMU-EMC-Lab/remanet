#!/usr/bin/env python3
"""E67：Bouc–Wen のベンチマーク（boucwen_v1_1p，1 周期）の SUBNET を「出力に同じ時刻の入力を入れる形」（deepSI の feedthrough=True，
y_k = h(x_k, u_k)）で学習し，比較に足す.

手順は今の Bouc–Wen の SUBNET（e67_plan の組 boucwen_v1_1p|subnet）と同じ：
  24 設定（規模 4 × 学習率 3 × エンコーダの遅延 2。deepSI の既定の設定 nx10_h64_na20_lr1e-03 を含む）× seed 100〜102，Adam 15 万反復 →
  最良が格子の端なら 1 段だけ延長（e67_plan.ext_configs）→ 上位 5 × seed 103〜109 → 10 本の中央値（失敗は除く，半分以上が失敗なら ∞）が
  最小の設定（同点の決め方は e67_plan.rank_key）。選ぶ値は Adam の run の検証誤差 best_val_rmse（今の SUBNET と同じ）.
  報告用 seed 0〜9：Adam 15 万反復 → 全長の L-BFGS（e67_lbfgs_subnet.py，20 反復 × 30 巡，許容値 0，20 巡目の写しも残す。
  今の SUBNET の報告用と同じ引数）.
条件名は今の SUBNET の名前に _ft を足したもの：runs_e67/boucwen_v1_1p/subnet_deepsi_<設定>_ft_E67(s)[_lbfgs]/s<seed>（今の結果は上書きしない）.

報告用がそろったら（評価の台本は変えない）：
  lit   ：文献の手順の 2 つの試験を，静止から回した予測で測り直す（multisine の 1 周期目・2 周期目の全点，sweep の全点・先頭 2000 点を除く値・
          先頭 2000 点だけの値）。<run>/eval_lit_full.json（e67_eval_lit_full.py と同じ鍵）
  closed：scripts/e58_eval_closed.py（標本値の接続：自由振動 24，硬い構造の自由振動 8，強制応答 24，硬い構造の強制応答 8，荷重と除荷 6）と
          scripts/e58_eval_closed_port.py（ポートでの接続）を今の SUBNET と同じ引数で。直達があるので同じ時刻の力が出力に入り代数ループになるが，
          e58_eval_closed.py の割線法（前の標本の傾きから始め，根を挟んだら二分に替える。許容 1e-10 σ_u，最大 50 回）がそのまま解く
          （oscsysid/ext_subnet.py の output は feedthrough の版で h(x_k, u_k) を返す）。反復の回数・残差は e58_closed.json の行に残る.

待ち行列は runs_e67/_subnet_ft_bw/q（jobs/<札>__<名前>.sh，lock，done，logs，ALLDONE）。ワーカーは jobs/E67_ft_ondemand.sh
（第 3 引数にこの待ち行列。ジョブがあるときだけ 1 ジョブの走らせ役を起動する）.
  python scripts/e67_subnet_ft_bw.py driver        # 1 本（期限 48 時間。最後に必ず ALLDONE を置く）
  python scripts/e67_subnet_ft_bw.py status
  python scripts/e67_subnet_ft_bw.py peek          # 今の段の値（積まずに読むだけ）
  python scripts/e67_subnet_ft_bw.py table         # runs_e67/_final/bw_subnet_ft_tables.md・.json
  <deepSI の venv> scripts/e67_subnet_ft_bw.py check <run>      # 試運転：y_k が u_{k+1} 以降を使わないこと，u_k を使うこと
  <deepSI の venv> scripts/e67_subnet_ft_bw.py lit <run>        # 上の lit
"""
from __future__ import annotations

import os  # noqa: E401
import argparse
import json
import math
import re
import statistics
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT))

PAIR = "boucwen_v1_1p|subnet"
DATA = "boucwen_v1_1p"
BASE = ROOT / "runs_e67/_subnet_ft_bw"
Q = BASE / "q"
DSI = os.environ.get("DEEPSI_PYTHON", "python")
ENV = ("cd ${REMANET_ROOT:-.} || exit 1\nexport PYTHONPATH=\n"
       "export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OSC_THREADS=1 TQDM_DISABLE=1 CUDA_VISIBLE_DEVICES=\n")
DEADLINE_H = 48
REPORT = list(range(10))
SUF = "_ft"
KEY = "best_val_rmse"
PUT_LOCK = threading.Lock()
SPEC_K = 2                                          # 先回りで報告用を回す 1 段目の上位の数
LBFGS = "--rounds 30 --max-iter 20 --suffix _lbfgs --tol-grad 0 --tol-change 0 --snap-round 20 --no-save-rounds --nan-safe"
SKIP = 2000


def log(*a):
    print(time.strftime("%m-%d %H:%M:%S"), *a, flush=True)


# ---- run の置き場 -------------------------------------------------------------------------------------------------
def rdir(m, idx, seed, report):
    """学習（Adam）の run の置き場（ROOT からの相対）。今の SUBNET の置き場の条件名に _ft を足す."""
    import e67_plan as P
    c = P.cfg_of(m, idx)[3]
    rd = P.dir_report(m, DATA, None, c, seed) if report else P.dir_search(m, DATA, None, c, seed)
    head, s = rd.rsplit("/", 1)
    par, cond = head.rsplit("/", 1)
    pre = f"subnet_deepsi_{c['cfg']}_E67"
    assert cond.startswith(pre), cond
    return f"{par}/subnet_deepsi_{c['cfg']}{SUF}_E67{cond[len(pre):]}/{s}"


def fin(rd):
    rd = Path(rd)
    return rd.parent.parent / (rd.parent.name + "_lbfgs") / rd.name


def read(p):
    try:
        return json.loads((Path(p) / "result.json").read_text())
    except Exception:                                                     # noqa: BLE001
        return None


# ---- 待ち行列 -----------------------------------------------------------------------------------------------------
def put(prio, name, body):
    """jobs/<札>__<名前>.sh。積んだものは積み直さず，札が今より小さければ名前を付け替えて先に回す."""
    with PUT_LOCK:
        for d in ("jobs", "lock", "done", "logs"):
            (Q / d).mkdir(parents=True, exist_ok=True)
        have = list((Q / "jobs").glob(f"*__{name}.sh"))
        if have:
            if int(have[0].name.split("__", 1)[0]) > prio:
                have[0].rename(Q / "jobs" / f"{prio:02d}__{name}.sh")
        else:
            tmp = Q / f".tmp_{name}.sh"
            tmp.write_text("#!/bin/bash\nset -u\n" + ENV + body)
            tmp.rename(Q / "jobs" / f"{prio:02d}__{name}.sh")
        return name


def train_cmd(m, idx, seed, report):
    """e67_plan.subnet_unit の学習の行（今の SUBNET と同じ引数：15 万反復，--threads 1，--out-root runs_e67）の --cfg を _ft の名前にし，
    --feedthrough を足す."""
    import e67_plan as P
    u = P.subnet_unit("e67ft", m, DATA, None, idx, seed, report)
    tr = [ln for ln in u["body"].splitlines() if "scripts/deepsi_subnet.py" in ln]
    assert len(tr) == 1, u["body"]
    rd = rdir(m, idx, seed, report)
    cfg = rd.split("/subnet_deepsi_", 1)[1].rsplit("/s", 1)[0]
    line, n = re.subn(r"--cfg \S+", f"--cfg {cfg}", tr[0].strip())
    assert n == 1 and "--n-its 150000" in line and "--out-root runs_e67" in line, tr[0]
    return line + " --feedthrough"


def train_job(prio, m, idx, seed, report):
    import e67_plan as P
    c = P.cfg_of(m, idx)[3]
    rd = rdir(m, idx, seed, report)
    body = (f"[ -f {rd}/result.json ] || timeout 43200 nice -n 10 {train_cmd(m, idx, seed, report)}\n"
            f"[ -f {rd}/result.json ] || {{ echo 'FAIL train'; exit 3; }}\n")
    if report:
        fd = fin(ROOT / rd).relative_to(ROOT)
        body += (f"[ -f {fd}/result.json ] || timeout 21600 nice -n 10 {DSI} scripts/e67_lbfgs_subnet.py {rd} {LBFGS}\n"
                 f"[ -f {fd}/result.json ] || {{ echo 'FAIL finish'; exit 4; }}\n")
    return put(prio, f"{'r' if report else 's'}_{c['cfg']}__s{seed}", body)


def eval_jobs(m, idx, prio):
    """報告用の仕上げ後の run の評価（文献の手順の全点，閉ループ 2 種）。seed ごとに 1 ジョブ."""
    names = []
    for s in REPORT:
        fd = fin(ROOT / rdir(m, idx, s, True)).relative_to(ROOT)
        oc = f"runs_e67/_closed/{DATA}/{fd.parent.name}/{fd.name}"
        names.append(put(prio, f"ev_{fd.parent.name}__s{s}",
                         f"[ -f {fd}/eval_lit_full.json ] || timeout 3600 nice -n 10 {DSI} scripts/e67_subnet_ft_bw.py lit {fd}\n"
                         f"[ -f {oc}/e58_closed.json ] || PYTHONPATH=$EXTRA_PYTHONPATH timeout 14400 nice -n 10 {DSI} "
                         f"scripts/e58_eval_closed.py {fd} --out-dir runs_e67/_closed --ref-dir runs/_e58_ref\n"
                         f"[ -f {oc}/e58_closed_port.json ] || PYTHONPATH=$EXTRA_PYTHONPATH timeout 14400 nice -n 10 {DSI} "
                         f"scripts/e58_eval_closed_port.py {fd} --out-dir runs_e67/_closed --ref-dir runs/_e58_ref\n"
                         f"[ -f {fd}/eval_lit_full.json ] && [ -f {oc}/e58_closed.json ] && [ -f {oc}/e58_closed_port.json ]\n"))
    return names


def wait(names, t_end):
    names = list(names)
    while time.time() < t_end:
        if all((Q / "done" / n).exists() for n in names):
            return True
        time.sleep(30)
    log("期限切れ：残り", sum(not (Q / "done" / n).exists() for n in names))
    return False


# ---- 選び方 -------------------------------------------------------------------------------------------------------
def value(m, idx, seed):
    r = read(ROOT / rdir(m, idx, seed, False))
    if r is None or "failed" in r:
        return math.inf, ("result.json がない" if r is None else str(r["failed"])), r
    v = r.get(KEY)
    if v is None or not math.isfinite(float(v)):
        return math.inf, f"{KEY} = {v}", r
    return float(v), None, r


def collect(m, idxs, seeds):
    import e67_plan as P
    rows = []
    for idx in idxs:
        c = P.cfg_of(m, idx)[3]
        vals, fails, np_ = [], [], None
        for s in seeds:
            v, why, r = value(m, idx, s)
            vals.append(v)
            if why:
                fails.append(f"s{s}: {why}")
            if r and np_ is None:
                np_ = r.get("n_params_model", r.get("n_params"))
        rows.append({"idx": list(idx), "cfg": c["cfg"], "vals": vals, "median": statistics.median(vals), "fails": fails, "n_params_model": np_})
    return rows


def narrow(rows):
    import e67_plan as P
    for r in rows:
        f_ = [v for v in r["vals"] if math.isfinite(v)]
        r["n_fail"] = len(r["vals"]) - len(f_)
        r["median3"] = statistics.median(r["vals"][:len(P.SEEDS1)])
        r["median"] = statistics.median(f_) if f_ and 2 * r["n_fail"] < len(r["vals"]) else math.inf
    return rows


def best(rows, m):
    import e67_plan as P
    ok = [r for r in rows if math.isfinite(r["median"])]
    return min(ok, key=lambda r: P.rank_key(r, m["cur"])) if ok else None


def missing(m, idx, seeds, report=False):
    return [s for s in seeds if read(ROOT / rdir(m, idx, s, report)) is None]


def select(t_end, apply=True, res=None, save=None):
    """e67_plan の Bouc–Wen の選び方と同じ段。apply なら足りない run を積んで待つ。段の区切りごとに res に書いて save を呼ぶ."""
    import e67_plan as P
    m = P.pairs()[PAIR][0]
    grid = P.grid_idx(m)
    out = res if res is not None else {}
    note = save or (lambda: None)
    miss1 = [(i, s) for i in grid for s in missing(m, i, P.SEEDS1)]
    if miss1 and apply:
        wait([train_job(10, m, i, s, False) for i, s in miss1], t_end)
    rows1 = collect(m, grid, P.SEEDS1)
    b1 = best(rows1, m)
    ext = [list(i) for i in P.ext_configs(b1, m)] if b1 else []
    out.update(stage1_best=b1["cfg"] if b1 else None, stage1_best_median3=b1["median"] if b1 else None,
               extension=[P.cfg_of(m, i)[3]["cfg"] for i in ext], stage1_done=time.strftime("%m-%d %H:%M:%S"))
    if apply:
        log("1 段目済み", out["stage1_best"], out["stage1_best_median3"], "延長", out["extension"]); note()
        pre = sorted([r for r in rows1 if math.isfinite(r["median"])], key=lambda r: P.rank_key(r, m["cur"]))[:SPEC_K]
        for r in pre:                                                     # 先回り：1 段目の上位の報告用（空いた枠だけで回る札）
            for s in missing(m, r["idx"], REPORT, True):
                train_job(40, m, r["idx"], s, True)
        miss_e = [(i, s) for i in ext for s in missing(m, i, P.SEEDS1)]
        if miss_e:
            wait([train_job(10, m, i, s, False) for i, s in miss_e], t_end)
    rows1e = rows1 + collect(m, ext, P.SEEDS1)
    top = sorted([r for r in rows1e if math.isfinite(r["median"])], key=lambda r: P.rank_key(r, m["cur"]))[:P.N_TOP]
    out["top5"] = [r["cfg"] for r in top]
    out["stage1"] = rows1e
    if apply:
        out["ext_done"] = time.strftime("%m-%d %H:%M:%S")
        log("延長済み，上位 5", out["top5"]); note()
        wait([train_job(15, m, r["idx"], s, False) for r in top for s in missing(m, r["idx"], P.SEEDS_N)], t_end)
    rows10 = narrow(collect(m, [r["idx"] for r in top], P.SEEDS10))
    ch = best(rows10, m)
    out["narrow"] = rows10
    out.update(chosen=ch["cfg"] if ch else None, chosen_idx=ch["idx"] if ch else None, chosen_median10=ch["median"] if ch else None,
               chosen_n_params_model=ch["n_params_model"] if ch else None)
    if apply:
        out["narrow_done"] = time.strftime("%m-%d %H:%M:%S")
        log("絞り込み済み，選んだ設定", out["chosen"], out["chosen_median10"]); note()
    return out


def report_stats(m, idx):
    out = {}
    for k in ("multisine_rmse", "sinesweep_rmse", "best_val_rmse"):
        vals, fails = [], []
        for s in REPORT:
            r = read(fin(ROOT / rdir(m, idx, s, True)))
            v = (r or {}).get(k)
            (vals.append(float(v)) if v is not None and math.isfinite(float(v)) else fails.append(s))
        out[k] = {"n": len(vals), "fails": fails}
        if vals:
            out[k].update(median=statistics.median(vals), min=min(vals), max=max(vals))
    return out


def cmd_driver():
    import e67_plan as P
    t_end = time.time() + DEADLINE_H * 3600
    BASE.mkdir(parents=True, exist_ok=True)
    out_p = BASE / "sel_subnet_ft_bw.json"
    res = {"started": time.strftime("%m-%d %H:%M:%S"), "rule": KEY}
    m = P.pairs()[PAIR][0]

    def save():
        out_p.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))

    try:
        select(t_end, True, res, save)
        if res.get("chosen_idx") is None:
            res["error"] = "選べる設定がない"; save()
        else:
            idx = res["chosen_idx"]
            wait([train_job(5, m, idx, s, True) for s in REPORT], t_end)
            res["report"] = report_stats(m, idx)
            res["report_cond"] = fin(ROOT / rdir(m, idx, 0, True)).parent.name
            res["report_done"] = time.strftime("%m-%d %H:%M:%S")
            log("報告用済み", res["report_cond"], res["report"]); save()
            # 先回りの残り（選ばれなかった設定の報告用）は取り下げる：まだ取られていないジョブを done に「取り下げ」と書いて外す
            n_drop = 0
            for f in sorted((Q / "jobs").glob("*.sh")):
                n = f.stem.split("__", 1)[1]
                if n.startswith("r_") and not (Q / "done" / n).exists() and not (Q / "lock" / n).exists():
                    try:
                        (Q / "lock" / n).mkdir()
                    except FileExistsError:
                        continue
                    (Q / "done" / n).write_text("dropped\n"); n_drop += 1
            res["dropped_spec"] = n_drop; save()
            wait(eval_jobs(m, idx, 2), t_end)
            res["eval_done"] = time.strftime("%m-%d %H:%M:%S")
            log("評価済み"); save()
        wait([f.stem.split("__", 1)[1] for f in (Q / "jobs").glob("*.sh")], min(t_end, time.time() + 6 * 3600))
        res["finished"] = time.strftime("%m-%d %H:%M:%S")
        save()
        log("済み")
    except Exception as e:                                                # noqa: BLE001
        import traceback
        traceback.print_exc()
        res["error"] = f"{type(e).__name__}: {e}"
        save()
    finally:
        Q.mkdir(parents=True, exist_ok=True)
        (Q / "ALLDONE").write_text(time.strftime("%m-%d %H:%M:%S\n"))
        log("ALLDONE を置いた")


def cmd_status():
    jobs = sorted(p.stem.split("__", 1)[1] for p in (Q / "jobs").glob("*.sh"))
    done = {p.name: p.read_text().strip() for p in (Q / "done").glob("*")}
    lock = {p.name for p in (Q / "lock").glob("*")}
    run = [j for j in jobs if j in lock and j not in done]
    bad = {j: v for j, v in done.items() if v not in ("0", "dropped")}
    hosts = {}
    for j in run:
        try:
            h = (Q / "lock" / j / "host").read_text().split()[0]
        except OSError:
            h = "?"
        hosts[h] = hosts.get(h, 0) + 1
    print(f"積んだ {len(jobs)}，済み {len(done)}，実行中 {len(run)}（{hosts}），待ち {len(jobs) - len(done) - len(run)}，失敗 {len(bad)}")
    for j, v in sorted(bad.items()):
        print("  失敗", j, v)
    print("ALLDONE" if (Q / "ALLDONE").exists() else "（ALLDONE なし）")


def cmd_peek():
    o = select(0, apply=False)
    print("1 段目の最良", o["stage1_best"], o["stage1_best_median3"], "延長", o["extension"])
    for r in sorted(o["stage1"], key=lambda r: r["median"]):
        print("  ", r["cfg"], "%.4g" % (r["median"] * 1e6), "µm", r["fails"] or "")
    print("上位 5", o["top5"])
    for r in o["narrow"]:
        print("  ", r["cfg"], "10 本の中央値 %.4g µm" % (r["median"] * 1e6), "失敗", r["n_fail"])
    print("今の選択", o["chosen"])


# ---- deepSI の venv で回す口 ---------------------------------------------------------------------------------------
def load_model(run):
    import torch
    import deepsi_subnet as D
    r = json.loads((Path(run) / "result.json").read_text())
    a = argparse.Namespace(**{"lookahead": False, "feedthrough": False, "layers": 2, "hidden": 64, **r["args"]})
    D.LOOKAHEAD, D.N_U = False, 1
    mdl = D.build(a)
    mdl.load_state_dict(torch.load(Path(run) / "best_state.pt", map_location="cpu"))
    return D, a, r, mdl.float().eval()


def cmd_check(run):
    """試運転：静止から回した予測で，(1) u_{k+1} 以降を変えても y_0..y_k は変わらない，(2) 直達ありなら u_k を変えると y_k が変わる."""
    import numpy as np
    import torch
    torch.set_num_threads(1)
    D, a, r, mdl = load_model(run)
    nm = r["norm"]
    d = np.load(ROOT / f"data/{DATA}/data.npz")
    u = (d["test_interp_u"][0, :2000, 0] - nm["umean"]) / nm["ustd"]
    u0, y0 = -nm["umean"] / nm["ustd"], -nm["ymean"] / nm["ystd"]
    y = D.free_run(mdl, u, u0, y0)
    out = {"run": str(run), "feedthrough": bool(a.feedthrough)}
    for k in (0, 1, 50, 999):
        u2 = u.copy(); u2[k + 1:] += 1.0
        y2 = D.free_run(mdl, u2, u0, y0)
        u3 = u.copy(); u3[k] += 1.0
        y3 = D.free_run(mdl, u3, u0, y0)
        out[f"k{k}"] = {"max|dy[0..k]| (u_{k+1} 以降を変えた)": float(np.abs(y2[:k + 1] - y[:k + 1]).max()),
                        "|dy[k]| (u_k を変えた)": float(abs(y3[k] - y[k])), "max|dy[0..k-1]| (u_k を変えた)":
                        float(np.abs(y3[:k] - y[:k]).max()) if k else 0.0}
    # Sim（閉ループの読み込み口）が同じ予測を出すか
    from oscsysid.simiface import load_sim
    sim = load_sim(run)
    B = 1
    s = sim.init(torch.zeros(B, sim.n_lag, 1, dtype=torch.float64), torch.zeros(B, sim.n_lag, 1, dtype=torch.float64))
    uu = torch.as_tensor(u * nm["ustd"] + nm["umean"], dtype=torch.float64)
    ys = []
    for k in range(200):
        uk = uu[k:k + 1, None]
        ys.append(float(sim.output(s, uk)[0, 0])); s = sim.step(s, uk)
    ref = y[:200] * nm["ystd"] + nm["ymean"]
    out["sim_feedthrough"] = bool(getattr(sim, "feedthrough", False))
    out["sim_vs_free_run_max_abs_m"] = float(np.abs(np.array(ys) - ref).max())
    out["y_rms_m"] = float(np.sqrt(np.mean(ref**2)))
    print(json.dumps(out, ensure_ascii=False, indent=1))


def cmd_lit(run):
    """文献の手順の 2 つの試験を，静止から回した予測で全点・先頭を除く値の両方で測る（e67_eval_lit_full.py と同じ鍵）."""
    import numpy as np
    import torch
    torch.set_num_threads(1)
    run = Path(run)
    D, a, r, mdl = load_model(run)
    nm = r["norm"]
    rm = lambda e: float(np.sqrt(np.mean(e**2))) if np.isfinite(e).all() else float("inf")
    d = np.load(ROOT / f"data/{DATA}/data.npz")
    u0, y0 = -nm["umean"] / nm["ustd"], -nm["ymean"] / nm["ystd"]
    u, y = d["test_interp_u"][0, :, 0], d["test_interp_y"][0, :, 0]
    yy = D.free_run(mdl, (np.concatenate([u, u]) - nm["umean"]) / nm["ustd"], u0, y0) * nm["ystd"] + nm["ymean"]
    us, ysw = d["test_sinesweep_u"][0, :, 0], d["test_sinesweep_y"][0, :, 0]
    yw = D.free_run(mdl, (us - nm["umean"]) / nm["ustd"], u0, y0) * nm["ystd"] + nm["ymean"]
    out = {"multisine_p1_all": rm(yy[:len(u)] - y), "multisine_p2_all": rm(yy[len(u):] - y),
           "sinesweep_all": rm(yw - ysw), "sinesweep_skip2000": rm(yw[SKIP:] - ysw[SKIP:]), "sinesweep_first2000": rm(yw[:SKIP] - ysw[:SKIP]),
           "n_lag_encoder_zero_history": max(int(mdl.na), int(mdl.nb)),
           "check_result_json": {"multisine_rmse": r.get("multisine_rmse"), "sinesweep_rmse": r.get("sinesweep_rmse")}}
    (run / "eval_lit_full.json").write_text(json.dumps(out, indent=1))
    print(run.relative_to(ROOT), {k: (round(v * 1e6, 4) if isinstance(v, float) else v) for k, v in out.items()}, flush=True)


def loop_stats(data, cond):
    """標本値の接続の代数ループ（割線法）の収束：seed × 70 条件の行の反復の回数・残差・許容に入らなかった標本・失敗."""
    rows = []
    for f in sorted((ROOT / "runs_e67/_closed" / data / cond).glob("s*/e58_closed.json")):
        j = json.loads(f.read_text())
        rows += j.get("rows", [])
    if not rows:
        return None
    g = lambda k: [r[k] for r in rows if isinstance(r.get(k), (int, float)) and math.isfinite(r[k])]   # noqa: E731
    return {"n_rows": len(rows), "iter_mean_median": statistics.median(g("iter_mean")), "iter_mean_max": max(g("iter_mean")),
            "iter_max": max(g("iter_max")), "resid_max_over_us": max(g("resid_max")), "n_loose_total": int(sum(g("n_loose"))),
            "n_iter_fail": sum(bool(r.get("iter_fail")) for r in rows), "n_diverged": sum(bool(r.get("diverged")) for r in rows)}


def full_points(cdir):
    out = {k: [] for k in ("multisine_p1_all", "multisine_p2_all", "sinesweep_all", "sinesweep_skip2000", "sinesweep_first2000")}
    for s in sorted(Path(cdir).glob("s[0-9]*"), key=lambda s: int(s.name[1:])):
        j = read_json(s / "eval_lit_full.json")
        if j:
            for k in out:
                out[k].append(j.get(k))
    return out


def read_json(p):
    try:
        return json.loads(Path(p).read_text())
    except Exception:                                                     # noqa: BLE001
        return None


def cmd_table():
    """runs_e67/_final/bw_subnet_ft_tables.md・.json：1 周期の開ループ（文献の手順・全点）と標本値の接続の閉ループ，代数ループの収束."""
    import e67_final_tables as T
    PR = T.pairs()
    sel = read_json(BASE / "sel_subnet_ft_bw.json") or {}
    ent = [("RemaNet", "後", PR[(DATA, "rema_sq_e001")][2]), ("SUBNET（直達なし）", "後", PR[(DATA, "subnet")][2])]
    if sel.get("report_cond"):
        f = ROOT / "runs_e67" / DATA / sel["report_cond"]
        ent += [("SUBNET（直達あり）", "前", f.parent / f.name[:-len("_lbfgs")]), ("SUBNET（直達あり）", "後", f)]
    L = ["# Bouc–Wen のベンチマーク（1 周期）：SUBNET の直達あり（自動生成：scripts/e67_subnet_ft_bw.py table）", "",
         f"選び方：{sel.get('rule', KEY)}（Adam の run の検証誤差）の 10 本（seed 100〜109）の中央値。選んだ設定 {sel.get('chosen')}，"
         f"中央値 {(sel.get('chosen_median10') or float('nan')) * 1e6:.4g} µm。1 段目の最良 {sel.get('stage1_best')}，延長 {sel.get('extension')}，上位 5 {sel.get('top5')}。",
         "", "値は seed 0〜9 の中央値（最小〜最大）。開ループは µm（文献の手順：multisine は 2 周期目，sinesweep は先頭 2000 点を除く。全点：静止から回した"
         "multisine の 1 周期目と sinesweep の全点）。閉ループは構造の変位の誤差 / 正解の RMS [%]（標本値の接続。SUBNET はポートの形をもたない）。",
         "", "| モデル | 段 | seed | multisine [µm] | sinesweep [µm] | multisine 1 周期目 全点 | sinesweep 全点 | 強制 標本 | 荷重と除荷 標本 | 硬い構造 標本 | 発散 | 置き場 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    J = {"selection": sel, "rows": []}
    for lab, stage, cdir in ent:
        n, ms, sw = T.lit(cdir)
        fp = full_points(cdir)
        c = T.closed(DATA, cdir.name) or {}
        lp = loop_stats(DATA, cdir.name)
        J["rows"].append({"model": lab, "stage": stage, "dir": str(cdir.relative_to(ROOT)), "n": n, "multisine": ms, "sinesweep": sw,
                          "full": fp, "closed": c, "loop": lp})
        L.append(f"| {lab} | {stage} | {n} | {T.mm(ms, 1e6)} | {T.mm(sw, 1e6)} | {T.mm(fp['multisine_p1_all'], 1e6)} | {T.mm(fp['sinesweep_all'], 1e6)} | "
                 f"{c.get('forced_s', '–')} | {c.get('pulse_s', '–')} | {c.get('k3_s', '–')} | {c.get('bad', '–')} | {cdir.relative_to(ROOT)} |")
    L += ["", "## 標本値の接続の代数ループ（割線法，許容 1e−10 σ_u，最大 50 回）", "",
          "| モデル | 段 | 行 | 標本あたりの反復（行の平均の中央値・最大） | 反復の最大 | 残差の最大 / σ_u | 残差 > 1e−6 σ_u の標本 | 反復の失敗 | 発散 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in J["rows"]:
        lp = r["loop"]
        if lp:
            L.append(f"| {r['model']} | {r['stage']} | {lp['n_rows']} | {lp['iter_mean_median']:.3g}・{lp['iter_mean_max']:.3g} | {lp['iter_max']:.0f} | "
                     f"{lp['resid_max_over_us']:.2g} | {lp['n_loose_total']} | {lp['n_iter_fail']} | {lp['n_diverged']} |")
    (ROOT / "runs_e67/_final/bw_subnet_ft_tables.md").write_text("\n".join(L) + "\n")
    (ROOT / "runs_e67/_final/bw_subnet_ft_tables.json").write_text(json.dumps(J, indent=1, ensure_ascii=False, default=str))
    print("\n".join(L))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "table":
        cmd_table(); sys.exit(0)
    if cmd == "driver":
        cmd_driver()
    elif cmd == "status":
        cmd_status()
    elif cmd == "peek":
        cmd_peek()
    elif cmd == "check":
        cmd_check(sys.argv[2])
    elif cmd == "lit":
        cmd_lit(sys.argv[2])
    else:
        raise SystemExit(f"知らないコマンド {cmd}")
