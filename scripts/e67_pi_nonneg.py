#!/usr/bin/env python3
"""E67：重みを非負にした PI 型（pinn）を，E67 と同じ手順で学習・選択・評価する.

型（oscsysid/opnn.py の nonneg=True。重み w = softplus(w_raw) ≥ 0，蓄積関数 S = Σ w z²/2）
  Bouc–Wen 系（pi_osc）：RemaNet と同じ中核（conservative "dg"，dg_iters 2，energy_fix，経路の平均の力）。z は [−r, r] に切ってから更新する。
    定理 1 と同じ収支 ΔK + ΔV + ΔS ≤ 0 が成り立つ（入力の半刻みを除く）。今の PI（Verlet，重みが自由）はそのまま残す
  MR（pi_port）：速度の中心は物理の 0（vzero）に固定。s(y − F0)Δq ≥ r(ΔS + Δ½kq²)（c = softplus ≥ 0）
探索（全モデルと同じ規則）：規模 n_ops 8/16/32/64 × 学習率 3 段 × 項目（経路の刻みの数 n_path 1・2）の 24 通り＋端の延長 1 段
  → seed 100〜102 の中央値の上位 5 設定 → seed 100〜109 の中央値が最小の設定 → 報告用の seed（Bouc–Wen 0〜9，MR 0〜29）
  選ぶ値：Bouc–Wen は best_val_rmse，MR は val_rmse（検証の区間 [1600, 2000)。11-29 夜の MR の選び直しと同じ）
  Bouc–Wen の 1 段目は seed 100〜109 を同じ GPU の群でまとめて回す（絞り込みの 7 本を先回り。選ぶ規則は変わらない）
Bouc–Wen の報告のあと：仕上げ（全長の L-BFGS 30 巡，許容値 0，scripts/e67_lbfgs_pilot.py），1 周期は文献の手順（eval_lit.py），
  閉ループ（e58_eval_closed.py・e58_eval_closed_port.py），記憶の系は静止（e58_eval_rest.py）とサンプルでの接続（check_memory_baselines.py）。
  どれも仕上げの前と後
MR の報告のあと：閉ループ（mr_closed_loop.py，168 配置，seed 0〜9），残る力（e55_small_hold.py mr，seed 0〜9），周期入力の仕事（cyclework_reeval.py mr112）

置き場：runs_e67/<データ>/pi_osc_nonneg-True_…（Bouc–Wen），runs_e67/mrdamper/pi_port_nonneg-True_…_vzero_lr…_E67v[s]（MR），
  記録と待ち行列は runs_e67/_pi_nonneg/（q：jobs/<札>__<名前>.sh，bodies/<名前>.sh，lock，done，logs）
走らせ役：jobs/E67_pinn_worker.sh（名前の頭 g_ は GPU，c_ は CPU）

  python scripts/e67_pi_nonneg.py show                # 格子と置き場の名前を出す（何も積まない）
  python scripts/e67_pi_nonneg.py driver [--only bw|mr]   # 1 本（期限 60 時間。最後に必ず ALLDONE を置く）
  python scripts/e67_pi_nonneg.py status
  python scripts/e67_pi_nonneg.py table               # runs_e67/_final/pi_nonneg_tables.md／.json
"""
from __future__ import annotations

import copy
import json
import math
import statistics
import sys
import threading
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT))
import make_e66_jobs as MJ  # noqa: E402
from make_e66_jobs import I, PY  # noqa: E402
import e67_plan as P  # noqa: E402

BASE = ROOT / "runs_e67/_pi_nonneg"
Q = BASE / "q"
QREL = "runs_e67/_pi_nonneg/q"
DEADLINE_H = 60
SEEDS1, SEEDS_N, SEEDS10 = P.SEEDS1, P.SEEDS_N, P.SEEDS10
REPORT_MR = list(range(30))
REPORT_BW = list(range(10))
CLOSED_SEEDS = list(range(10))
BW_DATA = ["boucwen_v1_1p", "boucwen_mem_v1"]
LIT = "boucwen_v1_1p"
ENV_CPU = ("cd ${REMANET_ROOT:-.} || exit 1\n"
           "export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OSC_THREADS=1 TQDM_DISABLE=1 CUDA_VISIBLE_DEVICES=\n")
PP_SCIPY = "export PYTHONPATH=$SCIPY_PYTHONPATH\n"

# ---- 型（今の PI の表の項目を写して，基本の引数と項目だけ替える） ------------------------------------------------
BW_KW = {"nonneg": True, "conservative": "dg", "dg_iters": 2, "energy_fix": True, "input_interp": "quadratic"}
M_BW = copy.deepcopy(MJ.BYKEY["pi"])
M_BW.update(key="pinn", name="PI 型（重み非負）", base=BW_KW, cur=(1, 1, 0),
            why="今の PI 型（pi）と同じ規模と項目（経路の分割 n_path）。重みを非負にし，中核を RemaNet と同じ dg＋energy_fix にした")
M_MR = copy.deepcopy(MJ.BYKEY["pi_mr"])
M_MR.update(key="pinn_mr", name="PI 型（重み非負）", base={"nonneg": True}, item_name="経路の分割 n_path",
            items=[I("1", {}), I("2", {"n_path": 2})], cur=(1, 1, 0), vel="zero",
            why="速度の中心は物理の 0 に固定（保証の条件）。項目は速度の中心の代わりに経路の分割の数（24 通りを保つ）")
# GPU の群の 100 エポックの時間の目安 [h]（家族の est の倍率）。dg の中核は Verlet より重い（11-29 夜の計測で決める。既定は今の PI の 2 倍）
P.GPU100["pinn"] = 2.0 * P.GPU100["pi"]
FIN_HOURS = {"boucwen_v1_1p": 20.0, "boucwen_mem_v1": 28.0}       # 仕上げの時間の目安（今の PI は 7・10 時間。dg は重い）


def log(*a):
    print(time.strftime("%m-%d %H:%M:%S"), *a, flush=True)


def read(rd):
    try:
        return json.loads((ROOT / rd / "result.json").read_text())
    except (OSError, ValueError):
        return None


# ---- 待ち行列 -------------------------------------------------------------------------------------------------
def put(prio, name, body, timeout):
    """jobs/<札>__<名前>.sh（timeout で bodies/<名前>.sh を呼ぶだけ）。積んであれば札だけ上げる."""
    for d in ("jobs", "bodies", "lock", "done", "logs"):
        (Q / d).mkdir(parents=True, exist_ok=True)
    have = list((Q / "jobs").glob(f"*__{name}.sh"))
    if have:
        if int(have[0].name.split("__", 1)[0]) > prio:
            have[0].rename(Q / "jobs" / f"{prio:03d}__{name}.sh")
        return name
    (Q / "bodies" / f"{name}.sh").write_text("#!/bin/bash\nset -u\n" + body)
    tmp = Q / f".tmp_{name}.sh"
    tmp.write_text(f"#!/bin/bash\nexec timeout {int(timeout)} bash {QREL}/bodies/{name}.sh\n")
    tmp.rename(Q / "jobs" / f"{prio:03d}__{name}.sh")
    return name


def wait(names, t_end, what=""):
    names = list(names)
    while time.time() < t_end:
        if all((Q / "done" / n).exists() for n in names):
            bad = [n for n in names if (Q / "done" / n).read_text().strip() != "0"]
            if bad:
                log(what, "終了コードが 0 でないジョブ", len(bad), bad[:5])
            return True
        time.sleep(60)
    log(what, "期限切れ：残り", sum(not (Q / "done" / n).exists() for n in names))
    return False


def jname(prefix, jid):
    return (prefix + jid).replace("/", "_").replace("'", "").replace(" ", "")


# ---- MR ---------------------------------------------------------------------------------------------------------
def mr_dir(idx, seed, report):
    c = P.cfg_of(M_MR, idx)[3]
    return P.dir_report(M_MR, "mrdamper", "v", c, seed) if report else P.dir_search(M_MR, "mrdamper", "v", c, seed)


def mr_value(idx, seed, report=False, key="val_rmse"):
    r = read(mr_dir(idx, seed, report))
    if r is None or "failed" in r:
        return math.inf, ("result.json がない" if r is None else str(r["failed"]))
    v = r.get(key)
    if v is None or not math.isfinite(float(v)):
        return math.inf, f"{key} = {v}"
    return float(v), None


def mr_collect(idxs, seeds, key="val_rmse"):
    rows = []
    for idx in idxs:
        c = P.cfg_of(M_MR, idx)[3]
        vals, fails, np_ = [], [], None
        for s in seeds:
            v, why = mr_value(idx, s, False, key)
            vals.append(v)
            if why:
                fails.append(f"s{s}: {why}")
            r = read(mr_dir(idx, s, False))
            if r and np_ is None:
                np_ = r.get("n_params_model", r.get("n_params"))
        rows.append({"idx": list(idx), "cond": c["cond"], "vals": vals, "median": statistics.median(vals), "fails": fails, "n_params_model": np_})
    return rows


def narrow10(rows):
    for r in rows:
        f_ = [v for v in r["vals"] if math.isfinite(v)]
        r["n_fail"] = len(r["vals"]) - len(f_)
        r["median3"] = statistics.median(r["vals"][:len(SEEDS1)])
        r["median"] = statistics.median(f_) if f_ and 2 * r["n_fail"] < len(r["vals"]) else math.inf
    return rows


def best(rows, m):
    ok = [r for r in rows if math.isfinite(r["median"])]
    return min(ok, key=lambda r: P.rank_key(r, m["cur"])) if ok else None


def mr_train(prio, idx, seed, report):
    rd = mr_dir(idx, seed, report)
    if read(rd) is not None:
        return None
    u = P.mr_unit("pn", M_MR, "v", idx, seed, report)
    c = P.cfg_of(M_MR, idx)[3]
    name = jname("c_mr_", f"{'r' if report else 's'}__{c['cond']}__s{seed}")
    return put(prio, name, u["body"], max(u["timeout"], 6 * 3600))


def mr_eval_jobs(cond, tag, key_hold, prio, closed=True):
    od, oy, oh = f"runs_e67/_mr_closed/{tag}", f"runs_e67/_mr_cyc/{tag}", "runs_e67/_mr_hold"
    jobs = []
    for s in CLOSED_SEEDS:
        if closed:
            jobs.append(put(prio, f"c_mrclosed_{tag}__s{s}", ENV_CPU + PP_SCIPY +
                            f"[ -f {od}/res_gru_s{s}.json ] || nice -n 10 {PY} scripts/mr_closed_loop.py --model gru --cond {cond} "
                            f"--roots runs_e67 --seed {s} --out {od}\n[ -f {od}/res_gru_s{s}.json ]\n", 3 * 3600))
        jobs.append(put(prio, f"c_mrhold_{tag}__s{s}", ENV_CPU + PP_SCIPY +
                        f"ls {oh}/small_mr_{cond}_s{s}.json >/dev/null 2>&1 || nice -n 10 {PY} scripts/e67_small_hold_pi.py mr --key {key_hold} "
                        f"--cond {cond} --seed {s} --roots runs_e67 --out {oh}\nls {oh}/small_mr_{cond}_s{s}.json\n", 4 * 3600))
    jobs.append(put(prio, f"c_mrcyc_{tag}", ENV_CPU + PP_SCIPY +
                    f"[ -f {oy}/mr112_00.json ] || nice -n 10 {PY} scripts/cyclework_reeval.py mr112 --only 0 --cond {cond} "
                    f"--roots runs_e67 --out {oy} -P 1\n[ -f {oy}/mr112_00.json ]\n", 12 * 3600))
    return jobs


def cur_pi_evals():
    """今の PI 型（試験誤差で選んだ原稿の設定。閉ループは runs_e67/_mr_closed/pi にある）の残る力と周期入力の仕事."""
    j = json.loads(sorted((ROOT / "runs_e67/_mr_closed/pi").glob("res_gru_s0.json"))[0].read_text())
    cond = Path(j["run"]).parent.name
    if (ROOT / "runs_e67/_mr_cyc/pi").exists() and not (ROOT / "runs_e67/_mr_cyc/pi/mr112_00.json").exists():
        log("runs_e67/_mr_cyc/pi が途中の状態で残っている（触らない）")
    return mr_eval_jobs(cond, "pi", "pi", 50, closed=False)


def mr_flow(t_end, res, lock):
    m = M_MR
    out = {"model": "pinn_mr"}
    try:
        grid = P.grid_idx(m)
        cur_jobs = cur_pi_evals()                                   # 今の PI 型（原稿の設定）の残る力と周期入力の仕事（隣に並べるため）
        names = [mr_train(20, i, s, False) for i in grid for s in SEEDS1]
        wait([n for n in names if n], t_end, "MR 1 段目")
        rows1 = mr_collect(grid, SEEDS1)
        b1 = best(rows1, m)
        ext = [list(i) for i in P.ext_configs(b1, m)] if b1 else []
        out.update(stage1_best=b1["cond"] if b1 else None, extension=[P.cfg_of(m, i)[3]["cond"] for i in ext])
        pre = sorted([r for r in rows1 if math.isfinite(r["median"])], key=lambda r: P.rank_key(r, m["cur"]))[:2]
        for r in pre:                                               # 先回り：1 段目の上位 2 の報告用
            for s in REPORT_MR:
                mr_train(60, r["idx"], s, True)
        names = [mr_train(25, i, s, False) for i in ext for s in SEEDS10]
        wait([n for n in names if n and int(n.rsplit("__s", 1)[1]) in SEEDS1], t_end, "MR 延長")
        rows1e = rows1 + mr_collect(ext, SEEDS1)
        top = sorted([r for r in rows1e if math.isfinite(r["median"])], key=lambda r: P.rank_key(r, m["cur"]))[:P.N_TOP]
        out["top5"] = [r["cond"] for r in top]
        out["stage1"] = rows1e
        names = [mr_train(25, r["idx"], s, False) for r in top for s in SEEDS10]
        wait([n for n in names if n], t_end, "MR 絞り込み")
        rows10 = narrow10(mr_collect([r["idx"] for r in top], SEEDS10))
        ch = best(rows10, m)
        out["narrow"] = rows10
        if ch is None:
            out["error"] = "選べる設定がない"
            return
        out.update(chosen=ch["cond"], chosen_idx=ch["idx"], chosen_median10=ch["median"], n_params_model=ch["n_params_model"])
        names = [mr_train(15, ch["idx"], s, True) for s in REPORT_MR]
        wait([n for n in names if n], t_end, "MR 報告用")
        st = {}
        for key in ("test_rmse", "val_rmse"):
            vals, fails = [], []
            for s in REPORT_MR:
                v, why = mr_value(ch["idx"], s, True, key)
                (fails.append(s) if why else vals.append(v))
            st[key] = {"n": len(vals), "fails": fails, "vals": vals}
            if vals:
                st[key].update(median=statistics.median(vals), min=min(vals), max=max(vals))
        out["report"] = st
        cond = Path(mr_dir(ch["idx"], 0, True)).parent.name
        out["report_cond"] = cond
        jobs = mr_eval_jobs(cond, "pinn", "pinn", 10)
        wait(jobs + cur_jobs, t_end, "MR 評価")
        out["evals_done"] = True
    except Exception as e:                                          # noqa: BLE001
        traceback.print_exc()
        out["error"] = f"{type(e).__name__}: {e}"
    finally:
        with lock:
            res["mr"] = out
            (BASE / "pinn_state.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))
        log("MR 済み", out.get("chosen"), out.get("error", ""))


# ---- Bouc–Wen -----------------------------------------------------------------------------------------------------
def bw_group(prio, data, size, item, lrs, seeds, tag):
    u = P.bw_gpu_cont_unit(tag, M_BW, data, size, [item], lrs, seeds, None, first=True)
    if all(read(r) is not None for r in u["runs"]):
        return None
    return put(prio, jname("g_", u["jid"]), u["body"], max(u["timeout"], 36 * 3600))


def bw_dirs(data, idx):
    c = P.cfg_of(M_BW, idx)[3]
    return [ROOT / P.dir_report(M_BW, data, None, c, s) for s in REPORT_BW]


def fin_dir(x):
    return x.parent.parent / (x.parent.name + "_lbfgs") / x.name


def fin_body(run, data, jid):
    import argparse
    import e67_finish_feed as F
    a = argparse.Namespace(rounds=30, max_iter=20, tol_grad=0.0, tol_change=0.0, snap_round=20)
    txt = F.job_text({"runner": "train"}, run.relative_to(ROOT), "cfs", True, FIN_HOURS[data], a, jid)
    return txt.replace("scripts/e67_finish_feed.py が積んだ", "scripts/e67_pi_nonneg.py が積んだ")


def eval_bodies(run, data, jtag):
    """(名前, 本体, 時間切れ [s]) の列：閉ループ（標本値とポート），記憶の系は静止とサンプルでの接続."""
    import e67_closed_jobs as CJ
    import e67_ablation_jobs as AJ
    out = []
    od = ROOT / "runs_e67/_closed" / data / run.parent.name / run.name
    if not ((od / "e58_closed.json").exists() and (od / "e58_closed_port.json").exists()):
        out.append((f"c_closed_{jtag}", CJ.job_text(run, jtag, 1.6), 8 * 3600))
    if data == "boucwen_mem_v1":
        if not (ROOT / "runs_e67/_rest" / data / run.parent.name / run.name / "e58_rest.json").exists():
            out.append((f"c_rest_{jtag}", AJ.rest_text(run, jtag), 6 * 3600))
        if not (ROOT / AJ.MEMCONN / "runs" / run.parent.name / f"{run.name}.json").exists():
            out.append((f"c_conn_{jtag}", AJ.memconn_text(run, jtag), 6 * 3600))
    return out


def bw_flow(data, t_end, res, lock):
    m = M_BW
    out = {"model": "pinn", "data": data}
    dk = "1p" if data == LIT else "mem"
    try:
        grid = P.grid_idx(m)
        # 1 段目：(規模，項目) ごとに学習率 3 × seed 10 の群（seed 103〜109 は絞り込みの先回り）
        names = [bw_group(30, data, size, item, m["lrs"], SEEDS10, f"pn1{dk}") for size in m["sizes"] for item in m["items"]]
        wait([n for n in names if n], t_end, f"{data} 1 段目")
        rows1 = P.collect(m, data, None, grid, "sel")
        b1 = P.choose(rows1, m)
        ext = [list(i) for i in P.ext_configs(b1, m)] if b1 else []
        out.update(stage1_best=b1["cond"] if b1 else None, extension=[P.cfg_of(m, i)[3]["cond"] for i in ext])
        names = []
        for i in ext:
            size, lr, item, c = P.cfg_of(m, i)
            names.append(bw_group(20, data, size, item, [lr], SEEDS10, f"pnx{dk}"))
        wait([n for n in names if n], t_end, f"{data} 延長")
        top = P.top_cands(m, data, None, grid + ext)
        out["stage1"] = [P.strip(r) for r in P.collect(m, data, None, grid + ext, "sel")]
        out["top5"] = [r["cond"] for r in top]
        rows10 = P.collect10(m, data, None, [r["idx"] for r in top])
        out["narrow"] = [P.strip(r) for r in rows10]
        ch = P.choose(rows10, m)
        if ch is None:
            out["error"] = "選べる設定がない"
            return
        out.update(chosen=ch["cond"], chosen_idx=ch["idx"], chosen_median10=ch["median"], n_params_model=ch["n_params_model"])
        u = P.bw_report_units(m, data, ch["idx"])[0]
        if not all(read(r) is not None for r in u["runs"]):
            wait([put(10, jname("g_", u["jid"]), u["body"], max(u["timeout"], 36 * 3600))], t_end, f"{data} 報告用")
        dirs = bw_dirs(data, ch["idx"])
        out["report_dirs"] = [str(d.relative_to(ROOT)) for d in dirs]
        # 仕上げ（CPU）と，仕上げの前の評価（CPU）
        names = []
        for s, x in zip(REPORT_BW, dirs):
            if read(x) is None or "failed" in (read(x) or {}):
                continue
            if not (fin_dir(x) / "pilot.json").exists():
                jid = f"pinn_fin_{dk}_s{s}"
                names.append(put(5, f"c_{jid}", fin_body(x, data, jid), int(FIN_HOURS[data] * 3600 * 2)))
            for n, b, to in eval_bodies(x, data, f"{dk}_pre_s{s}"):
                put(12, n, b, to)
        wait([n for n in names if n], t_end, f"{data} 仕上げ")
        ev = []
        for s, x in zip(REPORT_BW, dirs):
            f = fin_dir(x)
            if not ((f / "pilot.json").exists() and (f / "result.json").exists()):
                continue
            if data == LIT and not (f / "eval_lit.json").exists():
                ev.append(put(8, f"c_lit_{dk}_post_s{s}", ENV_CPU + f"nice -n 10 {PY} scripts/eval_lit.py '{f.relative_to(ROOT)}' -P 1\n"
                              f"[ -f {f.relative_to(ROOT)}/eval_lit.json ]\n", 4 * 3600))
            for n, b, to in eval_bodies(f, data, f"{dk}_post_s{s}"):
                ev.append(put(8, n, b, to))
        ev += [n for s, x in zip(REPORT_BW, dirs) for n, *_ in eval_bodies(x, data, f"{dk}_pre_s{s}")]
        wait(ev, t_end, f"{data} 評価")
        out["evals_done"] = True
    except Exception as e:                                          # noqa: BLE001
        traceback.print_exc()
        out["error"] = f"{type(e).__name__}: {e}"
    finally:
        with lock:
            res[data] = out
            (BASE / "pinn_state.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))
        log(data, "済み", out.get("chosen"), out.get("error", ""))


# ---- コマンド -------------------------------------------------------------------------------------------------------
def cmd_show():
    for m, datas in ((M_BW, BW_DATA), (M_MR, ["mrdamper"])):
        print(f"== {m['key']}（{m['name']}）")
        for idx in P.grid_idx(m)[:4] + [[-1, 1, 0], [4, 1, 1], [1, -1, 0], [1, 3, 1]]:
            c = P.cfg_of(m, idx)[3]
            for d in datas:
                print(" ", idx, c["cond"], "→", P.dir_search(m, d, "v" if d == "mrdamper" else None, c, 100))
    size, lr, item, c = P.cfg_of(M_BW, [1, 1, 1])
    u = P.bw_gpu_cont_unit("pn1mem", M_BW, "boucwen_mem_v1", size, [item], M_BW["lrs"], SEEDS10, None, first=True)
    print("\n例（GPU の群）：", u["jid"], u["timeout"], "\n" + u["body"])
    u = P.mr_unit("pn", M_MR, "v", [1, 1, 1], 100)
    print("例（MR）：", u["jid"], "\n" + u["body"])


def cmd_driver(only=None):
    t_end = time.time() + DEADLINE_H * 3600
    BASE.mkdir(parents=True, exist_ok=True)
    res, lock = {}, threading.Lock()
    th = []
    if only in (None, "mr"):
        th.append(threading.Thread(target=mr_flow, args=(t_end, res, lock)))
    if only in (None, "bw"):
        th += [threading.Thread(target=bw_flow, args=(d, t_end, res, lock)) for d in BW_DATA]
    try:
        for t in th:
            t.start(); time.sleep(5)
        for t in th:
            t.join()
        log("全部済み")
    finally:
        Q.mkdir(parents=True, exist_ok=True)
        (Q / "ALLDONE").write_text(time.strftime("%m-%d %H:%M:%S\n"))
        log("ALLDONE を置いた")


def cmd_status():
    jobs = sorted(p.stem.split("__", 1)[1] for p in (Q / "jobs").glob("*.sh"))
    done = {p.name: p.read_text().strip() for p in (Q / "done").glob("*")}
    lock = {p.name for p in (Q / "lock").glob("*")}
    run = [j for j in jobs if j in lock and j not in done]
    bad = {j: v for j, v in done.items() if v != "0"}
    for pre in ("g_", "c_"):
        js = [j for j in jobs if j.startswith(pre)]
        print(f"{pre}：積んだ {len(js)}，済み {sum(j in done for j in js)}，実行中 {sum(j in run for j in js)}")
    print(f"失敗 {len(bad)}")
    for j, v in sorted(bad.items()):
        print("  失敗", j, v)
    print("ALLDONE" if (Q / "ALLDONE").exists() else "（ALLDONE なし）")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "driver":
        cmd_driver(sys.argv[3] if len(sys.argv) > 3 and sys.argv[2] == "--only" else None)
    elif cmd == "table":
        import e67_pi_nonneg_table as T
        T.main()
    else:
        {"show": cmd_show, "status": cmd_status}[cmd]()
