#!/usr/bin/env python3
"""E67：MR ダンパの全 13 モデル（形 v）の設定を，検証の区間 [1600, 2000) の誤差（result.json の val_rmse）で選び直す
（検証区間によるモデル選択へ統一）.

規則は e67_plan の E67 の規則と同じで，選ぶ値だけを val_rmse に替える：
  1 段目：24 設定 × seed 100〜102 の中央値で順位 → 最良が格子の端なら，その向きに 1 段だけ延長（e67_plan.ext_configs，検証誤差で判定）
  → 24＋延長の上位 5 設定に seed 103〜109 を足す（ない分だけ学習）→ 10 本の中央値（失敗は除く，半分以上が失敗なら ∞）が最小の設定。
  同点の決め方は e67_plan.rank_key。SUBNET は L-BFGS を掛けた run（<探索の置き場>_lbfgs，scripts/e67_lbfgs_subnet_mr.py）の val_rmse。
選んだ設定が今の最終の設定（テスト誤差で選んだもの）と違えば，報告用の seed 0〜29 を学習する（上位 5 の報告用も先回りで回す）。
評価：閉ループ（scripts/mr_closed_loop.py，168 配置，seed 0〜9）と周期入力の負の仕事（scripts/cyclework_reeval.py mr112）。
置き場は runs_e67/_mr_closed/<名前>_val，runs_e67/_mr_cyc/<名前>_val（設定が変わらないモデルは今の結果をそのまま使う。ssnn は両方を新しく回す）.

待ち行列は runs_e67/_mr_valsel/q（jobs/E67_subnet_mr_worker.sh に置き場を渡して使う）.
  python scripts/e67_mr_valsel.py plan       # 今ある run だけで選び直しを試算（何も積まない）
  python scripts/e67_mr_valsel.py driver     # 1 本（期限 20 時間。最後に必ず ALLDONE を置く）
  python scripts/e67_mr_valsel.py status
"""
from __future__ import annotations

import os  # noqa: E401
import json
import math
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT))
import e67_plan as P  # noqa: E402

BASE = ROOT / "runs_e67/_mr_valsel"
Q = BASE / "q"
DSI = os.environ.get("DEEPSI_PYTHON", "python")
MAIN_PY = os.environ.get("REMANET_PYTHON", "python")
DDM_PY = os.environ.get("DDM_PYTHON", "python")
DEADLINE_H = 20
SEEDS1, SEEDS_N, SEEDS10 = P.SEEDS1, P.SEEDS_N, P.SEEDS10
REPORT = list(range(30))
CLOSED_SEEDS = list(range(10))
# (組の鍵, 名前（_mr_closed の下のフォルダ）, mr_closed_loop の鍵, cyclework の --only（None は回さない）, Python)
#   e67_mr_closed_jobs.TARGETS と同じ。ssnn は今回足す（mr_closed_loop の鍵 ssnn，周期入力は torch の汎用の番号 0）
# 先回りで報告用を回す上位の数（1 本の学習の時間で決める：重い pH NN は 1 段目の最良だけ）
SPEC_K = {"phnn_dg_mr": 1, "phnn_mr": 1, "rema_mr_sq_e001": 2, "ddm": 2, "preisach_mr": 2, "ren_p_mr": 2, "narx_mr": 2}
HEAVY = {"phnn_dg_mr", "phnn_mr"}
MODELS = [("rema_mr_sq_e001", "remanet", "proposed", 0, MAIN_PY),
          ("dmlp", "dmlp", "dmlp", 0, MAIN_PY),
          ("phnn_dg_mr", "phnn_dg", "phnn_dg", 0, MAIN_PY),
          ("phnn_mr", "phnn_rk4", "phnn_rk4", 0, MAIN_PY),
          ("ddm", "ddm", "ddm", 0, DDM_PY),
          ("ren_p_mr", "ren", "ren", 0, MAIN_PY),
          ("pi_mr", "pi", "gru", None, MAIN_PY),
          ("preisach_mr", "preisach", "gru", None, MAIN_PY),
          ("subnet_mr", "subnet", "subnet20k", 3, DSI),
          ("ssnn_mr", "ssnn", "ssnn", 0, MAIN_PY),
          ("gru_mr", "gru", "gru", 0, MAIN_PY),
          ("lstm_mr", "lstm", "lstm", 0, MAIN_PY),
          ("narx_mr", "narx", "gru", None, MAIN_PY)]
ENV = ("cd ${REMANET_ROOT:-.} || exit 1\n"
       "export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OSC_THREADS=1 TQDM_DISABLE=1 CUDA_VISIBLE_DEVICES=\n")


def log(*a):
    print(time.strftime("%m-%d %H:%M:%S"), *a, flush=True)


def pair(pk):
    return f"mrdamper|{pk}|v"


def fin(rd):
    rd = Path(rd)
    return rd.parent.parent / (rd.parent.name + "_lbfgs") / rd.name


def read(p):
    try:
        return json.loads((Path(p) / "result.json").read_text())
    except Exception:
        return None


def rdir(m, idx, seed, report):
    c = P.cfg_of(m, idx)[3]
    rd = ROOT / (P.dir_report(m, "mrdamper", "v", c, seed) if report else P.dir_search(m, "mrdamper", "v", c, seed))
    return fin(rd) if m["runner"] == "subnet" else rd


def value(m, idx, seed, report=False, key="val_rmse"):
    r = read(rdir(m, idx, seed, report))
    if r is None or "failed" in r:
        return math.inf, ("result.json がない" if r is None else str(r["failed"]))
    v = r.get(key)
    if v is None or not math.isfinite(float(v)):
        return math.inf, f"{key} = {v}"
    return float(v), None


def collect(m, idxs, seeds, key="val_rmse"):
    rows = []
    for idx in idxs:
        size, lr, item, c = P.cfg_of(m, idx)
        vals, fails, np_ = [], [], None
        for s in seeds:
            v, why = value(m, idx, s, False, key)
            vals.append(v)
            if why:
                fails.append(f"s{s}: {why}")
            r = read(rdir(m, idx, s, False))
            if r and np_ is None:
                np_ = r.get("n_params_model", r.get("n_params"))
        rows.append({"idx": list(idx), "cond": c["cond"], "vals": vals, "median": statistics.median(vals), "fails": fails, "n_params_model": np_})
    return rows


def narrow(rows):
    for r in rows:
        f_ = [v for v in r["vals"] if math.isfinite(v)]
        r["n_fail"] = len(r["vals"]) - len(f_)
        r["median3"] = statistics.median(r["vals"][:len(SEEDS1)])
        r["median"] = statistics.median(f_) if f_ and 2 * r["n_fail"] < len(r["vals"]) else math.inf
    return rows


def best(rows, m):
    ok = [r for r in rows if math.isfinite(r["median"])]
    return min(ok, key=lambda r: P.rank_key(r, m["cur"])) if ok else None


def missing(m, idx, seeds, report=False):
    return [s for s in seeds if read(rdir(m, idx, s, report)) is None]


def current_choice(pk):
    S = json.loads((ROOT / "runs_e67/e67_selection.json").read_text())[pair(pk)]
    return S["chosen"]["cond"], list(S["chosen"]["idx"])


def report_stats(m, idx, key="test_rmse"):
    vals, fails = [], []
    for s in REPORT:
        v, why = value(m, idx, s, True, key)
        (fails.append(s) if why else vals.append(v))
    out = {"n": len(vals), "fails": fails}
    if vals:
        out.update(median=statistics.median(vals), min=min(vals), max=max(vals))
    return out


# ---- 待ち行列 -------------------------------------------------------------------------------------------------
def put(prio, name, body):
    for d in ("jobs", "lock", "done", "logs"):
        (Q / d).mkdir(parents=True, exist_ok=True)
    have = list((Q / "jobs").glob(f"*__{name}.sh"))
    if have:
        if int(have[0].name.split("__", 1)[0]) > prio:
            have[0].rename(Q / "jobs" / f"{prio:02d}__{name}.sh")
    else:
        tmp = Q / f".tmp_{name}.sh"
        tmp.write_text("#!/bin/bash\nset -u\n" + body)
        tmp.rename(Q / "jobs" / f"{prio:02d}__{name}.sh")
    return name


def train_job(prio, pk, m, idx, seed, report):
    """学習の 1 本（なければ）。SUBNET は deepSI の学習 → L-BFGS の仕上げ（e67_subnet_mr.py と同じ）."""
    c = P.cfg_of(m, idx)[3]
    role = "r" if report else "s"
    name = f"{role}_{pk}__{c['cond']}__s{seed}"
    if m["runner"] == "subnet":
        rd = P.dir_report(m, "mrdamper", "v", c, seed) if report else P.dir_search(m, "mrdamper", "v", c, seed)
        u = P.subnet_unit("e67vs", m, "mrdamper", "v", idx, seed, report)
        tr = [ln for ln in u["body"].splitlines() if "scripts/deepsi_subnet.py" in ln][0].strip()
        fd = fin(ROOT / rd).relative_to(ROOT)
        body = (ENV + "export PYTHONPATH=\n"
                f"[ -f {rd}/result.json ] || timeout 10800 nice -n 10 {tr}\n[ -f {rd}/result.json ] || {{ echo 'FAIL train'; exit 3; }}\n"
                f"[ -f {fd}/result.json ] || timeout 21600 nice -n 10 {DSI} scripts/e67_lbfgs_subnet_mr.py {rd}\n"
                f"[ -f {fd}/result.json ] || {{ echo 'FAIL finish'; exit 4; }}\n")
    else:
        u = P.mr_unit("e67vs", m, "v", idx, seed, report)
        b = u["body"]
        lines = b.splitlines()
        i = next(k for k, ln in enumerate(lines) if "scripts/mrdamper.py" in ln)
        lines[i] = f"timeout {max(u['timeout'], 7200)} nice -n 10 " + lines[i]
        body = ENV + "\n".join(lines) + "\n"
    return put(prio, name, body)


def wait(names, t_end):
    names = list(names)
    while time.time() < t_end:
        if all((Q / "done" / n).exists() for n in names):
            return True
        time.sleep(30)
    log("期限切れ：残り", sum(not (Q / "done" / n).exists() for n in names))
    return False


# ---- 選び直し（段ごと。積むものがあれば積んで待つ） --------------------------------------------------------------
def select(pk, t_end, apply=True, spec_report=True):
    m, d, f = P.pairs()[pair(pk)]
    grid = P.grid_idx(m)
    out = {"pair": pair(pk)}
    rows1 = collect(m, grid, SEEDS1)
    miss1 = [(i, s) for i in grid for s in missing(m, i, SEEDS1)]
    if miss1:
        out["missing_stage1"] = [f"{P.cfg_of(m, i)[3]['cond']} s{s}" for i, s in miss1]
        if apply:
            wait([train_job(10, pk, m, i, s, False) for i, s in miss1], t_end)
            rows1 = collect(m, grid, SEEDS1)
    b1 = best(rows1, m)
    ext = [list(i) for i in P.ext_configs(b1, m)] if b1 else []
    out.update(stage1_best=b1["cond"] if b1 else None, extension=[P.cfg_of(m, i)[3]["cond"] for i in ext])
    miss_e = [(i, s) for i in ext for s in missing(m, i, SEEDS1)]
    out["missing_ext"] = [f"{P.cfg_of(m, i)[3]['cond']} s{s}" for i, s in miss_e]
    hp = 8 if pk in HEAVY else 10                                   # 重いモデルを先に取らせる
    if apply:
        # 先回り：1 段目の上位（延長の前に分かる分）の報告用と，延長の seed 103〜109
        cur_cond, cur_idx = current_choice(pk)
        k = SPEC_K.get(pk, 5)
        pre = sorted([r for r in rows1 if math.isfinite(r["median"])], key=lambda r: P.rank_key(r, m["cur"]))[:k]
        for r in pre:
            if r["cond"] != cur_cond:
                for s in missing(m, r["idx"], REPORT, True):
                    train_job(hp + 30, pk, m, r["idx"], s, True)
        for i in ext:
            for s in missing(m, i, SEEDS_N):
                train_job(hp + 10, pk, m, i, s, False)
        if miss_e:
            wait([train_job(hp, pk, m, i, s, False) for i, s in miss_e], t_end)
    rows1e = rows1 + collect(m, ext, SEEDS1)
    top = sorted([r for r in rows1e if math.isfinite(r["median"])], key=lambda r: P.rank_key(r, m["cur"]))[:P.N_TOP]
    out["top5"] = [r["cond"] for r in top]
    out["stage1"] = [{k: r[k] for k in ("idx", "cond", "vals", "median", "fails")} for r in rows1e]
    miss_n = [(r["idx"], s) for r in top for s in missing(m, r["idx"], SEEDS10)]
    out["missing_narrow"] = len(miss_n)
    if apply:
        names = [train_job(hp + 10, pk, m, i, s, False) for i, s in miss_n]
        if spec_report:                                            # 先回り：上位の報告用（今の選択と違う設定だけ）
            cur_cond, cur_idx = current_choice(pk)
            for r in top[:SPEC_K.get(pk, 5)]:
                if r["cond"] != cur_cond:
                    for s in missing(m, r["idx"], REPORT, True):
                        train_job(hp + 30, pk, m, r["idx"], s, True)
        wait(names, t_end)
    rows10 = narrow(collect(m, [r["idx"] for r in top], SEEDS10))
    ch = best(rows10, m)
    out["narrow"] = [{k: r[k] for k in ("idx", "cond", "vals", "median", "n_fail", "median3")} for r in rows10]
    cur_cond, cur_idx = current_choice(pk)
    out.update(chosen=ch["cond"] if ch else None, chosen_idx=ch["idx"] if ch else None, chosen_median10=ch["median"] if ch else None,
               test_rule_choice=cur_cond, changed=(ch is not None and ch["cond"] != cur_cond))
    if ch:
        out["missing_report"] = len(missing(m, ch["idx"], REPORT, True))
    return out


def closed_jobs(pk, name, key, cyc, py, cond, tag, prio=6):
    od, oy = f"runs_e67/_mr_closed/{tag}", f"runs_e67/_mr_cyc/{tag}"
    pp = "export PYTHONPATH=\n" if py == DSI else "export PYTHONPATH=$SCIPY_PYTHONPATH\n"
    names = []
    for s in CLOSED_SEEDS:
        names.append(put(prio, f"closed_{tag}__s{s}", ENV + pp +
                         f"[ -f {od}/res_{key}_s{s}.json ] || timeout 7200 nice -n 10 {py} scripts/mr_closed_loop.py --model {key} --cond {cond} "
                         f"--roots runs_e67 --seed {s} --out {od}\n[ -f {od}/res_{key}_s{s}.json ]\n"))
    if cyc is not None:
        names.append(put(prio, f"cyc_{tag}", ENV + pp +
                         f"[ -f {oy}/mr112_{cyc:02d}.json ] || timeout 36000 nice -n 10 {py} scripts/cyclework_reeval.py mr112 --only {cyc} --cond {cond} "
                         f"--roots runs_e67 --out {oy}\n[ -f {oy}/mr112_{cyc:02d}.json ]\n"))
    return names


def report_cond(m, idx):
    c = P.cfg_of(m, idx)[3]
    rd = ROOT / P.dir_report(m, "mrdamper", "v", c, 0)
    return (fin(rd) if m["runner"] == "subnet" else rd).parent.name


def cmd_plan():
    out = {}
    for pk, *_ in MODELS:
        o = select(pk, 0, apply=False)
        out[pk] = o
        print(f"{pk}: 1 段目の最良 {o['stage1_best']}，延長 {o['extension']}（ない run {len(o['missing_ext'])}），"
              f"絞り込みでない run {o['missing_narrow']}，選択 {o['chosen']}（今 {o['test_rule_choice']}，変わる {o['changed']}），"
              f"報告用でない run {o.get('missing_report')}", flush=True)
    BASE.mkdir(parents=True, exist_ok=True)
    (BASE / "plan.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str))


def cmd_driver():
    import threading
    t_end = time.time() + DEADLINE_H * 3600
    BASE.mkdir(parents=True, exist_ok=True)
    res, lock = {}, threading.Lock()

    def one(pk, name, key, cyc, py):
        try:
            o = select(pk, t_end)
            m = P.pairs()[pair(pk)][0]
            if o["chosen_idx"] is None:
                o["error"] = "選べる設定がない"
            else:
                if o["changed"]:
                    wait([train_job(3 if pk in HEAVY else 5, pk, m, o["chosen_idx"], s, True) for s in REPORT], t_end)
                o["report_test"] = report_stats(m, o["chosen_idx"])
                o["report_val"] = report_stats(m, o["chosen_idx"], "val_rmse")
                cond = report_cond(m, o["chosen_idx"])
                o["report_cond"] = cond
                jobs = []
                if o["changed"] or name == "ssnn":
                    o["closed_tag"] = f"{name}_val"
                    jobs += closed_jobs(pk, name, key, cyc, py, cond, f"{name}_val")
                else:
                    o["closed_tag"] = "subnet_lbfgs" if name == "subnet" else name
                if name == "ssnn":                                 # テスト誤差で選んだ今の設定の ssnn も（補足資料用）
                    cur_cond, cur_idx = current_choice(pk)
                    jobs += closed_jobs(pk, name, key, cyc, py, report_cond(m, cur_idx), "ssnn", prio=7)
                if name == "subnet" and not o["changed"]:
                    pass
                wait(jobs, t_end)
        except Exception as e:
            import traceback
            traceback.print_exc()
            o = {"error": f"{type(e).__name__}: {e}"}
        with lock:
            res[pk] = o
            (BASE / "valsel.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))
            log(pk, "済み", o.get("chosen"), "変わる" if o.get("changed") else "同じ", o.get("report_test"))

    try:
        th = [threading.Thread(target=one, args=mm) for mm in MODELS]
        for t in th:
            t.start()
        for t in th:
            t.join()
        log("全モデル済み")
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
    print(f"積んだ {len(jobs)}，済み {len(done)}，実行中 {len(run)}，待ち {len(jobs) - len(done) - len(run)}，失敗 {len(bad)}")
    for j, v in sorted(bad.items()):
        print("  失敗", j, v)
    print("ALLDONE" if (Q / "ALLDONE").exists() else "（ALLDONE なし）")


if __name__ == "__main__":
    {"plan": cmd_plan, "driver": cmd_driver, "status": cmd_status}[sys.argv[1]]()
