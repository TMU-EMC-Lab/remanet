#!/usr/bin/env python3
"""E67：MR ダンパの SUBNET を「出力に同じ時刻の入力を入れる形」（deepSI の feedthrough=True，y_k = h(x_k, u_k)）で学習し，
比較に足す.

手順は今の SUBNET（scripts/e67_subnet_mr.py，scripts/e67_mr_valsel.py）と同じ：
  24 設定（e67_plan の subnet_mr の格子：規模 4 × 学習率 3 × エンコーダの遅延 2，deepSI の既定の設定を含む）× seed 100〜102 →
  最良が格子の端なら 1 段だけ延長（e67_plan.ext_configs）→ 上位 5 × seed 103〜109 → 10 本の中央値（失敗は除く，半分以上が失敗なら ∞）が
  最小の設定 → 報告用 seed 0〜29。学習は Adam 3000 反復（deepsi_subnet.py --feedthrough）＋ほかのモデルと同じ L-BFGS（e67_lbfgs_subnet_mr.py，
  倍精度）。選ぶ値は L-BFGS の後の検証誤差 val_rmse（[1600, 2000)，主）。同じ run でテスト誤差 test_rmse（[2000, 3499)）で選んだ設定も
  出す（表 S13 用）。同点の決め方は e67_plan.rank_key.
条件名は今の SUBNET の名前に _ft を足したもの：runs_e67/mrdamper/subnet_deepsi_<設定>_ft_E67v(s)[_lbfgs]/s<seed>（今の結果は上書きしない）.

閉ループ・周期入力・推論時間は評価の台本（mr_closed_loop.py，cyclework_reeval.py，time_uniform.py）を変えず，この入口で SUBNET の読み込み口
だけを差し替えて呼ぶ：
  closed ：mr_closed_loop の SubnetWrap を SubnetFTWrap（float64，出力 h(x_k, u_k)，直達ありなので代数ループはニュートン法，
           収束しなければ二分法。許容 1e-13 はほかのモデルと同じ）に替え，鍵 subnet_ft で main() を呼ぶ
  cyc    ：cyclework_reeval の subnet_run_x を，h に u_k も渡すものに替えて main() を呼ぶ（float32，今の SUBNET と同じ）
  timing ：e67_timing_b（time_uniform）の SUBNET の読み込みと 1 標本の関数を，直達ありに対応させて E67 の MR の行（RemaNet，今の SUBNET，
           直達ありの SUBNET）だけ測る
  check  ：試運転の確認（y_k が u_{k+1} を使わないこと，float64 の閉ループの包みが学習のときの自由走行と同じ値になること）

待ち行列は runs_e67/_subnet_ft/q（jobs/<札>__<名前>.sh，lock，done，logs，ALLDONE）。ワーカーは jobs/E67_ft_ondemand.sh
（ジョブがあるときだけ 1 ジョブの走らせ役を起動する）.
  python scripts/e67_subnet_ft.py driver          # serverA で 1 本（期限 30 時間。最後に必ず ALLDONE を置く）
  python scripts/e67_subnet_ft.py status
  python scripts/e67_subnet_ft.py table           # runs_e67/_final/mr_subnet_ft_tables.md・.json と figdata の errors に subnet_ft を足す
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

PAIR = "mrdamper|subnet_mr|v"
BASE = ROOT / "runs_e67/_subnet_ft"
Q = BASE / "q"
DSI = os.environ.get("DEEPSI_PYTHON", "python")
ENV = ("cd ${REMANET_ROOT:-.} || exit 1\nexport PYTHONPATH=\n"
       "export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OSC_THREADS=1 TQDM_DISABLE=1 CUDA_VISIBLE_DEVICES=\n")
DEADLINE_H = 30
REPORT = list(range(30))
CLOSED_SEEDS = list(range(10))
KEY = "subnet_ft"                                   # mr_closed_loop の鍵（res_subnet_ft_s<seed>.json）
SUF = "_ft"
RULES = {"val": "val_rmse", "test": "test_rmse"}
PUT_LOCK = threading.Lock()
SPEC_K = 2                                          # 先回りで報告用を回す 1 段目の上位の数


def log(*a):
    print(time.strftime("%m-%d %H:%M:%S"), *a, flush=True)


# ---- run の置き場 -------------------------------------------------------------------------------------------------
def rdir(m, idx, seed, report):
    """学習（Adam）の run の置き場（ROOT からの相対）。今の SUBNET の置き場の条件名に _ft を足す."""
    import e67_plan as P
    c = P.cfg_of(m, idx)[3]
    rd = P.dir_report(m, "mrdamper", "v", c, seed) if report else P.dir_search(m, "mrdamper", "v", c, seed)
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


def report_cond(m, idx):
    return fin(ROOT / rdir(m, idx, 0, True)).parent.name


# ---- 待ち行列 -----------------------------------------------------------------------------------------------------
def put(prio, name, body):
    """jobs/<札>__<名前>.sh。積んだものは積み直さず，札が今より小さければ名前を付け替えて先に回す."""
    with PUT_LOCK:                                                        # 2 つの選び方の糸が同じジョブを同時に積まないように
        return _put(prio, name, body)


def _put(prio, name, body):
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
    """e67_plan.subnet_unit の学習の行（今の SUBNET と同じ引数）の --cfg を _ft の名前にし，--feedthrough を足す."""
    import e67_plan as P
    u = P.subnet_unit("e67ft", m, "mrdamper", "v", idx, seed, report)
    tr = [ln for ln in u["body"].splitlines() if "scripts/deepsi_subnet.py" in ln]
    assert len(tr) == 1, u["body"]
    cfg = rdir(m, idx, seed, report).split("/subnet_deepsi_", 1)[1].rsplit("/s", 1)[0]
    line, n = re.subn(r"--cfg \S+", f"--cfg {cfg}", tr[0].strip())
    assert n == 1, tr[0]
    return line + " --feedthrough"


def train_job(prio, m, idx, seed, report):
    import e67_plan as P
    c = P.cfg_of(m, idx)[3]
    rd = rdir(m, idx, seed, report)
    fd = fin(ROOT / rd).relative_to(ROOT)
    body = (f"[ -f {rd}/result.json ] || timeout 10800 nice -n 10 {train_cmd(m, idx, seed, report)}\n"
            f"[ -f {rd}/result.json ] || {{ echo 'FAIL train'; exit 3; }}\n"
            f"[ -f {fd}/result.json ] || timeout 21600 nice -n 10 {DSI} scripts/e67_lbfgs_subnet_mr.py {rd}\n"
            f"[ -f {fd}/result.json ] || {{ echo 'FAIL finish'; exit 4; }}\n")
    return put(prio, f"{'r' if report else 's'}_{c['cfg']}__s{seed}", body)


def wait(names, t_end):
    names = list(names)
    while time.time() < t_end:
        if all((Q / "done" / n).exists() for n in names):
            return True
        time.sleep(30)
    log("期限切れ：残り", sum(not (Q / "done" / n).exists() for n in names))
    return False


# ---- 選び方 -------------------------------------------------------------------------------------------------------
def value(m, idx, seed, report, key):
    r = read(fin(ROOT / rdir(m, idx, seed, report)))
    if r is None or "failed" in r:
        return math.inf, ("result.json がない" if r is None else str(r["failed"]))
    v = r.get(key)
    if v is None or not math.isfinite(float(v)):
        return math.inf, f"{key} = {v}"
    return float(v), None


def collect(m, idxs, seeds, key):
    import e67_plan as P
    rows = []
    for idx in idxs:
        c = P.cfg_of(m, idx)[3]
        vals, fails, np_ = [], [], None
        for s in seeds:
            v, why = value(m, idx, s, False, key)
            vals.append(v)
            if why:
                fails.append(f"s{s}: {why}")
            r = read(fin(ROOT / rdir(m, idx, s, False)))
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
    return [s for s in seeds if read(fin(ROOT / rdir(m, idx, s, report))) is None]


def report_stats(m, idx, key):
    vals, fails = [], []
    for s in REPORT:
        v, why = value(m, idx, s, True, key)
        (fails.append(s) if why else vals.append(v))
    out = {"n": len(vals), "fails": fails}
    if vals:
        out.update(median=statistics.median(vals), min=min(vals), max=max(vals))
    return out


def select(rule, t_end, apply=True):
    """e67_mr_valsel.select と同じ段（選ぶ値だけ RULES[rule]）。apply なら足りない run を積んで待つ."""
    import e67_plan as P
    key = RULES[rule]
    m = P.pairs()[PAIR][0]
    grid = P.grid_idx(m)
    out = {"rule": rule, "key": key}
    miss1 = [(i, s) for i in grid for s in missing(m, i, P.SEEDS1)]
    if miss1 and apply:
        wait([train_job(10, m, i, s, False) for i, s in miss1], t_end)
    rows1 = collect(m, grid, P.SEEDS1, key)
    b1 = best(rows1, m)
    ext = [list(i) for i in P.ext_configs(b1, m)] if b1 else []
    out.update(stage1_best=b1["cfg"] if b1 else None, extension=[P.cfg_of(m, i)[3]["cfg"] for i in ext])
    if apply:
        pre = sorted([r for r in rows1 if math.isfinite(r["median"])], key=lambda r: P.rank_key(r, m["cur"]))[:SPEC_K]
        for r in pre:                                                     # 先回り：1 段目の上位の報告用（空いた枠だけで回る札）
            for s in missing(m, r["idx"], REPORT, True):
                train_job(40, m, r["idx"], s, True)
        miss_e = [(i, s) for i in ext for s in missing(m, i, P.SEEDS1)]
        if miss_e:
            wait([train_job(10, m, i, s, False) for i, s in miss_e], t_end)
    rows1e = rows1 + collect(m, ext, P.SEEDS1, key)
    top = sorted([r for r in rows1e if math.isfinite(r["median"])], key=lambda r: P.rank_key(r, m["cur"]))[:P.N_TOP]
    out["top5"] = [r["cfg"] for r in top]
    out["stage1"] = [{k: r[k] for k in ("idx", "cfg", "vals", "median", "fails", "n_params_model")} for r in rows1e]
    if apply:
        wait([train_job(15, m, r["idx"], s, False) for r in top for s in missing(m, r["idx"], P.SEEDS_N)], t_end)
    rows10 = narrow(collect(m, [r["idx"] for r in top], P.SEEDS10, key))
    ch = best(rows10, m)
    out["narrow"] = [{k: r[k] for k in ("idx", "cfg", "vals", "median", "n_fail", "median3")} for r in rows10]
    out.update(chosen=ch["cfg"] if ch else None, chosen_idx=ch["idx"] if ch else None, chosen_median10=ch["median"] if ch else None)
    return out


def closed_jobs(cond, tag, prio):
    od, oy = f"runs_e67/_mr_closed/{tag}", f"runs_e67/_mr_cyc/{tag}"
    names = []
    for s in CLOSED_SEEDS:
        names.append(put(prio, f"closed_{tag}__s{s}",
                         f"[ -f {od}/res_{KEY}_s{s}.json ] || timeout 7200 nice -n 10 {DSI} scripts/e67_subnet_ft.py closed --model {KEY} "
                         f"--cond {cond} --roots runs_e67 --seed {s} --out {od}\n[ -f {od}/res_{KEY}_s{s}.json ]\n"))
    names.append(put(prio, f"cyc_{tag}",
                     f"[ -f {oy}/mr112_03.json ] || timeout 36000 nice -n 10 {DSI} scripts/e67_subnet_ft.py cyc mr112 --only 3 --cond {cond} "
                     f"--roots runs_e67 --out {oy}\n[ -f {oy}/mr112_03.json ]\n"))
    return names


def timing_job(cond_val):
    o = "runs_e67/_subnet_ft/timing"
    env = ("export CXX=${CXX:-g++} TORCHINDUCTOR_COMPILE_THREADS=1\n"
           f"mkdir -p {o}\n")
    run = (f"[ -f {o}/time_mr_ft.json ] || timeout 10800 nice -n 10 {DSI} scripts/e67_subnet_ft.py timing --cond {cond_val} "
           f"mr --e67 --floor --out {o}/time_mr_ft.json > {o}/time.log 2>&1\n"
           f"[ -f {o}/ops_mr_ft.json ] || timeout 10800 nice -n 10 {DSI} scripts/e67_subnet_ft.py timing --cond {cond_val} "
           f"mr --e67 --count --out {o}/ops_mr_ft.json > {o}/ops.log 2>&1\n"
           f"[ -f {o}/time_mr_ft.json ] && [ -f {o}/ops_mr_ft.json ]\n")
    return put(1, "timing", env + run)


def cmd_driver():
    import threading
    import e67_plan as P
    t_end = time.time() + DEADLINE_H * 3600
    BASE.mkdir(parents=True, exist_ok=True)
    out_p = BASE / "sel_subnet_ft.json"
    res, lk = {"started": time.strftime("%m-%d %H:%M:%S")}, threading.Lock()
    m = P.pairs()[PAIR][0]

    def save():
        out_p.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))

    def one(rule):
        try:
            o = select(rule, t_end)
            if o["chosen_idx"] is not None:
                wait([train_job(5, m, o["chosen_idx"], s, True) for s in REPORT], t_end)
                o["report_test"] = report_stats(m, o["chosen_idx"], "test_rmse")
                o["report_val"] = report_stats(m, o["chosen_idx"], "val_rmse")
                o["report_cond"] = report_cond(m, o["chosen_idx"])
            else:
                o["error"] = "選べる設定がない"
        except Exception as e:                                            # noqa: BLE001
            import traceback
            traceback.print_exc()
            o = {"error": f"{type(e).__name__}: {e}"}
        with lk:
            res[rule] = o; save()
            log(rule, "選んだ設定", o.get("chosen"), o.get("chosen_median10"), "報告用", o.get("report_test"))

    try:
        th = [threading.Thread(target=one, args=(r,)) for r in RULES]
        for t in th:
            t.start()
        for t in th:
            t.join()
        names, tags = [], {}
        for rule in RULES:
            c = (res.get(rule) or {}).get("report_cond")
            if not c:
                continue
            if c in tags:                                                 # 2 つの選び方で同じ設定なら閉ループは 1 回
                res[rule]["closed_tag"] = tags[c]; continue
            tag = f"{KEY}_{rule}"
            tags[c] = tag; res[rule]["closed_tag"] = tag
            names += closed_jobs(c, tag, 2 if rule == "val" else 3)
        save()
        wait(names, t_end)
        if (res.get("val") or {}).get("report_cond"):
            wait([timing_job(res["val"]["report_cond"])], t_end)
        # 先回りの残り（選ばれなかった設定の報告用）は取り下げる：まだ取られていないジョブを done に「取り下げ」と書いて外す
        n_drop = 0
        for f in sorted((Q / "jobs").glob("*.sh")):
            n = f.stem.split("__", 1)[1]
            if not (Q / "done" / n).exists() and not (Q / "lock" / n).exists():
                try:
                    (Q / "lock" / n).mkdir()
                except FileExistsError:
                    continue
                (Q / "done" / n).write_text("dropped\n"); n_drop += 1
        res["dropped_spec"] = n_drop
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


# ---- 評価の読み込み口の差し替え -------------------------------------------------------------------------------------
def to64(sub):
    """time_uniform.to64_subnet と同じ（deepSI の網を float64 に。正規化の定数は buffer でないので手で）."""
    import torch
    sub.double()
    for mm_ in [sub, sub.norm] + list(sub.modules()):
        for nm in ("umean", "ustd", "ymean", "ystd", "tau", "sampling_time"):
            v = getattr(mm_, nm, None)
            if isinstance(v, torch.Tensor):
                setattr(mm_, nm, v.double())
    return sub


def build_subnet(run):
    import torch
    import deepsi_subnet as D
    r = json.loads((Path(run) / "result.json").read_text())
    a = argparse.Namespace(**{**{"lookahead": False, "feedthrough": False, "layers": 2, "hidden": 64}, **r["args"]})
    assert not a.lookahead
    D.LOOKAHEAD = False; D.N_U = 1
    model = D.build(a)
    model.load_state_dict(torch.load(Path(run) / "best_state.pt", map_location="cpu"))
    return r, a, model.eval()


class SubnetFTWrap:
    """deepSI の SUBNET（直達あり：y_k = h(x_k, u_k)，x_{k+1} = f(x_k, u_k)）。float64。mr_closed_loop.SubnetWrap と同じ呼び方
    （init はエンコーダに速度の 0 の一定値の履歴と出力 0（正規化）を渡す）。直達なしの run を読んだときは h(x_k) だけを使う."""

    def __init__(self, run: Path, st):
        import torch
        r, a, model = build_subnet(run)
        self.m = to64(model)
        for p in self.m.parameters():
            p.requires_grad_(False)
        self.cls = "SUBNET_FT" if a.feedthrough else "SUBNET"
        self.feedthrough = bool(a.feedthrough); self.C = None; self.y0 = None; self.u_own0 = 0.0
        self.dtype = torch.float64

    def init(self, B, uz):
        import torch
        up = uz.double()[:, None].expand(B, self.m.nb).contiguous()
        yp = torch.zeros(B, self.m.na, dtype=torch.float64)
        with torch.no_grad():
            return self.m.encoder(up, yp)

    def out(self, x, u):
        return self.m.h(x, u.double()) if self.feedthrough else self.m.h(x)

    def step(self, x, u):
        return self.m.f(x, u.double())

    def energy(self, x):
        return None


def cmd_closed(argv):
    import mr_closed_loop as CL
    CL.SubnetWrap = SubnetFTWrap                                         # load_model は呼ぶときに名前を引くので，ここで差し替わる
    ent = (KEY, "SUBNET（直達あり，E67）", "subnet_deepsi_ft", "subnet")
    CL.MODELS.append(ent); CL.MODEL_BY_KEY[KEY] = ent
    sys.argv = ["mr_closed_loop.py"] + argv
    CL.main()


def cmd_cyc(argv):
    import numpy as np
    import torch
    import cyclework_reeval as CW

    @torch.no_grad()
    def subnet_run_x_ft(model, Un, u0n, y0n):
        """cyclework_reeval.subnet_run_x と同じ（float32）。直達ありなら h に u_k も渡す（deepSI の SUBNET.forward と同じ）."""
        B = Un.shape[1]
        full = np.concatenate([np.full((model.nb, B), float(u0n)), Un], 0).T
        up = torch.as_tensor(full[:, :model.nb], dtype=torch.float32)
        yp = torch.full((B, model.na), float(y0n), dtype=torch.float32)
        uf = torch.as_tensor(full[:, model.nb:], dtype=torch.float32)
        x = model.encoder(up, yp)
        xf = []
        for u in uf.swapaxes(0, 1):
            xf.append(x); x = model.f(x, u)
        xf = torch.stack(xf, 1)
        if model.feedthrough:
            y = torch.unflatten(model.h(torch.flatten(xf, 0, 1), torch.flatten(uf, 0, 1)), 0, xf.shape[:2])
        else:
            y = torch.unflatten(model.h(torch.flatten(xf, 0, 1)), 0, xf.shape[:2])
        return y.numpy().astype(float).T, xf.numpy().astype(float).swapaxes(0, 1)

    CW.subnet_run_x = subnet_run_x_ft
    sys.argv = ["cyclework_reeval.py"] + argv
    CW.main()


def cmd_timing(argv):
    """e67_timing_b の MR の行を，RemaNet・今の SUBNET（検証誤差で選んだ設定）・直達ありの SUBNET（--cond，seed 0）にして測る."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", required=True)
    a, rest = ap.parse_known_args(argv)
    import e67_timing_b as TB
    TU = TB.TU

    def load_subnet_ft(run):
        r, _, sub = build_subnet(run)
        return to64(sub), r

    def subnet_fn_ft(sub):
        if sub.feedthrough:
            def sample_subnet_ft(x, u):
                return sub.h(x, u), sub.f(x, u)
            return sample_subnet_ft

        def sample_subnet(x, u):
            return sub.h(x), sub.f(x, u)
        return sample_subnet

    TU.load_subnet = load_subnet_ft
    TU.subnet_fn = subnet_fn_ft
    run = ROOT / "runs_e67/mrdamper" / a.cond / "s0"
    assert (run / "result.json").exists(), run
    TB.MAP["subnet_ft"] = run
    keep = {"e67v_rema", "e67v_subnet"}
    TU.E67_MR = [e for e in TB.E67_MR if e[1] in keep] + [("subnet_ft", "e67v_subnet_ft", "SUBNET（直達あり，検証誤差で選んだ設定，L-BFGS あり，形 1）", "subnet")]
    print("E67_MR", {k: str(TB.MAP[k]) for k, *_ in TU.E67_MR}, flush=True)
    sys.argv = ["time_uniform.py"] + rest
    TU.main()


def cmd_check(argv):
    """試運転の確認：(1) y_k が u_{k+1} を使わない（u_{k+1} だけ変えても y_0..y_k は同じ，y_{k+1} は変わる），
    (2) SubnetFTWrap（float64）で回した開ループの値が，学習の自由走行（D.free_run，float32）と丸めの大きさで一致する."""
    import numpy as np
    import torch
    import deepsi_subnet as D
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    a = ap.parse_args(argv)
    run = Path(a.run) if Path(a.run).is_absolute() else ROOT / a.run
    r, args, model = build_subnet(run)
    d = np.load(ROOT / "data/mrdamper/data.npz"); V, Fo = d["V"], d["F"]
    N = D.N_EST
    um, us, ym, ys = V[:N].mean(), V[:N].std(), Fo[:N].mean(), Fo[:N].std()
    un = (V - um) / us
    u0, y0 = -um / us, -ym / ys
    out = {"run": str(run.relative_to(ROOT)), "feedthrough": bool(args.feedthrough)}
    m64 = to64(build_subnet(run)[2])
    with torch.no_grad():
        up = torch.full((1, m64.nb), u0, dtype=torch.float64); yp = torch.full((1, m64.na), y0, dtype=torch.float64)
        uf = torch.tensor(un[None, :600], dtype=torch.float64)
        y1 = m64(up, yp, uf)[0]
        res = []
        for k in (10, 100, 400):
            uf2 = uf.clone(); uf2[0, k + 1] += 1.0
            y2 = m64(up, yp, uf2)[0]
            res.append({"k": k, "max_diff_y_upto_k": float((y2[:k + 1] - y1[:k + 1]).abs().max()),
                        "diff_y_k1": float((y2[k + 1] - y1[k + 1]).abs())})
        out["causality"] = res
        # 包みで 1 標本ずつ回す（閉ループの包みの out・step と同じ呼び方）
        W = SubnetFTWrap(run, None)
        x = W.m.encoder(up, yp)
        yw = []
        for k in range(len(un)):
            u = torch.tensor([un[k]], dtype=torch.float64)
            yw.append(float(W.out(x, u)[0])); x = W.step(x, u)
        yw = np.array(yw) * ys + ym
    model.float()
    yf = D.free_run(model, un, u0, y0) * ys + ym
    out["max_abs_diff_wrap64_vs_free_run32_N"] = float(np.max(np.abs(yw - yf)))
    out["test_rmse_wrap64"] = D.rmse(yw[N:] - Fo[N:]); out["test_rmse_free_run32"] = D.rmse(yf[N:] - Fo[N:])
    out["result_json_test_rmse"] = r.get("test_rmse")
    print(json.dumps(out, ensure_ascii=False, indent=1))


# ---- 表 ----------------------------------------------------------------------------------------------------------
def cmd_table():
    import shutil
    import e67_plan as P
    import e67_valsel_tables as VT
    import tab_mr_closed_loop as TM
    m = P.pairs()[PAIR][0]
    sel = json.loads((BASE / "sel_subnet_ft.json").read_text())
    FIN = ROOT / "runs_e67/_final"
    J = {"selection": {k: {kk: v for kk, v in (sel.get(k) or {}).items() if kk not in ("stage1", "narrow")} for k in RULES}, "rows": {}}
    tm = None
    tp = BASE / "timing/time_mr_ft.json"
    if tp.exists():
        tm = json.loads(tp.read_text())
    L = ["# MR ダンパ：SUBNET の直達あり（y_k = h(x_k, u_k)，feedthrough=True）の行（自動生成：scripts/e67_subnet_ft.py table）", "",
         "手順は今の SUBNET と同じ（24 設定 × seed 100〜102 → 延長 → 上位 5 × seed 103〜109 → 10 本の中央値。Adam 3000 反復＋L-BFGS）。"
         "値は報告の 30 seed（0〜29）の中央値（最小〜最大）[N]。閉ループは seed 0〜9（168 配置，float64，代数ループはニュートン法と二分法，許容 1e-13）。"
         "列の定義は mr_valsel_tables.md と同じ。", "",
         "| モデル | 選び方 | 設定 | パラメータ数 | seed | 試験誤差 [N] | 検証誤差 [N] | 超過 | 持続 | 発散 | 最大比 | 負の仕事 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for rule, lab in (("val", "検証誤差"), ("test", "テスト誤差")):
        o = sel.get(rule) or {}
        cond = o.get("report_cond")
        if not cond:
            continue
        rr = VT.runs_of(cond)
        c = VT.closed_cell(o.get("closed_tag"))
        x = {"cond": cond, "n_params": VT.n_params(cond), "seeds": [s for s, _ in rr], "test_N": [r["test_rmse"] for _, r in rr],
             "val_N": [r.get("val_rmse") for _, r in rr], "closed": c, "chosen_median10": o.get("chosen_median10")}
        r0 = VT.rj(ROOT / "runs_e67/mrdamper" / cond / "s0" / "result.json") or {}
        x["n_params_enc"] = r0.get("n_params_enc"); x["n_params_total"] = r0.get("n_params_total")
        dd = ROOT / "runs_e67/_mr_closed" / (o.get("closed_tag") or "-")
        x["closed_by_zero"] = {}
        if dd.is_dir():
            for z in ("model", "phys"):
                s_ = TM.model_stats(dd, KEY, z, range(10))
                x["closed_by_zero"][z] = {"n_A": len(s_["seeds_A"]), "n_C": len(s_["seeds_C"]), "n_div": len(s_["seeds_div"]),
                                          "ratio_free": s_.get("ratio_free"), "n_seeds": s_["n_seeds"]}
        same = rule == "test" and (sel.get("val") or {}).get("report_cond") == cond
        J["rows"][rule] = x
        L.append(f"| {'SUBNET（直達あり）' if rule == 'val' else ''} | {lab}{'（同じ）' if same else ''} | {cond} | {x['n_params']} | {len(x['test_N'])} | "
                 f"{VT.mm(x['test_N'])} | {VT.mm(x['val_N'])} | {c.get('n_A', '–')} | {c.get('n_C', '–')} | {c.get('n_div', '–')} | "
                 f"{c.get('ratio_free', '–')} | {c.get('neg_work', '–')} |")
    L += ["", "## 閉ループのゼロごと（seed 0〜9 のうち，起きた seed の数）", "", "| 選び方 | ゼロ | 超過 | 持続 | 発散 | 最大比（自由振動） |", "|---|---|---|---|---|---|"]
    for rule, x in J["rows"].items():
        for z, zl in (("model", "学習の平均のゼロ"), ("phys", "物理的なゼロ")):
            s_ = x["closed_by_zero"].get(z)
            if s_:
                rf = s_["ratio_free"]
                L.append(f"| {rule} | {zl} | {s_['n_A']} | {s_['n_C']} | {s_['n_div']} | {'<1' if rf is None or rf <= 1 else f'{rf:.3g}'} |")
    if tm:
        L += ["", "## 推論時間（serverA の 1 コア，scripts/e67_timing_b.py と同じ測り方，seed 0）", "", "| 鍵 | 最も速い形 | 時間 [µs/刻み] | 測った形と時間 |", "|---|---|---|---|"]
        J["timing"] = {}
        for k, v in (tm.get("models") or {}).items():
            # e67_timing_b の形式：形ごとの us_per_step は variants の中にある（e67_timing_b_table.py と同じ選び方）
            ub = {n: w["us_per_step"] for n, w in (v.get("variants") or {}).items()
                  if isinstance(w.get("us_per_step"), (int, float)) and w["us_per_step"] == w["us_per_step"]}
            best = min(ub, key=ub.get) if ub else None
            us = ub[best] if best else float("nan")
            L.append(f"| {k} | {best} | {us:.1f} | {'，'.join(f'{a} {b:.1f}' for a, b in ub.items())} |")
            J["timing"][k] = {"best": best, "us_per_step": us, "us_by_variant": ub, "n_params": (v.get("info") or {}).get("n_params")}
    txt = "\n".join(L) + "\n"
    (FIN / "mr_subnet_ft_tables.md").write_text(txt)
    (FIN / "mr_subnet_ft_tables.json").write_text(json.dumps(J, indent=1, ensure_ascii=False, default=str))
    print(txt)
    # 図 9(b) 用：errors_e67_acc.json の "mr" と errors_mr_e67.json に subnet_ft を足す（前のものは写して残す）
    x = J["rows"].get("val")
    if x:
        FD = FIN / "figdata"
        bk = FD / f"before_subnet_ft_{time.strftime('%Y%m%d_%H%M')}"
        bk.mkdir(parents=True, exist_ok=True)
        for f in ("errors_e67_acc.json", "errors_mr_e67.json"):
            if (FD / f).exists():
                shutil.copy2(FD / f, bk / f)
        E = VT.rj(FD / "errors_e67_acc.json") or {}
        E.setdefault("mr", {})["subnet_ft"] = {"cond": x["cond"], "seeds": x["seeds"], "test_N": x["test_N"], "val_N": x["val_N"]}
        E["_source_mr_subnet_ft"] = "subnet_ft：SUBNET の直達あり（scripts/e67_subnet_ft.py table，検証誤差で選んだ設定の報告の run の test_rmse・val_rmse）"
        (FD / "errors_e67_acc.json").write_text(json.dumps(E, ensure_ascii=False, indent=1))
        E2 = VT.rj(FD / "errors_mr_e67.json") or {}
        E2["SUBNET（直達あり）"] = x["test_N"]
        (FD / "errors_mr_e67.json").write_text(json.dumps(E2, ensure_ascii=False, indent=1))
        print("figdata に subnet_ft を足した。前のものは", bk.relative_to(ROOT))


def cmd_plan():
    """今ある run だけで選んだ結果を試算する（何も積まない）."""
    t = time.time()
    for rule in RULES:
        o = select(rule, t, apply=False)
        print(rule, {k: o.get(k) for k in ("stage1_best", "extension", "top5", "chosen", "chosen_median10")}, flush=True)


if __name__ == "__main__":
    cmd, argv = sys.argv[1], sys.argv[2:]
    {"driver": lambda: cmd_driver(), "status": lambda: cmd_status(), "table": lambda: cmd_table(), "plan": lambda: cmd_plan(),
     "closed": lambda: cmd_closed(argv), "cyc": lambda: cmd_cyc(argv), "timing": lambda: cmd_timing(argv),
     "check": lambda: cmd_check(argv)}[cmd]()
