#!/usr/bin/env python3
"""E67：MR ダンパの公式の SUBNET（形 v）に L-BFGS の段（scripts/e67_lbfgs_subnet_mr.py）を足し，ほかの MR のモデルと同じ選び方で
設定を選び直す.

選び方は e67_plan の MR の E67 の規則と同じ（選ぶ値は試験の区間 [2000, 3499) の RMSE。ただし仕上げの後の値）：
  1 段目：24 設定 × seed 100〜102 の中央値 → 最良が端なら延長（e67_plan.ext_configs）→ 24＋延長の上位 5 設定 →
  seed 100〜109 の 10 本の中央値（失敗は除く。半分以上が失敗なら ∞）が最小の設定。同点の決め方は e67_plan.rank_key。
報告用は選んだ設定の seed 0〜29 を仕上げる。閉ループ（scripts/mr_closed_loop.py，168 配置，seed 0〜9）と
周期入力の負の仕事（scripts/cyclework_reeval.py mr112 --only 3）は仕上げた run（<報告の置き場>_lbfgs）にかける.

待ち行列は runs_e67/_subnet_mr/q（jobs/*.sh，lock/<名前>（mkdir で取る），done/<名前>（終了コード），logs/）。
ワーカーは jobs/E67_subnet_mr_worker.sh（各計算機で起動，ALLDONE があり残りがなければ自分で止まる）.
  python scripts/e67_subnet_mr.py driver      # serverD で 1 本（期限 20 時間。最後に必ず ALLDONE を置く）
  python scripts/e67_subnet_mr.py status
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

PAIR = "mrdamper|subnet_mr|v"
BASE = ROOT / "runs_e67/_subnet_mr"
Q = BASE / "q"
DSI = os.environ.get("DEEPSI_PYTHON", "python")
ENV = ("cd ${REMANET_ROOT:-.} || exit 1\nexport PYTHONPATH=\n"
       "export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OSC_THREADS=1 TQDM_DISABLE=1 CUDA_VISIBLE_DEVICES=\n")
DEADLINE_H = 20
SEEDS1, SEEDS_N, SEEDS10 = P.SEEDS1, P.SEEDS_N, P.SEEDS10
REPORT = list(range(30))
CLOSED_SEEDS = list(range(10))
TAG = "subnet_lbfgs"


def log(*a):
    print(time.strftime("%m-%d %H:%M:%S"), *a, flush=True)


def fin(rd):
    rd = Path(rd)
    return rd.parent.parent / (rd.parent.name + "_lbfgs") / rd.name


def put(prio, name, body):
    """ジョブを積む。ファイルは jobs/<札>__<名前>.sh（札の小さいものから取られる），lock・done・logs は名前で持つ。
    積んだものは積み直さず，札が今より小さければ名前を付け替えて先に回す（mv は原子的）."""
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


def run_job(prio, m, idx, seed, report):
    """学習（なければ）→ 仕上げ（なければ）の 1 本."""
    size, lr, item, c = P.cfg_of(m, idx)
    rd = P.dir_report(m, "mrdamper", "v", c, seed) if report else P.dir_search(m, "mrdamper", "v", c, seed)
    u = P.subnet_unit("e67sl", m, "mrdamper", "v", idx, seed, report)
    train = [ln for ln in u["body"].splitlines() if "scripts/deepsi_subnet.py" in ln]
    assert len(train) == 1, u["body"]
    fd = fin(ROOT / rd)
    body = (f"[ -f {rd}/result.json ] || timeout 10800 nice -n 10 {train[0].strip()}\n"
            f"[ -f {rd}/result.json ] || {{ echo 'FAIL train'; exit 3; }}\n"
            f"[ -f {fd.relative_to(ROOT)}/result.json ] || timeout 21600 nice -n 10 {DSI} scripts/e67_lbfgs_subnet_mr.py {rd}\n"
            f"[ -f {fd.relative_to(ROOT)}/result.json ] || {{ echo 'FAIL finish'; exit 4; }}\n")
    role = "r" if report else "s"
    return put(prio, f"{role}_{c['cfg']}__s{seed}", body)


def wait(names, t_end):
    names = list(names)
    while time.time() < t_end:
        left = [n for n in names if not (Q / "done" / n).exists()]
        if not left:
            return True
        time.sleep(30)
    log("期限切れ：残り", len([n for n in names if not (Q / "done" / n).exists()]))
    return False


def read(p):
    try:
        return json.loads((Path(p) / "result.json").read_text())
    except Exception:
        return None


def collect(m, idxs, seeds, after=True):
    rows = []
    for idx in idxs:
        size, lr, item, c = P.cfg_of(m, idx)
        vals, fails, np_ = [], [], None
        for s in seeds:
            rd = ROOT / P.dir_search(m, "mrdamper", "v", c, s)
            r = read(fin(rd) if after else rd)
            if r is None:
                vals.append(math.inf); fails.append(f"s{s}: result.json がない"); continue
            np_ = np_ or r.get("n_params_model", r.get("n_params"))
            v = r.get("test_rmse")
            if v is None or not math.isfinite(float(v)):
                vals.append(math.inf); fails.append(f"s{s}: test_rmse = {v}")
            else:
                vals.append(float(v))
        rows.append({"idx": list(idx), "cfg": c["cfg"], "size": size["label"], "lr": lr, "item": item["label"],
                     "vals": vals, "median": statistics.median(vals), "fails": fails, "n_params_model": np_})
    return rows


def narrow(rows):
    for r in rows:
        fin_ = [v for v in r["vals"] if math.isfinite(v)]
        r["n_fail"] = len(r["vals"]) - len(fin_)
        r["median3"] = statistics.median(r["vals"][:len(SEEDS1)])
        r["median"] = statistics.median(fin_) if fin_ and 2 * r["n_fail"] < len(r["vals"]) else math.inf
    return rows


def report_stats(m, idx, after):
    size, lr, item, c = P.cfg_of(m, idx)
    vals, fails = [], []
    for s in REPORT:
        rd = ROOT / P.dir_report(m, "mrdamper", "v", c, s)
        r = read(fin(rd) if after else rd)
        v = None if r is None else r.get("test_rmse")
        if v is None or not math.isfinite(float(v)):
            fails.append(s)
        else:
            vals.append(float(v))
    out = {"n": len(vals), "fails": fails}
    if vals:
        out.update(median=statistics.median(vals), min=min(vals), max=max(vals))
    return out


def cmd_driver():
    t_end = time.time() + DEADLINE_H * 3600
    m, d, f = P.pairs()[PAIR]
    cur = m["cur"]
    sel = {"pair": PAIR, "rule": "仕上げ（L-BFGS 20 反復 × 20 巡，[1600, 2000) で巡を選ぶ）の後の試験誤差。選び方は e67_plan の MR の E67 の規則",
           "started": time.strftime("%m-%d %H:%M:%S")}
    out = BASE / "sel_subnet_mr_lbfgs.json"
    try:
        grid = P.grid_idx(m)
        old = json.loads((ROOT / "runs_e67/e67_selection.json").read_text())[PAIR]
        oe = old.get("ext_idx") or []
        old_ext = [list(oe)] if oe and not isinstance(oe[0], (list, tuple)) else [list(i) for i in oe]
        # 1 段目と（先回りの）絞り込みの seed 103〜109：24 設定と前の延長
        names1, names_n = [], []
        for idx in grid + [i for i in old_ext if i not in grid]:
            for s in SEEDS1:
                j = run_job(10, m, idx, s, False)
                if idx in grid:
                    names1.append(j)
            for s in SEEDS_N:
                names_n.append(run_job(20, m, idx, s, False))
        log("1 段目", len(names1), "本，先回りの 103〜109", len(names_n), "本")
        wait(names1, t_end)
        rows1 = collect(m, grid, SEEDS1)
        best = min([r for r in rows1 if math.isfinite(r["median"])], key=lambda r: P.rank_key(r, cur))
        ext = P.ext_configs(best, m)
        sel.update(stage1=rows1, stage1_best=best["cfg"], extension=[P.cfg_of(m, i)[3]["cfg"] for i in ext])
        log("1 段目の最良", best["cfg"], best["median"], "延長", sel["extension"])
        names_e = [run_job(10, m, i, s, False) for i in ext for s in SEEDS10]
        wait(names_e, t_end)
        rows1e = rows1 + collect(m, ext, SEEDS1)
        top = sorted([r for r in rows1e if math.isfinite(r["median"])], key=lambda r: P.rank_key(r, cur))[:P.N_TOP]
        sel["top5"] = [r["cfg"] for r in top]
        log("上位 5", sel["top5"])
        # 先回り：上位 5 の報告用 30 本（学習＋仕上げ）
        rep = {r["cfg"]: [run_job(30, m, r["idx"], s, True) for s in REPORT] for r in top}
        wait([run_job(10, m, r["idx"], s, False) for r in top for s in SEEDS10], t_end)
        rows10 = narrow(collect(m, [r["idx"] for r in top], SEEDS10))
        ch = min([r for r in rows10 if math.isfinite(r["median"])], key=lambda r: P.rank_key(r, cur))
        sel.update(narrow=rows10, chosen=ch["cfg"], chosen_idx=ch["idx"], chosen_median10=ch["median"])
        log("選んだ設定", ch["cfg"], ch["median"])
        out.write_text(json.dumps(sel, indent=1, ensure_ascii=False, default=str))
        # 選んだ設定の報告用を先に（札を 5 に付け替える）
        names_r = [run_job(5, m, ch["idx"], s, True) for s in REPORT]
        wait(names_r, t_end)
        _, _, _, c = P.cfg_of(m, ch["idx"])
        cond = fin(ROOT / P.dir_report(m, "mrdamper", "v", c, 0)).parent.name
        sel.update(report_before=report_stats(m, ch["idx"], False), report_after=report_stats(m, ch["idx"], True), report_cond=cond)
        out.write_text(json.dumps(sel, indent=1, ensure_ascii=False, default=str))
        log("報告用", sel["report_before"], "→", sel["report_after"])
        # 閉ループと負の仕事
        od, oy = f"runs_e67/_mr_closed/{TAG}", f"runs_e67/_mr_cyc/{TAG}"
        names_c = []
        for s in CLOSED_SEEDS:
            names_c.append(put(1, f"closed_{TAG}__s{s}",
                               f"[ -f {od}/res_subnet20k_s{s}.json ] || timeout 7200 nice -n 10 {DSI} scripts/mr_closed_loop.py --model subnet20k "
                               f"--cond {cond} --roots runs_e67 --seed {s} --out {od}\n[ -f {od}/res_subnet20k_s{s}.json ]\n"))
        names_c.append(put(1, f"cyc_{TAG}",
                           f"[ -f {oy}/mr112_03.json ] || timeout 36000 nice -n 10 {DSI} scripts/cyclework_reeval.py mr112 --only 3 --cond {cond} "
                           f"--roots runs_e67 --out {oy}\n[ -f {oy}/mr112_03.json ]\n"))
        wait(names_c, t_end)
        sel["closed_dir"], sel["cyc_dir"] = od, oy
        # 先回りの残り（上位 5 のほかの設定の報告用）は止めずに済ませる（選び直しはしないが，値は残る）
        wait([n for v in rep.values() for n in v], min(t_end, time.time() + 3 * 3600))
        sel["finished"] = time.strftime("%m-%d %H:%M:%S")
        out.write_text(json.dumps(sel, indent=1, ensure_ascii=False, default=str))
        log("済み")
    except Exception as e:
        import traceback
        traceback.print_exc()
        sel["error"] = f"{type(e).__name__}: {e}"
        out.write_text(json.dumps(sel, indent=1, ensure_ascii=False, default=str))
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


def cmd_table():
    """選び直しと報告用の値，閉ループ（2 通りのゼロ），負の仕事を runs_e67/_subnet_mr/subnet_mr_lbfgs_table.md・.json に書く."""
    import numpy as np
    import tab_mr_closed_loop as TM
    from summarize_cyclework_reeval import group_stats, model_rows
    m, d, f = P.pairs()[PAIR]
    sel = json.loads((BASE / "sel_subnet_mr_lbfgs.json").read_text())
    fm = lambda v: f"{v:.3f}" if isinstance(v, (int, float)) and math.isfinite(v) else "∞"   # noqa: E731
    L = ["# E67：MR ダンパの SUBNET に L-BFGS の段を足した選び直し（自動生成：scripts/e67_subnet_mr.py table）", "",
         "L-BFGS（lr 1，history 50，strong Wolfe，既定の許容値）20 反復 × 20 巡。損失は静止から [0, 1600) を回した [50, 1600) の正規化した MSE。"
         "[1600, 2000) の RMSE が最小の巡を残す（0 巡目 = deepSI の重みを含む）。学習は float64，誤差の測定は float32。"
         "選ぶ値は仕上げの後の試験の RMSE [N]（E67 の MR の規則）。", ""]
    grid = P.grid_idx(m)
    best1 = next(r["idx"] for r in sel["stage1"] if r["cfg"] == sel["stage1_best"])
    idxs = grid + [list(i) for i in P.ext_configs({"idx": best1}, m) if list(i) not in grid]
    rb, ra = collect(m, idxs, SEEDS1, after=False), collect(m, idxs, SEEDS1, after=True)
    J = {"stage1": []}
    L += ["## 1 段目（seed 100〜102 の中央値 [N]，仕上げの後の順）", "", "| 設定 | 仕上げの前 | 仕上げの後 | 失敗 |", "|---|---|---|---|"]
    for b, a in sorted(zip(rb, ra), key=lambda t: P.rank_key(t[1], m["cur"])):
        L.append(f"| {a['cfg']} | {fm(b['median'])} | {fm(a['median'])} | {'; '.join(a['fails']) or '–'} |")
        J["stage1"].append({"cfg": a["cfg"], "before": b["median"], "after": a["median"], "fails": a["fails"]})
    L += ["", f"延長：{sel.get('extension')}。上位 5：{sel.get('top5')}", "", "## 絞り込み（seed 100〜109 の中央値 [N]，失敗は除く）", "",
          "| 設定 | 仕上げの前 | 仕上げの後 | 失敗の数（後） |", "|---|---|---|---|"]
    top_idx = [r["idx"] for r in sel["narrow"]]
    nb, na = narrow(collect(m, top_idx, SEEDS10, after=False)), narrow(collect(m, top_idx, SEEDS10, after=True))
    J["narrow"] = []
    for b, a in zip(nb, na):
        L.append(f"| {a['cfg']} | {fm(b['median'])} | {fm(a['median'])} | {a['n_fail']} |")
        J["narrow"].append({"cfg": a["cfg"], "before": b["median"], "after": a["median"], "n_fail_after": a["n_fail"]})
    ch = sel["chosen_idx"]
    _, _, _, c = P.cfg_of(m, ch)
    rbef, raft = report_stats(m, ch, False), report_stats(m, ch, True)
    old = [2, 1, 1]
    old_cfg = P.cfg_of(m, old)[3]["cfg"]
    obef = report_stats(m, old, False)
    br = []
    for s in REPORT:
        r = read(fin(ROOT / P.dir_report(m, "mrdamper", "v", c, s)))
        if r:
            br.append(r["finetune"]["best_round"])
    r0 = read(ROOT / P.dir_report(m, "mrdamper", "v", c, 0)) or {}
    J.update(chosen=sel["chosen"], report_before=rbef, report_after=raft, previous_choice={"cfg": old_cfg, "before": obef},
             best_rounds=br, n_params=r0.get("n_params"), n_params_enc=r0.get("n_params_enc"))
    L += ["", f"## 選んだ設定：{sel['chosen']}（10 本の中央値 {fm(sel['chosen_median10'])} N，パラメータ数 {r0.get('n_params')}，"
          f"エンコーダ {r0.get('n_params_enc')}）", "",
          "報告用 30 本（seed 0〜29）の試験の RMSE [N]：", "", "| 設定 | 段 | 本数 | 中央値 | 最小〜最大 |", "|---|---|---|---|---|"]
    for lab, st, x in ((sel["chosen"], "仕上げの前", rbef), (sel["chosen"], "仕上げの後", raft), (old_cfg + "（前の選択）", "仕上げの前", obef)):
        L.append(f"| {lab} | {st} | {x['n']} | {fm(x.get('median'))} | {fm(x.get('min'))}〜{fm(x.get('max'))} |")
    L += ["", f"残した巡（0 = deepSI の重みのまま）：{sorted(br)}", ""]
    L += ["## 閉ループ（168 配置，seed 0〜9）と負の仕事（周期定常の行のうち負の行 / 周期定常の行）", "",
          "| run | ゼロ | 超過 / 持続 / 発散の seed | 最大比（自由振動） | 負の仕事 |", "|---|---|---|---|---|"]
    J["closed"] = {}
    for name, dd, oy in ((f"仕上げの後（{sel['chosen']}）", ROOT / f"runs_e67/_mr_closed/{TAG}", ROOT / f"runs_e67/_mr_cyc/{TAG}/mr112_03.json"),
                         (f"前の行（{old_cfg}，仕上げなし）", ROOT / "runs_e67/_mr_closed/subnet", ROOT / "runs_e67/_mr_cyc/subnet/mr112_03.json")):
        if not dd.is_dir():
            continue
        cy = "--"
        if oy.exists():
            t = model_rows(json.loads(oy.read_text())["model"]["seeds"])
            g = group_stats(t, np.ones_like(t["isf"], bool))
            cy = f"{g['n_neg_steady']}/{g['n_steady']}"
        for z, zl in (("model", "学習の平均で中心化したゼロ"), ("phys", "物理的なゼロ")):
            st = TM.model_stats(dd, "subnet20k", z, range(10))
            rf = st.get("ratio_free")
            L.append(f"| {name} | {zl} | {st['n_A']} / {st['n_C']} / {st['n_div']} | {'<1' if rf is None or rf <= 1 else f'{rf:.3g}'} | {cy} |")
            J["closed"][f"{name}|{z}"] = {"seeds_exc": st["seeds_A"], "seeds_sus": st["seeds_C"], "seeds_div": st["seeds_div"],
                                          "ratio_free": rf, "n_seeds": st["n_seeds"], "neg_work": cy, "diverged": st["diverged"]}
    (BASE / "subnet_mr_lbfgs_table.md").write_text("\n".join(L) + "\n")
    (BASE / "subnet_mr_lbfgs_table.json").write_text(json.dumps(J, indent=1, ensure_ascii=False, default=str))
    print("\n".join(L))


if __name__ == "__main__":
    {"driver": cmd_driver, "status": cmd_status, "table": cmd_table}[sys.argv[1]]()
