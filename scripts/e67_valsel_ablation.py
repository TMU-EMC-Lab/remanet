#!/usr/bin/env python3
"""E67：MR ダンパの RemaNet を検証誤差で選び直した設定（scripts/e67_mr_valsel.py の valsel.json）で，設計要素を外した型
（アブレーション）を学習し直して評価する.

手順は scripts/e67_ablation_jobs.py の mr_ablation と同じ（型の定義 VARIANTS_MR，mrdamper.py の学習，評価の台本と引数をそのまま使う）。
違うのは主の設定だけ：選び直した RemaNet の報告用の run（runs_e67/mrdamper/<report_cond>/s0/result.json の model_kw）。
  型：none（緩和なし），input（静止でも正の緩和率），free（順序なし），quad（2 次の蓄積関数），zpath（|z| だけの緩和）
  学習：30 seed（0〜29），置き場 runs_e67/mrdamper/<条件>_vzero_lr<学習率>_E67vabl/s<seed>
  評価（seed 0〜9）：閉ループ（mr_closed_loop.py --model proposed，runs_e67/_mr_closed/vabl_<型>），残る力（e55_small_hold.py mr，
    runs_e67/_mr_hold。選び直した主の RemaNet も），周期入力の仕事（cyclework_reeval.py mr112，runs_e67/_mr_cyc/vabl_<型>）
待ち行列：runs_e67/_valsel_abl/q（jobs/E67_subnet_mr_worker.sh に置き場を渡して使う）。投入役は 1 本で，前の段がそろいしだい積み，
  全部が済むか期限（既定 30 時間）で ALLDONE を置いて抜ける.
  python scripts/e67_valsel_ablation.py show      # 主の設定と条件の名前を表示（何も積まない）
  python scripts/e67_valsel_ablation.py driver    # 投入役
  python scripts/e67_valsel_ablation.py status
  python scripts/e67_valsel_ablation.py table     # runs_e67/_final/mr_ablation_valsel.md と .json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT))
import e67_ablation_jobs as AB  # noqa: E402
import e67_plan as P  # noqa: E402
from make_e66_jobs import kwname  # noqa: E402

BASE = ROOT / "runs_e67/_valsel_abl"
Q = BASE / "q"
VALSEL = ROOT / "runs_e67/_mr_valsel/valsel.json"
PY = AB.PY
SEEDS = list(range(30)); EVAL_SEEDS = list(range(10))
DEADLINE_H = 30.0


def log(*a):
    BASE.mkdir(parents=True, exist_ok=True)
    s = time.strftime("%m-%d %H:%M:%S ") + " ".join(str(x) for x in a)
    print(s, flush=True)
    with open(BASE / "driver.log", "a") as f:
        f.write(s + "\n")


def main_setting():
    o = json.loads(VALSEL.read_text())["rema_mr_sq_e001"]
    cond = o["report_cond"]
    a = json.loads((ROOT / "runs_e67/mrdamper" / cond / "s0" / "result.json").read_text())["args"]
    return o, cond, json.loads(a["model_kw"]), float(a["lr"])


def conds():
    o, cmain, kw0, lr = main_setting()
    tag = f"_vzero_lr{lr:.0e}_E67vabl"
    c = {v: (kwname("hystport", fn(kw0)) + tag, fn(kw0)) for v, fn in AB.VARIANTS_MR.items()}
    return o, cmain, kw0, lr, tag, c


def put(prio, name, text):
    for d in ("jobs", "bodies", "lock", "done", "logs"):
        (Q / d).mkdir(parents=True, exist_ok=True)
    if list((Q / "jobs").glob(f"*__{name}.sh")):
        return False
    (Q / "bodies" / f"{name}.sh").write_text("#!/bin/bash\nexport CUDA_VISIBLE_DEVICES=\n" + text)   # set -u は付けない（P.wrap の環境が未設定の変数を読む）。GPU は使わない（主の学習と同じく CPU）
    (Q / "jobs" / f"{prio:03d}__{name}.sh").write_text(f"exec bash runs_e67/_valsel_abl/q/bodies/{name}.sh\n")
    return True


def state(name):
    f = Q / "done" / name
    if f.exists():
        return "ok" if f.read_text().strip() == "0" else "fail"
    return "run" if (Q / "lock" / name).exists() else ("wait" if list((Q / "jobs").glob(f"*__{name}.sh")) else "none")


def ok_run(cond, s):
    return (ROOT / "runs_e67/mrdamper" / cond / f"s{s}" / "result.json").exists()


def feed():
    """積めるものを積み，残りの数を返す."""
    o, cmain, kw0, lr, tag, C = conds()
    left = 0
    for v, (cond, kw) in C.items():
        kwj = json.dumps(kw, separators=(",", ":"))
        for s in SEEDS:
            rd = f"runs_e67/mrdamper/{cond}/s{s}"
            body = (f"timeout 21600 nice -n 10 {PY} -u scripts/mrdamper.py --model hystport --model-kw '{kwj}' --vel-center zero --compile "
                    f"--seed {s} --lr {lr} --tag {tag} --out-root runs_e67")
            put(20 if s < 10 else 40, f"tr_{v}__s{s}", P.wrap(body, [rd], PY))
            left += state(f"tr_{v}__s{s}") not in ("ok", "fail")
    for v, (cond, kw) in list(C.items()) + [("main", (cmain, None))]:
        ready = [s for s in EVAL_SEEDS if ok_run(cond, s)]
        for s in ready:
            if v != "main":
                od = f"runs_e67/_mr_closed/vabl_{v}"
                put(10, f"cl_{v}__s{s}", AB.MR_ENV + f"[ -f {od}/res_proposed_s{s}.json ] || timeout 7200 nice -n 10 {PY} scripts/mr_closed_loop.py "
                    f"--model proposed --cond {cond} --roots runs_e67 --seed {s} --out {od}\n[ -f {od}/res_proposed_s{s}.json ]\n")
            oh = "runs_e67/_mr_hold"
            put(10, f"ho_{v}__s{s}", AB.ENVC + f"ls {oh}/small_mr_{cond}_s{s}.json >/dev/null 2>&1 || timeout 14400 nice -n 10 {PY} "
                f"scripts/e55_small_hold.py mr --key {v} --cond {cond} --seed {s} --roots runs_e67 --out {oh} --compile\n"
                f"ls {oh}/small_mr_{cond}_s{s}.json\n")
        if v != "main" and len(ready) == len(EVAL_SEEDS):
            oy = f"runs_e67/_mr_cyc/vabl_{v}"
            put(5, f"cy_{v}", AB.MR_ENV + f"[ -f {oy}/mr112_00.json ] || timeout 36000 nice -n 10 {PY} scripts/cyclework_reeval.py mr112 --only 0 "
                f"--cond {cond} --roots runs_e67 --out {oy}\n[ -f {oy}/mr112_00.json ]\n")
        # 評価が積めていない（学習が済んでいない／失敗）分
        for s in EVAL_SEEDS:
            names = ([f"cl_{v}__s{s}"] if v != "main" else []) + [f"ho_{v}__s{s}"]
            for n in names:
                st = state(n)
                if st == "none":
                    if v == "main" or state(f"tr_{v}__s{s}") != "fail":
                        left += 1
                elif st not in ("ok", "fail"):
                    left += 1
        if v != "main":
            st = state(f"cy_{v}")
            if st in ("run", "wait") or (st == "none" and not any(state(f"tr_{v}__s{s}") == "fail" for s in EVAL_SEEDS)):
                left += 1
    return left


def cmd_show():
    o, cmain, kw0, lr, tag, C = conds()
    print("選び直した主：", cmain, kw0, "学習率", lr, "変わる", o.get("changed"), "今（テスト誤差で選んだ）", o.get("test_rule_choice"))
    for v, (c, kw) in C.items():
        print(v, c, kw, "既存の run", sum(ok_run(c, s) for s in SEEDS))


def cmd_driver():
    t_end = time.time() + DEADLINE_H * 3600
    log("投入役を始めた")
    try:
        while time.time() < t_end:
            if (Q / "stop").exists():
                log("stop"); break
            left = feed()
            if left == 0:
                log("全部済んだ"); break
            time.sleep(120)
        else:
            log("期限")
    finally:
        Q.mkdir(parents=True, exist_ok=True)
        (Q / "ALLDONE").write_text(time.strftime("%m-%d %H:%M:%S\n"))
        log("ALLDONE を置いた")


def cmd_status():
    n = {}
    for f in (Q / "jobs").glob("*.sh"):
        nm = f.stem.split("__", 1)[1]
        st = state(nm); n[st] = n.get(st, 0) + 1
    print(n, "ALLDONE" if (Q / "ALLDONE").exists() else "")
    for f in sorted((Q / "done").glob("*")):
        if f.read_text().strip() != "0":
            print("失敗", f.name, f.read_text().strip())


def cmd_table():
    """主と 5 つの型を，選び直した設定（主）とテスト誤差で選んだ設定（参考，*_E67abl）で並べる
    （runs_e67/_final/mr_ablation_valsel.md と .json）。試験誤差は 30 seed，閉ループ・負の仕事・残る力は seed 0〜9."""
    import os
    import statistics as st_
    import numpy as np
    import e55_ablation as A
    import e67_mr_closed_table as CT
    hr = BASE / "holdroot"
    hr.mkdir(parents=True, exist_ok=True)
    if not (hr / "small_hold").exists():
        os.symlink(os.path.relpath(ROOT / "runs_e67/_mr_hold", hr), hr / "small_hold")

    def mm(v, nd=3):
        v = [x for x in v if isinstance(x, (int, float)) and np.isfinite(x)]
        if not v:
            return "–"
        return f"{st_.median(v):.{nd}g}（{min(v):.{nd}g}〜{max(v):.{nd}g}）"

    def one(cond, ctag, ytag):
        rs = [json.loads(f.read_text()) for f in sorted((ROOT / "runs_e67/mrdamper" / cond).glob("s*/result.json"))]
        rs = [r for r in rs if "failed" not in r and np.isfinite(r.get("test_rmse", np.nan))]
        rec = {"cond": cond, "n": len(rs), "test_N": [r["test_rmse"] for r in rs], "val_N": [r.get("val_rmse") for r in rs],
               "n_params": next((r.get("n_params_model", r.get("n_params")) for r in rs), None)}
        d = ROOT / "runs_e67/_mr_closed" / ctag
        keys = {f.name[4:f.name.rindex("_s")] for f in d.glob("res_*_s*.json")} if d.exists() else set()
        if len(keys) == 1:
            s_, rt, exc = CT.closed(d, keys.pop())
            rec["closed"] = {"n_seeds": s_["n_seeds"], "n_A": s_["n_A"], "n_C": s_["n_C"], "n_div": s_["n_div"], "ratio_free": rt}
        cf = sorted((ROOT / "runs_e67/_mr_cyc" / ytag).glob("mr112_*.json"))
        rec["neg_work"] = CT.cyc(cf[0]) if cf else None
        rec["hold"] = [float(x) for x in (A.mr_hold(hr, cond) or [])]
        return rec

    o, cmain, kw0, lr, tag, C = conds()
    old = {v: kwname("hystport", fn(json.loads(json.loads((ROOT / "runs_e67/mrdamper" / o["test_rule_choice"].replace("_vzero_lr3e-03", "_vzero_lr3e-03_E67v") / "s0" / "result.json").read_text())["args"]["model_kw"]))) + "_vzero_lr3e-03_E67abl"
           for v, fn in AB.VARIANTS_MR.items()}
    LAB = {"main": "主（RemaNet）", "none": "緩和なし", "input": "静止でも正の緩和率", "free": "順序なし", "quad": "2 次の蓄積関数", "zpath": "|z| だけの緩和"}
    R = {"val": {"main": one(cmain, o.get("closed_tag") or "remanet_val", o.get("closed_tag") or "remanet_val")},
         "test": {"main": one(o["test_rule_choice"] + "_E67v", "remanet", "remanet")}}
    for v, (cond, kw) in C.items():
        R["val"][v] = one(cond, f"vabl_{v}", f"vabl_{v}")
        R["test"][v] = one(old[v], f"abl_{v}", f"abl_{v}")
    L = ["# MR ダンパ：設計要素を外した型（自動生成：scripts/e67_valsel_ablation.py table）", "",
         f"主の設定を検証誤差で選び直した RemaNet（{cmain}）にして学習し直したもの（論文で報告する設定）と，テスト誤差で選んだ設定（{o['test_rule_choice']}）の"
         "もの（選び方への感度を見るための参考）。試験誤差と検証誤差は 30 seed の中央値（最小〜最大）[N]。閉ループと負の仕事は seed 0〜9（scripts/e67_mr_closed_table.py と同じ定義）。"
         "残る力は速度 0 で 1000 s 保持したあとの力の残り（scripts/e55_ablation.py の mr_hold と同じ：seed ごとの中央値，その seed の中央値（最小〜最大））。", ""]
    for which, title in (("val", "主の設定を検証誤差で選んだもの（論文で報告する設定）"), ("test", "主の設定をテスト誤差で選んだもの（参考）")):
        L += [f"## {title}", "", "| 型 | 条件 | パラメータ数 | seed | 試験誤差 [N] | 検証誤差 [N] | 超過 | 持続 | 発散 | 最大比 | 負の仕事 | 残る力（seed） |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for v in ["main"] + list(C):
            x = R[which][v]; c = x.get("closed", {})
            L.append(f"| {LAB[v]} | {x['cond']} | {x['n_params']} | {x['n']} | {mm(x['test_N'])} | {mm(x['val_N'])} | {c.get('n_A', '–')} | {c.get('n_C', '–')} | "
                     f"{c.get('n_div', '–')} | {c.get('ratio_free', '–')} | {x['neg_work'] or '–'} | {mm(x['hold'])}（{len(x['hold'])}） |")
        L.append("")
    txt = "\n".join(L) + "\n"
    (ROOT / "runs_e67/_final/mr_ablation_valsel.md").write_text(txt)
    (ROOT / "runs_e67/_final/mr_ablation_valsel.json").write_text(json.dumps(R, ensure_ascii=False, indent=1))
    print(txt)


if __name__ == "__main__":
    {"show": cmd_show, "driver": cmd_driver, "status": cmd_status, "table": cmd_table}[sys.argv[1]]()
