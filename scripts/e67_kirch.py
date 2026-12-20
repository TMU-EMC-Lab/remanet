#!/usr/bin/env python3
"""E67：Kirchgässner の等価回路の型（oscsysid/kirch.py）を，MR ダンパで E67 と同じ手順で学習・選択・評価する（12-07）.

型（どれも速度の中心は物理の 0（vzero）。緩和の枝は 2 本）
  kirch_passive   ：フィードバックなし。どのパラメータでも 1 標本ごとに s(y − y0)Δq ≥ ΔH（scripts/e67_kirch_check.py）
  kirch_classical ：Kirchgässner の古典の回路（平均場のフィードバックつき。保証なし）
  kirch_hyper     ：ゲインスケジュールの回路（MLP が素子の値を標本ごとにずらす。play は 6 個。保証なし）
探索（全モデルと同じ規則。各 24 通り＋端の延長 1 段）
  kirch_passive・kirch_classical：規模 n_play 6/12/24/48（延長 3・96）× 学習率 1e-3/3e-3/1e-2（延長 3e-4・3e-2）× 項目（並列の線形粘性 なし・あり）
  kirch_hyper：規模 hidden 8/16/32/64（延長 4・96）× 同じ学習率 × 同じ項目
  選ぶ値は val_rmse（検証の区間 [1600, 2000)）の中央値。scripts/e67_mr_valsel.py・e67_pi_nonneg.py の MR と同じ：
  1 段目 seed 100〜102 → 最良が格子の端なら 1 段だけ延長 → 上位 5 設定を seed 100〜109（失敗は除く。半分以上が失敗なら ∞）
  → 中央値が最小の設定（同点は e67_plan.rank_key）→ 報告用の seed 0〜29
報告のあと：閉ループ（mr_closed_loop.py，168 配置，seed 0〜9），残る力（e55_small_hold.py mr，seed 0〜9），周期入力の仕事（cyclework_reeval.py mr112）。
  閉ループと残る力は scripts/e67_kirch_wrap.py を通す（評価のスクリプトは変えない）

置き場：runs_e67/mrdamper/<cond>_E67vs/s<seed>（探索），<cond>_E67v/s<seed>（報告），
  評価は runs_e67/_mr_closed/<札>，runs_e67/_mr_hold，runs_e67/_mr_cyc/<札>（札 = kirch_passive，kirch_classical，kirch_hyper），
  記録と待ち行列は runs_e67/_kirch/（kirch_state.json，q：jobs/<札>__<名前>.sh，bodies/<名前>.sh，lock，done，logs，cancelled）
ワーカー：jobs/E67_kirch_worker.sh（どのジョブも CPU の 1 スレッド）

自動で止まる作り
  driver は 1 本だけ起動する。期限（既定 18 時間。--hours）を過ぎた段は待たずにその型を打ち切り，新しいジョブは積まない。
  終わるとき（正常・例外・SIGTERM・期限切れのどれでも）に，自分が積んでまだ誰も取っていないジョブを q/cancelled へ外し，q/ALLDONE を置く。
  ワーカーは ALLDONE があって取れるジョブがなければ止まる。仕事のない状態が続いたとき・期限を過ぎたときも自分で止まる（ワーカーの冒頭）

  python scripts/e67_kirch.py show                          # 格子・置き場・ジョブの例を出す（何も積まない）
  python scripts/e67_kirch.py driver [--hours 18] [--only kirch_passive,kirch_hyper]
  python scripts/e67_kirch.py status
  python scripts/e67_kirch.py table                         # runs_e67/_final/kirch_mr_tables.md／.json
"""
from __future__ import annotations

import argparse
import json
import math
import signal
import statistics
import sys
import threading
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT))
import make_e66_jobs as MJ  # noqa: E402
from make_e66_jobs import I, PY, S  # noqa: E402
import e67_plan as P  # noqa: E402

BASE = ROOT / "runs_e67/_kirch"
Q = BASE / "q"
QREL = "runs_e67/_kirch/q"
STATE = BASE / "kirch_state.json"
DEADLINE_H = 18
SEEDS1, SEEDS_N, SEEDS10 = P.SEEDS1, P.SEEDS_N, P.SEEDS10
REPORT_MR = list(range(30))
CLOSED_SEEDS = list(range(10))
# サーバの scripts/e67_pi_nonneg.py と同じ（12-07 に serverA の $REMANET_ROOT で確かめた）
ENV_CPU = ("cd ${REMANET_ROOT:-.} || exit 1\n"
           "export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OSC_THREADS=1 TQDM_DISABLE=1 CUDA_VISIBLE_DEVICES=\n")
PP_SCIPY = "export PYTHONPATH=$SCIPY_PYTHONPATH\n"

# ---- 型（make_e66_jobs の表と同じ形の項目。P.cfg_of・P.mr_unit・P.rank_key・P.ext_configs をそのまま使う） ---------------------
VISCOUS = [I("なし", {"viscous": False}), I("あり", {"viscous": True})]


def _model(key, name, mdl, sizes, ext, cur, why):
    return dict(key=key, name=name, data=MJ.MR, runner="mr", model=mdl, base={}, sizes=sizes, ext=ext, item_name="並列の線形粘性",
                items=VISCOUS, cur=cur, why=why, lrs=MJ.LR_MR, extra="", py=PY, seeds2=None, vel="zero", compile=False, var=None)


# est：1 本の時間の目安 [h]（CPU 1 スレッド）。12-07 に Mac で 1 標本の時間を PI 型（n_ops 16，est 0.4）と比べた：
# kirch_passive・kirch_classical は 0.75 倍（n_play によらずほぼ同じ），kirch_hyper は 1.9 倍（hidden によらずほぼ同じ）
_PLAY = ([S(str(n), {"n_play": n}, est=0.35) for n in (6, 12, 24, 48)], (S("3", {"n_play": 3}, est=0.35), S("96", {"n_play": 96}, est=0.4)))
MODELS = {
    "kirch_passive": _model("kirch_passive", "等価回路（フィードバックなし，受動的）", "kirch_passive", *_PLAY, (0, 1, 0),
                            "規模は粘性のある play の数（緩和の枝は 2 本）。項目は並列の線形粘性 c_v Δq。速度の中心は物理の 0 に固定（保証の条件）"),
    "kirch_classical": _model("kirch_classical", "等価回路（Kirchgässner の古典の回路）", "kirch_classical", *_PLAY, (0, 1, 0),
                              "kirch_passive と同じ規模と項目。平均場のフィードバックつき（保証なし）"),
    "kirch_hyper": _model("kirch_hyper", "等価回路（Kirchgässner のゲインスケジュール）", "kirch_hyper",
                          [S(str(h), {"hidden": h}, est=0.8) for h in (8, 16, 32, 64)], (S("4", {"hidden": 4}, est=0.8), S("96", {"hidden": 96}, est=0.9)),
                          (1, 1, 0), "規模はゲインスケジュールの MLP の幅（2 層。play は 6 個，緩和の枝は 2 本）。項目は kirch_passive と同じ"),
}
KEYS = list(MODELS)


class Deadline(Exception):
    """期限切れ（その型の残りの段を打ち切る）."""


def log(*a):
    print(time.strftime("%m-%d %H:%M:%S"), *a, flush=True)


def read(rd):
    try:
        return json.loads((ROOT / rd / "result.json").read_text())
    except (OSError, ValueError):
        return None


# ---- 待ち行列 -------------------------------------------------------------------------------------------------
MINE = set()                                                      # この driver が積んだ（または待った）ジョブの名前


def put(prio, name, body, timeout):
    """jobs/<札>__<名前>.sh（timeout で bodies/<名前>.sh を呼ぶだけ）。積んであれば札だけ上げる."""
    for d in ("jobs", "bodies", "lock", "done", "logs", "cancelled"):
        (Q / d).mkdir(parents=True, exist_ok=True)
    MINE.add(name)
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
    """全部の done がそろうまで待つ。期限を過ぎたら Deadline."""
    names = [n for n in names if n]
    while True:
        if all((Q / "done" / n).exists() for n in names):
            bad = [n for n in names if (Q / "done" / n).read_text().strip() != "0"]
            if bad:
                log(what, "終了コードが 0 でないジョブ", len(bad), bad[:5])
            return
        if time.time() >= t_end:
            left = sum(not (Q / "done" / n).exists() for n in names)
            log(what, "期限切れ：残り", left)
            raise Deadline(f"期限切れ（{what}，残り {left} 本）")
        time.sleep(60)


def purge_unstarted():
    """この driver が積んだジョブのうち，まだ誰も取っていないものを q/cancelled へ外す（ワーカーと同じ mkdir lock で取り合う）."""
    n = 0
    for f in sorted((Q / "jobs").glob("*.sh")) if (Q / "jobs").exists() else []:
        name = f.stem.split("__", 1)[1]
        if name not in MINE or (Q / "done" / name).exists():
            continue
        lk = Q / "lock" / name
        try:
            lk.mkdir()
        except OSError:                                             # ワーカーが取っている（実行中）
            continue
        try:
            f.rename(Q / "cancelled" / f.name); n += 1
        except OSError:
            pass
        lk.rmdir()
    return n


# ---- 学習 ---------------------------------------------------------------------------------------------------------
def mr_dir(m, idx, seed, report):
    c = P.cfg_of(m, idx)[3]
    return P.dir_report(m, "mrdamper", "v", c, seed) if report else P.dir_search(m, "mrdamper", "v", c, seed)


def mr_value(m, idx, seed, report=False, key="val_rmse"):
    r = read(mr_dir(m, idx, seed, report))
    if r is None or "failed" in r:
        return math.inf, ("result.json がない" if r is None else str(r["failed"]))
    v = r.get(key)
    if v is None or not math.isfinite(float(v)):
        return math.inf, f"{key} = {v}"
    return float(v), None


def mr_collect(m, idxs, seeds, key="val_rmse"):
    rows = []
    for idx in idxs:
        c = P.cfg_of(m, idx)[3]
        vals, fails, np_ = [], [], None
        for s in seeds:
            v, why = mr_value(m, idx, s, False, key)
            vals.append(v)
            if why:
                fails.append(f"s{s}: {why}")
            r = read(mr_dir(m, idx, s, False))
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


def train_name(m, idx, seed, report):
    c = P.cfg_of(m, idx)[3]
    return f"c_{'r' if report else 's'}__{c['cond']}__s{seed}"


def train_unit(m, idx, seed, report):
    return P.mr_unit("kirch", m, "v", idx, seed, report)


def mr_train(prio, m, idx, seed, report):
    if read(mr_dir(m, idx, seed, report)) is not None:
        return None
    u = train_unit(m, idx, seed, report)
    return put(prio, train_name(m, idx, seed, report), u["body"], max(u["timeout"], 6 * 3600))


# ---- 評価 ---------------------------------------------------------------------------------------------------------
def eval_bodies(cond, tag):
    """(名前, 本体, 時間切れ [s]) の列：閉ループ・残る力（seed 0〜9）と周期入力の仕事（112 通り × seed 0〜9 を 1 本で）."""
    od, oy, oh = f"runs_e67/_mr_closed/{tag}", f"runs_e67/_mr_cyc/{tag}", "runs_e67/_mr_hold"
    out = []
    for s in CLOSED_SEEDS:
        out.append((f"c_mrclosed_{tag}__s{s}", ENV_CPU + PP_SCIPY +
                    f"[ -f {od}/res_gru_s{s}.json ] || {PY} scripts/e67_kirch_wrap.py closed --model gru --cond {cond} "
                    f"--roots runs_e67 --seed {s} --out {od}\n[ -f {od}/res_gru_s{s}.json ]\n", 3 * 3600))
        out.append((f"c_mrhold_{tag}__s{s}", ENV_CPU + PP_SCIPY +
                    f"ls {oh}/small_mr_{cond}_s{s}.json >/dev/null 2>&1 || {PY} scripts/e67_kirch_wrap.py hold mr --key {tag} "
                    f"--cond {cond} --seed {s} --roots runs_e67 --out {oh}\nls {oh}/small_mr_{cond}_s{s}.json\n", 4 * 3600))
    out.append((f"c_mrcyc_{tag}", ENV_CPU + PP_SCIPY +
                f"[ -f {oy}/mr112_00.json ] || {PY} scripts/cyclework_reeval.py mr112 --only 0 --cond {cond} "
                f"--roots runs_e67 --out {oy} -P 1\n[ -f {oy}/mr112_00.json ]\n", 12 * 3600))
    return out


# ---- 1 つの型の流れ -----------------------------------------------------------------------------------------------
def save(res, lock, key, out):
    with lock:
        res[key] = out
        BASE.mkdir(parents=True, exist_ok=True)
        tmp = STATE.with_suffix(".tmp")
        tmp.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))
        tmp.replace(STATE)


def flow(key, t_end, res, lock):
    m = MODELS[key]
    out = {"model": key, "name": m["name"], "stage": "1 段目"}
    try:
        grid = P.grid_idx(m)
        save(res, lock, key, out)
        wait([mr_train(20, m, i, s, False) for i in grid for s in SEEDS1], t_end, f"{key} 1 段目")
        rows1 = mr_collect(m, grid, SEEDS1)
        b1 = best(rows1, m)
        ext = [list(i) for i in P.ext_configs(b1, m)] if b1 else []
        out.update(stage="延長", stage1_best=b1["cond"] if b1 else None, extension=[P.cfg_of(m, i)[3]["cond"] for i in ext], stage1=rows1)
        save(res, lock, key, out)
        wait([mr_train(20, m, i, s, False) for i in ext for s in SEEDS1], t_end, f"{key} 延長")
        rows1e = rows1 + mr_collect(m, ext, SEEDS1)
        top = sorted([r for r in rows1e if math.isfinite(r["median"])], key=lambda r: P.rank_key(r, m["cur"]))[:P.N_TOP]
        out.update(stage="絞り込み", top5=[r["cond"] for r in top], stage1=rows1e)
        save(res, lock, key, out)
        wait([mr_train(15, m, r["idx"], s, False) for r in top for s in SEEDS10], t_end, f"{key} 絞り込み")
        rows10 = narrow10(mr_collect(m, [r["idx"] for r in top], SEEDS10))
        ch = best(rows10, m)
        out["narrow"] = rows10
        if ch is None:
            out["error"] = "選べる設定がない"
            return
        out.update(stage="報告用", chosen=ch["cond"], chosen_idx=ch["idx"], chosen_median10=ch["median"], n_params_model=ch["n_params_model"])
        save(res, lock, key, out)
        wait([mr_train(10, m, ch["idx"], s, True) for s in REPORT_MR], t_end, f"{key} 報告用")
        st = {}
        for k in ("test_rmse", "val_rmse"):
            vals, fails = [], []
            for s in REPORT_MR:
                v, why = mr_value(m, ch["idx"], s, True, k)
                (fails.append(s) if why else vals.append(v))
            st[k] = {"n": len(vals), "fails": fails, "vals": vals}
            if vals:
                st[k].update(median=statistics.median(vals), min=min(vals), max=max(vals))
        cond = Path(mr_dir(m, ch["idx"], 0, True)).parent.name
        out.update(stage="評価", report=st, report_cond=cond, closed_tag=key)
        save(res, lock, key, out)
        wait([put(5, n, b, to) for n, b, to in eval_bodies(cond, key)], t_end, f"{key} 評価")
        out.update(stage="済み", evals_done=True)
    except Deadline as e:
        out["error"] = str(e)
    except Exception as e:                                          # noqa: BLE001
        traceback.print_exc()
        out["error"] = f"{type(e).__name__}: {e}"
    finally:
        save(res, lock, key, out)
        log(key, "済み" if out.get("evals_done") else "打ち切り", out.get("chosen"), out.get("error", ""))


# ---- コマンド -------------------------------------------------------------------------------------------------------
def cmd_show():
    n_s1 = n_all = 0
    for key, m in MODELS.items():
        grid = P.grid_idx(m)
        assert len(grid) == 24 and len({P.cfg_of(m, i)[3]["cond"] for i in grid}) == 24
        n_s1 += len(grid) * len(SEEDS1)
        n_all += len(grid) * len(SEEDS1) + P.N_TOP * len(SEEDS_N) + len(REPORT_MR) + 2 * len(CLOSED_SEEDS) + 1
        print(f"== {key}（{m['name']}）：規模 {[s['label'] for s in m['sizes']]}（延長 {[s['label'] for s in m['ext']]}）× 学習率 {m['lrs']}"
              f"（延長 {list(MJ.LR_EXT[tuple(m['lrs'])])}）× {m['item_name']} {[i['label'] for i in m['items']]}，今の値の番号 {m['cur']}")
        for idx in grid:
            c = P.cfg_of(m, idx)[3]
            print(f"  {idx} {c['cond']}")
        for idx in ([-1, 1, 0], [len(m["sizes"]), 1, 1], [1, -1, 0], [1, len(m["lrs"]), 1]):
            print("  延長の例", idx, P.cfg_of(m, idx)[3]["cond"])
        c = P.cfg_of(m, list(m["cur"]))[3]
        print("  探索の置き場：", P.dir_search(m, "mrdamper", "v", c, 100))
        print("  報告の置き場：", P.dir_report(m, "mrdamper", "v", c, 0))
    m = MODELS["kirch_passive"]
    u = train_unit(m, [1, 1, 1], 100, False)
    print("\n例（学習。待ち行列の名前", train_name(m, [1, 1, 1], 100, False), "，時間切れ", max(u["timeout"], 6 * 3600), "s）：\n" + u["body"])
    cond = Path(mr_dir(m, [1, 1, 1], 0, True)).parent.name
    ev = eval_bodies(cond, "kirch_passive")
    for n, b, to in (ev[0], ev[1], ev[-1]):
        print(f"例（評価。{n}，時間切れ {to} s）：\n{b}")
    print(f"ジョブの数：1 段目 {n_s1} 本，全体で約 {n_all} 本＋延長（型ごとに最大 2 設定 × 3 本）。待ち行列 {QREL}，状態 {STATE.relative_to(ROOT)}，期限 {DEADLINE_H} 時間")


def cmd_driver(hours, only):
    keys = [k for k in KEYS if only is None or k in only]
    if only and set(only) - set(KEYS):
        raise SystemExit(f"--only：知らない型 {sorted(set(only) - set(KEYS))}")
    t_end = time.time() + hours * 3600
    BASE.mkdir(parents=True, exist_ok=True)
    Q.mkdir(parents=True, exist_ok=True)
    (Q / "ALLDONE").unlink(missing_ok=True)                         # 前の回の印が残っていると，ワーカーがすぐ止まる

    def on_term(sig, frm):                                          # SIGTERM でも finally を通す
        raise SystemExit(f"signal {sig}")
    signal.signal(signal.SIGTERM, on_term)
    try:
        res = json.loads(STATE.read_text())
    except (OSError, ValueError):
        res = {}
    lock = threading.Lock()
    th = [threading.Thread(target=flow, args=(k, t_end, res, lock), daemon=True) for k in keys]   # daemon：main が抜ければ一緒に止まる
    try:
        log("driver 開始：", keys, f"期限 {hours} 時間")
        for t in th:
            t.start(); time.sleep(2)
        for t in th:
            while t.is_alive():
                t.join(30)
        log("全部済み")
    finally:
        try:
            n = purge_unstarted()
            if n:
                log("取られていないジョブを外した：", n)
        finally:
            (Q / "ALLDONE").write_text(time.strftime("%m-%d %H:%M:%S\n"))
            log("ALLDONE を置いた")


def cmd_status():
    jobs = sorted(p.stem.split("__", 1)[1] for p in (Q / "jobs").glob("*.sh"))
    done = {p.name: p.read_text().strip() for p in (Q / "done").glob("*")}
    lock = {p.name for p in (Q / "lock").glob("*")}
    run = [j for j in jobs if j in lock and j not in done]
    bad = {j: v for j, v in done.items() if v != "0"}
    print(f"積んだ {len(jobs)}，済み {sum(j in done for j in jobs)}，実行中 {len(run)}，外した {len(list((Q / 'cancelled').glob('*.sh')))}，失敗 {len(bad)}")
    for j in run:
        try:
            print("  実行中", j, (Q / "lock" / j / "host").read_text().strip())
        except OSError:
            print("  実行中", j)
    for j, v in sorted(bad.items()):
        print("  失敗", j, v)
    try:
        st = json.loads(STATE.read_text())
    except (OSError, ValueError):
        st = {}
    for k in KEYS:
        s = st.get(k) or {}
        print(f"{k}：段 {s.get('stage', '–')}，1 段目の最良 {s.get('stage1_best')}，選んだ設定 {s.get('chosen')}，"
              f"報告の試験誤差の中央値 {((s.get('report') or {}).get('test_rmse') or {}).get('median')}，{s.get('error', '')}")
    print("ALLDONE" if (Q / "ALLDONE").exists() else "（ALLDONE なし）", "／ stop あり" if list(Q.glob("stop*")) else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["show", "driver", "status", "table"])
    ap.add_argument("--hours", type=float, default=DEADLINE_H, help="driver の期限 [h]（既定 18）")
    ap.add_argument("--only", default=None, help="driver：型を絞る（カンマ区切り）")
    a = ap.parse_args()
    if a.cmd == "driver":
        cmd_driver(a.hours, a.only.split(",") if a.only else None)
    elif a.cmd == "table":
        import e67_kirch_table as T
        T.main()
    else:
        {"show": cmd_show, "status": cmd_status}[a.cmd]()


if __name__ == "__main__":
    main()
