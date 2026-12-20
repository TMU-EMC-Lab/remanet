#!/usr/bin/env python3
"""E67 の報告用の run（Bouc–Wen 系，選んだ設定 × seed 0〜9）に，全モデル共通の全長の L-BFGS の仕上げを積む進行役（11-26 夕の案）.

鎖（scripts/e67_chain.py）には組み込まない（sq の選択・報告の流れに触れないため）。報告用の run の result.json がそろった seed から順に，
待ち行列へ e67f_<モデル>__<データ>__s<seed> のジョブを積む。仕上げの手順は scripts/e67_lbfgs_pilot.py（SUBNET は scripts/e67_lbfgs_subnet.py）
と同じで，止める判定の許容値と巡の数だけを引数で渡す。出力は <報告用の置き場>_lbfgs/<seed>/（仕上げの前の値は before/ と pilot.json に残る）.

どの組をどの走らせ役の種類（計算機）に回すかは runs_e67/finish_route に 1 行 1 組で書く：
  <データ>|<モデルの札> <種類> <compile 0|1> <1 本の時間の上限（時間）>
書いていない組は積まない（同じモデル・同じデータの組を 1 台にそろえるため）.

  python scripts/e67_finish_feed.py --rounds 30 --snap-round 20 [--tol-grad 0 --tol-change 0] [--apply] [--loop 600]
--apply を付けないときは，積むはずのジョブを表示するだけ。--snap-round 20 で，20 巡までで検証が最良の重み（best_r20.pt）と
その試験誤差も残す（巡の数を 20 に読み替えられるように）.
終わりの条件：Bouc–Wen 系の全 24 組の設定が決まり，全 seed のジョブが done か fail になったら，仕上げ専用の走らせ役（FIN_WORKERS）に
stop.<名前> を置いて抜ける（走っているジョブが終われば走らせ役も抜ける）。途中で止めるときは runs_e67/finish_feed.stop を置く.
"""
import os  # noqa: E401
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT))
import e67_plan as P  # noqa: E402
try:
    import e66_wait_notice as WN  # （研究室の待ち行列の部品。公開物には含めない）
except ImportError:
    WN = None
#  # noqa: E402（11-27 夕：まだ積む対象が残る種類のワーカーの届けを延ばす）

Q = ROOT / "runs_e66/_queue"
ROUTE = ROOT / "runs_e67/finish_route"
SUFFIX = "_lbfgs"
EXPECT = set()                                                # この回の見回りで，まだ積む・回す対象が残る種類（cfa・cfc・cfs）
FIN_WORKERS = ("serverC-fin", "serverD-fin", "serverB-fin")   # 仕上げ専用の走らせ役（種類 cfa・cfs・cfc。ほかのジョブは取らない）


def prio(hours):
    """待ち行列の札：仕上げ専用の種類の中で，重いものほど先（99950〜99959）."""
    return 99959 - min(9, int(hours // 5))
DS_PY = os.environ.get("DEEPSI_PYTHON", "python")


def route():
    r = {}
    if ROUTE.exists():
        for ln in ROUTE.read_text().splitlines():
            ln = ln.split("#")[0].split()
            if len(ln) >= 4:
                r[ln[0]] = {"kind": ln[1], "compile": ln[2] == "1", "hours": float(ln[3])}
    return r


def jstate(jid):
    if (Q / "done" / jid).exists():
        return "done"
    if (Q / "claim" / jid).is_dir():
        return "claim"
    if list((Q / "todo").glob(f"*__{jid}")):
        return "todo"
    if (Q / "fail" / jid).exists():
        return "fail"
    return "none"


def report_dirs(key, m, d, f):
    sel = P.SEL / f"{P.safe(key)}.final.json"
    if not sel.exists():
        return None
    j = json.loads(sel.read_text())
    ch = j.get("chosen")
    if not ch:
        return None
    rep = j.get("report") or {}
    if str(rep.get("source", "")).startswith("E66") and rep.get("dirs"):
        # 11-29：報告に E66 の 2 段目を使い回した組（1 周期の GRU と状態空間 NN）は，その置き場を使う。
        # 前は dir_report（E67 の置き場）だけを見ていたので，この 2 組には仕上げが積まれていなかった
        return [(int(Path(x).name[1:]), ROOT / x) for x in rep["dirs"]]
    c = P.cfg_of(m, ch["idx"])[3]
    return [(s, ROOT / P.dir_report(m, d, f, c, s)) for s in P.report_seeds(m, d)]   # dir_report は ROOT からの相対


def retry_old_error(jid, out):
    """--nan-safe なしの版で，直線探索の IndexError か NaN で終わった仕上げを積み直す（11-26 夕）。出力は runs_e67/_finish_err/ へ，
    done の印は runs_e67/_failbak/ へ移す（消さない）。積み直したら True."""
    pj, rj = out / "pilot.json", out / "result.json"
    if not pj.exists() or not rj.exists():
        return False
    p = json.loads(pj.read_text())
    if not (p.get("errors") or p.get("nonfinite")):
        return False
    if json.loads(rj.read_text()).get("args", {}).get("finetune", {}).get("nan_safe"):
        return False                                            # nan_safe の版でも落ちた：積み直さない（表で見る）
    dst = ROOT / "runs_e67/_finish_err" / out.parent.parent.name / out.parent.name / f"{out.name}_{time.strftime('%m%d%H%M%S')}"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(out), str(dst))
    bak = Path("runs_e67/_failbak"); bak.mkdir(parents=True, exist_ok=True)
    if (Q / "done" / jid).exists():
        shutil.move(str(Q / "done" / jid), str(bak / f"{jid}_{time.strftime('%m%d%H%M%S')}"))
    print("積み直す（--nan-safe なしで落ちた）", jid, "→", dst.relative_to(ROOT), flush=True)
    return True


def job_text(m, run, kind, compile_, hours, a, jid):
    rel = run.resolve().relative_to(ROOT) if run.is_absolute() else run
    tol = (f" --tol-grad {a.tol_grad:g} --tol-change {a.tol_change:g}" + (f" --snap-round {a.snap_round}" if a.snap_round else "")
           + " --nan-safe")                                          # 11-26 夕：試しの刻みで発散しても直線探索が落ちないように
    if m["runner"] == "subnet":
        cmd = (f"OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 10 {DS_PY} scripts/e67_lbfgs_subnet.py {rel} --rounds {a.rounds} "
               f"--max-iter {a.max_iter} --suffix {SUFFIX}{tol} --no-save-rounds")
    else:
        cmd = (f"python scripts/e67_lbfgs_pilot.py {rel} --rounds {a.rounds} --max-iter {a.max_iter} "
               f"--suffix {SUFFIX}{tol}{' --compile' if compile_ else ''}")
    return (f"# E66 kind={kind} cost={hours:.3f} mem=4.0 timeout={int(hours * 3600 * 2)}\n"
            f"# E67 の仕上げ（全長の L-BFGS，{a.rounds} 巡，許容値 grad {a.tol_grad:g}・change {a.tol_change:g}）。scripts/e67_finish_feed.py が積んだ\n"
            "cd ${REMANET_ROOT:-.} || exit 1\n"
            f"export TORCHINDUCTOR_CACHE_DIR=/tmp/remanet_{jid}_$(hostname -s)_$$; trap 'rm -rf \"$TORCHINDUCTOR_CACHE_DIR\"' EXIT\n"
            f"{cmd}\n")


def once(a):
    rt = route(); n_new = 0; summary = []; n_all = n_end = 0; complete = True
    for key, (m, d, f) in P.pairs().items():
        if d == "mrdamper":
            continue
        dirs = report_dirs(key, m, d, f)
        r = rt.get(key)
        if dirs is None:
            summary.append(f"{key}: 設定が未確定"); complete = False
            if r:
                EXPECT.add(r["kind"])
            continue
        ready = [(s, x) for s, x in dirs if (x / "result.json").exists()]
        states = {}
        for s, x in ready:
            jid = f"e67f_{m['key']}__{d}__s{s}"
            out = x.parent.parent / (x.parent.name + SUFFIX) / x.name
            st = jstate(jid)
            if st == "done" and a.apply and retry_old_error(jid, out):
                st = "none"
            states[st] = states.get(st, 0) + 1
            n_end += st in ("done", "fail")
            if r and st not in ("done", "fail"):
                EXPECT.add(r["kind"])
            if st != "none" or r is None:
                continue
            if (x.parent.parent / (x.parent.name + SUFFIX) / x.name / "pilot.json").exists():
                continue
            n_new += 1
            print(("積む " if a.apply else "（積まない）") + f"{jid} kind={r['kind']} compile={int(r['compile'])} {x.relative_to(ROOT)}")
            if a.apply:
                (Q / "jobs" / f"{jid}.sh").write_text(job_text(m, x.relative_to(ROOT), r["kind"], r["compile"], r["hours"], a, jid))
                (Q / "todo" / f"{prio(r['hours'])}__{jid}").touch()
        if r and len(ready) < len(dirs):
            EXPECT.add(r["kind"])                                       # 報告の run がまだそろっていない seed がある
        n_all += len(dirs)
        summary.append(f"{key}: 報告 {len(ready)}/{len(dirs)}，仕上げ {states}" + ("" if r else "，割り当てなし（finish_route）"))
    print("\n".join(summary)); print(time.strftime("%m-%d %H:%M:%S"), "新しく", n_new, "本，終わり", n_end, "/", n_all, flush=True)
    return complete and n_all > 0 and n_end == n_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, required=True); ap.add_argument("--max-iter", type=int, default=20)
    ap.add_argument("--tol-grad", type=float, default=0.0); ap.add_argument("--tol-change", type=float, default=0.0)
    ap.add_argument("--snap-round", type=int, default=0, help="この巡までの最良の重みと試験誤差も残す（0 で使わない）")
    ap.add_argument("--apply", action="store_true"); ap.add_argument("--loop", type=int, default=0, help="秒。0 なら 1 回だけ")
    a = ap.parse_args()
    while True:
        EXPECT.clear()
        finished = once(a)
        if a.apply and not finished:
            try:
                ren = WN.renew(EXPECT, "e67_finish_feed.py")
                print("  まだ積む・回す種類：", " ".join(sorted(EXPECT)) or "なし", "／届けを延ばした：", " ".join(ren) or "なし", flush=True)
                WN.noworker(lambda *x: print(" ", *x, flush=True), kinds=EXPECT)
            except Exception as ex:                                     # noqa: BLE001
                print("  届けの更新で例外", type(ex).__name__, str(ex)[:200], flush=True)
        if a.apply:                                                 # どのジョブをどの計算機で回したかを runs_e67/job_hosts.md に残す
            import subprocess
            subprocess.run([sys.executable, str(ROOT / "scripts/e67_job_hosts.py")], cwd=ROOT, capture_output=True)
        if finished and a.apply:
            for w in FIN_WORKERS:
                (Q / f"stop.{w}").touch()
            print("全部の仕上げが終わった。走らせ役に stop を置いて抜ける", FIN_WORKERS, flush=True); break
        if not a.loop:
            break
        if (ROOT / "runs_e67/finish_feed.stop").exists():
            print("stop"); break
        time.sleep(a.loop)


if __name__ == "__main__":
    main()
