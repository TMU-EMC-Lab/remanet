#!/usr/bin/env python3
"""E67 の run に閉ループの評価（E58 と同じ：標本値の接続 scripts/e58_eval_closed.py とポート scripts/e58_eval_closed_port.py）を
かけるジョブを積む.

評価の中身は E58 のまま（構造 70 通り：free 24，free_k3 8，forced 24，forced_k3 8，pulse 6。参照解は runs/_e58_ref の既存のもの）。
結果は runs_e67/_closed/<データ>/<条件>/<seed>/e58_closed.json と e58_closed_port.json（run のフォルダには書かない）。
ポートの形がないモデルは，理由だけを書いた e58_closed_port.json が置かれる。済んだものは評価し直さない（E58 の --force なし）.
ジョブは e67c_<札>__<データ>__<seed>，種類 cev の走らせ役が取る。表は scripts/e67_closed_table.py.

  python scripts/e67_closed_jobs.py --preset now [--apply]      # 11-26 夜の先行の評価（今ある重み）
  python scripts/e67_closed_jobs.py --preset report [--data boucwen_v1_1p ...] [--apply]   # 本番：報告用の run と仕上げのあと
--preset report は，Bouc–Wen 系の組のうち設定が決まったものの報告用の run（result.json がある seed）と，その仕上げ（<置き場>_lbfgs，
pilot.json がある seed）を積む。何度回してもよい（積んだジョブ・済んだジョブは積まない）。
"""
import os  # noqa: E401
import argparse
import glob
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT))

Q = ROOT / "runs_e66/_queue"
OUT = "runs_e67/_closed"
REF = "runs/_e58_ref"
KIND = "cev"
MAIN_PY = os.environ.get("REMANET_PYTHON", "python")
DS_PY = os.environ.get("DEEPSI_PYTHON", "python")
SQ1P = "boucwen_v1_1p/phhyst_n_path-2_dg_iters-2_energy_fix-True_sym-True_input_interp-quadratic_relax-path_g_max-10_switch-sq_switch_eps-0.01_n_hyst-1_width-8_lr3e-03"
# --preset now：(札, run の glob, 済んだ印のファイル, 待ち行列の札（小さいほど先），1 本の時間の見込み（時間）)
NOW = [("remasq1p", f"runs_e67/{SQ1P}_E67s/s1[0-9][0-9]", "result.json", 99900, 0.8),               # Adam 250 エポック（100 + 150）
       ("remasq1plb", f"runs_e67/{SQ1P}_E67s_lbfgs_pilot/s1[0-9][0-9]", "pilot.json", 99900, 0.8),   # 第 1 段の L-BFGS の最良
       ("subnet", "runs_e67/boucwen_v1_1p/subnet_deepsi_*_E67/s[0-9]", "result.json", 99910, 0.1),
       ("subnetf", "runs_e67/boucwen_v1_1p/subnet_deepsi_*_E67_lbfgs/s[0-9]", "pilot.json", 99910, 0.1)]
for k, c in (("ssnn", "ssnn_w"), ("phnn", "phnn_input"), ("lstm", "lstm_n"), ("narx", "narx_w")):    # 余力があれば（仕上げの前後）
    NOW += [(k, f"runs_e67/boucwen_v1_1p/{c}*_E67cont/s[0-9]", "result.json", 99920, 0.5),
            (k + "f", f"runs_e67/boucwen_v1_1p/{c}*_E67cont_lbfgs/s[0-9]", "pilot.json", 99920, 0.5)]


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


def job_text(run: Path, jid: str, hours: float):
    rel = run.relative_to(ROOT)
    subnet = "/subnet_deepsi" in str(rel)
    py = DS_PY if subnet else MAIN_PY
    pp = "$EXTRA_PYTHONPATH" + ("" if subnet else ":$SCIPY_PYTHONPATH")   # 本体の venv には scipy がない
    od = ROOT / OUT / rel.parent.parent.name / rel.parent.name / rel.name
    return (f"# E66 kind={KIND} cost={hours:.3f} mem=2.0 timeout={int(max(hours * 3, 1) * 3600)}\n"
            "# E67 の閉ループの評価（E58 と同じ。標本値の接続とポート）。scripts/e67_closed_jobs.py が積んだ\n"
            "cd ${REMANET_ROOT:-.} || exit 1\n"
            "export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OSC_THREADS=1 TQDM_DISABLE=1 CUDA_VISIBLE_DEVICES=\n"
            f"export PYTHONPATH={pp}${{PYTHONPATH:+:$PYTHONPATH}}\n"
            f"nice -n 10 {py} scripts/e58_eval_closed.py {rel} --out-dir {OUT} --ref-dir {REF} || exit 1\n"
            f"nice -n 10 {py} scripts/e58_eval_closed_port.py {rel} --out-dir {OUT} --ref-dir {REF} || exit 1\n"
            f"[ -f {od.relative_to(ROOT)}/e58_closed.json ] && [ -f {od.relative_to(ROOT)}/e58_closed_port.json ]\n")


def targets_now():
    for tag, pat, mark, prio, hours in NOW:
        for d in sorted(glob.glob(str(ROOT / pat))):
            d = Path(d)
            if (d / mark).exists() and (d / "result.json").exists():
                yield tag, d, prio, hours


def targets_report(datas):
    import e67_plan as P
    import e67_finish_feed as F
    heavy = ("phhyst", "phnn", "pi_osc", "preisach", "mlpz")
    for key, (m, d, f) in P.pairs().items():
        if d == "mrdamper" or (datas and d not in datas):
            continue
        dirs = F.report_dirs(key, m, d, f)
        if not dirs:
            continue
        hours = 0.8 if any(h in str(dirs[0][1].parent.name) for h in heavy) else 0.3
        prio = 99900 if m["key"].startswith("rema") else 99920
        for s, x in dirs:
            if (x / "result.json").exists():
                yield m["key"], x, prio, hours
            fin = x.parent.parent / (x.parent.name + F.SUFFIX) / x.name
            if (fin / "pilot.json").exists() and (fin / "result.json").exists():
                yield m["key"] + "f", fin, prio, hours


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=["now", "report"], required=True)
    ap.add_argument("--data", nargs="*", default=None)
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    it = targets_now() if a.preset == "now" else targets_report(a.data)
    n = 0
    for tag, run, prio, hours in it:
        data = run.parent.parent.name
        jid = f"e67c_{tag}__{data}__{run.name}"
        od = ROOT / OUT / data / run.parent.name / run.name
        if (od / "e58_closed.json").exists() and (od / "e58_closed_port.json").exists():
            continue
        if jstate(jid) != "none":
            continue
        n += 1
        print(("積む " if a.apply else "（積まない）") + f"{jid}  {run.relative_to(ROOT)}")
        if a.apply:
            (Q / "jobs" / f"{jid}.sh").write_text(job_text(run, jid, hours))
            (Q / "todo" / f"{prio}__{jid}").touch()
    print("計", n, "本")


if __name__ == "__main__":
    main()
