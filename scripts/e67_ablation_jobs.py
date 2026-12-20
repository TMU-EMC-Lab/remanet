#!/usr/bin/env python3
"""E67 の追加：設計要素を外した型（本文の表 tab:ablation と補足の表）と，記憶の試験（表 tab:bw-memory と補足の表）
のジョブを，前の段がそろいしだい積む（何度回してもよい。積んだ・済んだジョブは積まない）.

■ 設計要素を外した型（すべて切り替えは sq，平滑化パラメータ 0.01）
  主の設定（今回の最終の設定）のまま，設計要素を 1 つだけ替える。主の設定は報告用の run の args.json（model_kw）から読む：
    Bouc–Wen 1 周期：(1, 8)・g_max 10・3e-3，記憶の系：(1, 16)・g_max 100・3e-3，MR：(4)・g_max 10・3e-3（v の形）
  型（VARIANTS）：
    none  緩和なし              relax = "none"（g_max を外す）
    input 静止でも正の緩和率    relax = "input"（softplus(MLP(q, p, u))，LTC 型。g_max を外す）
    free  順序なし              hyst = "free"（a_L, a_U > 0 で順序の制約なし。sq の式 a = 1 − (1 − a_L)ρ，1 + (a_U − 1)ρ はそのまま使う：
                                正は保つが a_L ≤ 1 ≤ a_U は保たない。z = 0 で負荷も除荷も a = 1 になる点は主と同じ）
    quad  2 次の蓄積関数        storage = "quad"（φ_ref が定数）
    zpath |z| だけの緩和（MR だけ） relax = "zpath"（κ = |u|·g(|z|)，g_max 10）
  Bouc–Wen（1 周期・記憶の系，seed 0〜9）：報告と同じ GPU の群の学習（train_stacked.py，100 エポック → 150 エポック。1 周期は eval_lit.py -P 1）
    → 主と同じ仕上げ（e67_lbfgs_pilot.py，全長の L-BFGS 20 反復 × 30 巡，許容値 0，--nan-safe，20 巡目の写し，--compile）
    → 閉ループ（E58：scripts/e67_closed_jobs.job_text と同じ），記憶の系は静止の試験（e58_eval_rest.py）。どれも仕上げの前と後
    置き場：runs_e67/<データ>/<条件>_E67abl/s<seed> → <条件>_E67ablcont/s<seed> → <条件>_E67ablcont_lbfgs/s<seed>
    GPU：種類 gpuab（serverA の空いている GPU に専用の走らせ役）。仕上げ：種類 cfb（serverB-abl）を先に，あふれたら cfr（serverA-abl）
  MR（30 seed）：主と同じ手順（mrdamper.py，Adam 3000 反復 ＋ L-BFGS，検証の区間を残す形，--vel-center zero）。
    置き場 runs_e67/mrdamper/<条件>_vzero_lr3e-03_E67abl/s<seed>。種類 cpu（札 99970：ほかのどの E67 のジョブより後）
    seed 0〜9 がそろったら閉ループ（mr_closed_loop.py，168 条件）と周期入力の仕事（cyclework_reeval.py mr112），
    速度 0 で 1000 s 保持したときの残る力（e55_small_hold.py mr。主の RemaNet も）
■ 記憶の試験（記憶の系の報告用の run，仕上げの前と後。設定が決まった組すべて）
  単独：e58_eval_rest.py（本文の表の単独の行と同じ。原稿の値の出どころ runs/boucwen_mem_v1/*/s*/e58_rest.json と同じ台本）
  接続（RemaNet）：ポートは check_port_memory.py（--condition に runs/boucwen_mem_v1 からの相対で runs_e67 の条件を渡す），
    サンプルでの接続は check_memory_baselines.py run（RemaNet と，受動 REN・縮小 REN・pH NN・SUBNET）
  結果：runs_e67/_rest/，runs_e67/_memport/<条件>/，runs_e67/_memconn/（参照解は runs/_E55_20261105/memory_test_M のものの写し）
  ジョブ：種類 cev（serverA-cev）

  python scripts/e67_ablation_jobs.py [--apply] [--loop 600] [--only abl|mem|rest]
"""
from __future__ import annotations

import os  # noqa: E401
import argparse
import json
import re
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT))
import e67_closed_jobs as C  # noqa: E402
import e67_finish_feed as F  # noqa: E402
import e67_plan as P  # noqa: E402
try:
    import e66_wait_notice as WN  # （研究室の待ち行列の部品。公開物には含めない）
except ImportError:
    WN = None
#  # noqa: E402（11-27 夕：待ちの届けを自分で延ばす）
from make_e66_jobs import kwname  # noqa: E402

Q = ROOT / "runs_e66/_queue"
PY = os.environ.get("REMANET_PYTHON", "python")
DS_PY = C.DS_PY
OUT = "runs_e67"
BW_DATA = ("boucwen_v1_1p", "boucwen_mem_v1")
MAIN_BW = {d: f"{d}|rema_sq_e001" for d in BW_DATA}
MAIN_MR = "mrdamper|rema_mr_sq_e001|v"
LR = 0.003
SEEDS_BW = list(range(10))
SEEDS_MR = list(range(30))
ALC_SLOTS = 55                        # serverB-abl の枠（これを超える仕上げは serverA-abl へ。RemaNet の仕上げは 1 本約 6.5 GB）
STOP = ROOT / "runs_e67/ablation_feed.stop"
FIN5_HOURS = 30.0                    # 5 周期の仕上げ 30 巡の見込み（時間。時間切れは 2 倍）。11-27 に測った 1 回の評価は serverB で 69 s（1 周期とほぼ同じ。5 本の記録は並べて計算される）


def v_none(kw):
    kw = dict(kw); kw["relax"] = "none"; kw.pop("g_max", None); return kw


def v_input(kw):
    kw = dict(kw); kw["relax"] = "input"; kw.pop("g_max", None); return kw


def v_free(kw):
    kw = dict(kw); kw["hyst"] = "free"; return kw


def v_quad(kw):
    kw = dict(kw); kw["storage"] = "quad"; return kw


def v_zpath(kw):
    kw = dict(kw); kw["relax"] = "zpath"; return kw


VARIANTS = {"none": v_none, "input": v_input, "free": v_free, "quad": v_quad}
VARIANTS_MR = dict(VARIANTS, zpath=v_zpath)


def jstate(jid):
    return C.jstate(jid)


# 自分で終わる・待ちの届けを自分で延ばすための記録。ループのたびに空にし，
# 「これから積む・いま回っている」ジョブの種類を入れる。空になったら（全部が done か fail）--loop でも抜ける
EXPECT = {}
MY_PREFIX = ("e67at_", "e67ac_", "e67ar_", "e67af_", "e67am_", "e67an_", "e67ah_", "e67ay_", "e67k_", "e67j_", "e67q_",
             "e67t5_", "e67f5_", "e67c5_", "e67w_", "e67i_")


def expect(kinds, why):
    for k in ([kinds] if isinstance(kinds, str) else kinds):
        EXPECT.setdefault(k, set()).add(why)


def kind_of(text):
    m = re.search(r"kind=([a-z0-9]+)", text.split("\n", 1)[0])
    return m.group(1) if m else None


def add(jid, text, prio, apply, log):
    st = jstate(jid)
    if st in ("todo", "claim"):
        expect(kind_of(text), jid)
    if st != "none":
        return 0
    expect(kind_of(text), jid)
    log.append(("積む " if apply else "（積まない）") + jid)
    if apply:
        (Q / "jobs" / f"{jid}.sh").write_text(text)
        (Q / "todo" / f"{prio}__{jid}").touch()
    return 1


def main_dirs(key):
    m, d, f = P.pairs()[key]
    return F.report_dirs(key, m, d, f)


def main_kw(key):
    dirs = main_dirs(key)
    if not dirs:
        return None, None
    a = json.loads((dirs[0][1] / "args.json").read_text()) if (dirs[0][1] / "args.json").exists() else None
    if a is None:                                             # MR の run は args.json がない：result.json の args から
        r = json.loads((dirs[0][1] / "result.json").read_text())
        a = r.get("args", {})
    kw = a["model_kw"]
    return (json.loads(kw) if isinstance(kw, str) else dict(kw)), dirs


def ok(d: Path, mark="result.json"):
    return (d / mark).exists()


def failed_run(d: Path):
    try:
        return bool(json.loads((d / "result.json").read_text()).get("failed"))
    except (OSError, ValueError):
        return False


# ---- Bouc–Wen ---------------------------------------------------------------------------------------------------
def bw_train_text(data, kw, cond, jid, tags=("_E67abl", "_E67ablcont"), what="設計要素を外した型の学習"):
    kwj = json.dumps(kw, separators=(",", ":"))
    seeds = ",".join(str(s) for s in SEEDS_BW)
    args = (f"--data {data} --model phhyst --model-kw '{kwj}' --compile --n-lag 50 --T 100 --double --seeds {seeds} --lrs 3e-03 "
            f"--device cuda:0 --fuse")
    t1, t2 = f"{OUT}/{data}/{cond}{tags[0]}/s{{seed}}", f"{OUT}/{data}/{cond}{tags[1]}/s{{seed}}"
    body = (f"{PY} scripts/train_stacked.py {args} --epochs 100 --out-tmpl '{t1}' && "
            f"{PY} scripts/train_stacked.py {args} --epochs 150 --init '{t1}' --out-tmpl '{t2}'")
    if data in ("boucwen_v1_1p", "boucwen_v1_5p"):
        body += " && " + " && ".join(f"{PY} scripts/eval_lit.py '{OUT}/{data}/{cond}{tags[1]}/s{s}' -P 1" for s in SEEDS_BW)
    runs = [t1.format(seed=s) for s in SEEDS_BW] + [t2.format(seed=s) for s in SEEDS_BW]
    head = f"# E66 kind=gpuab cost=12.000 mem=10.0 timeout=172800\n# E67 の{what}（scripts/e67_ablation_jobs.py が積んだ）\n"
    return head + P.wrap(body, runs, PY)


def fin_text(run: Path, jid, kind, hours=24.0):
    a = argparse.Namespace(rounds=30, max_iter=20, tol_grad=0.0, tol_change=0.0, snap_round=20)
    return F.job_text({"runner": "train"}, run, kind, True, hours, a, jid).replace(
        "scripts/e67_finish_feed.py が積んだ", "scripts/e67_ablation_jobs.py が積んだ（設計要素を外した型）")


def n_cfb():
    n = 0
    for pre in ("e67af_", "e67f5_"):                              # 設計要素を外した型と 5 周期の仕上げ
        n += sum(1 for p in (Q / "claim").glob(pre + "*") if (Q / "jobs" / f"{p.name}.sh").exists()
                 and "kind=cfb" in (Q / "jobs" / f"{p.name}.sh").read_text().split("\n", 1)[0])
        n += sum(1 for p in (Q / "todo").glob(f"*__{pre}*") if "kind=cfb" in (Q / "jobs" / f"{p.name.split('__', 1)[1]}.sh").read_text().split("\n", 1)[0])
    return n


def rest_text(run: Path, jid, out="runs_e67/_rest"):
    rel = run.relative_to(ROOT)
    subnet = "/subnet_deepsi" in str(rel)
    py = DS_PY if subnet else PY
    pp = "$EXTRA_PYTHONPATH" + ("" if subnet else ":$SCIPY_PYTHONPATH")
    od = f"{out}/{rel.parent.parent.name}/{rel.parent.name}/{rel.name}"
    return (f"# E66 kind=cev cost=0.300 mem=2.0 timeout=10800\n"
            "# E67 の記憶の試験（単独：e58_eval_rest.py，原稿と同じ台本）。scripts/e67_ablation_jobs.py が積んだ\n"
            "cd ${REMANET_ROOT:-.} || exit 1\n"
            "export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OSC_THREADS=1 TQDM_DISABLE=1 CUDA_VISIBLE_DEVICES=\n"
            f"export PYTHONPATH={pp}${{PYTHONPATH:+:$PYTHONPATH}}\n"
            f"nice -n 10 {py} scripts/e58_eval_rest.py {rel} --out-dir {out} --ref-dir {C.REF} || exit 1\n"
            f"[ -f {od}/e58_rest.json ]\n")


def bw_ablation(apply, log):
    n = 0
    for data in BW_DATA:
        kw0, _ = main_kw(MAIN_BW[data])
        if kw0 is None:
            log.append(f"{data}：主の設定が未確定"); expect(("gpuab", "cev", "cfb", "cfr"), f"{data} の主の設定"); continue
        for v, fn in VARIANTS.items():
            kw = fn(kw0)
            cond = kwname("phhyst", kw) + "_lr3e-03"
            jt = f"e67at_{v}__{data}"
            cont = [ROOT / OUT / data / f"{cond}_E67ablcont" / f"s{s}" for s in SEEDS_BW]
            if not all(ok(d) for d in cont):
                n += add(jt, bw_train_text(data, kw, cond, jt), 20500, apply, log)
                if jstate(jt) != "fail":
                    expect(("cev", "cfb", "cfr"), f"{jt} のあと")
                continue
            for d in cont:
                s = d.name
                if failed_run(d):
                    continue
                n += add(f"e67ac_{v}__{data}__{s}", C.job_text(d, f"e67ac_{v}__{data}__{s}", 0.8), 99930, apply, log)
                if data == "boucwen_mem_v1":
                    n += add(f"e67ar_{v}__{data}__{s}", rest_text(d, f"e67ar_{v}__{data}__{s}"), 99930, apply, log)
                fin = d.parent.parent / (d.parent.name + F.SUFFIX) / s
                jf = f"e67af_{v}__{data}__{s}"
                if jstate(jf) == "none" and not ok(fin, "pilot.json"):
                    kind = "cfb" if n_cfb() < ALC_SLOTS else "cfr"
                    n += add(jf, fin_text(d, jf, kind), 99960, apply, log)
                if ok(fin, "pilot.json") and ok(fin):
                    n += add(f"e67ac_{v}f__{data}__{s}", C.job_text(fin, f"e67ac_{v}f__{data}__{s}", 0.8), 99930, apply, log)
                    if data == "boucwen_mem_v1":
                        n += add(f"e67ar_{v}f__{data}__{s}", rest_text(fin, f"e67ar_{v}f__{data}__{s}"), 99930, apply, log)
                elif jstate(jf) != "fail":
                    expect(("cfb", "cfr", "cev"), f"{jf} とそのあと")
    return n


def five_periods(apply, log):
    """5 周期での学習：RemaNet（sq，0.01）だけ，1 周期の最終の設定のまま 10 seed
    （E55 でも 5 周期は 1 周期と同じ設定だった）。報告と同じ学習 → 主と同じ仕上げ → 閉ループ（E58。仕上げの前と後）。
    置き場 runs_e67/boucwen_v1_5p/<条件>_E67/s<seed> → _E67cont → _E67cont_lbfgs。札は設計要素を外した型の学習より後."""
    data = "boucwen_v1_5p"
    kw, _ = main_kw(MAIN_BW["boucwen_v1_1p"])
    if kw is None:
        return 0
    cond = kwname("phhyst", kw) + "_lr3e-03"
    cont = [ROOT / OUT / data / f"{cond}_E67cont" / f"s{s}" for s in SEEDS_BW]
    if not all(ok(d) for d in cont):
        if jstate("e67t5_remasq__boucwen_v1_5p") != "fail":
            expect(("gpuab", "cev", "cfb", "cfr"), "5 周期の学習とそのあと")
        return add("e67t5_remasq__boucwen_v1_5p", bw_train_text(data, kw, cond, "e67t5_remasq__boucwen_v1_5p", ("_E67", "_E67cont"),
                                                              "5 周期での学習（RemaNet）"), 20600, apply, log)
    n = 0
    for d in cont:
        s = d.name
        if failed_run(d):
            continue
        n += add(f"e67c5_remasq__{data}__{s}", C.job_text(d, f"e67c5_remasq__{data}__{s}", 0.8), 99930, apply, log)
        fin = d.parent.parent / (d.parent.name + F.SUFFIX) / s
        jf = f"e67f5_remasq__{data}__{s}"
        if jstate(jf) == "none" and not ok(fin, "pilot.json"):
            kind = "cfb" if n_cfb() < ALC_SLOTS else "cfr"
            n += add(jf, fin_text(d, jf, kind, FIN5_HOURS).replace("（設計要素を外した型）", "（5 周期）"), 99960, apply, log)
        if ok(fin, "pilot.json") and ok(fin):
            n += add(f"e67c5_remasqf__{data}__{s}", C.job_text(fin, f"e67c5_remasqf__{data}__{s}", 0.8), 99930, apply, log)
        elif jstate(jf) != "fail":
            expect(("cfb", "cfr", "cev"), f"{jf} とそのあと")
    return n


# ---- 評価だけの補足（11-27 午後）：乱数パラメータ，学習済みの重みでの不等式，打ち切った反復 --------------------------------
SQ1P_C = "phhyst_n_path-2_dg_iters-2_energy_fix-True_sym-True_input_interp-quadratic_relax-path_g_max-10_switch-sq_switch_eps-0.01_n_hyst-1_width-8_lr3e-03_E67cont"
SQM_C = "phhyst_n_path-2_dg_iters-2_energy_fix-True_sym-True_input_interp-quadratic_relax-path_g_max-100_switch-sq_switch_eps-0.01_n_hyst-1_width-16_lr3e-03_E67cont"
EV_ENV = ("cd ${REMANET_ROOT:-.} || exit 1\n"
          "export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OSC_THREADS=1 TQDM_DISABLE=1 CUDA_VISIBLE_DEVICES=\n"
          "export PYTHONPATH=$SCIPY_PYTHONPATH${PYTHONPATH:+:$PYTHONPATH}\n")


def all_failed_fin(runs, tag):
    """待っている run のどれかが，もう出てこない（仕上げのジョブ e67f_ が fail）か。そのときは待たない."""
    for r in runs:
        if tag and not ok(r, "pilot.json"):
            m = re.search(r"/(boucwen_[a-z0-9_]+)/.*?/s(\d+)$", str(r))
            if m and jstate(f"e67f_rema_sq_e001__{m.group(1)}__s{m.group(2)}") == "fail":
                return True
    return False


def eval_only(apply, log):
    """原稿の台本のまま（scripts/stress_random_params.py に sq の版と条件を足しただけ，scripts/e55_iter_cut.py はそのまま）."""
    n = 0
    so = "runs_e67/_stress_random"
    for v in ("relax_path_sq", "relax_path_sq_nofix"):              # 学習していない乱数の重み（1 周期の最終の設定の形）
        txt = (f"# E66 kind=cev cost=3.000 mem=4.0 timeout=43200\n# E67 の乱数パラメータでの不等式（{v}）。scripts/e67_ablation_jobs.py が積んだ\n"
               + EV_ENV + f"mkdir -p {so}\nnice -n 10 {PY} scripts/stress_random_params.py random --version {v} --out {so}\n"
               f"[ -f {so}/random_{v}.json ]\n")
        n += add(f"e67w_rand_{v}", txt, 99927, apply, log)
    for tag in ("", "_lbfgs"):                                       # 学習済みの重み（seed 0〜4，1 周期と記憶用）
        runs = [ROOT / OUT / d / (c + tag) / f"s{s}" for d, c in (("boucwen_v1_1p", SQ1P_C), ("boucwen_mem_v1", SQM_C)) for s in range(5)]
        if not all(ok(r) and (not tag or ok(r, "pilot.json")) for r in runs):
            if not all_failed_fin(runs, tag):
                expect("cev", f"学習済みの重みの不等式（{tag or 'adam'}）の前の run")
            continue
        lab = "仕上げ後" if tag else "仕上げ前"
        txt = (f"# E66 kind=cev cost=1.000 mem=4.0 timeout=21600\n# E67 の学習済みの重みでの不等式（sq，{lab}）。scripts/e67_ablation_jobs.py が積んだ\n"
               + EV_ENV + f"mkdir -p {so}\nnice -n 10 {PY} scripts/stress_random_params.py trained --only 'sq（1 周期，{lab}）' 'sq（記憶用，{lab}）' "
               f"--roots runs_e67 --tag sq{tag or '_adam'} --out {so}\n[ -f {so}/trained__sq{tag or '_adam'}.json ]\n")       # 台本が札の前に __ を足す
        n += add(f"e67w_trained_sq{tag or '_adam'}", txt, 99927, apply, log)
    io = "runs_e67/_iter_cut"
    for tag in ("", "_lbfgs"):                                       # 打ち切った反復（1 周期の主の RemaNet，10 seed）
        for s in SEEDS_BW:
            r = ROOT / OUT / "boucwen_v1_1p" / (SQ1P_C + tag) / f"s{s}"
            if not ok(r) or (tag and not ok(r, "pilot.json")):
                if not all_failed_fin([r], tag):
                    expect("cev", f"打ち切った反復 s{s}{tag} の前の run")
                continue
            rel = r.relative_to(ROOT)
            txt = (f"# E66 kind=cev cost=1.500 mem=2.0 timeout=21600\n# E67 の打ち切った反復（e55_iter_cut.py bw_prop）。scripts/e67_ablation_jobs.py が積んだ\n"
                   + EV_ENV + f"mkdir -p {io}\nnice -n 10 {PY} scripts/e55_iter_cut.py run --kind bw_prop --run {rel} --out {io}\n")
            n += add(f"e67i_sq{tag}__s{s}", txt, 99927, apply, log)
    return n


# ---- MR -----------------------------------------------------------------------------------------------------------
MR_ENV = ("cd ${REMANET_ROOT:-.} || exit 1\n"
          "export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OSC_THREADS=1 TQDM_DISABLE=1 CUDA_VISIBLE_DEVICES=\n"
          "export PYTHONPATH=$SCIPY_PYTHONPATH${PYTHONPATH:+:$PYTHONPATH}\n")
ENVC = ("cd ${REMANET_ROOT:-.} || exit 1\n"
        "export OSC_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= "
        "PATH=${GXX_BIN_DIR:-/usr/bin}:/sbin:$PATH CXX=${CXX:-g++} TORCHINDUCTOR_COMPILE_THREADS=1 "
        "PYTHONPATH=$COMPILE_PYTHONPATH:$SCIPY_PYTHONPATH\n"
        "export TORCHINDUCTOR_CACHE_DIR=/tmp/remanet_e67hold_$(hostname -s)_$$; trap 'rm -rf \"$TORCHINDUCTOR_CACHE_DIR\"' EXIT\n")


def mr_ablation(apply, log):
    n = 0
    kw0, dirs = main_kw(MAIN_MR)
    if kw0 is None:
        log.append("MR：主の設定が未確定"); expect(("cpu", "cev"), "MR の主の設定"); return 0
    tag = "_vzero_lr3e-03_E67abl"
    conds = {v: kwname("hystport", fn(kw0)) + tag for v, fn in VARIANTS_MR.items()}
    conds["main"] = dirs[0][1].parent.name                       # 残る力だけ主の RemaNet も
    for v, cond in conds.items():
        if v != "main":
            kwj = json.dumps(VARIANTS_MR[v](kw0), separators=(",", ":"))
            for s in SEEDS_MR:
                rd = f"{OUT}/mrdamper/{cond}/s{s}"
                body = (f"{PY} -u scripts/mrdamper.py --model hystport --model-kw '{kwj}' --vel-center zero --compile --seed {s} "
                        f"--lr {LR} --tag {tag} --out-root {OUT}")
                txt = ("# E66 kind=cpu cost=1.000 mem=0.0 timeout=21600\n# E67 の設計要素を外した型（MR）。scripts/e67_ablation_jobs.py が積んだ\n"
                       + P.wrap(body, [rd], PY))
                if not ok(ROOT / rd):
                    n += add(f"e67am_{v}__s{s}", txt, 99970, apply, log)
        ready = [s for s in range(10) if ok(ROOT / OUT / "mrdamper" / cond / f"s{s}")]
        if len(ready) < 10 and any(jstate(f"e67am_{v}__s{s}") != "fail" for s in range(10) if s not in ready):
            expect("cev", f"MR の {v} の評価の前の学習")
        for s in ready:
            if v != "main":
                od = f"runs_e67/_mr_closed/abl_{v}"
                if not (ROOT / od / f"res_proposed_s{s}.json").exists():
                    txt = ("# E66 kind=cev cost=0.100 mem=2.0 timeout=7200\n# E67 の MR の閉ループ（設計要素を外した型）。scripts/e67_ablation_jobs.py が積んだ\n"
                           + MR_ENV + f"nice -n 10 {PY} scripts/mr_closed_loop.py --model proposed --cond {cond} --roots runs_e67 --seed {s} --out {od}\n")
                    n += add(f"e67an_{v}__s{s}", txt, 99935, apply, log)
            oh = "runs_e67/_mr_hold"
            if not list((ROOT / oh).glob(f"small_mr_{cond}_s{s}.json")):
                txt = ("# E66 kind=cev cost=0.500 mem=2.0 timeout=14400\n# E67 の MR の残る力（速度 0 で 1000 s。e55_small_hold.py mr）。scripts/e67_ablation_jobs.py が積んだ\n"
                       + ENVC + f"nice -n 10 {PY} scripts/e55_small_hold.py mr --key {v} --cond {cond} --seed {s} --roots runs_e67 --out {oh} --compile\n")
                n += add(f"e67ah_{v}__s{s}", txt, 99935, apply, log)
        if v != "main" and len(ready) == 10:
            oy = f"runs_e67/_mr_cyc/abl_{v}"
            if not (ROOT / oy / "mr112_00.json").exists():
                txt = ("# E66 kind=cev cost=1.000 mem=4.0 timeout=36000\n# E67 の MR の周期入力の仕事（設計要素を外した型）。scripts/e67_ablation_jobs.py が積んだ\n"
                       + MR_ENV + f"nice -n 10 {PY} scripts/cyclework_reeval.py mr112 --only 0 --cond {cond} --roots runs_e67 --out {oy}\n"
                       f"[ -f {oy}/mr112_00.json ]\n")
                n += add(f"e67ay_{v}", txt, 99936, apply, log)
    return n


# ---- 記憶の試験（記憶の系の報告用の run，仕上げの前と後）----------------------------------------------------------
CONN = ("rema_sq_e001", "ren_p", "ren_c", "phnn", "phnn_dg", "subnet")     # サンプルでの接続（check_memory_baselines.py）を回す型
MEMCONN = "runs_e67/_memconn"
REF_M = "runs/_E55_20261105/memory_test_M"


def memconn_text(run: Path, jid):
    rel = run.relative_to(ROOT)
    subnet = "/subnet_deepsi" in str(rel)
    py = DS_PY if subnet else PY
    pp = "" if subnet else "export PYTHONPATH=$SCIPY_PYTHONPATH${PYTHONPATH:+:$PYTHONPATH}\n"
    return (f"# E66 kind=cev cost=0.500 mem=2.0 timeout=14400\n"
            "# E67 の記憶の試験（サンプルでの接続：check_memory_baselines.py run，原稿と同じ台本）。scripts/e67_ablation_jobs.py が積んだ\n"
            "cd ${REMANET_ROOT:-.} || exit 1\n"
            "export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OSC_THREADS=1 TQDM_DISABLE=1 CUDA_VISIBLE_DEVICES=\n" + pp +
            f"nice -n 10 {py} scripts/check_memory_baselines.py run --run {rel} --out {MEMCONN}\n"
            f"[ -f {MEMCONN}/runs/{rel.parent.name}/{rel.name}.json ]\n")


def memport_text(cond_dir: Path, jid):
    rel = cond_dir.relative_to(ROOT)
    out = f"runs_e67/_memport/{rel.parent.name}__{rel.name}"
    return (f"# E66 kind=cev cost=2.000 mem=4.0 timeout=28800\n"
            "# E67 の記憶の試験（RemaNet のポートでの接続：check_port_memory.py，原稿と同じ台本）。scripts/e67_ablation_jobs.py が積んだ\n"
            "cd ${REMANET_ROOT:-.} || exit 1\n"
            "export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OSC_THREADS=1 TQDM_DISABLE=1 CUDA_VISIBLE_DEVICES=\n"
            "export PYTHONPATH=$SCIPY_PYTHONPATH${PYTHONPATH:+:$PYTHONPATH}\n"
            f"[ -e {out} ] && {{ echo '出力のフォルダがある（消さない）'; exit 1; }}\n"
            f"nice -n 10 {PY} scripts/check_port_memory.py --condition ../../{rel} --out {out} --workers 5\n")


def memory_tests(apply, log, conn=True):
    n = 0
    mc = ROOT / MEMCONN
    if apply and not (mc / "reference_baselines.npz").exists():
        mc.mkdir(parents=True, exist_ok=True)
        for f in ("reference_baselines.npz", "reference_checks.json"):
            shutil.copy2(ROOT / REF_M / f, mc / f)
    for key, (m, d, f) in P.pairs().items():
        if d != "boucwen_mem_v1":
            continue
        dirs = F.report_dirs(key, m, d, f)
        if not dirs:
            log.append(f"{key}：設定が未確定"); expect("cev", f"{key} の設定"); continue
        for s, x in dirs:
            for tag, run in (("", x), ("f", x.parent.parent / (x.parent.name + F.SUFFIX) / x.name)):
                if not ok(run) or (tag and not ok(run, "pilot.json")) or failed_run(run):
                    if not failed_run(run) and not (tag and jstate(f"e67f_{m['key']}__{d}__s{s}") == "fail"):
                        expect("cev", f"{key} s{s}{tag} の run")
                    continue
                jid = f"e67k_{m['key']}{tag}__s{s}"
                if not (ROOT / "runs_e67/_rest" / d / run.parent.name / run.name / "e58_rest.json").exists():
                    n += add(jid, rest_text(run, jid), 99925, apply, log)
                if conn and m["key"] in CONN:
                    jc = f"e67j_{m['key']}{tag}__s{s}"
                    if not (mc / "runs" / run.parent.name / f"{run.name}.json").exists():
                        n += add(jc, memconn_text(run, jc), 99926, apply, log)
        if conn and m["key"] == "rema_sq_e001":
            for tag, cd in (("", dirs[0][1].parent), ("f", dirs[0][1].parent.parent / (dirs[0][1].parent.name + F.SUFFIX))):
                if all(ok(cd / f"s{s}") and (not tag or ok(cd / f"s{s}", "pilot.json")) for s, _ in dirs):
                    n += add(f"e67q_rema{tag}", memport_text(cd, f"e67q_rema{tag}"), 99924, apply, log)
                elif jstate(f"e67q_rema{tag}") != "fail":
                    expect("cev", f"e67q_rema{tag} の前の run")
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--loop", type=int, default=0)
    ap.add_argument("--only", choices=["abl", "mem", "rest"], default=None)
    a = ap.parse_args()
    while True:
        log = []
        n = 0
        EXPECT.clear()
        if a.only in (None, "abl"):
            n += bw_ablation(a.apply, log) + mr_ablation(a.apply, log) + five_periods(a.apply, log) + eval_only(a.apply, log)
        if a.only in (None, "mem", "rest"):
            n += memory_tests(a.apply, log, conn=a.only != "rest")      # rest：単独の試験だけ（接続の確認の前）
        for ln in log:
            print(ln, flush=True)
        # 自分のジョブで todo か claim にあるもの（上で拾えなかった分も）
        for j in WN.open_jobs():
            if j.startswith(MY_PREFIX):
                expect(WN.job_kind(j) or "?", j)
        print(time.strftime("%m-%d %H:%M:%S"), "新しく", n, "本", flush=True)
        if a.apply and a.only is None:
            try:
                kinds = {k for k in EXPECT if k != "?"}
                ren = WN.renew(kinds, "e67_ablation_jobs.py")
                print("  これから積む・回っている種類：", " ".join(f"{k}({len(EXPECT[k])})" for k in sorted(EXPECT)) or "なし",
                      "／届けを延ばした：", " ".join(ren) or "なし", flush=True)
                WN.noworker(lambda *x: print(" ", *x, flush=True), kinds=kinds)
            except Exception as ex:                                     # noqa: BLE001
                print("  届けの更新で例外", type(ex).__name__, str(ex)[:200], flush=True)
        if not a.loop or STOP.exists():
            break
        if a.apply and a.only is None and not EXPECT:
            print(time.strftime("%m-%d %H:%M:%S"), "積む対象が全部 done か fail になったので終わる", flush=True)
            break
        time.sleep(a.loop)


if __name__ == "__main__":
    main()
