#!/usr/bin/env python3
"""E67（11-24 夜）：探索を途中で切らずに最後まで学習して選び直す実験の，組・設定・run の置き場・ジョブ・選ぶ規則・表.

設計は jobs/E67_README.md。要点：
  ・探索の設定は E66 の 24 通り（make_e66_jobs.py の表をそのまま使う）。探索の seed 100〜102，報告の seed 0〜9（MR は全モデル 0〜29。
    E66 で 10 だった ren_p_mr と ddm も 11-25 午後に 30 本にそろえた）。探索の学習は本番と同じ最後までの手順で回す。端なら 1 段階だけ広げる（1 回だけ）
  ・Bouc–Wen 系（boucwen_v1_1p，boucwen_mem_v1）：探索の run の検証誤差（best_val_rmse，最後まで学習した run の中の最小）の
    seed の中央値で選ぶ。試験誤差は選ぶのに使わない
  ・MR ダンパ：形 1（検証の区間を残す。今の本番の手順）と形 2（[50, 2000) の全部で当てはめ，最後の重み）を両方回す。
    どちらも探索の run の試験誤差（形 1 は残した重み，形 2 は最後の重み）の seed の中央値で選ぶ（全モデル同じ規則）。
    形 1 では「検証誤差で選んだ場合の設定」とその試験誤差も記録する（補足資料用）
  ・使い回し：Bouc–Wen 系は E66 の 1 段目（seed 100〜102 の最初の 100 エポック。runs_e66/<data>/<cond>_E66s1）から
    本番と同じ続け方（--init で best.pt から 150 エポック）で続ける。MR の形 1 は E66 の 1 段目（Adam の段だけ，--rounds 0）の
    best.pt から L-BFGS だけ回す（mrdamper.py --resume-from。通しの run と同じ値になることは jobs/E67_verify.sh で確かめた）。
    E66 の 2 段目で済んだ Bouc–Wen 系の run（runs_e66/<data>/<cond>_E66cont）は，同じ設定が選ばれたらそのまま使う

組のキー：Bouc–Wen 系は "<データ>|<モデル>"，MR は "mrdamper|<モデル>|v"（形 1）と "mrdamper|<モデル>|f"（形 2）。
置き場（runs/，runs_gpu/，runs_e66/ には書かない）：
  Bouc–Wen 探索      runs_e67/<data>/<cond>_E67s/s<seed>（E66 にない延長の設定の最初の 100 エポックは <cond>_E67s1）
  Bouc–Wen 報告      runs_e67/<data>/<cond>_E67/s<seed> → <cond>_E67cont/s<seed>（1 周期は eval_lit.py -P 1 も）
  SUBNET（BW）       runs_e67/<data>/subnet_deepsi_<cfg>_E67s/s<seed>（探索，150,000 反復），..._E67/s<seed>（報告）
  MR 形 1            runs_e67/mrdamper/<名前><札>_E67vs/s<seed>（探索），..._E67v/s<seed>（報告）
  MR 形 2            runs_e67/mrdamper/<名前><札>_E67fs/s<seed>（探索），..._E67f/s<seed>（報告）
待ち行列は E66 のもの（runs_e66/_queue）を使い回す（走らせ役も同じ）。E67 のジョブの id は e67s_（探索），e67x_（延長），e67r_（報告）で始まる。
"""
from __future__ import annotations

import json
import math
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from make_e66_jobs import (BYKEY, DSI, ENV_TORCH, LIT, LR_EXT, M, PY, REPO, SEEDS1, config, grid, kwname,  # noqa: E402
                           lr_tag)
try:
    import e66_queue as q  # noqa: E402  （研究室の待ち行列。公開物には含めない）
except ImportError:
    q = None

# 11-24 23:45 に追加：CPU で compile するジョブが同じ計算機に数十本重なると，共有の inductor の置き場
# （走らせ役が渡す /tmp/remanet_e66_ind_<host>_cpu）の file lock を 600 秒待ちきれずに落ちた（BackendCompilerFailed，env）。
# CPU のジョブ（CUDA_VISIBLE_DEVICES が空）はジョブごとの置き場にし，終わったら消す。生成されるコードは同じで，計算は変わらない。
ENV_TORCH = (ENV_TORCH + '\n[ -z "$CUDA_VISIBLE_DEVICES" ] && { export TORCHINDUCTOR_CACHE_DIR=/tmp/remanet_e67_ind_$(hostname -s)_$$; '
             'trap \'rm -rf "$TORCHINDUCTOR_CACHE_DIR"\' EXIT; }')

OUT = "runs_e67"
# 速い GPU の走らせ役（1 枚に 1 本）。11-25：報告の群と，まだ始まっていない RemaNet の続きを，空いている枚数に合わせて分ける
FAST = [f"serverA-g{i}" for i in range(7)] + ["serverB-g0"]
# 11-25 午後：80 GB 以上の GPU の 2 つ目の走らせ役（同じ GPU に 2 プロセス）。生きていて手が空いていれば数える
FAST += ["serverA-g0b", "serverA-g3b", "serverA-g4b", "serverB-g0b"]
# 11-25 03:20：分けると seed ごとの値が丸めの大きさで変わる（2 エポックで検証誤差の相対差 1e-7〜1e-6，
# 長い試験で 1e-3）ことと，RemaNet がもう全体の終わりを決めない見込み（README 13 節）なので，既定では分けない（1）。
# 分けるときは MAX_PARTS_REPORT = 5，MAX_PARTS_CONT = 3 にして鎖を起動し直す（すでに決めた組は sel/<組>.state.json の split のまま）
MAX_PARTS_REPORT = 1                                             # 分けるなら 5（報告の 10 seed を 2 seed ずつ）
MAX_PARTS_CONT = 1                                               # 分けるなら 3（RemaNet の続きを学習率で）

O = ROOT / OUT
SEL = O / "sel"
Q = q.Q if q is not None else None                                                   # 待ち行列は E66 のものを使い回す
CPU_CONT = {"phnn", "phnn_dg", "pi", "preisach", "mlpz", "ssnn", "gru", "lstm", "narx"}   # 続きは CPU で 1 本ずつ（速い GPU は RemaNet に空ける。README の割り振り）
# 負荷と除荷の切り替えを z = 0 でなめらかにつなぐ RemaNet（oscsysid/models.py の switch="sq"，
# 幅 ε = 0.01 と 0.1）の探索を，今の RemaNet（rema，rema_mr）とは別の組としてやり直す。設定の格子・seed・手順・選ぶ規則は同じ。
# E66 の 1 段目がないので最初から回す（fresh）。今の型の結果はそのまま残す。ε は探索の項目に入れない（ε ごとに別の組）
FRESH_EPS = {"e001": 0.01, "e01": 0.1}


def _add_fresh():
    for bk in ("rema", "rema_mr"):
        b = BYKEY[bk]
        for lab, eps in FRESH_EPS.items():
            k = f"{bk}_sq_{lab}"
            if k in BYKEY:
                continue
            m = dict(b)
            m.update(key=k, name=f"{b['name']}（なめらかな切り替え，ε = {eps}）", base={**b["base"], "switch": "sq", "switch_eps": eps},
                     fresh=True)
            M.append(m); BYKEY[k] = m


_add_fresh()


FRESH_KEYS = [m["key"] for m in M if m.get("fresh")]


def fresh_hold(m):
    """新しい型の Bouc–Wen 系の組を保留するか（11-25 午後：ε = 0.1 は MR の試しを見てから決める）。runs_e67/hold_<key> があれば積まない."""
    return (O / f"hold_{m['key']}").exists()
GPU_CONT = {"rema"} | {k for k in FRESH_KEYS if k.startswith("rema_sq_")}                                       # 続きはいつも GPU の群（ほかの stacked は 1 段目が GPU の群なら GPU の群）
# 時間の目安（README の割り振り。E66 の done の記録から）：
CPU100 = {"phnn": 3.5, "phnn_dg": 4.7, "pi": 3.75, "preisach": 4.1, "mlpz": 4.6, "ssnn": 0.3, "gru": 0.55, "lstm": 0.6, "narx": 0.2}
GPU100 = {"rema": 1.4, "rema_sq_e001": 1.4, "rema_sq_e01": 1.4, "phnn": 1.2, "phnn_dg": 1.3, "pi": 3.5, "preisach": 3.5, "mlpz": 2.4, "ssnn": 1.5, "gru": 1.5, "lstm": 1.5, "narx": 1.5}
#   CPU100：CPU 1 スレッドで 1 本の 100 エポックの時間 [h]（家族の中の規模は est の比で変える）
#   GPU100：GPU の群（A100）の 100 エポックの時間 [h] ＝ 家族の est の何倍か（rema は est × 1.4，small は 0.15 × 1.5 ≈ 0.23 h）
SMALL = {"ssnn", "gru", "lstm", "narx"}


def safe(key):
    return key.replace("|", "__")


CANCEL_NOTE = "取りやめ（Bouc–Wen 系の平滑化パラメータ ε = 0.1 は回さない）"


def cancelled(m, d):
    """取りやめた組か（11-25 16 時すぎ）。runs_e67/cancel_<モデルのキー> があるモデルの Bouc–Wen 系の組。MR の組は対象にしない."""
    return d != "mrdamper" and (O / f"cancel_{m['key']}").exists()


def pairs():
    """組のキー → (モデルの表の項目，データ，形 or None)。取りやめた組（cancelled）は入れない（鎖・pick3・表のどれも待たない）."""
    out = {}
    for m in M:
        for d in m["data"]:
            if d == "mrdamper":
                for f in ("v", "f"):
                    out[f"{d}|{m['key']}|{f}"] = (m, d, f)
            elif not cancelled(m, d):
                out[f"{d}|{m['key']}"] = (m, d, None)
    return out


def waiting_pairs():
    """待機中の組の一覧（現状は空）."""
    return []


def cancelled_pairs():
    """取りやめた組のキーの一覧（表と状態の表示に「取りやめ」と出すため）."""
    return [f"{d}|{m['key']}" for m in M for d in m["data"] if cancelled(m, d)]


def cancelled_items():
    """取りやめた組のキー → (モデルの表の項目，データ，None)（表に 1 段目の結果を残すため。11-26 朝）."""
    return {f"{d}|{m['key']}": (m, d, None) for m in M for d in m["data"] if cancelled(m, d)}


def cancel_note(key):
    """取りやめた組の状態の文。印 runs_e67/cancel_<モデルのキー> に書いた文があればそれ，なければ ε = 0.1 のときの文（11-26 朝）."""
    try:
        t = (O / f"cancel_{key.split('|')[1]}").read_text().strip()
    except OSError:
        t = ""
    return t or CANCEL_NOTE


def cfg_of(m, idx):
    si, li, ii = idx
    size = m["ext"][0] if si < 0 else m["ext"][1] if si >= len(m["sizes"]) else m["sizes"][si]
    lr = LR_EXT[tuple(m["lrs"])][0] if li < 0 else LR_EXT[tuple(m["lrs"])][1] if li >= len(m["lrs"]) else m["lrs"][li]
    item = m["items"][ii]
    return size, lr, item, config(m, size, lr, item)


def grid_idx(m):
    return [list(i) for i, *_ in grid(m)]


def report_seeds(m, data):
    # MR は全モデル 30 本にそろえる（E66 で 10 本だった ren_p_mr と ddm も seed 10〜29 を足す）。Bouc–Wen 系は 10 本のまま
    if data == "mrdamper":
        return list(range(30))
    return list(m["seeds2"] or range(10))


def fresh_prio(u):
    """新しい型の RemaNet のジョブの待ち行列の札（11-25 午後）。GPU（Bouc–Wen 系）は鎖の報告（10000 台）の次で，ほかの族の探索より先
    （20000 台）。CPU（MR）は鎖のジョブの後で pick3（99950 以上）より先（99940 台）。札は小さいほど先に取られる."""
    d = max(0, 99999 - int(round(u["cost"] * 1000)))
    if u["kind"] == "gpu":
        return 20000 + d // 10
    return 99949 - min(9, int(round(u["cost"])))


def report_prio(u):
    """鎖の報告（e67r_）の札（11-25 午後）：ほかのどのジョブより先（10000 台，重いものほど先）."""
    return 10000 + max(0, 99999 - int(round(u["cost"] * 1000))) // 10


# ---- run の置き場 ---------------------------------------------------------------------------------------------
def name_mr(m, c):
    return kwname(m["model"], c["kw"]) + c["tag"]


def dir_search(m, data, form, c, seed):
    """探索の run（選ぶ値を読む run）."""
    if m["runner"] == "subnet":
        suf = "_E67s" if data != "mrdamper" else f"_E67{form}s"
        return f"{OUT}/{data}/subnet_deepsi_{c['cfg']}{suf}/s{seed}"
    if m["runner"] == "mr":
        return f"{OUT}/{data}/{name_mr(m, c)}_E67{form}s/s{seed}"
    return f"{OUT}/{data}/{c['cond']}_E67s/s{seed}"


def dir_report(m, data, form, c, seed):
    if m["runner"] == "subnet":
        suf = "_E67" if data != "mrdamper" else f"_E67{form}"
        return f"{OUT}/{data}/subnet_deepsi_{c['cfg']}{suf}/s{seed}"
    if m["runner"] == "mr":
        return f"{OUT}/{data}/{name_mr(m, c)}_E67{form}/s{seed}"
    return f"{OUT}/{data}/{c['cond']}_E67cont/s{seed}"


def dir_e66_s1(m, data, c, seed):
    """E66 の 1 段目（延長も同じ名前）の run."""
    if m["runner"] == "subnet":
        return f"runs_e66/{data}/subnet_deepsi_{c['cfg']}_E66s1/s{seed}"
    if m["runner"] == "mr":
        return f"runs_e66/{data}/{name_mr(m, c)}_E66s1/s{seed}"
    return f"runs_e66/{data}/{c['cond']}_E66s1/s{seed}"


def dir_e66_report(m, data, c, seed):
    if m["runner"] == "subnet":
        return f"runs_e66/{data}/subnet_deepsi_{c['cfg']}_E66/s{seed}"
    return f"runs_e66/{data}/{c['cond']}_E66cont/s{seed}"


def read(rd):
    try:
        return json.loads((ROOT / rd / "result.json").read_text())
    except (OSError, ValueError):
        return None


def s1_state(rd):
    """E66 の 1 段目の run の状態：ok（続けられる），failed（発散），none（まだない）."""
    r = read(rd)
    if r is None:
        return "none"
    if "failed" in r or not (ROOT / rd / "best.pt").exists():
        return "failed"
    return "ok"


# ---- ジョブの本体 ---------------------------------------------------------------------------------------------
def wrap(body, runs, py, pre=""):
    env = ENV_TORCH if py == PY else "export PYTHONPATH="
    chk = " && ".join(f"[ -f {r}/result.json ]" for r in runs)
    return f"cd {REPO} || exit 1\n{env}\n{pre}if {chk}; then echo 'already done'; exit 0; fi\nset -o pipefail\n{body}\n"


def size_scale(m, size):
    ests = [s["est"] for s in m["sizes"]]
    return size["est"] / (sum(ests) / len(ests))


def bw_base(m, data, c, seed):
    kwj = json.dumps(c["kw"], separators=(",", ":"))
    return (f"{m['py']} -m oscsysid.train --data {data} --model {m['model']} --model-kw '{kwj}' {c['extra']} --n-lag 50 --T 100 "
            f"--double --seed {seed} --lr {c['lr']}")


def threads4(m, size):
    return m["runner"] == "train" and size["est"] >= 1.5


def cpu_hours(m, size, epochs):
    if m["runner"] == "train":
        h = size["est"] * epochs / 100
        return h / 1.55 if threads4(m, size) else h
    return CPU100[m["key"]] * size_scale(m, size) * epochs / 100


def unit(jid, kind, cost, mem, body, runs, py, pre="", extra_to=0):
    to = int(3600 * (3 * cost + 2)) + extra_to
    return {"jid": jid, "kind": kind, "cost": round(cost, 3), "mem": mem, "timeout": to, "body": wrap(body, runs, py, pre), "runs": runs}


def bw_cpu_unit(stage, m, data, idx, seed, first: bool):
    """Bouc–Wen の CPU の 1 本：first なら最初の 100 エポックから（E67 の _E67s1），そうでなければ E66 の 1 段目から続ける."""
    size, lr, item, c = cfg_of(m, idx)
    base = bw_base(m, data, c, seed)
    out = dir_search(m, data, None, c, seed)
    if first:
        s1 = f"{OUT}/{data}/{c['cond']}_E67s1/s{seed}"
        body = f"{base} --epochs 100 --out {s1} && {base} --epochs 150 --init {s1} --out {out}"
        cost = cpu_hours(m, size, 250)
    else:
        s1 = dir_e66_s1(m, data, c, seed)
        body = f"{base} --epochs 150 --init {s1} --out {out}"
        cost = cpu_hours(m, size, 150)
    if threads4(m, size):
        body = "export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 OSC_THREADS=4\n" + body
    jid = f"{stage}_{m['key']}__{data}__{c['cond']}__s{seed}"
    return unit(jid, "cpu", cost, 0.0, body, [out], m["py"])


def tmpl_of(m, size, items, lrs, data):
    """cmd_group（make_e66_jobs.py）と同じ型：cond の学習率を {lr}，--var の値を {var} にした文字列と --var の引数."""
    c0 = config(m, size, lrs[0], items[0])
    t = c0["cond"].rsplit("_lr", 1)[0] + "_lr{lr}"
    var = ""
    if len(items) > 1:
        v = m["var"]
        vals = [it["kw"][v] for it in items]
        t = t.replace(f"{v}-{c0['kw'][v]}", f"{v}-{{var}}", 1)
        var = f" --var {v}=" + ",".join(json.dumps(x) for x in vals)
    return c0, t, var


def stacked_args(m, data, c0, seeds, lrs, var):
    kwj = json.dumps(c0["kw"], separators=(",", ":"))
    return (f"--data {data} --model {m['model']} --model-kw '{kwj}' {c0['extra']} --n-lag 50 --T 100 --double "
            f"--seeds {','.join(str(s) for s in seeds)} --lrs {','.join(lr_tag(l) for l in lrs)}{var} --device cuda:0 --fuse")


def gpu_kind(m):
    return "gpus" if m["key"] in SMALL else "gpu"


def bw_gpu_cont_unit(stage, m, data, size, items, lrs, seeds, init_tmpl, wait_s=0, s1_job=None, first=False, part=None):
    """GPU の群の続き 150 エポック（scripts/e67_stacked_cont.py：1 段目の終わりを待ち，発散したメンバーを外して train_stacked.py）。
    first なら最初の 100 エポックも E67 で（延長の設定で E66 の 1 段目がないとき）."""
    c0, t, var = tmpl_of(m, size, items, lrs, data)
    out_t = f"{OUT}/{data}/{t}_E67s/s{{seed}}"
    runs = [dir_search(m, data, None, config(m, size, l, it), s) for l in lrs for it in items for s in seeds]
    args = stacked_args(m, data, c0, seeds, lrs, var)
    body = ""
    h100 = GPU100[m["key"]] * size["est"]
    cost = 1.5 * h100
    if first:
        init_tmpl = f"{OUT}/{data}/{t}_E67s1/s{{seed}}"
        body = f"{m['py']} scripts/train_stacked.py {args} --epochs 100 --out-tmpl '{init_tmpl}' && "
        cost = 2.5 * h100
    body += (f"{m['py']} -u scripts/e67_stacked_cont.py --wait {wait_s}" + (f" --s1-job {s1_job}" if s1_job else "") +
             f" -- {args} --epochs 150 --init '{init_tmpl}' --out-tmpl '{out_t}'")
    sl = size["label"].replace(" ", "").replace(",", "x").replace("(", "").replace(")", "")
    il = "+".join(it["label"] for it in items)
    jid = f"{stage}_{m['key']}__{data}__{sl}_{il}" + ("" if stage == "e67s" else "_lr" + "+".join(lr_tag(l) for l in lrs))
    if part:                                                      # 11-25：空いた速い GPU に分けた群（学習率で分ける）
        jid += f"__{part}"
    mem = size["mem"] * len(lrs) * len(items) * len(seeds) / 9.0 + 2
    return unit(jid, gpu_kind(m), cost, mem, body, runs, m["py"], extra_to=wait_s)


def subnet_unit(stage, m, data, form, idx, seed, report=False):
    size, lr, item, c = cfg_of(m, idx)
    kw = c["kw"]
    rd = dir_report(m, data, form, c, seed) if report else dir_search(m, data, form, c, seed)
    cfg = rd.split("/subnet_deepsi_", 1)[1].rsplit("/s", 1)[0]
    if data == "mrdamper":
        n_its, vf = 3000, " --val-freq 100"
        if form == "f":
            vf += " --select last --n-fit 2000"
        cost = size["est"]
    else:
        n_its, vf = 150000, ""
        cost = 2.5 * size["est"]
    body = (f"{DSI} scripts/deepsi_subnet.py --data {data} --seed {seed} --cfg {cfg} --nx {kw['nx']} --layers 2 --hidden {kw['hidden']} "
            f"--na {kw['na']} --nb {kw['nb']} --n-its {n_its}{vf} --lr {c['lr']} --threads 1 --out-root {OUT}")
    key = m["key"] + (f"_{form}" if form else "")
    jid = f"{stage}_{key}__{data}__{c['cfg']}__s{seed}"
    return unit(jid, "cpu", cost, 0.0, body, [rd], DSI)


def mr_unit(stage, m, form, idx, seed, report=False):
    size, lr, item, c = cfg_of(m, idx)
    kwj = json.dumps(c["kw"], separators=(",", ":"))
    rd = dir_report(m, "mrdamper", form, c, seed) if report else dir_search(m, "mrdamper", form, c, seed)
    tag = rd.split("/mrdamper/", 1)[1].rsplit("/s", 1)[0][len(kwname(m["model"], c["kw"])):]
    body = (f"{m['py']} -u scripts/mrdamper.py --model {m['model']} --model-kw '{kwj}' {c['extra']} --seed {seed} --lr {c['lr']} "
            f"--tag {tag} --out-root {OUT}")
    cost = 1.6 * size["est"]
    if form == "f":
        body += " --select last --n-fit 2000"
    elif not report and seed in SEEDS1:
        s1 = dir_e66_s1(m, "mrdamper", c, seed)
        if s1_state(s1) == "ok":                                  # E66 の 1 段目（Adam の段）から L-BFGS だけ
            pre = "ext_" if list(idx) not in grid_idx(m) else "s1_"
            log = f"runs_e66/_queue/logs/{pre}{m['key']}__mrdamper__{c['cond']}__s{seed}.log"
            body += f" --resume-from {s1}" + (f" --resume-log {log}" if (ROOT / log).exists() else "")
            cost = 0.6 * size["est"]
    jid = f"{stage}_{m['key']}_{form}__mrdamper__{c['cond']}__s{seed}"
    return unit(jid, "cpu", cost, 0.0, body, [rd], m["py"])


def chunks(xs, p):
    """xs を p 個のほぼ同じ長さの連続した塊に分ける（前の塊が長い）."""
    p = max(1, min(p, len(xs)))
    q_, r = divmod(len(xs), p)
    out, i = [], 0
    for j in range(p):
        n = q_ + (1 if j < r else 0)
        out.append(xs[i:i + n]); i += n
    return out


def bw_report_units(m, data, idx, parts=1):
    """parts > 1 なら，まとめた学習の報告の seed を parts 個の群に分ける（11-25。seed ごとに独立なので結果は変わらない：
    ）。"""
    size, lr, item, c = cfg_of(m, idx)
    seeds = report_seeds(m, data)
    if m["runner"] == "subnet":
        return [subnet_unit("e67r", m, data, None, idx, s, report=True) for s in seeds]
    if m["runner"] == "train":
        out = []
        for s in seeds:
            base = bw_base(m, data, c, s)
            r1, r2 = f"{OUT}/{data}/{c['cond']}_E67/s{s}", f"{OUT}/{data}/{c['cond']}_E67cont/s{s}"
            body = f"{base} --epochs 100 --out {r1} && {base} --epochs 150 --init {r1} --out {r2}"
            if data in LIT:
                body += f" && {m['py']} scripts/eval_lit.py '{r2}' -P 1"
            if threads4(m, size):
                body = "export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 OSC_THREADS=4\n" + body
            out.append(unit(f"e67r_{m['key']}__{data}__{c['cond']}__s{s}", "cpu", cpu_hours(m, size, 250), 0.0, body, [r1, r2], m["py"]))
        return out
    # stacked：報告の seed を GPU の群に（E66 の 2 段目と同じ。parts > 1 なら seed で分けた複数の群）
    c0, t, var = tmpl_of(m, size, [item], [lr], data)
    t1, t2 = f"{OUT}/{data}/{t}_E67/s{{seed}}", f"{OUT}/{data}/{t}_E67cont/s{{seed}}"
    out = []
    for j, ss in enumerate(chunks(seeds, parts)):
        args = stacked_args(m, data, c0, ss, [lr], var)
        body = (f"{m['py']} scripts/train_stacked.py {args} --epochs 100 --out-tmpl '{t1}' && "
                f"{m['py']} scripts/train_stacked.py {args} --epochs 150 --init '{t1}' --out-tmpl '{t2}'")
        runs = [f"{OUT}/{data}/{c['cond']}_E67/s{s}" for s in ss] + [f"{OUT}/{data}/{c['cond']}_E67cont/s{s}" for s in ss]
        if data in LIT:
            body += " && " + " && ".join(f"{m['py']} scripts/eval_lit.py '{OUT}/{data}/{c['cond']}_E67cont/s{s}' -P 1" for s in ss)
        mem = size["mem"] * len(ss) / 9.0 + 2
        jid = f"e67r_{m['key']}__{data}__{c['cond']}" + (f"__p{j + 1}of{len(chunks(seeds, parts))}" if parts > 1 else "")
        out.append(unit(jid, gpu_kind(m), 2.5 * GPU100[m["key"]] * size["est"], mem, body, runs, m["py"]))
    return out


def report_reuse(m, data, idx):
    """E66 の 2 段目で同じ設定の報告の run が全部そろっていれば，その置き場の列（なければ None）."""
    if data == "mrdamper":
        return None                                               # MR は history と最後の重みの記録がないので使い回さない
    size, lr, item, c = cfg_of(m, idx)
    dirs = [dir_e66_report(m, data, c, s) for s in report_seeds(m, data)]
    for d in dirs:
        if read(d) is None:
            return None
        if data in LIT and m["runner"] != "subnet" and not (ROOT / d / "eval_lit.json").exists():
            return None
    return dirs


# ---- 選ぶ規則 -------------------------------------------------------------------------------------------------
def value(m, data, form, c, seed, which):
    """（値，失敗の理由 or None，result）。which：sel（選ぶ値），val（検証誤差），test（試験誤差）."""
    rd = dir_search(m, data, form, c, seed)
    r = read(rd)
    if r is None:
        if m["runner"] != "subnet" and data != "mrdamper" and s1_state(dir_e66_s1(m, data, c, seed)) == "failed":
            return math.inf, "1 段目（最初の 100 エポック）で発散", None
        if (ROOT / f"{OUT}/{data}/{c.get('cond')}_E67s1/s{seed}").exists() and s1_state(f"{OUT}/{data}/{c.get('cond')}_E67s1/s{seed}") == "failed":
            return math.inf, "最初の 100 エポックで発散", None
        return math.inf, "result.json がない", None
    if "failed" in r:
        return math.inf, str(r["failed"]), r
    if which == "sel":
        k = "best_val_rmse" if data != "mrdamper" else "test_rmse"
    elif which == "val":
        k = "best_val_rmse" if data != "mrdamper" else "val_rmse"
    else:
        k = test_key(data, r)
    v = r.get(k)
    if v is None or not math.isfinite(float(v)):
        return math.inf, f"{k} = {v}", r
    return float(v), None, r


def test_key(data, r):
    if data == "mrdamper":
        return "test_rmse"
    for k in ("test_interp_rmse", "multisine_rmse"):
        if k in r:
            return k
    return "test_interp_rmse"


def collect(m, data, form, idxs, which="sel", seeds=None):
    rows = []
    for idx in idxs:
        size, lr, item, c = cfg_of(m, idx)
        vals, fails, res = [], [], []
        for s in (seeds or SEEDS1):
            v, why, r = value(m, data, form, c, s, which)
            vals.append(v); res.append(r)
            if why:
                fails.append(f"s{s}: {why}")
        np_ = next((r.get("n_params_model", r.get("n_params")) for r in res if r), None)
        rows.append({"idx": list(idx), "size": size["label"], "lr": lr, "item": item["label"], "cond": c["cond"],
                     "current": list(idx) == list(m["cur"]), "vals": vals, "median": statistics.median(vals), "fails": fails,
                     "n_params_model": np_, "results": res})
    return rows


def choose(rows, m):
    """E66 と同じ同点の決め方：中央値 → パラメータ数 → 学習率が今の値に近い → 項目が今の値 → 規模の番号が小さい."""
    cur = m["cur"]
    ok = [r for r in rows if math.isfinite(r["median"])]
    if not ok:
        return None
    return min(ok, key=lambda r: rank_key(r, cur))


def rank_key(r, cur):
    return (r["median"], r["n_params_model"] if r["n_params_model"] is not None else math.inf,
            abs(r["idx"][1] - cur[1]), 0 if r["idx"][2] == cur[2] else 1, r["idx"][0])


def ext_configs(best, m):
    si, li, ii = best["idx"]
    out = []
    if si == 0:
        out.append([-1, li, ii])
    elif si == len(m["sizes"]) - 1:
        out.append([len(m["sizes"]), li, ii])
    if li == 0:
        out.append([si, -1, ii])
    elif li == len(m["lrs"]) - 1:
        out.append([si, len(m["lrs"]), ii])
    return out


def strip(r):
    return {k: v for k, v in r.items() if k != "results"}


# ---- 絞り込み ----------------------------
# 1 段目（seed 100〜102 の中央値で 24 通り＋延長を並べる）の上位 5 設定を seed 103〜109 の 7 本で追加に学習し，seed 100〜109 の
# 10 本の中央値（選ぶ値は 1 段目と同じ）が最小の設定を選ぶ。同点の決め方は choose と同じ。失敗の本は除いて中央値を取り，
# 半分以上（5 本以上）が失敗した設定は候補から外す（∞）。置き場は探索の run と同じ（dir_search に seed を足すだけ）。
SEEDS_N = list(range(103, 110))
SEEDS10 = SEEDS1 + SEEDS_N
N_TOP = 5
NARROW_CPU = set()                        # Bouc–Wen 系で絞り込みを CPU の 1 本ずつで回す stacked のモデル（phnn・phnn_dg も GPU の群で実行）
# 11-25 夜：phnn・phnn_dg の絞り込みの群は，速い GPU を RemaNet の sq と取り合わないよう，遅い GPU（自分のジョブしか
# 載っていないもの）の走らせ役だけが取る種類 gpup にする（jobs/E67_start_gpup.sh で起動する走らせ役）
NARROW_GPUP = {"phnn", "phnn_dg"}


def top_cands(m, data, form, idxs):
    """1 段目の中央値の上位 N_TOP 設定の行（∞ の設定は除く。足りなければある分だけ）."""
    rows = collect(m, data, form, idxs, "sel")
    ok = sorted([r for r in rows if math.isfinite(r["median"])], key=lambda r: rank_key(r, m["cur"]))
    return ok[:N_TOP]


def collect10(m, data, form, idxs, which="sel"):
    """10 本（seed 100〜109）の行。median は成功した本の中央値（半分以上が失敗なら ∞），median3 は 1 段目の 3 本の中央値."""
    rows = collect(m, data, form, idxs, which, seeds=SEEDS10)
    for r in rows:
        fin = [v for v in r["vals"] if math.isfinite(v)]
        r["n_fail"] = len(r["vals"]) - len(fin)
        r["median3"] = statistics.median(r["vals"][:len(SEEDS1)])
        r["median"] = statistics.median(fin) if fin and 2 * r["n_fail"] < len(r["vals"]) else math.inf
    return rows


def narrow_prio(u, data):
    """絞り込みのジョブの札（小さいほど先）。GPU の群は 25000 台，MR は 50000 台，Bouc–Wen の CPU は 60000 台."""
    d = max(0, 99999 - int(round(u["cost"] * 1000))) // 100
    if u["kind"] in ("gpu", "gpus", "gpup"):
        return 25000 + d
    if data == "mrdamper":
        return 50000 + d
    return 60000 + d


def narrow_units(m, data, form, idxs):
    """絞り込みの学習（seed 103〜109）。MR と CPU のモデルは 1 本ずつ（最初から通し），まとめられるモデルは (規模, 項目) ごとに
    学習率をまとめた GPU の群（最初の 100 エポックから。探索の延長の新しい設定と同じ形）."""
    out = []
    if data == "mrdamper":
        for idx in idxs:
            for s in SEEDS_N:
                out.append(subnet_unit("e67n", m, data, form, idx, s) if m["runner"] == "subnet" else mr_unit("e67n", m, form, idx, s))
    elif m["runner"] == "subnet":
        out = [subnet_unit("e67n", m, data, None, idx, s) for idx in idxs for s in SEEDS_N]
    elif m["runner"] == "train" or m["key"] in NARROW_CPU:
        out = [bw_cpu_unit("e67n", m, data, idx, s, first=True) for idx in idxs for s in SEEDS_N]
    else:
        groups = {}
        for idx in idxs:
            size, lr, item, c = cfg_of(m, idx)
            g = groups.setdefault((size["label"], item["label"]), {"size": size, "item": item, "lrs": []})
            if lr not in g["lrs"]:
                g["lrs"].append(lr)
        for g in groups.values():
            u = bw_gpu_cont_unit("e67n", m, data, g["size"], [g["item"]], sorted(g["lrs"]), SEEDS_N, None, first=True)
            if m["key"] in NARROW_GPUP:
                u["kind"] = "gpup"                                     # 本体は同じ（種類だけ変えて，取る走らせ役を分ける）
            out.append(u)
    for u in out:
        u["prio"] = narrow_prio(u, data)
    return out


# ---- 表（runs_e67/e67_selection.md／.json。鎖が選ぶたびと最後に書き直す） -------------------------------------
def med(xs):
    xs = [x for x in xs if x is not None and isinstance(x, (int, float)) and math.isfinite(x)]
    return statistics.median(xs) if xs else math.nan


def report_stats(m, data, form, idx, dirs):
    """報告の run の試験誤差の中央値など."""
    rs = [read(d) for d in dirs]
    ok = [r for r in rs if r and "failed" not in r]
    out = {"n": len(dirs), "n_ok": len(ok), "dirs_head": dirs[:1]}
    if not ok:
        return out
    if data == "mrdamper":
        out["test_rmse_med"] = med([r.get("test_rmse") for r in ok])
        out["last_test_rmse_med"] = med([r.get("last_test_rmse") for r in ok])
        out["val_rmse_med"] = med([r.get("val_rmse") for r in ok])
    else:
        out["best_val_rmse_med"] = med([r.get("best_val_rmse") for r in ok])
        for k in sorted({k for r in ok for k in r if k.startswith("test_") and k.endswith("_rmse")} |
                        {k for r in ok for k in r if k in ("multisine_rmse_um", "sinesweep_rmse_um")}):
            out[k + "_med"] = med([r.get(k) for r in ok])
        if data in LIT and m["runner"] != "subnet":
            lit = []
            for d in dirs:
                try:
                    lit.append(json.loads((ROOT / d / "eval_lit.json").read_text()))
                except (OSError, ValueError):
                    pass
            for k in sorted({k for x in lit for k, v in x.items() if isinstance(v, (int, float)) and ("rmse" in k)}):
                out["lit_" + k + "_med"] = med([x.get(k) for x in lit])
    return out


def _rep_test(stats):
    return (stats or {}).get("test_rmse_med", (stats or {}).get("test_interp_rmse_med", (stats or {}).get("multisine_rmse_um_med", math.nan)))


def narrow_line(key, m, data, form, fj, nj):
    """絞り込みの表の 1 行（final.json に narrow があれば結果，なければ narrow.json の候補と途中の値）."""
    if "narrow" in fj:
        rows = fj["narrow"]["rows"]; st1 = fj.get("chosen_stage1") or {}
    else:
        n = json.loads(nj.read_text())
        st1 = n.get("stage1") or {}
        rows = [strip(r) for r in collect10(m, data, form, n["cands"])]
    def lab(r):
        return f"{r['size']}・lr {r['lr']:g}・{r['item']}"
    cand = "<br>".join(f"{lab(r)}：{r['median3']:.4g} → {r['median']:.4g}（{r['n_fail']}）" for r in rows)
    ch = fj.get("chosen") if "narrow" in fj else None
    fin = "（絞り込み中）" if ch is None else lab(ch) + ("（1 段目と同じ）" if list(ch["idx"]) == list(st1.get("idx", [])) else "（変わった）")
    rep = fj.get("report") if ch is not None else None
    rv = _rep_test((rep or {}).get("stats")) if rep else math.nan
    pre = fj.get("report_pre") or ({"dirs": (fj.get("report") or {}).get("dirs")} if ch is None and fj.get("report") else None)
    pv = math.nan
    if pre and pre.get("dirs"):
        pv = _rep_test(pre.get("stats") or report_stats(m, data, form, None, pre["dirs"]))
    return (f"| {key} | {lab(st1) if st1 else ''}（{st1.get('median', math.nan):.4g}） | {cand} | {fin} | "
            f"{rv:.4g}{'' if rep is None else '（' + str((rep.get('stats') or {}).get('n_ok', '')) + ' 本）'} | {pv:.4g} |")


def table(write=True):
    P = pairs()
    allj, L = {}, ["# E67 の選択の表（scripts/e67_plan.py table が自動で書く。手で直さない）", "",
                   "選ぶ値：Bouc–Wen 系は探索の run（最後まで学習）の検証誤差の seed の中央値，MR は試験誤差の seed の中央値（形 1 は残した重み，形 2 は最後の重み）。",
                   "順位は，同じ組の全候補（24 通り＋延長）を選ぶ値（同点の決め方も含む）で並べたもの。失敗は ∞。", ""]
    L += ["| 組 | 選んだ設定 | 選ぶ値の中央値 | 検証誤差の中央値 | 試験誤差の中央値（探索の seed） | 今の原稿の設定の順位 | 延長 | 報告の seed の試験誤差の中央値 | 報告の run |",
          "|---|---|---|---|---|---|---|---|---|"]
    detail, narrow_rows = [], []
    canc = cancelled_pairs()
    canc_shown = set()
    # 11-26 朝：取りやめた組でも 1 段目の結果（探索の値）があれば表に残す（状態の欄は「取りやめ」，絞り込みの行は出さない）
    for key, (m, data, form) in list(P.items()) + list(cancelled_items().items()):
        fin = SEL / f"{safe(key)}.final.json"
        r1 = SEL / f"{safe(key)}.r1.json"
        src = fin if fin.exists() else r1 if r1.exists() else None
        if src is None:
            continue
        is_canc = key in canc
        if is_canc:
            canc_shown.add(key)
        s = json.loads(src.read_text())
        njp = SEL / f"{safe(key)}.narrow.json"
        if njp.exists() and "narrow" not in s:                  # 絞り込み中：選んだ設定の欄は 1 段目の選択（延長を含めた最終）
            s = {**s, "chosen": json.loads(njp.read_text())["stage1"]}
        idxs = grid_idx(m) + [list(x) for x in s.get("ext_idx", [])]
        rows = collect(m, data, form, idxs, "sel")
        vrows = collect(m, data, form, idxs, "val")
        trows = collect(m, data, form, idxs, "test")
        order = sorted(rows, key=lambda r: rank_key(r, m["cur"]))
        cur_rank = next((i + 1 for i, r in enumerate(order) if r["current"]), None)
        ch = s.get("chosen")
        tmed = {tuple(r["idx"]): r["median"] for r in trows}
        vmed = {tuple(r["idx"]): r["median"] for r in vrows}
        rep = s.get("report") or {}
        rs = rep.get("stats", {})
        rep_test = rs.get("test_rmse_med", rs.get("test_interp_rmse_med", rs.get("multisine_rmse_um_med", math.nan)))
        nj = SEL / f"{safe(key)}.narrow.json"
        status = ("最終（絞り込みの後）" if "narrow" in s else "絞り込み中（1 段目の選択）" if nj.exists() else
                  "1 段目の最終（絞り込みの前）" if fin.exists() else "1 回目（延長の前）")
        if is_canc:
            status = "1 段目の選択。" + cancel_note(key)
        if (nj.exists() or "narrow" in s) and not is_canc:
            narrow_rows.append(narrow_line(key, m, data, form, s, nj))
        if ch:
            L.append(f"| {key} | {ch['cond']}（{status}） | {ch['median']:.4g} | {vmed.get(tuple(ch['idx']), math.nan):.4g} | "
                     f"{tmed.get(tuple(ch['idx']), math.nan):.4g} | {cur_rank}／{len(rows)} | {s.get('ext_idx', [])} | "
                     f"{rep_test:.4g}（{rs.get('n_ok', 0)}／{rs.get('n', 0)} 本） | {rep.get('source', '')} |")
        else:
            L.append(f"| {key} | 全設定が失敗 | | | | | | | |")
        ent = {"key": key, "status": status, "chosen": ch, "current_rank": cur_rank, "n_candidates": len(rows),
               "ext_idx": s.get("ext_idx", []), "report": rep,
               "rows": [{**strip(r), "val_median": vmed.get(tuple(r["idx"])), "test_median": tmed.get(tuple(r["idx"]))} for r in rows]}
        if data == "mrdamper" and form == "v":                   # 検証誤差で選んだ場合（補足資料用）
            vb = choose(vrows, m)
            ent["val_rule_choice"] = None if vb is None else {"cond": vb["cond"], "idx": vb["idx"], "val_median": vb["median"],
                                                              "test_median": tmed.get(tuple(vb["idx"]))}
        allj[key] = ent
        detail += [f"## {key}", "", "| 規模 | 学習率 | 項目 | 選ぶ値の中央値 | seed 100／101／102 | 検証誤差の中央値 | 試験誤差の中央値 | 失敗 | パラメータ数 |",
                   "|---|---|---|---|---|---|---|---|---|"]
        for r in order:
            mark = "（選んだ）" if ch and r["idx"] == ch["idx"] else ""
            detail.append(f"| {r['size']}{'＊' if r['idx'][0] == m['cur'][0] else ''}{mark} | {r['lr']:g} | {r['item']} | {r['median']:.4g} | "
                          + "／".join(f"{v:.4g}" for v in r["vals"]) + f" | {vmed.get(tuple(r['idx']), math.nan):.4g} | "
                          f"{tmed.get(tuple(r['idx']), math.nan):.4g} | {len(r['fails'])} {'；'.join(r['fails'])} | {r['n_params_model']} |")
        detail.append("")
    L += [f"| {k} | {cancel_note(k)} |  |  |  |  |  |  |  |" for k in canc if k not in canc_shown]      # 11-25 16 時すぎ：取りやめた組
    # 11-25 夜：絞り込み（1 段目の上位 5 設定を seed 103〜109 で足し，10 本の中央値で選び直す）
    L += ["", "## 絞り込み（1 段目の上位 5 設定 × seed 103〜109 を足し，seed 100〜109 の 10 本の中央値で選ぶ）", "",
          "選ぶ値は 1 段目と同じ（Bouc–Wen 系は検証誤差，MR は試験誤差）。候補の欄は「設定：3 本の中央値 → 10 本の中央値（失敗の本数）」で，"
          "1 段目の順に並べた。10 本の中央値は成功した本だけで取り，半分以上が失敗した設定は ∞。報告の値は試験誤差の中央値。", "",
          "| 組 | 1 段目の 1 位 | 候補 | 最終の設定 | 報告の値 | 絞り込みの前の選択の報告の値 |", "|---|---|---|---|---|---|"] + narrow_rows
    # MR：検証誤差で選んだ場合と，形 1・形 2 の比べ
    L += ["", "## MR：検証誤差で選んだ場合（形 1）と，形 1・形 2 の比べ", "",
          "| モデル | 形 1 の選択（試験誤差で） | 探索の試験誤差の中央値 | 形 1 を検証誤差で選んだ場合 | その探索の試験誤差の中央値 | 形 2 の選択 | 探索の試験誤差の中央値 | 報告の試験誤差の中央値（形 1／形 2） |",
          "|---|---|---|---|---|---|---|---|"]
    for m in M:
        if m["data"] != ["mrdamper"]:
            continue
        v, f = allj.get(f"mrdamper|{m['key']}|v"), allj.get(f"mrdamper|{m['key']}|f")
        if not v and not f:
            continue
        def g(e, k):
            return (e or {}).get("chosen") or {}
        vv = (v or {}).get("val_rule_choice") or {}
        rv = ((v or {}).get("report") or {}).get("stats", {}); rf = ((f or {}).get("report") or {}).get("stats", {})
        tv = next((r["test_median"] for r in (v or {}).get("rows", []) if g(v, 0) and r["idx"] == g(v, 0).get("idx")), math.nan)
        tf = next((r["test_median"] for r in (f or {}).get("rows", []) if g(f, 0) and r["idx"] == g(f, 0).get("idx")), math.nan)
        L.append(f"| {m['name']}（{m['key']}） | {g(v, 0).get('cond', '')} | {tv:.4g} | {vv.get('cond', '')} | {vv.get('test_median', math.nan) or math.nan:.4g} | "
                 f"{g(f, 0).get('cond', '')} | {tf:.4g} | {rv.get('test_rmse_med', math.nan):.4g}／{rf.get('test_rmse_med', math.nan):.4g} |")
    L += ["", "# 組ごとの全候補", ""] + detail
    if write:
        O.mkdir(exist_ok=True)
        (O / "e67_selection.md").write_text("\n".join(L) + "\n")
        (O / "e67_selection.json").write_text(json.dumps(allj, ensure_ascii=False, indent=1, default=str))
    return allj


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "table":
        table(); print("→ runs_e67/e67_selection.md，e67_selection.json")
    elif len(sys.argv) > 1 and sys.argv[1] == "pairs":
        for k in pairs():
            print(k)
    else:
        print(__doc__)
