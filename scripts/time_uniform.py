#!/usr/bin/env python3
"""計算時間を全モデル同じ条件で測り直す（11-08，原稿 7.2 節の点検。著者の判断「測り方をそろえる。速いほうの条件で」）.

  cd <repo> && OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1 \
    <deepSI と oscsysid の両方が入る venv の python> scripts/time_uniform.py {bw,mr,train} --out <json> [--reps 3]

  bw    ：Bouc–Wen の推論。提案（緩和なし E39cont，静止で 0 の緩和 g_max 10 の E55cont）と SUBNET 既定（150k 反復），seed 0，
          1 周期の学習。公式の試験と同じく静止から試験の multisine を 2 周期（16 384 刻み）。
          11-08 夜に表 II の比較相手（pH NN の RK4・離散勾配，縮小 REN・受動 REN。BW_OTHERS）も足した（--only-prop で前の組）
  --count ：時間でなく 1 標本あたりの演算の回数（count_ops の説明）。--floor：ほぼ計算しない関数で，時刻のループと呼び出しの下限の目安
  mr    ：MR ダンパの推論。提案（静止で 0 の緩和 g_max 100，緩和なし，静止で正の緩和），pH NN（RK4・離散勾配，表の 4 行），
          受動 REN，DMLP，SUBNET 既定（3000 反復），seed 0。記録の 3 499 点を状態 0（SUBNET はエンコーダに静止の履歴）から
  train ：Bouc–Wen の学習の 1 反復（前向き＋逆伝播＋Adam の 1 回）。提案（報告する型）と SUBNET 既定を同じ 12 800 標本の刻みで
          （提案は 128 区間 × 100 標本。SUBNET は既定の 256 × 50 と，形もそろえた 128 × 100）

共通の条件：1 つのプロセス（同じ torch），1 スレッド（torch.set_num_threads(1)，環境変数も 1），float64，モデル単体
（閉ループ・データの読み込み・正規化の逆変換は測らない）。推論はバッチ 1・勾配なし。
torch.compile（dynamic=False，既定のモード）は「1 標本の関数」に掛け，compile の時間（最初の数刻み）は除く。eager も同じ回し方で測る。
1 標本の関数は (x_k, u_k[, u_{k+1}]) → (y_k, x_{k+1}) の 1 つにまとめ，同じ量を 2 回計算しない：
  提案（HystPort）は _parts を 1 回（11-06 の mr_inference_time.py は output と step で 2 回計算していた。その回し方も「old」として測る），
  pH NN（RK4）は出力と RK4 の 1 段目で J・R・G・∇H(x_k) を共有，離散勾配の pH NN は小刻みの反復を 1 回（モデルの _parts と同じ計算。
  使い回しの印は compile できないので使わない），受動 REN・DMLP は明示的なパラメータを始めに 1 回作る（モデルの使い回しと同じ），
  SUBNET は y_k = h(x_k)，x_{k+1} = f(x_k, u_k)（deepSI の forward は h を全時刻まとめて計算するが，1 標本ずつの回し方にそろえる）。
  初期状態（提案のエンコーダ，SUBNET のエンコーダ）は 1 回だけで，eager のまま時間に含める。
pH NN（RK4）の ∇H は，自動微分（モデルのまま）と，tanh の MLP を手でたどる式（PHNNDG._H_grad と同じ。値は丸めの範囲で同じ）の 2 通り。
時間：時刻のループ全体。モデルを交互に（回ごとに順を逆にして）測り，捨てる 1 回のあと --reps 回の中央値。各回の前の 1 分の負荷を残す。
確認：compile と eager の出力の差の最大，試験の誤差（Bouc–Wen は 2 周期目の RMSE，MR は試験の区間の RMSE）を保存の値と並べる。
--inductor noinplace（既定）は inductor のその場の書き換え（inplace_buffers）を切る（torch 2.5.1 の既定では E39cont の compile が違う答えを
返したため。setup の説明）。safe（再利用も切る）は E39cont も正しいが遅い。noinplace_nosimd はベクトル化も切り，受動 REN も同じ設定で compile できる。
受動 REN は，既定のベクトル化で C++ の compile に失敗するので，ベクトル化を切った版（compile_nosimd）と，その場の書き換えをしない
同じ式の版（eager_func・compile_func）も測る。
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
E_ROOT = Path(os.environ.get("REMANET_ROOT", "."))          # 学習済みの run の置き場（ROOT になければこちら）

BWKW = "phhyst_n_path-2_dg_iters-2_energy_fix-True_sym-True_input_interp-quadratic"
BW_PROP = {"prop_none": ("提案（緩和なし，E39cont）", f"runs/boucwen_v1_1p/{BWKW}_E39cont/s0"),
           "prop_path": ("提案（静止で 0 の緩和，g_max 10，E55cont）", f"runs/boucwen_v1_1p/{BWKW}_relax-path_g_max-10_E55cont/s0")}
BW_SUBNET = ("SUBNET（既定の大きさ，150k 反復）", "runs/boucwen_v1_1p/subnet_deepsi_default_150k/s0")
DG = "dg_iters-5_energy_fix-True"
BW_OTHERS = [  # 鍵，表示名，run，種類（表 II の 1 周期の行と同じ条件，seed 0。11-08 夜に足した）
    ("phnn_rk4", "pH NN（RK4，状態 3）", "runs/boucwen_v1_1p/phnn_n_x-3_dt-0.3_input_interp-linear_E55cont/s0", "rk4"),
    ("phnn_dg", "pH NN（離散勾配，状態 3，補正あり，速度の出力）",
     "runs/boucwen_v1_1p/phnn_dg_n_x-3_dt-0.3_input_interp-linear_dg_iters-5_energy_fix-True_E55cont/s0", "dg"),
    ("ren_contract", "縮小 REN（状態 16，64）", "runs/boucwen_v1_1p/ren_contract_n_x-16_n_v-64_E55cont/s0", "ren"),
    ("ren_passive", "受動 REN（状態 16，64）", "runs/boucwen_v1_1p/ren_passive_vel_n_x-16_n_v-64_E55cont/s0", "ren"),
]
# 11-29（E67）：E67 の報告の run（seed 0，仕上げの前）の行。--e67 で前からある行に足して測る（前からある行は変えない）。
# 組のキー → (鍵，表示名，種類)。run の置き場は scripts/e67_finish_feed.py の report_dirs で引く
E67_BW = [("boucwen_v1_1p|rema_sq_e001", "e67_rema", "RemaNet（E67，sq ε 0.01，1 周期の最終の設定）", "hyst"),
          ("boucwen_v1_1p|phnn", "e67_phnn_rk4", "pH NN（RK4，E67 の選んだ大きさ）", "rk4"),
          ("boucwen_v1_1p|phnn_dg", "e67_phnn_dg", "pH NN（離散勾配，E67 の選んだ大きさ）", "dg"),
          ("boucwen_v1_1p|ren_c", "e67_ren_contract", "縮小 REN（E67 の選んだ大きさ）", "ren"),
          ("boucwen_v1_1p|ren_p", "e67_ren_passive", "受動 REN（E67 の選んだ大きさ）", "ren"),
          ("boucwen_v1_1p|subnet", "e67_subnet", "SUBNET（E67 の選んだ大きさ）", "subnet")]
E67_MR = [("mrdamper|rema_mr_sq_e001|v", "e67_rema", "RemaNet（E67，sq ε 0.01，形 1）", "hyst"),
          ("mrdamper|phnn_mr|v", "e67_phnn_rk4", "pH NN（RK4，E67 の選んだ大きさ，形 1）", "rk4"),
          ("mrdamper|phnn_dg_mr|v", "e67_phnn_dg", "pH NN（離散勾配，E67 の選んだ大きさ，形 1）", "dg"),
          ("mrdamper|ren_p_mr|v", "e67_ren", "受動 REN（E67 の選んだ大きさ，形 1）", "ren"),
          ("mrdamper|dmlp|v", "e67_dmlp", "DMLP（E67 の選んだ大きさ，形 1）", "dmlp"),
          ("mrdamper|subnet_mr|v", "e67_subnet", "SUBNET（E67 の選んだ大きさ，形 1）", "subnet")]


def e67_run(key):
    """E67 の組の報告の run（seed 0，仕上げの前）の置き場."""
    import e67_finish_feed as F
    import e67_plan as P
    m, d, f = P.pairs()[key]
    dirs = dict(F.report_dirs(key, m, d, f) or [])
    if 0 not in dirs or not (dirs[0] / "result.json").exists():
        raise FileNotFoundError(f"{key} の seed 0 の報告の run")
    return dirs[0]


MR_MODELS = [  # 鍵，表示名，条件，種類
    ("prop_path", "提案（静止で 0 の緩和，g_max 100）", "hystport_n_hyst-4_relax-path_g_max-100_vzero", "hyst"),
    ("prop_none", "提案（緩和なし）", "hystport_n_hyst-4_relax-none_vzero", "hyst"),
    ("prop_input", "提案（静止で正の緩和）", "hystport_n_hyst-4_vzero", "hyst"),
    ("phnn_rk4_sel", "pH NN（RK4，選んだ大きさ 3）", "phnn_port_n_x-3_dt-0.3_vzero", "rk4"),
    ("phnn_rk4_our", "pH NN（RK4，同じ大きさ 3，幅 10）", "phnn_port_n_x-3_dt-0.3_width-10_vzero", "rk4"),
    ("phnn_dg_sel", "pH NN（離散勾配，選んだ大きさ 4）", f"phnn_dg_port_n_x-4_dt-0.3_{DG}_vzero", "dg"),
    ("phnn_dg_our", "pH NN（離散勾配，同じ大きさ 3，幅 10）", f"phnn_dg_port_n_x-3_dt-0.3_width-10_{DG}_vzero", "dg"),
    ("ren", "受動 REN（4，16）", "ren_passive_n_x-4_n_v-16", "ren"),
    ("dmlp", "DMLP（8）", "dmlp_n_x-8_width-32_layers-2_vzero", "dmlp"),
    ("subnet", "SUBNET（既定の大きさ，3000 反復）", "subnet_deepsi_it3000", "subnet"),
]


# ---------------------------------------------------------------------------------------------------------------- 共通
def find(rel: str) -> Path:
    for base in (ROOT, E_ROOT):
        if (base / rel / "result.json").exists():
            return base / rel
    raise FileNotFoundError(rel)


def cpu_model() -> str:
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def env_info() -> dict:
    try:
        head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:
        head = None
    aff = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    return {"torch": torch.__version__, "python": platform.python_version(), "host": platform.node(), "cpu": cpu_model(),
            "torch_threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
            "affinity": aff if aff is None or len(aff) <= 8 else f"{len(aff)} 個", "nice": os.nice(0),
            "env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                                   "TORCHINDUCTOR_COMPILE_THREADS", "CXX")},
            "git": head, "default_dtype": str(torch.get_default_dtype()), "load1_start": os.getloadavg()[0],
            "inductor": inductor_info()}


def inductor_info() -> dict:
    import torch._inductor.config as icfg
    return {"allow_buffer_reuse": icfg.allow_buffer_reuse, "inplace_buffers": icfg.inplace_buffers, "cpp.simdlen": icfg.cpp.simdlen,
            "fx_graph_cache": getattr(icfg, "fx_graph_cache", None)}


SAFE = {"allow_buffer_reuse": False, "inplace_buffers": False}
MODES = {"safe": SAFE, "noinplace": {"inplace_buffers": False}, "noreuse": {"allow_buffer_reuse": False}, "default": {},
         "noinplace_nosimd": {"inplace_buffers": False, "cpp.simdlen": 1}}   # 受動 REN も含めて全モデルを同じ設定で compile する（ベクトル化なし）


def setup(inductor: str = "noinplace"):
    """inductor="noinplace"：その場の書き換えを切る（"safe" はバッファの再利用も切る）。torch 2.5.1 の既定では Bouc–Wen の E39cont（緩和なし）の model.step の compile が
    1 標本目から eager と違う答えを返した（aot_eager は一致，ベクトル化・融合を切っても違い，allow_buffer_reuse か inplace_buffers の
    どちらかを切ると一致。11-08）。全モデルを同じ設定で compile するため，既定は速いほうの noinplace。"default" は torch の既定のまま（比べる用）."""
    import torch._inductor.config as icfg
    for k, v in MODES[inductor].items():                         # noinplace・noreuse は片方だけ切る（どちらでも E39cont は eager と一致した）
        obj, attr = (icfg.cpp, k.split(".", 1)[1]) if k.startswith("cpp.") else (icfg, k)
        setattr(obj, attr, v)
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.set_default_dtype(torch.float64)
    import torch._dynamo.config as dcfg
    dcfg.cache_size_limit = 256                                   # 同じ関数の形を多くのモデルで使うので（既定 8 だと黙って eager に戻る）
    if hasattr(dcfg, "accumulated_cache_size_limit"):
        dcfg.accumulated_cache_size_limit = 4096


def dyn_counters() -> dict:
    from torch._dynamo.utils import counters
    return {"unique_graphs": int(counters["stats"]["unique_graphs"]), "graph_breaks": int(sum(counters["graph_break"].values())),
            "break_reasons": dict(counters["graph_break"])}


def rollout(fn, init, U, Un=None):
    """fn(x, u[, un]) → (y, x1)。U: (L, B, …)（Un は u_{k+1}）。返り値 (L, B, …)."""
    x = init()
    ys = []
    if Un is None:
        for k in range(U.shape[0]):
            y, x = fn(x, U[k]); ys.append(y)
    else:
        for k in range(U.shape[0]):
            y, x = fn(x, U[k], Un[k]); ys.append(y)
    return torch.stack(ys)


def timed(fn, init, U, Un, L):
    with torch.no_grad():
        t0 = time.perf_counter()
        y = rollout(fn, init, U[:L], None if Un is None else Un[:L])
        return time.perf_counter() - t0, y


def to64_subnet(sub):
    """deepSI の網を float64 に（正規化の定数は buffer でないので手で）."""
    sub.double()
    for m in [sub, sub.norm] + list(sub.modules()):
        for nm in ("umean", "ustd", "ymean", "ystd", "tau", "sampling_time"):
            v = getattr(m, nm, None)
            if isinstance(v, torch.Tensor):
                setattr(m, nm, v.double())
    return sub


def load_subnet(run: Path):
    import deepsi_subnet as D
    r = json.loads((run / "result.json").read_text())
    a = argparse.Namespace(**{**{"lookahead": False, "feedthrough": False, "layers": 2, "hidden": 64}, **r["args"]})
    assert not a.lookahead and not a.feedthrough
    D.LOOKAHEAD = False; D.N_U = 1
    sub = D.build(a)
    sub.load_state_dict(torch.load(run / "best_state.pt", map_location="cpu"))
    return to64_subnet(sub.eval()), r


def subnet_fn(sub):
    def sample_subnet(x, u):
        return sub.h(x), sub.f(x, u)
    return sample_subnet


# ---------------------------------------------------------------------------------------------------------------- 測る順
def measure(specs: dict, reps: int, log=print) -> dict:
    """specs[鍵] = {"variants": {名前: (fn, compile するか)}, "init", "U", "Un", "L_eager", "L", "metric": y→誤差, ...}.
    1. eager の基準（L_eager 刻み）→ 2. compile（最初の 8 刻み × 2 回で compile と再 compile の確認）→ 3. compile の全長で誤差と eager との差
    → 4. 交互に計時。返り値は鍵ごとの記録."""
    out = {}
    runs = []                                                   # (鍵, 変種, 関数, 刻みの数)
    for key, s in specs.items():
        rec = out[key] = {k: v for k, v in s.items() if k in ("label", "run", "info", "stored", "stored_name")}
        rec["variants"] = {}
        ref = None
        for vname, (fn, comp) in s["variants"].items():
            v = rec["variants"][vname] = {"compile": bool(comp), "compile_options": comp if isinstance(comp, dict) else None}
            try:
                if comp:
                    c0 = dyn_counters(); t0 = time.perf_counter()
                    cfn = torch.compile(fn, dynamic=False)
                    import torch._inductor.config as icfg
                    with torch.no_grad(), icfg.patch(comp if isinstance(comp, dict) else {}):   # compile は最初の呼び出しで起きる
                        rollout(cfn, s["init"], s["U"][:8], None if s["Un"] is None else s["Un"][:8])
                    v["compile_s"] = time.perf_counter() - t0
                    c1 = dyn_counters()
                    with torch.no_grad():
                        rollout(cfn, s["init"], s["U"][:8], None if s["Un"] is None else s["Un"][:8])
                    c2 = dyn_counters()
                    v["graphs"] = c1["unique_graphs"] - c0["unique_graphs"]
                    v["graph_breaks"] = c1["graph_breaks"] - c0["graph_breaks"]
                    v["break_reasons"] = {k: c1["break_reasons"].get(k, 0) - c0["break_reasons"].get(k, 0)
                                          for k in c1["break_reasons"] if c1["break_reasons"].get(k, 0) != c0["break_reasons"].get(k, 0)}
                    v["recompiled_on_second_call"] = c2["unique_graphs"] != c1["unique_graphs"]
                    fn_use, L = cfn, s["L"]
                else:
                    fn_use, L = fn, s["L_eager"]
                dt, y = timed(fn_use, s["init"], s["U"], s["Un"], L)
                v["first_run_s"], v["n_steps"] = dt, L
                v["error"] = s["metric"](y) if L == s["L"] else None
                if s.get("metric_part") is not None:
                    v["error_part"] = s["metric_part"](y[:s["L_eager"]])
                yy = y[:s["L_eager"]].reshape(s["L_eager"], -1)
                if ref is None:
                    ref = yy; v["max_abs_diff_to_first"] = 0.0
                else:
                    v["max_abs_diff_to_first"] = float((yy - ref).abs().max())
                v["out_dtype"] = str(y.dtype).replace("torch.", "")
                runs.append((key, vname, fn_use, L))
                log(f"{key:14s} {vname:26s} compile {v.get('compile_s', 0):7.1f} s  graphs {v.get('graphs', '-')}  breaks {v.get('graph_breaks', '-')}  "
                    f"first {dt / L * 1e6:9.1f} µs/刻み  誤差 {v['error']}  差 {v['max_abs_diff_to_first']:.2e}", flush=True)
            except Exception as e:                              # compile できない変種は理由を残して飛ばす
                v["failed"] = f"{type(e).__name__}: {str(e)[:2000]}"
                v["traceback"] = traceback.format_exc()[-4000:]
                log(f"{key:14s} {vname:26s} 失敗：{v['failed'][:300]}", flush=True)
    c_before = dyn_counters()
    for rep in range(reps + 1):                                 # 0 回目は捨てる
        order = runs if rep % 2 == 0 else runs[::-1]
        for key, vname, fn_use, L in order:
            s = specs[key]; v = out[key]["variants"][vname]
            ld = os.getloadavg()[0]
            dt, _ = timed(fn_use, s["init"], s["U"], s["Un"], L)
            if rep:
                v.setdefault("us_per_step_reps", []).append(dt / L * 1e6); v.setdefault("load1_reps", []).append(ld)
        log(f"回 {rep} 終わり（負荷 {os.getloadavg()[0]:.1f}）", flush=True)
    c_after = dyn_counters()
    for key in out:
        for v in out[key]["variants"].values():
            if "us_per_step_reps" in v:
                v["us_per_step"] = statistics.median(v["us_per_step_reps"])
    return {"models": out, "no_recompile_during_timing": c_after["unique_graphs"] == c_before["unique_graphs"]}


# ---------------------------------------------------------------------------------------------------------------- 演算の回数
MATMUL = {"mm", "addmm", "bmm", "baddbmm", "mv", "addmv", "dot", "matmul", "linear"}
MOVE = {"cat", "stack", "copy_", "clone", "_to_copy", "copy", "index", "index_select", "where", "fill_", "zero_",
        "zeros", "zeros_like", "empty", "empty_like", "ones_like", "full", "full_like", "new_zeros", "new_empty", "scalar_tensor",
        "lift_fresh", "_local_scalar_dense", "constant_pad_nd"}


def _mm_flops(name, args, out):
    """積和の回数 ×2（掛け算と足し算を別に数える。addmm の足し算の項は要素の数）."""
    def sh(t):
        return tuple(t.shape)
    if name in ("mm",):
        (m_, k), (_, n) = sh(args[0]), sh(args[1]); return 2 * m_ * k * n
    if name == "addmm":
        (m_, k), (_, n) = sh(args[1]), sh(args[2]); return 2 * m_ * k * n + m_ * n
    if name == "bmm":
        (b, m_, k), (_, _, n) = sh(args[0]), sh(args[1]); return 2 * b * m_ * k * n
    if name == "baddbmm":
        (b, m_, k), (_, _, n) = sh(args[1]), sh(args[2]); return 2 * b * m_ * k * n + b * m_ * n
    if name in ("mv", "addmv"):
        A = args[0] if name == "mv" else args[1]; m_, k = sh(A); return 2 * m_ * k
    if name == "dot":
        return 2 * args[0].numel()
    return 0


def count_ops(specs: dict, n: int) -> dict:
    """1 標本あたりの演算を eager で数える（勾配なし，バッチ 1，最初の n 標本の平均）.

    数えるのは torch の演算子（aten）の呼び出し。積和の行列の演算（mm・addmm・bmm）は 2·m·k·n（＋足す項），
    それ以外の計算の演算（tanh・mul・add・exp・sum など）は出力（和は入力）の要素の数を 1 回ずつと数える（tanh や exp の重さは区別しない概算）。
    形だけ変える演算（view・transpose・slice など）と，写すだけの演算（cat・where・copy など）は回数だけ別に数える。
    torch.utils.flop_counter.FlopCounterMode の値（行列の演算だけ）も並べる。
    compile しても計算の量はほぼ同じで，融合で呼び出しの回数（＝1 回あたりの固定の手間）が減る."""
    from collections import Counter
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils.flop_counter import FlopCounterMode

    class Count(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.c = Counter(); self.mm = 0; self.elem = 0; self.view = 0; self.move = 0; self.comp = 0; self.all = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            name = func.overloadpacket.__name__
            self.all += 1; self.c[name] += 1
            if getattr(func, "is_view", False) or name in ("view", "_unsafe_view", "t", "transpose", "expand", "slice", "select",
                                                            "unsqueeze", "squeeze", "permute", "alias", "detach", "as_strided",
                                                            "reshape", "unbind", "split", "split_with_sizes", "narrow"):
                self.view += 1
            elif name in MATMUL:
                self.mm += _mm_flops(name, args, out); self.comp += 1
            elif name in MOVE:
                self.move += 1
            else:
                self.comp += 1
                ts = [t for t in ([out] if isinstance(out, torch.Tensor) else list(out) if isinstance(out, (tuple, list)) else [])
                      if isinstance(t, torch.Tensor)]
                ins = [t for t in args if isinstance(t, torch.Tensor)]
                ne = max([t.numel() for t in ts] + [0])
                if name in ("sum", "mean", "amax", "amin", "max", "min", "norm", "linalg_vector_norm", "prod", "all", "any") and ins:
                    ne = max(ne, ins[0].numel())
                self.elem += ne
            return out

    out = {}
    for key, s in specs.items():
        rec = out[key] = {k: v for k, v in s.items() if k in ("label", "run", "info")}
        rec["variants"] = {}
        for vname, (fn, comp) in s["variants"].items():
            if comp:
                continue
            v = rec["variants"][vname] = {}
            try:
                U = s["U"][:n]; Un = None if s["Un"] is None else s["Un"][:n]
                with torch.no_grad():
                    x = s["init"]()                                # エンコーダは数えない
                    cm = Count()
                    with cm:
                        for k in range(n):
                            _, x = (fn(x, U[k]) if Un is None else fn(x, U[k], Un[k]))
                    x = s["init"]()
                    fc = FlopCounterMode(display=False)
                    with fc:
                        for k in range(n):
                            _, x = (fn(x, U[k]) if Un is None else fn(x, U[k], Un[k]))
                v.update({"matmul_flops": cm.mm / n, "elementwise_elems": cm.elem / n, "compute_ops": cm.comp / n,
                          "view_ops": cm.view / n, "move_ops": cm.move / n, "all_ops": cm.all / n,
                          "flopcounter": fc.get_total_flops() / n, "n_samples": n,
                          "top_ops": {k_: c / n for k_, c in cm.c.most_common(25)}})
            except Exception as e:
                v["failed"] = f"{type(e).__name__}: {str(e)[:2000]}"; v["traceback"] = traceback.format_exc()[-4000:]
            print(key, vname, {k_: v.get(k_) for k_ in ("matmul_flops", "elementwise_elems", "compute_ops", "all_ops", "flopcounter", "failed")},
                  flush=True)
    return {"models": out}


# ---------------------------------------------------------------------------------------------------------------- Bouc–Wen
def bw_rk4_variants(m):
    """Bouc–Wen の pH NN（RK4，出力は y = C x + MLP(x)）。model.step と同じ計算で，∇H を自動微分か手でたどる式に."""
    from oscsysid.phnn_dg import PHNNDG
    assert m.output_kind == "general" and m.D is None, (m.output_kind, m.D)
    h = m.dt

    def make(analytic):
        grad = (lambda x: PHNNDG._H_grad(m, x)[1]) if analytic else m.grad_H

        def vf(x, u):
            J, R, G = m._mats(x)
            return ((J - R) @ grad(x).unsqueeze(-1) + G @ u.unsqueeze(-1)).squeeze(-1)

        def sample_rk4(x, u, un):
            um, u1 = ((u + un) / 2, un) if m.uses_next_input else (u, u)
            k1 = vf(x, u); k2 = vf(x + h / 2 * k1, um); k3 = vf(x + h / 2 * k2, um); k4 = vf(x + h * k3, u1)
            return m.output(x, u), x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return sample_rk4
    return {"eager": (make(False), False), "eager_analytic": (make(True), False), "compile_analytic": (make(True), True),
            "compile": (make(False), True)}


def bw_ren_variants(m):
    """Bouc–Wen の REN（縮小：u → y を直接，受動：力 → 速度の和で変位）。RENCore.call と同じ計算で，明示的なパラメータは固定."""
    from oscsysid.ren import tril_equilibrium
    core = m.core
    with torch.no_grad():
        e = core.explicit()
    passive_vel = hasattr(m, "n_ren")

    def tril_func(b, D11, act):                                  # MR と同じ：その場の書き換えなしの同じ式
        f_ = torch.relu if act == "relu" else torch.tanh
        ws = []
        for i in range(b.shape[1]):
            vi = b[:, i:i + 1]
            if i:
                vi = vi + torch.cat(ws, 1) @ D11[i:i + 1, :i].T
            ws.append(f_(vi))
        return torch.cat(ws, 1)

    def make(func=False):
        tril = tril_func if func else tril_equilibrium

        def core_call(x, u):
            b = torch.addmm(core.bv, torch.cat([x, u], 1), e["Wv"])
            w = tril(b, e["D11"], core.act)
            xwu = torch.cat([x, w, u], 1)
            return torch.addmm(core.bx, xwu, e["Wx"]), torch.addmm(core.by, xwu, e["Wy"])

        if passive_vel:
            def sample_ren(x, u, un):
                n = m.n_ren
                xr1, v = core_call(x[:, :n], u)
                return x[:, n:] + m.y_bias, torch.cat([xr1, x[:, n:] + torch.exp(m.log_g) * v], 1)
        else:
            def sample_ren(x, u, un):
                x1, y = core_call(x, u)
                return y, x1
        return sample_ren
    return {"eager": (make(), False), "compile": (make(), True), "compile_nosimd": (make(), {"cpp.simdlen": 1}),
            "eager_func": (make(func=True), False), "compile_func": (make(func=True), True)}


def floor_spec(L, with_next):
    """下限の目安：状態を少し動かすだけの関数（モデルの計算はほぼ 0）。時刻のループと compile した関数の呼び出しの分."""
    U = torch.zeros(L, 1, 1, dtype=torch.float64)

    def sample_floor(x, u, un=None):
        return x[:, :1] + u, x * 0.5 + u
    init = lambda: torch.zeros(1, 4, dtype=torch.float64)
    return {"label": "下限の目安（ほぼ計算しない関数）", "init": init, "U": U, "Un": (U if with_next else None), "L": L, "L_eager": L,
            "metric": (lambda y: None), "variants": {"eager": (sample_floor, False), "compile": (sample_floor, True)}}


def bw_specs(a):
    from eval_hyst import load_run
    specs = {}
    y_ref = None
    items = [(k, lab, rel, "hyst") for k, (lab, rel) in BW_PROP.items()]
    items += [] if a.only_prop else BW_OTHERS
    subnets = [(BW_SUBNET[0], BW_SUBNET[1], "subnet")]
    if a.e67:                                                     # 11-29：E67 の行（run は絶対の置き場）
        for pk, key, label, kind in E67_BW:
            run = e67_run(pk)
            if kind == "subnet":
                subnets.append((label, str(run), key))
            else:
                items.append((key, label, str(run), kind))
    for key, label, rel, kind in items:
        if a.only and key not in a.only and not (key.startswith("prop") and "prop" in a.only):
            continue
        run = Path(rel) if rel.startswith("/") else find(rel)
        args, cfg, ds, norm, model, enc = load_run(run)
        u_test = ds["test_interp"]["u"][0]
        u2 = np.concatenate([u_test, u_test])                  # 2 周期，16 384 刻み
        L = len(u2) if a.L is None else a.L
        y_ref = ds["test_interp"]["y"][0, :, 0]
        U = torch.as_tensor(norm.u(u2[None])).permute(1, 0, 2).contiguous()           # (L, 1, 1)
        Un = torch.cat([U[1:], U[-1:]]).contiguous()
        n_lag, n_u = args["n_lag"], u2.shape[-1]
        u0 = torch.as_tensor(norm.u(np.zeros((1, n_lag, n_u)))); y0 = torch.as_tensor(norm.y(np.zeros((1, n_lag, 1))))
        init = (lambda enc=enc, u0=u0, y0=y0: enc(u0, y0))

        def make(model=model):
            def sample_phhyst(x, u, un):
                return model.output(x, u), model.step(x, u, un)
            return sample_phhyst
        variants = {"eager": (make(), False), "compile": (make(), True)}
        if kind == "rk4":
            variants = bw_rk4_variants(model)
        elif kind == "ren":
            variants = bw_ren_variants(model)
        n_t = len(u_test)

        def metric(y, norm=norm, n_t=n_t, y_ref=y_ref):
            yh = norm.y_inv(y.numpy()[:, 0, :])[:, 0]
            return float(np.sqrt(np.mean((yh[n_t:] - y_ref) ** 2)) * 1e6) if len(yh) >= 2 * n_t else None
        stored = json.loads((run / "eval_lit.json").read_text())["multisine_rmse"] * 1e6 if (run / "eval_lit.json").exists() else None
        specs[key] = {"label": label, "run": str(run), "init": init, "U": U, "Un": Un, "L": L, "L_eager": min(a.L_eager, L),
                      "metric": metric, "stored": stored, "stored_name": "eval_lit.json の multisine_rmse [µm]",
                      "info": {"n_params_model": sum(p.numel() for p in model.parameters()), "n_x": model.n_x, "kind": kind,
                               "substeps": getattr(model, "substeps", None), "dg_iters": getattr(model, "dg_iters", None)},
                      "variants": variants}
    for label, rel, skey in subnets:
        if a.only and skey not in a.only:
            continue
        specs[skey] = bw_subnet_spec(a, label, rel, u_test, y_ref, n_t)
    return specs


def bw_subnet_spec(a, label, rel, u_test, y_ref, n_t):
    """SUBNET の行（11-29 に関数へ切り出した。中身は前と同じ）."""
    run = Path(rel) if rel.startswith("/") else find(rel)
    sub, r = load_subnet(run)
    nm = r["norm"]
    Uf = lambda u: (u - nm["umean"]) / nm["ustd"]
    us_ = np.concatenate([u_test, u_test])[:, 0]
    U = torch.as_tensor(Uf(us_))[:, None].contiguous()          # (L, 1)：1 チャンネルの入力は (B,)
    L = len(us_) if a.L is None else a.L
    u0, y0 = Uf(0.0), (0.0 - nm["ymean"]) / nm["ystd"]
    up, yp = torch.full((1, sub.nb), float(u0)), torch.full((1, sub.na), float(y0))
    init = lambda: sub.encoder(up, yp)

    def metric_s(y):
        yh = y.numpy()[:, 0] * nm["ystd"] + nm["ymean"]
        return float(np.sqrt(np.mean((yh[n_t:] - y_ref) ** 2)) * 1e6) if len(yh) >= 2 * n_t else None
    with torch.no_grad():                                       # deepSI の forward（float64）と 1 標本ずつの回し方が同じ答えか
        y_ds = sub(up, yp, U[:min(a.L_eager, L), 0][None])[0]
        y_mine = rollout(subnet_fn(sub), init, U[:min(a.L_eager, L)])
    return {"label": label, "run": str(run), "init": init, "U": U, "Un": None, "L": L, "L_eager": min(a.L_eager, L),
            "metric": metric_s, "stored": r.get("multisine_rmse_um"), "stored_name": "result.json の multisine_rmse_um（float32）",
            "info": {"n_params_model": sum(p.numel() for p in sub.f.parameters()) + sum(p.numel() for p in sub.h.parameters()),
                     "n_x": sub.nx, "max_abs_diff_to_deepsi_forward": float((y_ds - y_mine[:, 0]).abs().max())},
            "variants": {"eager": (subnet_fn(sub), False), "compile": (subnet_fn(sub), True)}}


# ---------------------------------------------------------------------------------------------------------------- MR
def mr_specs(a):
    import mr_closed_loop as CL
    import mrdamper as MD
    from oscsysid.phnn_dg import PHNNDG
    from oscsysid.ren import tril_equilibrium
    d = np.load(ROOT / "data" / "mrdamper" / "data.npz"); V, Fo = d["V"].astype(float), d["F"].astype(float)
    L = len(V) if a.L is None else a.L
    st0 = CL.mr_stats()
    roots = [str(ROOT / "runs"), str(E_ROOT / "runs")]
    specs = {}
    rows = [(k, lab, c, kd, None) for k, lab, c, kd in MR_MODELS]
    if a.e67:                                                     # 11-29：E67 の行（run は報告の置き場から）
        rows += [(key, label, None, kind, pk) for pk, key, label, kind in E67_MR]
    for key, label, cond, kind, pk in rows:
        if a.only and key not in a.only:
            continue
        run = CL.find_run(roots, cond, 0) if pk is None else e67_run(pk)
        if run is None:
            print("見つからない：", key, cond, flush=True); continue
        r = json.loads((run / "result.json").read_text())
        if kind == "subnet":
            sub, _ = load_subnet(run)
            um, us, ym, ys = V[:2000].mean(), V[:2000].std(), Fo[:2000].mean(), Fo[:2000].std()   # deepsi_subnet.run_mrdamper と同じ
            U = torch.as_tensor((V - um) / us)[:, None].contiguous()
            up, yp = torch.full((1, sub.nb), float(-um / us)), torch.full((1, sub.na), float(-ym / ys))
            init = (lambda sub=sub, up=up, yp=yp: sub.encoder(up, yp))

            def metric(y, ym=ym, ys=ys):
                yh = y.numpy()[:, 0] * ys + ym
                return float(np.sqrt(np.mean((yh[2000:] - Fo[2000:len(yh)]) ** 2))) if len(yh) > 2000 else None
            specs[key] = {"label": label, "run": str(run), "init": init, "U": U, "Un": None, "L": L, "L_eager": L, "metric": metric,
                          "stored": r["test_rmse"], "stored_name": "result.json の test_rmse [N]（float32）",
                          "info": {"n_params": r.get("n_params"), "n_x": sub.nx},
                          "variants": {"eager": (subnet_fn(sub), False), "compile": (subnet_fn(sub), True)}}
            continue
        st = st0
        if MD.run_vel_center(run) == "zero":
            st = {**st0, "um_data": st0["um"], "um": 0.0}
        U = torch.as_tensor((V - st["um"]) / st["us"])[:, None, None].contiguous()          # (L, 1, 1)
        W_old, W = CL.TorchWrap(run, st), CL.TorchWrap(run, st)    # 前の回し方用と，新しい 1 標本の関数用（別のインスタンス）
        mo, m = W_old.m, W.m
        init = (lambda n=m.n_x: torch.zeros(1, n))

        def old_fn(mo=mo):                                       # 11-06 の mr_inference_time.py と同じ：output と step を別々に
            def sample_old(x, u):
                return mo.output(x, u), mo.step(x, u)
            return sample_old
        variants = {"old_eager": (old_fn(), False)}
        if kind == "hyst":
            def make(m=m):
                def sample_hyst(x, u):
                    return m._parts(x, u)
                return sample_hyst
            variants.update({"eager": (make(), False), "compile": (make(), True)})
        elif kind == "rk4":
            def make(m=m, analytic=False):
                h = m.dt
                grad = (lambda x: PHNNDG._H_grad(m, x)[1]) if analytic else m.grad_H

                def vf(x, u):
                    J, R, G = m._mats(x)
                    return ((J - R) @ grad(x).unsqueeze(-1) + G @ u.unsqueeze(-1)).squeeze(-1)

                def sample_rk4(x, u):
                    J, R, G = m._mats(x); g = grad(x)                # 出力と 1 段目で共有
                    y = m.port_out((G.transpose(1, 2) @ g.unsqueeze(-1)).squeeze(-1), u)
                    k1 = ((J - R) @ g.unsqueeze(-1) + G @ u.unsqueeze(-1)).squeeze(-1)
                    k2 = vf(x + h / 2 * k1, u); k3 = vf(x + h / 2 * k2, u); k4 = vf(x + h * k3, u)
                    return y, x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
                return sample_rk4
            variants.update({"eager": (make(), False), "eager_analytic": (make(analytic=True), False),
                             "compile_analytic": (make(analytic=True), True), "compile": (make(), True)})
        elif kind == "dg":
            def make(m=m):
                S = m.substeps; h = m.dt / S

                def sample_dg(x, u):
                    ub = u[:, :m.n_u]; x1, ybar = x, 0.0
                    for _ in range(S):
                        x1, yb = m._sub_port(x1, ub, h); ybar = ybar + yb / S
                    return m.port_out(ybar, u), x1
                return sample_dg
            variants.update({"eager": (make(), False), "compile": (make(), True)})
        elif kind == "ren":
            def tril_func(b, D11, act):                          # 狭義下三角の平衡を，その場の書き換えなしで（同じ式。和の順が違うだけ）
                f_ = torch.relu if act == "relu" else torch.tanh
                ws = []
                for i in range(b.shape[1]):
                    vi = b[:, i:i + 1]
                    if i:
                        vi = vi + torch.cat(ws, 1) @ D11[i:i + 1, :i].T
                    ws.append(f_(vi))
                return torch.cat(ws, 1)

            def make(m=m, func=False):
                core = m.core
                with torch.no_grad():
                    e = core.explicit()
                tril = tril_func if func else tril_equilibrium

                def sample_ren(x, u):                            # RENCore.call と同じ計算（明示的なパラメータは固定）
                    b = torch.addmm(core.bv, torch.cat([x, u], 1), e["Wv"])
                    w = tril(b, e["D11"], core.act)
                    xwu = torch.cat([x, w, u], 1)
                    x1 = torch.addmm(core.bx, xwu, e["Wx"]); yr = torch.addmm(core.by, xwu, e["Wy"])
                    y = m.sign * m._r() * yr
                    return (y + m.y0 if m.y0 is not None else y), x1
                return sample_ren
            # torch 2.5.1 の inductor は _TrilEq のその場の書き換えを float64 でベクトル化すると C++ の型が合わず compile に失敗する
            # （'?:' の両辺が VectorizedN<double, 2> と double）。ベクトル化を切った版と，書き換えなしの式の版も測る
            variants.update({"eager": (make(), False), "compile": (make(), True), "compile_nosimd": (make(), {"cpp.simdlen": 1}),
                             "eager_func": (make(func=True), False), "compile_func": (make(func=True), True)})
        elif kind == "dmlp":
            with torch.no_grad():
                e = m.explicit()
            m.explicit = (lambda e=e: e)                         # 明示的なパラメータを固定（モデルの使い回しと同じ値）

            def make(m=m):
                def sample_dmlp(x, u):
                    return m.output(x, u), m.step(x, u)
                return sample_dmlp
            variants.update({"eager": (make(), False), "compile": (make(), True)})

        def metric(y, st=st):
            yh = y.numpy()[:, 0, 0] * st["ys"] + st["ym"]
            return float(np.sqrt(np.mean((yh[2000:] - Fo[2000:len(yh)]) ** 2))) if len(yh) > 2000 else None
        specs[key] = {"label": label, "run": str(run), "init": init, "U": U, "Un": None, "L": L, "L_eager": L, "metric": metric,
                      "stored": r["test_rmse"], "stored_name": "result.json の test_rmse [N]",
                      "info": {"cls": W.cls, "n_params": r.get("n_params"), "n_x": m.n_x, "vel_center": MD.run_vel_center(run)},
                      "variants": variants}
    return specs


# ---------------------------------------------------------------------------------------------------------------- 学習の 1 反復
def train_iter(a):
    from eval_hyst import load_run
    from oscsysid.train import batches, simulate
    log = print
    rng = np.random.default_rng(0)
    rel = BW_PROP["prop_path"][1]; run = find(rel)
    res = {"run_prop": str(run), "variants": {}}
    n_b = 4
    ub_l = yb_l = None

    def prop_model():
        args, cfg, ds, norm, model, enc = load_run(run)
        model.train(); enc.train()
        return args, ds, norm, model, enc
    args, ds, norm, _, _ = prop_model()
    ut, yt = norm.u(ds["train"]["u"]), norm.y(ds["train"]["y"])
    n_lag, T, B = args["n_lag"], args["T"], args["batch"]
    bl = [batches(ut, yt, n_lag, T, B, rng, None) for _ in range(n_b)]
    bl = [(torch.as_tensor(u), torch.as_tensor(y)) for u, y in bl]
    res["prop_shape"] = {"batch": B, "T": T, "n_lag": n_lag, "sample_steps": B * T}
    V = {}

    # P1：train.py のまま（model.step だけ compile）
    _, _, _, m1, e1 = prop_model()
    m1.step = torch.compile(m1.step, dynamic=False)
    p1 = list(m1.parameters()) + list(e1.parameters())
    o1 = torch.optim.Adam(p1, lr=1e-3, foreach=False)
    V["prop_trainpy"] = ("提案：train.py のまま（model.step を compile）",
                         lambda b: ((simulate(m1, e1, b[0], b[1], n_lag) - b[1][:, n_lag:]) ** 2).mean(), o1)
    # P2：1 標本の関数（出力＋状態）とエンコーダを compile
    _, _, _, m2, e2 = prop_model()

    def sample_phhyst(x, u, un):
        return m2.output(x, u), m2.step(x, u, un)
    cs2, ce2 = torch.compile(sample_phhyst, dynamic=False), torch.compile(e2, dynamic=False)

    def loss2(b):
        u, y = b; Lb = u.shape[1]
        x = ce2(u[:, :n_lag], y[:, :n_lag]); out = []
        for k in range(n_lag, Lb):
            yk, x = cs2(x, u[:, k], u[:, min(k + 1, Lb - 1)]); out.append(yk)
        return ((torch.stack(out, 1) - y[:, n_lag:]) ** 2).mean()
    o2 = torch.optim.Adam(list(m2.parameters()) + list(e2.parameters()), lr=1e-3, foreach=False)
    V["prop_sample"] = ("提案：1 標本の関数とエンコーダを compile", loss2, o2)
    # P0：eager（参考）
    _, _, _, m0, e0 = prop_model()
    o0 = torch.optim.Adam(list(m0.parameters()) + list(e0.parameters()), lr=1e-3, foreach=False)
    V["prop_eager"] = ("提案：eager（参考）", lambda b: ((simulate(m0, e0, b[0], b[1], n_lag) - b[1][:, n_lag:]) ** 2).mean(), o0)

    # SUBNET 既定（BW 1 周期，150k 反復の重みから。学習の時間は重みに依らない）
    srun = find(BW_SUBNET[1])
    nm = json.loads((srun / "result.json").read_text())["norm"]
    tu, ty = (ds["train"]["u"][..., 0] - nm["umean"]) / nm["ustd"], (ds["train"]["y"][..., 0] - nm["ymean"]) / nm["ystd"]
    res["run_subnet"] = str(srun)

    def sub_batches(Bs, Ts, k=n_b):
        s0, _ = load_subnet(srun); nb, na = s0.nb, s0.na
        R, N = tu.shape
        out = []
        for _ in range(k):
            r_ = rng.integers(0, R, Bs); i = rng.integers(max(na, nb), N - Ts + 1, Bs)
            up = np.stack([tu[a_, j - nb:j] for a_, j in zip(r_, i)]); yp = np.stack([ty[a_, j - na:j] for a_, j in zip(r_, i)])
            uf = np.stack([tu[a_, j:j + Ts] for a_, j in zip(r_, i)]); yf = np.stack([ty[a_, j:j + Ts] for a_, j in zip(r_, i)])
            out.append(tuple(torch.as_tensor(z) for z in (up, yp, uf, yf)))
        return out

    def subnet_variant(mode):
        s, _ = load_subnet(srun); s.train()
        if mode == "module":                                     # f・h・エンコーダを compile（提案の 1 標本の関数と同じ粒度）
            s.f = torch.compile(s.f, dynamic=False); s.h = torch.compile(s.h, dynamic=False)
            s.encoder = torch.compile(s.encoder, dynamic=False)
            fwd = lambda b: torch.mean((s(*b[:3]) - b[3]) ** 2 / s.norm.ystd ** 2)       # deepSI の compute_NMSE と同じ
        elif mode == "whole":                                    # 前向き全体（全刻みを展開）を 1 つのグラフに（参考）
            fwd = torch.compile(lambda up, yp, uf, yf: torch.mean((s(up, yp, uf) - yf) ** 2 / s.norm.ystd ** 2), dynamic=False)
            fwd = (lambda f_: (lambda b: f_(*b)))(fwd)
        else:
            fwd = lambda b: torch.mean((s(*b[:3]) - b[3]) ** 2 / s.norm.ystd ** 2)
        return fwd, torch.optim.Adam(s.parameters())             # deepSI の fit の既定（lr 1e-3）
    SB = {}
    for (Bs, Ts) in ((256, 50), (128, 100)):
        SB[(Bs, Ts)] = sub_batches(Bs, Ts)
        for mode in ("module", "eager") + (("whole",) if (Bs, Ts) == (256, 50) else ()):
            fwd, opt = subnet_variant(mode)
            V[f"subnet_{mode}_{Bs}x{Ts}"] = (f"SUBNET（{mode}，{Bs} × {Ts}）", fwd, opt)
    data = {k: (SB[(int(k.split("_")[-1].split("x")[0]), int(k.split("_")[-1].split("x")[1]))] if k.startswith("subnet") else bl) for k in V}

    def one(fwd, opt, b):
        t0 = time.perf_counter(); opt.zero_grad(set_to_none=True)
        loss = fwd(b); t1 = time.perf_counter()
        loss.backward(); t2 = time.perf_counter(); opt.step(); t3 = time.perf_counter()
        return t3 - t0, t1 - t0, t2 - t1, t3 - t2, float(loss)
    for k, (label, fwd, opt) in V.items():                        # compile（初めの 2 反復）
        v = res["variants"][k] = {"label": label}
        try:
            c0 = dyn_counters(); t0 = time.perf_counter()
            r1 = one(fwd, opt, data[k][0]); r2 = one(fwd, opt, data[k][1])
            v["warmup_s"] = time.perf_counter() - t0; c1 = dyn_counters()
            v["graphs"] = c1["unique_graphs"] - c0["unique_graphs"]; v["graph_breaks"] = c1["graph_breaks"] - c0["graph_breaks"]
            v["loss_first"] = [r1[4], r2[4]]
            log(f"{k:24s} 準備 {v['warmup_s']:.1f} s，graphs {v['graphs']}，breaks {v['graph_breaks']}，loss {r1[4]:.12g} {r2[4]:.12g}", flush=True)
        except Exception as e:
            v["failed"] = f"{type(e).__name__}: {str(e)[:2000]}"; v["traceback"] = traceback.format_exc()[-4000:]
            log(f"{k} 失敗：{v['failed'][:300]}", flush=True)
    keys = [k for k in V if "failed" not in res["variants"][k]]
    for rep in range(a.reps + 1):
        order = keys if rep % 2 == 0 else keys[::-1]
        for k in order:
            label, fwd, opt = V[k]; v = res["variants"][k]
            n = max(1, a.n_it // 5) if k == "prop_eager" else a.n_it
            ld = os.getloadavg()[0]
            rr = np.array([one(fwd, opt, data[k][(rep * n + j) % n_b])[:4] for j in range(n)])
            if rep:
                v.setdefault("s_per_iter_reps", []).append(float(rr[:, 0].mean()))
                v.setdefault("fwd_bwd_opt_reps", []).append([float(z) for z in rr[:, 1:].mean(0)])
                v.setdefault("load1_reps", []).append(ld); v["n_iter_per_rep"] = n
        log(f"回 {rep} 終わり（負荷 {os.getloadavg()[0]:.1f}）", flush=True)
    for v in res["variants"].values():
        if "s_per_iter_reps" in v:
            v["s_per_iter"] = statistics.median(v["s_per_iter_reps"])
            v["fwd_bwd_opt"] = [statistics.median(z) for z in zip(*v["fwd_bwd_opt_reps"])]
    sv = res["variants"]
    if "s_per_iter" in sv.get("prop_sample", {}):
        res["ratio_prop_sample_over_subnet"] = {k: sv["prop_sample"]["s_per_iter"] / sv[k]["s_per_iter"]
                                                for k in sv if k.startswith("subnet") and "s_per_iter" in sv[k]}
    if "s_per_iter" in sv.get("prop_trainpy", {}):
        res["ratio_prop_trainpy_over_subnet"] = {k: sv["prop_trainpy"]["s_per_iter"] / sv[k]["s_per_iter"]
                                                 for k in sv if k.startswith("subnet") and "s_per_iter" in sv[k]}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["bw", "mr", "train"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--L", type=int, default=None, help="刻みの数を減らす（試しの実行用）")
    ap.add_argument("--L-eager", type=int, default=2048, help="Bouc–Wen の eager は遅いのでこの刻みだけ（MR は全長）")
    ap.add_argument("--n-it", type=int, default=5, help="学習：1 回あたりの反復の数（提案の eager は 1/5）")
    ap.add_argument("--only", nargs="*", default=None, help="この鍵だけ（試し用。Bouc–Wen は prop で提案の 2 つ）")
    ap.add_argument("--only-prop", action="store_true", help="Bouc–Wen：比較相手を足さない（11-08 午後の回と同じ組）")
    ap.add_argument("--floor", action="store_true", help="下限の目安（ほぼ計算しない関数）も測る")
    ap.add_argument("--count", action="store_true", help="時間でなく，1 標本あたりの演算の回数を数える（eager，count_ops の説明）")
    ap.add_argument("--count-n", type=int, default=64, help="数える標本の数")
    ap.add_argument("--inductor", choices=list(MODES), default="noinplace", help="noinplace：その場の書き換えを切る（既定。setup の説明）")
    ap.add_argument("--e67", action="store_true", help="11-29：E67 の報告の run（seed 0）の行を足す（前からある行は変えない）")
    a = ap.parse_args()
    setup(a.inductor)
    info = env_info()
    print(json.dumps(info, ensure_ascii=False), flush=True)
    t0 = time.time()
    if a.kind == "train":
        res = train_iter(a)
    else:
        specs = bw_specs(a) if a.kind == "bw" else mr_specs(a)
        if a.floor:
            specs["floor"] = floor_spec(a.L or (16384 if a.kind == "bw" else 3499), a.kind == "bw")
        res = count_ops(specs, a.count_n) if a.count else measure(specs, a.reps)
    info["load1_end"] = os.getloadavg()[0]; info["wall_s"] = time.time() - t0
    out = {"kind": a.kind, "inductor_mode": a.inductor, "env": info, "conditions": "1 スレッド，float64，" + ("推論はバッチ 1・勾配なし，" if a.kind != "train" else "")
           + f"torch.compile（dynamic=False）は 1 標本の関数に，compile の時間は除く，交互に測った {a.reps} 回の中央値", **res}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str))
    # 要約
    if a.count:
        for k, r in res["models"].items():
            for vn, v in r["variants"].items():
                print(f"{k:14s} {vn:16s} 積和 {v.get('matmul_flops', 0):10.0f}  要素 {v.get('elementwise_elems', 0):9.0f}  "
                      f"演算 {v.get('compute_ops', 0):7.1f}  全 op {v.get('all_ops', 0):7.1f}  FlopCounter {v.get('flopcounter', 0):10.0f}"
                      f"  {v.get('failed', '')[:100]}")
    elif a.kind != "train":
        for k, r in res["models"].items():
            for vn, v in r["variants"].items():
                print(f"{k:14s} {vn:18s} {v.get('us_per_step', float('nan')):10.1f} µs/刻み  誤差 {v.get('error')}（保存 {r.get('stored')}）"
                      f"  差 {v.get('max_abs_diff_to_first')}  {v.get('failed', '')[:120]}")
    else:
        for k, v in res["variants"].items():
            print(f"{k:24s} {v.get('s_per_iter', float('nan')):8.4f} s/反復  {v.get('fwd_bwd_opt')}  {v.get('failed', '')[:120]}")
        print("比（提案 1 標本 compile ／ SUBNET）", res.get("ratio_prop_sample_over_subnet"))
        print("比（提案 train.py ／ SUBNET）", res.get("ratio_prop_trainpy_over_subnet"))


if __name__ == "__main__":
    main()
