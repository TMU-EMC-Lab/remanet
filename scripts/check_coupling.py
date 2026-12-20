#!/usr/bin/env python3
"""追加検証：他の系とつなぐ試験を，主な比較相手の SUBNET（deepSI）にも行い，提案を 10 本にし，判定の基準を直す.

試験は scripts/eval_hyst.py の reconnect と同じ：静止させた（エンコーダに入力 0・出力 0（正規化）の履歴，入力 0 で 2000 刻み）
モデルの出力 y に，減衰のない質量 m2 をばね k2 でつなぎ（入力 u = k2(x2 − y)），質量を A だけずらして 12000 刻み回す。
単位は正規化した入出力（同じデータのモデルはすべて学習データの同じ統計で正規化）。外の系のエネルギー
E2 = ½m2v2² + ½k2(x2 − y)² の最大 / 初期値を測る。u_{k+1} は y_{k+1} と自己無撞着になるまで反復し（最大 50 回，
残差 ≤ 1e-9·k2·A で止める），外の系は力の台形則（eval_hyst.reconnect と同じ式）。
  主の 24 通り：k2 ∈ {0.1, 0.3, 1}・m2 ∈ {3, 10, 30, 100}・A ∈ {1, 4}（論文の表 tab_coupling と同じ）
  追加の 8 通り：k2 = 3（今までは「受動的なモデルでも反復が発散する」として外していた）。収束しない行があると同じバッチの
    他の行も毎刻み 50 回反復して遅くなるので，別のバッチで回す
判定（直した点）
  1. 結合の前のモデルの蓄積 E(x₀)：PHHyst（提案・順序なしの版）は energy(x) を結合の時点で出す。受動的なモデルなら
     E2(t) + E(x_t) ≤ E2(0) + E(x₀)（つなぎ目の誤差を除く）なので，外の系のエネルギーは「初期値 + E(x₀)」を超えない。
     (a) E2 の最大 > E2(0)（今までの基準）と (b) E2 の最大 > E2(0) + E(x₀) の両方で数え，
     全体 (E2 + E)/(E2(0) + E(x₀)) の最大も残す（順序なしの版の E は自分の蓄積関数で，保証はない）
  2. 反復の扱い（結果を見る前に決めた規則）：ある刻みで 50 回の反復のあとの残差が 1e-3·k2·A を超えたか，反復の途中で
     力か出力が有限でなくなった設定を「固定点の反復が収束しない」として除き，モデル・seed ごとに数える（その行はそこで止める）。
     残差の最大が 1e-6〜1e-3 の設定は残して数だけ数える
  3. 反復は収束したのに出力が発散した（|y| > 1e6）設定は「発散」（比 = ∞，エネルギーを生んだ側）に数える
SUBNET（既定は直達なし，y_k = h(x_k)）は y_{k+1} が u_{k+1} によらないので，代数ループは外の系の台形則だけ（利得
k2/(4 m2) ≤ 0.25 で必ず収束）。deepSI の f・h・エンコーダを float64 にして 1 刻みずつ回す（エンコーダの履歴は nb = na = 20 点）。

  OMP_NUM_THREADS=1 .venv/bin/python scripts/check_coupling.py run <run dir> [...] --out runs/_passivity_checks_20261022/coupling
  OMP_NUM_THREADS=1 .venv_deepsi/bin/python scripts/check_coupling.py run <SUBNET の run dir> [...] --out ...
  .venv/bin/python scripts/check_coupling.py summary --out runs/_passivity_checks_20261022/coupling
結果：<out>/<data>/<cond>/s<seed>.json（run ごと。既存の run のフォルダには書かない）と summary.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))

CFG_MAIN = [(k2, m2, A) for k2 in (0.1, 0.3, 1.0) for m2 in (3.0, 10.0, 30.0, 100.0) for A in (1.0, 4.0)]   # 表と同じ順
CFG_K3 = [(3.0, m2, A) for m2 in (3.0, 10.0, 30.0, 100.0) for A in (1.0, 4.0)]
N_STEPS, SETTLE, ITERS, TOL = 12000, 2000, 50, 1e-9
TOL_KEEP = 1e-6        # 残差の最大がこれ以下なら「収束」
TOL_FAIL = 1e-3        # これを超えたら「反復が収束しない」として除く（結果を見る前に決めた）
Y_DEAD = 1e6


# ---------------------------------------------------------------------------------------------------------------- 読み込み
class SubnetSS(torch.nn.Module):
    """deepSI の SUBNET を eval_hyst.reconnect と同じ呼び方（step・output・uses_next_input）で使う包み."""
    uses_next_input = False

    def __init__(self, net):
        super().__init__()
        self.net, self.n_x = net, net.nx

    def step(self, x, u, u_next=None):
        return self.net.f(x, u[:, 0])

    def output(self, x, u=None):
        y = self.net.h(x, u[:, 0]) if self.net.feedthrough else self.net.h(x)
        return y.reshape(-1, 1)


class SubnetEnc:
    def __init__(self, net):
        self.net = net

    def __call__(self, up, yp):                                 # (B, n_lag, 1) → 最後の nb・na 点
        return self.net.encoder(up[:, -self.net.nb:, 0], yp[:, -self.net.na:, 0])


def load_any(run: Path):
    """(種類, モデル, エンコーダ, n_lag, 付帯情報)。種類は "phhyst"（oscsysid のモデル）か "subnet"（deepSI）."""
    res = json.loads((run / "result.json").read_text())
    if (run / "best_state.pt").exists() and "deepSI" in json.dumps(res.get("settings", {})):
        from stress_cycle_work import load_subnet
        r, a, net = load_subnet(run)
        if getattr(a, "lookahead", False):
            raise SystemExit(f"先読みの SUBNET には対応していない：{run}")
        net = net.double().eval()
        info = {"data": r["args"]["data"], "nb": net.nb, "na": net.na, "feedthrough": bool(net.feedthrough)}
        return "subnet", SubnetSS(net), SubnetEnc(net), max(net.nb, net.na), info
    from eval_hyst import load_run
    a, cfg, ds, norm, model, enc = load_run(run)
    return "phhyst", model, enc, a["n_lag"], {"data": a["data"], "model": a["model"], "model_kw": a["model_kw"]}


# ---------------------------------------------------------------------------------------------------------------- 試験
@torch.no_grad()
def reconnect_v2(model, enc, n_lag, cfgs, n=N_STEPS, settle=SETTLE, iters=ITERS, tol=TOL, traj=False, interp_after=None):
    """eval_hyst.reconnect と同じ試験（同じ式・同じ反復）に，結合の前の蓄積 E(x₀)，全体のエネルギー，反復の収束の分類を足したもの.
    cfgs：(k2, m2, A) の並び（1 行 1 設定のバッチ）。返り値：設定ごとの dict のリストと，結合の時点の状態の情報.
    traj なら 4 つ目の返り値に外の質量の位置 x2・モデルの出力 y の軌道（(B, n)，各刻みの後）を返す。
    interp_after（"linear" など）なら，入力 0 で落ち着かせたあとの結合の間だけ入力の補間をそれに替える（同じ重みで補間だけを
    切り分ける診断。2 次 → 直線では状態の最後の u_{k−1} を落とす。落ち着かせるところと E(x₀) は学習と同じ補間）"""
    B = len(cfgs)
    k2, m2, A = (torch.tensor([c[i] for c in cfgs], dtype=torch.float64)[:, None] for i in range(3))
    x = enc(torch.zeros(B, n_lag, 1, dtype=torch.float64), torch.zeros(B, n_lag, 1, dtype=torch.float64))
    nxt = getattr(model, "uses_next_input", False)
    has_E = model.__class__.__name__ == "PHHyst"
    u0 = torch.zeros(B, 1, dtype=torch.float64)
    for _ in range(settle):                                      # 入力 0 で落ち着かせる
        x = model.step(x, u0, u0) if nxt else model.step(x, u0)
    y = model.output(x, u0)[:, :1]
    at_connect = {"y": float(y[0, 0]), "x": [float(v) for v in x[0]]}
    if has_E:
        Em0 = model.energy(x)                                    # (B, 1)。どの行も同じ（入力 0 の静止は設定によらない）
        at_connect.update({"E_x0": float(Em0[0, 0]), "kinetic": float(0.5 * x[0, 1]**2),
                           "storage_z": float(model.storage_fn(x[:1, 2:2 + model.m]).sum()) if model.m else 0.0})
        # 1 刻み入力 0 で回したときの y の変化（静止しているかの確認）
        x_chk = model.step(x, u0, u0) if nxt else model.step(x, u0)
        at_connect["dy_one_step"] = float((model.output(x_chk, u0)[0, 0] - y[0, 0]).abs())
    if interp_after is not None and getattr(model, "interp", None) != interp_after:
        if model.interp == "quadratic":
            x = x[:, :2 + model.m]                               # u_{k−1} を落とす（直線・0 次ホールドは持ち回らない）
        model.interp = interp_after
        model.uses_next_input = interp_after in ("linear", "quadratic")
        nxt = model.uses_next_input
        at_connect["interp_after"] = interp_after
    x2, v2 = y + A, torch.zeros_like(y)
    E2 = lambda x2, v2, y: 0.5 * m2 * v2**2 + 0.5 * k2 * (x2 - y)**2
    tx2, ty = [], []
    e0 = E2(x2, v2, y)
    tot0 = e0 + Em0 if has_E else None
    fk = k2 * (x2 - y)
    scale = k2 * A
    alive = torch.ones(B, 1, dtype=torch.bool)
    model_dead = torch.zeros(B, 1, dtype=torch.bool)             # 反復は収束したのに出力が発散
    iter_fail = torch.zeros(B, 1, dtype=torch.bool)              # 固定点の反復が収束しない（除く）
    fail_step = torch.full((B, 1), -1, dtype=torch.long)
    res_max = torch.zeros(B, 1, dtype=torch.float64)
    n_loose = torch.zeros(B, 1, dtype=torch.long)               # 残差 > TOL_KEEP の刻みの数（収束しきらない刻み）
    it_max = 0; it_sum = 0
    e2max = torch.zeros(B, 1, dtype=torch.float64); e2last = torch.zeros(B, 1, dtype=torch.float64)
    totmax = torch.zeros(B, 1, dtype=torch.float64)
    Emin = torch.full((B, 1), float("inf"), dtype=torch.float64)
    n_last = n // 4
    for k in range(n):
        f1 = fk
        for it in range(iters):
            x1 = model.step(x, fk, f1) if nxt else model.step(x, fk)
            y1 = model.output(x1, f1)[:, :1]
            v21 = v2 - (fk + f1) / (2 * m2); x21 = x2 + (v2 + v21) / 2
            f_new = k2 * (x21 - y1)
            fin = torch.isfinite(f_new) & torch.isfinite(y1)
            r = torch.where(alive & fin, (f_new - f1).abs(), torch.zeros_like(f_new))   # 有限でない行は収束の判定から外す（旧版と同じ）
            if bool((r <= tol * scale).all()) or it == iters - 1:
                break
            f1 = f_new
        it_max = max(it_max, it + 1); it_sum += it + 1
        rel = r / scale
        # 分類：反復のあとの残差が大きい・有限でない → 反復が収束しない。反復は収束したが |y| が大きい → モデルの発散
        nonfin = alive & ~fin
        if nxt:
            fail_now = alive & ((rel > TOL_FAIL) | nonfin)
            dead_now = alive & ~fail_now & (y1.abs() > Y_DEAD)
        else:                                                    # 代数ループは外の系だけ（必ず収束）：有限でないのはモデルの発散
            fail_now = alive & (rel > TOL_FAIL) & ~nonfin
            dead_now = alive & ~fail_now & (nonfin | (y1.abs() > Y_DEAD))
        res_max = torch.where(alive & fin, torch.maximum(res_max, rel), res_max)
        n_loose += (alive & fin & (rel > TOL_KEEP)).long()
        fail_step = torch.where(fail_now & (fail_step < 0), torch.full_like(fail_step, k), fail_step)
        iter_fail |= fail_now; model_dead |= dead_now
        alive = alive & ~fail_now & ~dead_now
        z0 = lambda t: torch.where(alive, t, torch.zeros_like(t))
        x = torch.where(alive, x1, torch.zeros_like(x1)); y = z0(y1)
        x2 = z0(x21); v2 = z0(v21); fk = z0(f1)
        e2 = E2(x2, v2, y)
        if traj:
            tx2.append(x2[:, 0].clone()); ty.append(y[:, 0].clone())
        e2max = torch.where(alive, torch.maximum(e2max, e2), e2max)
        if k >= n - n_last:
            e2last = e2last + torch.where(alive, e2, torch.zeros_like(e2)) / n_last
        if has_E:
            Em = model.energy(x)
            totmax = torch.where(alive, torch.maximum(totmax, e2 + Em), totmax)
            Emin = torch.where(alive, torch.minimum(Emin, Em), Emin)
        if not bool(alive.any()):
            break
    rows = []
    for i, (kk, mm, aa) in enumerate(cfgs):
        d = {"k2": kk, "m2": mm, "A": aa, "E2_0": float(e0[i, 0]),
             "E2_max_ratio": float(e2max[i, 0] / e0[i, 0]), "E2_last_ratio": float(e2last[i, 0] / e0[i, 0]),
             "resid_max": float(res_max[i, 0]), "n_loose_steps": int(n_loose[i, 0]),
             "iter_fail": bool(iter_fail[i, 0]), "fail_step": int(fail_step[i, 0]), "diverged": bool(model_dead[i, 0])}
        if model_dead[i, 0]:
            d["E2_max_ratio"] = float("inf")
        if has_E:
            d["E_x0"] = float(Em0[i, 0])
            d["bound_ratio"] = float((e0[i, 0] + Em0[i, 0]) / e0[i, 0])          # 1 + E(x₀)/E2(0)
            d["total_max_ratio"] = float(totmax[i, 0] / tot0[i, 0])              # max (E2 + E)/(E2(0) + E(x₀))
            d["E_model_min"] = float(Emin[i, 0])
        rows.append(d)
    st = {"iter_max": it_max, "iter_mean": it_sum / max(k + 1, 1), "steps_run": k + 1}
    if traj:
        return rows, at_connect, st, {"x2": torch.stack(tx2, 1), "y": torch.stack(ty, 1)}
    return rows, at_connect, st


def run_one(run: Path, out_root: Path, n=N_STEPS, batches=("main24", "k2_3"), interp_after=None):
    kind, model, enc, n_lag, info = load_any(run)
    data, cond, seed = run.parent.parent.name, run.parent.name, run.name
    dst = out_root / data / cond / f"{seed}.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    out = {"run": str(run), "kind": kind, "info": info, "n_steps": n, "settle": SETTLE, "iters": ITERS, "tol": TOL,
           "tol_keep": TOL_KEEP, "tol_fail": TOL_FAIL, "y_dead": Y_DEAD, "interp_after": interp_after, "batches": {}}
    for name, cfgs in (("main24", CFG_MAIN), ("k2_3", CFG_K3)):
        if name not in batches:
            continue
        t0 = time.time()
        rows, at_c, st = reconnect_v2(model, enc, n_lag, cfgs, n=n, interp_after=interp_after)
        if interp_after is not None:                             # 次のバッチのために学習と同じ補間に戻す（読み直す）
            kind, model, enc, n_lag, info = load_any(run)
        out["batches"][name] = {"rows": rows, "at_connect": at_c, "iter_stats": st, "time_s": time.time() - t0}
        dst.write_text(json.dumps(out, indent=1, ensure_ascii=False))
        mx = max(r["E2_max_ratio"] for r in rows if not r["iter_fail"]) if any(not r["iter_fail"] for r in rows) else None
        print(f"{data}/{cond}/{seed} {name}：E2 の最大/初期値 {mx}，反復が収束しない {sum(r['iter_fail'] for r in rows)}，"
              f"発散 {sum(r['diverged'] for r in rows)}，E(x₀) {at_c.get('E_x0')}，反復 平均 {st['iter_mean']:.1f}・最大 {st['iter_max']}，"
              f"{time.time() - t0:.0f} s", flush=True)
    return out


# ---------------------------------------------------------------------------------------------------------------- まとめ
def seed_summary(d, batches=("main24",)):
    rows = [r for b in batches for r in d["batches"].get(b, {}).get("rows", [])]
    kept = [r for r in rows if not r["iter_fail"]]
    s = {"n_cfg": len(rows), "n_excluded": len(rows) - len(kept),
         "excluded_cfgs": [(r["k2"], r["m2"], r["A"]) for r in rows if r["iter_fail"]],
         "n_loose": sum(r["resid_max"] > TOL_KEEP for r in kept), "n_diverged": sum(r["diverged"] for r in kept)}
    if kept:
        s["max_ratio"] = max(r["E2_max_ratio"] for r in kept)
        s["exceeds_initial"] = s["max_ratio"] > 1.0
        if "bound_ratio" in kept[0]:
            s["exceeds_bound"] = any(r["E2_max_ratio"] > r["bound_ratio"] for r in kept)
            s["max_ratio_over_bound"] = max(r["E2_max_ratio"] / r["bound_ratio"] for r in kept)
            s["max_total_ratio"] = max(r["total_max_ratio"] for r in kept)
            s["E_x0"] = kept[0]["E_x0"]
            s["max_E_x0_over_E2_0"] = max(r["E_x0"] / r["E2_0"] for r in kept)
    return s


def part_summary(a):
    out_root = Path(a.out)
    summ = {}
    for f in sorted(out_root.glob("*/*/s*.json")):
        d = json.loads(f.read_text())
        data, cond, seed = f.parent.parent.name, f.parent.name, f.stem
        e = summ.setdefault(data, {}).setdefault(cond, {"kind": d["kind"], "seeds": {}})
        e["seeds"][seed] = {"main24": seed_summary(d, ("main24",)), "k2_3": seed_summary(d, ("k2_3",)),
                            "all32": seed_summary(d, ("main24", "k2_3")),
                            "at_connect": d["batches"].get("main24", {}).get("at_connect")}
    for data, conds in summ.items():
        for cond, e in conds.items():
            for key in ("main24", "k2_3", "all32"):
                ss = [v[key] for v in e["seeds"].values() if key in v and "max_ratio" in v[key]]
                if not ss:
                    continue
                agg = {"n_seeds": len(ss), "n_seeds_exceed_initial": sum(s["exceeds_initial"] for s in ss),
                       "max_ratio": max(s["max_ratio"] for s in ss),
                       "n_excluded_total": sum(s["n_excluded"] for s in ss),
                       "n_seeds_with_exclusion": sum(s["n_excluded"] > 0 for s in ss),
                       "n_loose_total": sum(s["n_loose"] for s in ss), "n_diverged_total": sum(s["n_diverged"] for s in ss)}
                if "exceeds_bound" in ss[0]:
                    agg.update({"n_seeds_exceed_bound": sum(s["exceeds_bound"] for s in ss),
                                "max_ratio_over_bound": max(s["max_ratio_over_bound"] for s in ss),
                                "max_total_ratio": max(s["max_total_ratio"] for s in ss),
                                "E_x0_range": [min(s["E_x0"] for s in ss), max(s["E_x0"] for s in ss)],
                                "max_E_x0_over_E2_0": max(s["max_E_x0_over_E2_0"] for s in ss)})
                e[key] = agg
                print(f"{data} {cond} {key}：{agg}")
    (out_root / "summary.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["run", "summary"])
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=N_STEPS, help="結合してからの刻みの数（試しに短くするとき）")
    ap.add_argument("--batches", nargs="+", default=["main24", "k2_3"], choices=["main24", "k2_3"], help="回す設定の組")
    ap.add_argument("--interp-after", default=None, choices=["linear", "zoh"], help="結合の間だけ入力の補間を替える（同じ重みでの診断）")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    torch.set_default_dtype(torch.float64)
    if a.part == "summary":
        return part_summary(a)
    for r in a.runs:
        run_one(Path(r), Path(a.out), n=a.n, batches=a.batches, interp_after=a.interp_after)


if __name__ == "__main__":
    main()
