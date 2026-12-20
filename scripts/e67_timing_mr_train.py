#!/usr/bin/env python3
"""E67：MR ダンパでの学習 1 反復の時間（11-30）。ベンチマークの scripts/time_uniform.py train（jobs/E67_timing_b.sh train）と同じ条件・同じ書式.

条件：1 スレッド，float64（SUBNET は学習と同じ float32 も），compile の時間（初めの 2 反復）は除く，形を交互に（回ごとに順を逆に）測り，
捨てる 1 回のあと 3 回の中央値。各回は --n-it 反復の平均。torch.compile は dynamic=False，inductor は time_uniform.setup の noinplace。
測るもの（どれも seed 0 の重み。学習の時間は重みにほとんど依らない）
  RemaNet（MR，検証誤差で選んだ設定）：scripts/mrdamper.py の Adam の 1 反復のまま。200 点の区間 16 本，区間の初期状態は全長を回した状態，
    損失 → 逆伝播 → clip_grad_norm_(10) → Adam → 学習率の更新。
    rema_trainpy：学習に用いた形（mrdamper.py --compile：model._parts（1 標本の出力と次の状態）を compile）。
      MR の学習では compile するのがもとから 1 標本の関数なので，「1 標本の関数を compile した形」と同じものになる
    rema_eager：eager（参考）
    ほかに，25 反復ごとの区間の初期状態の回し直し（勾配なし，1600 点）の時間も測る（反復あたりはその 1/25）
  SUBNET（MR，検証誤差で選んだ設定の Adam の段の run）：既定の形（直達なし）と，同時刻の入力あり（直達）。deepSI の fit と同じ
    256 × 50 の区間（過去 nb・na 点），損失は正規化した出力の二乗誤差の平均，AdamW（lr 3e-3，wd 0。deepsi_subnet.make_optimizer と同じ）
    eager（deepSI の fit と同じ回し方）と module（f・h・エンコーダを compile，参考）を，float64 と float32 で
  L-BFGS の 1 巡（max_iter 20，history 50，strong Wolfe。mrdamper.py と e67_lbfgs_subnet_mr.py の段と同じ損失）：
    RemaNet は Adam の段の最良の重み（best_adam.pt）から，SUBNET は deepSI の重み（Adam の段の best_state.pt）から，float64。
    巡ごとに損失の評価の回数が変わるので，1 巡の時間と評価 1 回あたりの時間の両方を出す（3 巡，続けて）
  python scripts/e67_timing_mr_train.py --out runs_e67/_timing/mr_train/train_mr.json
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import time_uniform as TU  # noqa: E402

R67 = ROOT / "runs_e67"
V = json.loads((R67 / "_final" / "mr_valsel_tables.json").read_text())
FT = json.loads((R67 / "_final" / "mr_subnet_ft_tables.json").read_text())
VROW = {r["pk"]: r for r in V["rows"]}
REMA = R67 / "mrdamper" / VROW["rema_mr_sq_e001"]["val"]["cond"] / "s0"
SUB_DEF = R67 / "mrdamper" / VROW["subnet_mr"]["val"]["cond"].removesuffix("_lbfgs") / "s0"
SUB_FT = R67 / "mrdamper" / FT["rows"]["val"]["cond"].removesuffix("_lbfgs") / "s0"
N_EST, FIT_START = 2000, 50


def load_subnet_any(run, dtype):
    """deepsi_subnet.build で作って重みを読む（直達ありも通す）."""
    import deepsi_subnet as D
    from types import SimpleNamespace
    r = json.loads((run / "result.json").read_text())
    a = SimpleNamespace(**{**{"lookahead": False, "feedthrough": False, "layers": 2, "hidden": 64}, **r["args"]})
    D.N_U, D.LOOKAHEAD = 1, False
    s = D.build(a)
    s.load_state_dict(torch.load(run / "best_state.pt", map_location="cpu"))
    s = TU.to64_subnet(s) if dtype == torch.float64 else s.float()
    return s, a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--n-it", type=int, default=5)
    ap.add_argument("--lbfgs-rounds", type=int, default=3)
    a = ap.parse_args()
    TU.setup("noinplace")
    info = TU.env_info()
    print(json.dumps(info, ensure_ascii=False), flush=True)
    t_all = time.time()
    import mr_closed_loop as CL
    import mrdamper as MD
    rng = np.random.default_rng(0)
    d = np.load(ROOT / "data" / "mrdamper" / "data.npz"); Vd, Fo = d["V"].astype(float), d["F"].astype(float)
    res = {"run_rema": str(REMA.relative_to(ROOT)), "run_subnet_default": str(SUB_DEF.relative_to(ROOT)),
           "run_subnet_ft": str(SUB_FT.relative_to(ROOT)), "variants": {}, "lbfgs": {}}
    log = print

    # ---- RemaNet（mrdamper.py の Adam の 1 反復）
    rr = json.loads((REMA / "result.json").read_text()); ra = rr["args"]
    st0 = CL.mr_stats()
    st = {**st0, "um": 0.0} if MD.run_vel_center(REMA) == "zero" else st0
    U = torch.tensor((Vd - st["um"]) / st["us"])[None, :, None]; Y = torch.tensor((Fo - st["ym"]) / st["ys"])[None, :, None]
    T_, Bt, n_fit, fs = ra["T"], ra["batch"], ra["n_fit"], ra["fit_start"]
    res["rema_shape"] = {"batch": Bt, "T": T_, "sample_steps": Bt * T_, "refresh": ra["refresh"], "lr": ra["lr"], "n_params": rr.get("n_params")}

    def rema_model(compiled):
        m = CL.TorchWrap(REMA, st).m
        m.train()
        for q in m.parameters():
            q.requires_grad_(True)
        if compiled:
            m._parts = torch.compile(m._parts, dynamic=False)
        return m
    m_ref = rema_model(False)
    with torch.no_grad():
        Xs = MD.run(m_ref, U[:, :n_fit], keep_states=True)[1][0]
    n_b = 4
    bl = []
    for _ in range(n_b):
        s = rng.integers(fs, n_fit - T_, Bt)
        bl.append((torch.stack([U[0, i:i + T_] for i in s]), torch.stack([Y[0, i:i + T_] for i in s]), Xs[s].clone()))
    VV = {}
    for key, lab, comp in (("rema_trainpy", "RemaNet：学習に用いた形（mrdamper.py --compile，_parts を compile）", True),
                           ("rema_eager", "RemaNet：eager（参考）", False)):
        m = rema_model(comp)
        p = list(m.parameters())
        opt = torch.optim.Adam(p, lr=ra["lr"])
        sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: 1.0)

        def fwd(b, m=m):
            yh, _ = MD.run(m, b[0], x0=b[2].clone())
            return ((yh - b[1]) ** 2).mean()

        def stepper(opt=opt, sch=sch, p=p):
            torch.nn.utils.clip_grad_norm_(p, 10.0); opt.step(); sch.step()
        VV[key] = (lab, fwd, opt, stepper, "rema", m)

    # ---- SUBNET（deepSI の fit の 1 反復）
    un, yn = {}, {}
    SB = {}
    for skey, run, slab in (("subnet_default", SUB_DEF, "SUBNET，既定の形"), ("subnet_ft", SUB_FT, "SUBNET，同時刻の入力あり")):
        _, sa = load_subnet_any(run, torch.float64)
        um, us, ym, ys = Vd[:N_EST].mean(), Vd[:N_EST].std(), Fo[:N_EST].mean(), Fo[:N_EST].std()
        f0 = getattr(sa, "fit_start", 0) or 0
        tu, ty = ((Vd - um) / us)[f0:sa.n_fit], ((Fo - ym) / ys)[f0:sa.n_fit]
        nb, na, Ts, Bs = sa.nb, sa.na, sa.T, sa.batch
        res.setdefault("subnet_shape", {})[skey] = {"batch": Bs, "T": Ts, "nb": nb, "na": na, "nx": sa.nx, "hidden": sa.hidden,
                                                    "feedthrough": bool(sa.feedthrough), "lr": sa.lr,
                                                    "n_params": json.loads((run / "result.json").read_text()).get("n_params_total")}
        out = []
        for _ in range(n_b):
            i = rng.integers(max(na, nb), len(tu) - Ts + 1, Bs)
            out.append(tuple(torch.as_tensor(np.stack(z)) for z in ([tu[j - nb:j] for j in i], [ty[j - na:j] for j in i],
                                                                     [tu[j:j + Ts] for j in i], [ty[j:j + Ts] for j in i])))
        SB[skey] = out
        for dt, dn in ((torch.float64, "fp64"), (torch.float32, "fp32")):
            for mode in ("eager", "module"):
                s, _ = load_subnet_any(run, dt); s.train()
                if mode == "module":
                    s.f = torch.compile(s.f, dynamic=False); s.h = torch.compile(s.h, dynamic=False)
                    s.encoder = torch.compile(s.encoder, dynamic=False)
                opt = torch.optim.AdamW(s.parameters(), lr=sa.lr, weight_decay=0.0)

                def fwd(b, s=s):
                    up, yp, uf, yf = b
                    return torch.mean((s(up, yp, uf) - yf) ** 2)

                def stepper(opt=opt):
                    opt.step()
                VV[f"{skey}_{mode}_{dn}"] = (f"{slab}（{mode}，{dn}，{Bs} × {Ts}）", fwd, opt, stepper, skey, s)

    data = {k: (bl if v[4] == "rema" else [tuple(z.to(torch.float32 if k.endswith("fp32") else torch.float64) for z in b) for b in SB[v[4]]])
            for k, v in VV.items()}

    def one(fwd, opt, stepper, b):
        t0 = time.perf_counter(); opt.zero_grad(set_to_none=True)
        loss = fwd(b); t1 = time.perf_counter()
        loss.backward(); t2 = time.perf_counter(); stepper(); t3 = time.perf_counter()
        return t3 - t0, t1 - t0, t2 - t1, t3 - t2, float(loss)
    for k, (label, fwd, opt, stepper, _, _) in VV.items():
        v = res["variants"][k] = {"label": label}
        try:
            c0 = TU.dyn_counters(); t0 = time.perf_counter()
            r1 = one(fwd, opt, stepper, data[k][0]); r2 = one(fwd, opt, stepper, data[k][1])
            v["warmup_s"] = time.perf_counter() - t0; c1 = TU.dyn_counters()
            v["graphs"] = c1["unique_graphs"] - c0["unique_graphs"]; v["graph_breaks"] = c1["graph_breaks"] - c0["graph_breaks"]
            v["loss_first"] = [r1[4], r2[4]]
            log(f"{k:28s} 準備 {v['warmup_s']:.1f} s，graphs {v['graphs']}，breaks {v['graph_breaks']}，loss {r1[4]:.10g} {r2[4]:.10g}", flush=True)
        except Exception as e:                                   # noqa: BLE001
            v["failed"] = f"{type(e).__name__}: {str(e)[:2000]}"; v["traceback"] = traceback.format_exc()[-4000:]
            log(f"{k} 失敗：{v['failed'][:300]}", flush=True)
    keys = [k for k in VV if "failed" not in res["variants"][k]]
    # 区間の初期状態の回し直し（RemaNet，勾配なし，1600 点）
    m_tp = VV["rema_trainpy"][5]
    for rep in range(a.reps + 1):
        order = keys if rep % 2 == 0 else keys[::-1]
        for k in order:
            label, fwd, opt, stepper, _, _ = VV[k]; v = res["variants"][k]
            n = a.n_it
            ld = os.getloadavg()[0]
            rr_ = np.array([one(fwd, opt, stepper, data[k][(rep * n + j) % n_b])[:4] for j in range(n)])
            if rep:
                v.setdefault("s_per_iter_reps", []).append(float(rr_[:, 0].mean()))
                v.setdefault("fwd_bwd_opt_reps", []).append([float(z) for z in rr_[:, 1:].mean(0)])
                v.setdefault("load1_reps", []).append(ld); v["n_iter_per_rep"] = n
        with torch.no_grad():
            t0 = time.perf_counter(); MD.run(m_tp, U[:, :n_fit], keep_states=True); t_ref = time.perf_counter() - t0
        if rep:
            res.setdefault("rema_refresh_s_reps", []).append(t_ref)
        log(f"回 {rep} 終わり（負荷 {os.getloadavg()[0]:.1f}）", flush=True)
    for v in res["variants"].values():
        if "s_per_iter_reps" in v:
            v["s_per_iter"] = statistics.median(v["s_per_iter_reps"])
            v["fwd_bwd_opt"] = [statistics.median(z) for z in zip(*v["fwd_bwd_opt_reps"])]
    res["rema_refresh_s"] = statistics.median(res["rema_refresh_s_reps"])
    res["rema_refresh_per_iter_s"] = res["rema_refresh_s"] / ra["refresh"]
    sv = res["variants"]
    for pk in ("rema_trainpy", "rema_eager"):
        if "s_per_iter" in sv.get(pk, {}):
            res[f"ratio_{pk}_over_subnet"] = {k: sv[pk]["s_per_iter"] / sv[k]["s_per_iter"] for k in sv if k.startswith("subnet") and "s_per_iter" in sv[k]}

    # ---- L-BFGS の 1 巡（max_iter 20），float64
    def lbfgs_time(label, params, loss_fn, n_rounds):
        opt = torch.optim.LBFGS(params, lr=1.0, max_iter=20, history_size=50, line_search_fn="strong_wolfe")
        cnt = [0]

        def closure():
            opt.zero_grad(); l = loss_fn(); cnt[0] += 1
            if torch.isfinite(l):
                l.backward()
            return l
        out = {"label": label, "rounds": []}
        for rd in range(n_rounds):
            c0 = cnt[0]; t0 = time.perf_counter(); l = float(opt.step(closure).detach()); t1 = time.perf_counter()
            out["rounds"].append({"s": t1 - t0, "n_eval": cnt[0] - c0, "loss": l})
            log(f"L-BFGS {label} 巡 {rd + 1}：{t1 - t0:.2f} s，評価 {cnt[0] - c0} 回，loss {l:.6g}", flush=True)
        rs = out["rounds"][1:] if len(out["rounds"]) > 1 else out["rounds"]   # 1 巡目は compile を含むので除く
        out["s_per_round_median"] = statistics.median(r["s"] for r in rs)
        out["s_per_eval_median"] = statistics.median(r["s"] / max(1, r["n_eval"]) for r in rs)
        out["note"] = "1 巡目（compile を含む）を除いた巡の中央値"
        return out
    try:
        m = CL.TorchWrap(REMA, st).m
        if (REMA / "best_adam.pt").exists():
            m.load_state_dict(torch.load(REMA / "best_adam.pt"))
        for q in m.parameters():
            q.requires_grad_(True)
        m.train(); m._parts = torch.compile(m._parts, dynamic=False)
        sl = slice(fs, n_fit)
        res["lbfgs"]["rema"] = lbfgs_time("RemaNet（学習に用いた形，_parts を compile）", list(m.parameters()),
                                          lambda: ((MD.run(m, U[:, :n_fit])[0][:, sl] - Y[:, sl]) ** 2).mean(), a.lbfgs_rounds + 1)
    except Exception as e:                                       # noqa: BLE001
        res["lbfgs"]["rema"] = {"failed": f"{type(e).__name__}: {str(e)[:1000]}"}
    for skey, run in (("subnet_default", SUB_DEF), ("subnet_ft", SUB_FT)):
        try:
            s, sa = load_subnet_any(run, torch.float64); s.train()
            um, us, ym, ys = Vd[:N_EST].mean(), Vd[:N_EST].std(), Fo[:N_EST].mean(), Fo[:N_EST].std()
            unn = torch.tensor((Vd - um) / us); ynn = torch.tensor((Fo - ym) / ys)
            upast = torch.full((1, s.nb), float(-um / us)); ypast = torch.full((1, s.na), float(-ym / ys))
            uf, yt = unn[None, :sa.n_fit], ynn[FIT_START:sa.n_fit]
            res["lbfgs"][skey] = lbfgs_time(f"{skey}（eager，fp64）", list(s.parameters()),
                                            lambda s=s, upast=upast, ypast=ypast, uf=uf, yt=yt, n=sa.n_fit: ((s(upast, ypast, uf)[0][FIT_START:n] - yt) ** 2).mean(),
                                            a.lbfgs_rounds + 1)
        except Exception as e:                                   # noqa: BLE001
            res["lbfgs"][skey] = {"failed": f"{type(e).__name__}: {str(e)[:1000]}"}
    L = res["lbfgs"]
    if "s_per_round_median" in L.get("rema", {}):
        res["ratio_lbfgs_rema_over_subnet"] = {k: {"per_round": L["rema"]["s_per_round_median"] / L[k]["s_per_round_median"],
                                                   "per_eval": L["rema"]["s_per_eval_median"] / L[k]["s_per_eval_median"]}
                                               for k in ("subnet_default", "subnet_ft") if "s_per_round_median" in L.get(k, {})}
    info["load1_end"] = os.getloadavg()[0]; info["wall_s"] = time.time() - t_all
    out = {"kind": "train_mr", "inductor_mode": "noinplace", "env": info,
           "conditions": f"1 スレッド，float64（SUBNET は float32 も），torch.compile（dynamic=False），compile の時間は除く，交互に測った {a.reps} 回の中央値", **res}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str))
    for k, v in res["variants"].items():
        print(f"{k:28s} {v.get('s_per_iter', float('nan')):8.4f} s/反復  {v.get('fwd_bwd_opt')}  {v.get('failed', '')[:120]}")
    print("回し直し", res["rema_refresh_s"], "s（反復あたり", res["rema_refresh_per_iter_s"], "s）")
    print("比（RemaNet 学習の形 ／ SUBNET）", res.get("ratio_rema_trainpy_over_subnet"))
    print("L-BFGS", {k: (v.get("s_per_round_median"), v.get("s_per_eval_median")) for k, v in L.items()}, res.get("ratio_lbfgs_rema_over_subnet"))


if __name__ == "__main__":
    main()
