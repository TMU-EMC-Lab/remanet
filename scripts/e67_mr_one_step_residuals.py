#!/usr/bin/env python3
"""One-step and cumulative residuals of each model's own passivity inequality in the closed-loop MR damper tests.

Backs the residual counts of Table S8 and the corresponding statements in the closed-loop MR damper and slope-constraint
paragraphs of the main paper.

Definitions (units of joules; C converts the normalized storage and supply to joules, see mr_closed_loop.TorchWrap):
    B_k = C [E(x_{k+1}) - E(x_0)] - sum_{j<=k} C s (y_j - F_0) u_j      cumulative residual
    b_k = B_k - B_{k-1}                                                 one-step residual (B_{-1} = 0)
Both are divided by the reference energy E_ref(k) = E_s(0) + sum |external work| of that sample. A trial counts as a violation
when the maximum over its samples exceeds TOL = 1e-6. Positive values at or below about 1e-14 are floating-point rounding.
Trials: 10 trained models (seeds 0-9) x 168 configurations = 1,680 per model, at the velocity reference listed in Table S8
(rows with zero = "model").

scripts/mr_closed_loop.py records the per-trial values (own_step_max_*, own_balance_max_*). They exist only for models with a
storage function: RemaNet and its variants, passive REN, DMLP, both pH NNs, the model of Okamoto et al., and the PI model with
nonnegative weights. For the last one (PIPort, nonneg) the storage is S = sum_j w_j z_j^2 / 2 and C = 0.01 (r/g) sigma_F sigma_V dt,
the same form as for RemaNet; the unconstrained PI model has no storage function and is not checked.

Usage (from the repository root):
    python scripts/e67_mr_one_step_residuals.py check
        Standard library only. Compares results/final/mr_one_step_residuals.json with the values printed in the paper and with
        the independent per-trial records in results/per_trial/mr_closed_trials.csv.gz.
    python scripts/e67_mr_one_step_residuals.py run remanet_val --seed 0
        Closed-loop run of one trained model (needs data/mrdamper and runs_e67/mrdamper/<condition>/s<seed>; for ddm_val also the
        external repository described in README.md). Repeat for the names in MODELS and seeds 0-9.
    python scripts/e67_mr_one_step_residuals.py table [--out runs_e67/_final/mr_one_step_residuals]
        Aggregates the runs into <out>.json and <out>.md.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs_e67" / "_mr_closed_step"
FINAL = ROOT / "results" / "final" / "mr_one_step_residuals.json"
TOL = 1e-6

# name -> (label, key of mr_closed_loop.MODELS, condition under runs_e67/mrdamper/)
MODELS = {
    "remanet_val": ("RemaNet", "proposed", "hystport_relax-path_switch-sq_switch_eps-0.01_n_hyst-2_g_max-100_vzero_lr3e-03_E67v"),
    "ren_val": ("Passive REN", "ren", "ren_passive_n_x-16_n_v-64_act-tanh_lr3e-02_E67v"),
    "dmlp_val": ("DMLP", "dmlp", "dmlp_layers-2_n_x-4_width-32_x_scale-0.3_vzero_lr1e-02_E67v"),
    "phnn_dg_val": ("pH NN (discrete gradient + correction)", "phnn_dg",
                    "phnn_dg_port_dg_iters-5_energy_fix-True_n_x-3_width-10_dt-0.3_vzero_lr1e-02_E67v"),
    # "gru" only selects the generic torch loader; the model itself is set by the condition
    "pinn": ("PI model (nonnegative weights)", "gru", "pi_port_nonneg-True_n_ops-64_vzero_lr1e-02_E67v"),
    "phnn_rk4_val": ("pH NN (RK4)", "phnn_rk4", "phnn_port_n_x-4_width-16_dt-0.3_vzero_lr1e-02_E67v"),
    "ddm_val": ("Okamoto et al.", "ddm", "ddm_port_dt-0.3_eps_P-1.0_n_x-2_width-16_reg-0.01_vzero_lr1e-02_E67v"),
    "vabl_free": ("RemaNet without the slope constraint", "proposed",
                  "hystport_relax-path_switch-sq_switch_eps-0.01_n_hyst-2_g_max-100_hyst-free_vzero_lr3e-03_E67vabl"),
}

# Values printed in the paper: trials (models) above the threshold, one step and cumulative
PAPER = {
    "remanet_val": (0, 0, 0, 0), "ren_val": (0, 0, 0, 0), "dmlp_val": (0, 0, 0, 0), "phnn_dg_val": (0, 0, 0, 0), "pinn": (0, 0, 0, 0),
    "phnn_rk4_val": (884, 10, 182, 5), "ddm_val": (1680, 10, 1533, 10), "vabl_free": (1629, 10, 603, 9),
}
PAPER_REMANET = {"one_step": "2.2e-16", "cumulative": "-1.45e-06", "structure": "-3.60e-06"}
PER_TRIAL_KEY = {"remanet_val": "rema_mr_sq_e001", "ren_val": "ren_p_mr", "dmlp_val": "dmlp", "phnn_dg_val": "phnn_dg_mr",
                 "pinn": "pinn_mr", "phnn_rk4_val": "phnn_mr", "ddm_val": "ddm", "vabl_free": "abl_free"}


def cmd_run(name: str, seed: int, out: str | None) -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    import mr_closed_loop as CL
    _, key, cond = MODELS[name]
    sys.argv = ["mr_closed_loop.py", "--model", key, "--cond", cond, "--roots", str(ROOT / "runs_e67"), "--seed", str(seed),
                "--out", out or str(RUNS / name)]
    CL.main()


def aggregate(files: list[Path], zero: str) -> dict:
    """Aggregate res_*_s<seed>.json of one model over the rows with the given velocity reference."""
    step = {"max_over_Eref": None, "max_J": None, "n_trials_over_tol": 0, "seeds_over_tol": []}
    cum = {"max_over_Eref": None, "n_trials_over_tol": 0, "seeds_over_tol": []}
    jump = {"n_steps": 0, "one_step_max_over_Eref": None, "one_step_max_J": None}
    res = {"n_models": len(files), "n_trials": 0, "one_step": step, "cumulative": cum, "structure_excess_max_over_Eref": None,
           "jump_handler": jump}

    def up(d, k, v):
        if v is not None and (d[k] is None or v > d[k]):
            d[k] = v

    for f in files:
        j = json.loads(f.read_text())
        rows = [r for r in j["rows"] if r["zero"] == zero]
        if any("own_step_max_norm" not in r for r in rows) or j["C_J"] is None:
            raise SystemExit(f"{f}: no one-step residuals (old output, or a model without a storage function)")
        res["n_trials"] += len(rows)
        for r in rows:
            up(step, "max_over_Eref", r["own_step_max_norm"]); up(step, "max_J", r["own_step_max_J"])
            up(cum, "max_over_Eref", r["own_balance_max_norm"]); up(res, "structure_excess_max_over_Eref", r["D_max_norm"])
            up(jump, "one_step_max_over_Eref", r["own_step_incl_max_norm"]); up(jump, "one_step_max_J", r["own_step_incl_max_J"])
            jump["n_steps"] += int(r["n_incl_steps"])
        for d, k in ((step, "own_step_max_norm"), (cum, "own_balance_max_norm")):
            n = sum(r[k] is not None and r[k] > TOL for r in rows)
            d["n_trials_over_tol"] += n
            if n:
                d["seeds_over_tol"].append(j["seed"])
    for d in (step, cum):
        d["seeds_over_tol"].sort()
    return res


def fmt(v) -> str:
    return "–" if v is None else f"{v:.3g}"


def markdown(J: dict) -> str:
    L = ["# MR damper closed loop: one-step and cumulative residuals of each model's own passivity inequality", "",
         "Source of the residual counts in Table S8 and of the corresponding values in the main text. "
         "Script and definitions: `scripts/e67_mr_one_step_residuals.py`.", "",
         "- One-step residual: b_k = C [E(x_{k+1}) − E(x_k)] − C s (y_k − F_0) u_k. Cumulative residual: B_k = Σ_{i≤k} b_i.",
         "- Both are divided by the reference energy E_ref(k). A trial counts when its maximum exceeds 1e-6.",
         "- 10 trained models × 168 configurations = 1,680 trials per model, at the velocity reference of Table S8.",
         "- Structure-side excess: (structural energy − initial energy − external work) / E_ref, the quantity behind the Exc. column "
         "of Table 6. It is not the residual of the model's inequality.", "",
         "| Model | Max. b_k / E_ref | Max. b_k [J] | Trials with b_k > 1e-6 (models) | Max. B_k / E_ref | Trials with B_k > 1e-6 (models) "
         "| Max. structure-side excess |", "|---|---|---|---|---|---|---|"]
    for M in J["models"].values():
        a, c = M["one_step"], M["cumulative"]
        L.append(f"| {M['label']} | {fmt(a['max_over_Eref'])} | {fmt(a['max_J'])} | {a['n_trials_over_tol']:,} ({len(a['seeds_over_tol'])}) | "
                 f"{fmt(c['max_over_Eref'])} | {c['n_trials_over_tol']:,} ({len(c['seeds_over_tol'])}) | {fmt(M['structure_excess_max_over_Eref'])} |")
    L.append("")
    for n, M in J.get("physical_zero", {}).items():
        L += [f"{M['label']} coupled at the physical zero instead of the estimation-segment mean: max. b_k / E_ref "
              f"{fmt(M['one_step']['max_over_Eref'])}, max. B_k / E_ref {fmt(M['cumulative']['max_over_Eref'])}, "
              f"trials above 1e-6: {M['one_step']['n_trials_over_tol']} and {M['cumulative']['n_trials_over_tol']}.", ""]
    jp = [M for M in J["models"].values() if M["jump_handler"]["n_steps"]]
    if jp:
        L += ["Samples solved by the jump handler: " + "; ".join(
            f"{M['label']} {M['jump_handler']['n_steps']:,} samples, max. b_k / E_ref {fmt(M['jump_handler']['one_step_max_over_Eref'])}" for M in jp) + ".", ""]
    if J.get("notes"):
        L += ["## Notes", ""] + [f"- {t}" for t in J["notes"]] + [""]
    return "\n".join(L)


def write(J: dict, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(J, indent=1, ensure_ascii=False) + "\n")
    out.with_suffix(".md").write_text(markdown(J))


def cmd_table(runs: Path, out: Path) -> None:
    J = {"tol": TOL, "n_configurations": 168, "models": {}, "physical_zero": {}}
    for name, (label, key, _) in MODELS.items():
        files = sorted((runs / name).glob(f"res_{key}_s*.json"))
        if not files:
            print("missing:", runs / name); continue
        J["models"][name] = {"label": label, **aggregate(files, "model")}
        if json.loads(files[0].read_text())["stats"]["um"] != 0.0:           # trained around the estimation-segment mean
            J["physical_zero"][name] = {"label": label, **aggregate(files, "phys")}
    write(J, out)
    print(markdown(J))


def cmd_check(path: Path) -> int:
    J = json.loads(path.read_text())
    dmax: dict[str, float] = {}
    with gzip.open(ROOT / "results" / "per_trial" / "mr_closed_trials.csv.gz", "rt", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["zero"] == "model" and r["selection"] == "val" and r["D_max_over_Eref"] != "":
                dmax[r["model_key"]] = max(dmax.get(r["model_key"], float("-inf")), float(r["D_max_over_Eref"]))
    bad = 0
    for name, want in PAPER.items():
        M = J["models"][name]
        a, c = M["one_step"], M["cumulative"]
        got = (a["n_trials_over_tol"], len(a["seeds_over_tol"]), c["n_trials_over_tol"], len(c["seeds_over_tol"]))
        D, D0 = M["structure_excess_max_over_Eref"], dmax[PER_TRIAL_KEY[name]]
        ok = got == want and M["n_trials"] == 1680 and M["n_models"] == 10 and abs(D - D0) <= 1e-5 * abs(D0)
        bad += not ok
        print(f"{M['label']:40s} trials (models) one step {got[0]} ({got[1]}), cumulative {got[2]} ({got[3]}); "
              f"structure-side max {D:.4g} (per-trial records {D0:.4g}) {'ok' if ok else 'MISMATCH'}")
    R = J["models"]["remanet_val"]
    for k, v, spec in (("one_step", R["one_step"]["max_over_Eref"], ".1e"), ("cumulative", R["cumulative"]["max_over_Eref"], ".2e"),
                       ("structure", R["structure_excess_max_over_Eref"], ".2e")):
        ok = format(v, spec) == PAPER_REMANET[k]
        bad += not ok
        print(f"RemaNet {k}: {v:.4g} (paper {PAPER_REMANET[k]}) {'ok' if ok else 'MISMATCH'}")
    print(f"\nMismatches: {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="One-step and cumulative passivity residuals on the MR damper (closed loop)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("check"); p.add_argument("--json", type=Path, default=FINAL)
    p = sub.add_parser("run"); p.add_argument("name", choices=list(MODELS)); p.add_argument("--seed", type=int, default=0); p.add_argument("--out")
    p = sub.add_parser("table"); p.add_argument("--runs", type=Path, default=RUNS)
    p.add_argument("--out", type=Path, default=ROOT / "runs_e67" / "_final" / "mr_one_step_residuals")
    a = ap.parse_args()
    if a.cmd == "run":
        cmd_run(a.name, a.seed, a.out)
    elif a.cmd == "table":
        cmd_table(a.runs, a.out)
    else:
        sys.exit(cmd_check(a.json))
