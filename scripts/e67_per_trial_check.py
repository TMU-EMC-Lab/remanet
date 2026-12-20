#!/usr/bin/env python3
"""Recompute and verify Tables V and VI of the paper directly from per-trial CSVs.

Usage (from repository root):
    python scripts/e67_per_trial_check.py [results/per_trial]

Uses only the Python standard library. Transparently reads .csv or .csv.gz.
Verifies:
  - Table V  (Bouc-Wen benchmark, 1 training period, after L-BFGS):
      all 12 rows (11 learned models + identified Bouc-Wen reference),
      8 open/closed-loop accuracy columns + 2 failure-count columns (70 configs).
  - Table VI (MR damper):
      all 15 rows (14 learned models + Spencer et al.),
      open-loop median RMSE (30 models; 10 for Spencer et al.) +
      closed-loop Exc., Osc., Div., Peak energy ratio (seeds 0..9 across 168 configs).
"""
from __future__ import annotations

import csv
import gzip
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

DEFAULT_DIR = Path(__file__).resolve().parents[1] / "results" / "per_trial"
DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DIR

# Table V (tab:closed-acc):
# model_key -> (Multisine [um], Swept sine [um], Forced S [%], Forced P [%],
#               Stiff S [%], Stiff P [%], Pulse S [%], Pulse P [%], Failures S, Failures P)
PAPER_TABLE_V = {
    "rema_sq_e001": ("2.32", "2.98", "7.1", "0.96", "45", "5.0", "0.55", "0.49", 0, 0),
    "phnn":         ("3.99", "6.25", "17",  "--",   "45", "--",  "43",   "--",   0, None),
    "phnn_dg":      ("6.52", "6.83", "24",  "--",   "20", "--",  "21",   "--",   74, None),
    "ren_p":        ("37.4", "20.1", "46",  "44",   "70", "68",  "114",  "114",  0, 0),
    "pinn":         ("102",  "55.6", "23",  "26",   "57", "44",  "8.7",  "8.7",  4, 0),
    "preisach":     ("105",  "63.7", "27",  "29",   "72", "59",  "5.9",  "5.9",  0, 0),
    "subnet":       ("3.08", "3.79", "14",  "--",   "37", "--",  "28",   "--",   3, None),
    "ssnn":         ("5.25", "5.09", "19",  "--",   "41", "--",  "58",   "--",   0, None),
    "gru":          ("6.66", "8.35", "20",  "--",   "42", "--",  "28",   "--",   0, None),
    "lstm":         ("6.75", "9.42", "19",  "--",   "42", "--",  "28",   "--",   0, None),
    "narx":         ("10.8", "6.75", "30",  "--",   "46", "--",  "26",   "--",   7, None),
    "phys":         ("2.26", "2.80", "8.0", "0.52", "44", "3.05", "0.40", "0.37", 4, 0),
}
COLS_V = [
    ("open", "multisine"), ("open", "sinesweep"),
    ("sample", "forced"), ("port", "forced"),
    ("sample", "forced_k3"), ("port", "forced_k3"),
    ("sample", "pulse"), ("port", "pulse"),
]

# Table VI (tab:mr-closed):
# (model_key, selection) -> (Open-loop RMSE [N], n_open_models, Exc., Osc., Div., Peak energy ratio)
PAPER_TABLE_VI = {
    ("rema_mr_sq_e001", "val"): ("4.65", 30, 0,  0, 0, "<1"),
    ("ren_p_mr",        "val"): ("5.13", 30, 0,  0, 0, "<1"),
    ("phnn_dg_mr",      "val"): ("5.56", 30, 2,  0, 0, "1.03"),
    ("phnn_mr",         "val"): ("5.97", 30, 3,  1, 0, "4.66"),
    ("ddm",             "val"): ("9.83", 30, 8,  2, 6, "1350"),
    ("dmlp",            "val"): ("12.8", 30, 0,  0, 0, "<1"),
    ("pinn_mr",         "val"): ("8.49", 30, 0,  0, 0, "<1"),
    ("kirch_hyper",     "val"): ("9.60", 30, 10, 1, 2, "24.5"),
    ("preisach_mr",     "val"): ("21.7", 30, 9,  0, 0, "<1"),
    ("subnet_ft",       "val"): ("4.46", 30, 10, 6, 5, "54.8"),
    ("ssnn_mr",         "val"): ("4.74", 30, 9,  5, 6, "283"),
    ("gru_mr",          "val"): ("5.29", 30, 9,  6, 0, "208"),
    ("lstm_mr",         "val"): ("5.53", 30, 10, 6, 0, "169"),
    ("narx_mr",         "val"): ("5.56", 30, 10, 9, 9, "284"),
    ("spencer",       "fixed"): ("11.3", 10, 0,  0, 3, "<1"),
}


def read_table(stem: str) -> list[dict[str, str]]:
    p_csv = DIR / stem
    p_gz = DIR / (stem + ".gz")
    if p_csv.exists():
        with open(p_csv, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    if p_gz.exists():
        with gzip.open(p_gz, mode="rt", newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    raise FileNotFoundError(f"Neither {p_csv} nor {p_gz} exists")


def half_unit(s: str) -> float:
    return 0.5 * 10 ** (-(len(s.split(".")[1]) if "." in s else 0))


def fmt_ratio(v: float | None) -> str:
    if v is None or v <= 1.0:
        return "<1"
    r = float(f"{v:.3g}")
    return str(int(round(r))) if r >= 100 else f"{v:.3g}"


def verify_table_v() -> int:
    op: dict[tuple[str, str], list[float]] = defaultdict(list)
    for r in read_table("bw_open_trials.csv"):
        if r["data"] == "boucwen_v1_1p" and r["rmse_um"] != "":
            v = float(r["rmse_um"])
            if math.isfinite(v):
                op[(r["model_key"], r["test"])].append(v)

    cl: dict[tuple[str, str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    fails: dict[tuple[str, str], int] = defaultdict(int)
    seen_conn: set[tuple[str, str]] = set()
    for r in read_table("bw_closed_trials.csv"):
        if r["data"] != "boucwen_v1_1p":
            continue
        k, conn = r["model_key"], r["connection"]
        seen_conn.add((k, conn))
        if r["status"] == "ok":
            cl[(k, conn, r["test"])][r["seed"]].append(float(r["rel_rms_err_x2_pct"]))
        else:
            fails[(k, conn)] += 1

    n_bad = 0
    print("Table V (Bouc-Wen benchmark, 1 training period, after L-BFGS):")
    for k, spec in PAPER_TABLE_V.items():
        acc_spec = spec[:8]
        fail_s_spec, fail_p_spec = spec[8], spec[9]
        cells = []
        for (kind, test), p in zip(COLS_V, acc_spec):
            if kind == "open":
                v = st.median(op[(k, test)]) if op[(k, test)] else None
            else:
                by = cl.get((k, kind, test))
                seed_med = [st.median(vs) for vs in by.values() if vs] if by else []
                v = st.median(seed_med) if seed_med else None
            ok = (v is None) if p == "--" else (v is not None and abs(v - float(p)) <= half_unit(p) + 1e-12)
            n_bad += not ok
            cells.append(f"{'--' if v is None else f'{v:.4g}'}({p}){'' if ok else ' X'}")
        fs = fails[(k, "sample")] if (k, "sample") in seen_conn else None
        fp = fails[(k, "port")] if (k, "port") in seen_conn else None
        ok_fs = (fs == fail_s_spec)
        ok_fp = (fp == fail_p_spec)
        n_bad += (not ok_fs) + (not ok_fp)
        cells.append(f"failS={fs}({fail_s_spec}){'' if ok_fs else ' X'}")
        cells.append(f"failP={fp}({fail_p_spec}){'' if ok_fp else ' X'}")
        print(f"  {k:13s}: " + " | ".join(cells))
    return n_bad


def verify_table_vi() -> int:
    open_rmse: dict[tuple[str, str], list[float]] = defaultdict(list)
    for r in read_table("mr_open_trials.csv"):
        if r["test_rmse_N"] != "":
            open_rmse[(r["model_key"], r["selection"])].append(float(r["test_rmse_N"]))

    agg = defaultdict(lambda: {"exc": set(), "grow": set(), "div": set(), "ratio": None, "seeds": set()})
    for r in read_table("mr_closed_trials.csv"):
        if r["zero"] != "model":
            continue
        a = agg[(r["model_key"], r["selection"])]
        s = int(r["seed"])
        a["seeds"].add(s)
        D = float(r["D_max_over_Eref"]) if r["D_max_over_Eref"] != "" else None
        exc = D is not None and D > 1e-6
        alive = r["alive"] == "1"
        vp = float(r["v_rms_prev_m_s"]) if r["v_rms_prev_m_s"] != "" else None
        ve = float(r["v_rms_end_m_s"]) if r["v_rms_end_m_s"] != "" else None
        W = float(r["W_ext_abs_J"]) if r["W_ext_abs_J"] != "" else 0.0
        grow = alive and ve is not None and ve >= vp and float(r["m_kg"]) * ve ** 2 > float(r["E_s0_J"]) + W
        assert exc == (r["excess"] == "1"), (r["model_key"], s, exc, r["excess"])
        assert grow == (r["growing_oscillation"] == "1"), (r["model_key"], s, grow, r["growing_oscillation"])
        assert (not alive) == (r["diverged"] == "1"), (r["model_key"], s, alive, r["diverged"])
        if exc:
            a["exc"].add(s)
        if grow:
            a["grow"].add(s)
        if not alive:
            a["div"].add(s)
        if r["kind"] == "free" and D is not None:
            a["ratio"] = max(a["ratio"] or -math.inf, 1.0 + D)

    n_bad = 0
    print("\nTable VI (MR damper open-loop RMSE and closed-loop passivity):")
    for key, (p_rmse, n_open_exp, p_exc, p_osc, p_div, p_ratio) in PAPER_TABLE_VI.items():
        vals = open_rmse[key]
        med_rmse = st.median(vals) if vals else None
        ok_rmse = (
            len(vals) == n_open_exp
            and med_rmse is not None
            and abs(med_rmse - float(p_rmse)) <= half_unit(p_rmse) + 1e-12
        )
        a = agg[key]
        mine_cl = (len(a["exc"]), len(a["grow"]), len(a["div"]), fmt_ratio(a["ratio"]))
        ok_cl = (mine_cl == (p_exc, p_osc, p_div, p_ratio)) and (a["seeds"] == set(range(10)))
        n_bad += (not ok_rmse) + (not ok_cl)
        print(
            f"  {key[0]:16s} ({key[1]:5s}): "
            f"RMSE={'--' if med_rmse is None else f'{med_rmse:.4g}'}({p_rmse}, n={len(vals)}/{n_open_exp}){'' if ok_rmse else ' X'} | "
            f"CL={mine_cl}({(p_exc, p_osc, p_div, p_ratio)}, seeds={len(a['seeds'])}){'' if ok_cl else ' X'}"
        )
    return n_bad


if __name__ == "__main__":
    bad = verify_table_v() + verify_table_vi()
    print(f"\nMismatched cells: {bad}")
    sys.exit(1 if bad else 0)
