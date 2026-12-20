#!/usr/bin/env python3
"""E67：図 10（MR の予測）の SUBNET を直達ありの形（検証誤差で選んだ設定）に替える（11-30）.

scripts/e67_valsel_tables.py figdata の図 10 の部分と同じ書き方で，subnet の 3 つの tex（mr_pred・mr_err・mr_zoom）と
mr_pred_summary.json の subnet の欄だけを書き直す。seed は報告の 30 seed のうちテスト誤差が中央値に最も近いもの。
前のものは runs_e67/_final/figdata/before_subnet_ft_fig_<日時>/ に写して残す。ほかの鍵（prop・guar・spencer・true）は触らない.
  python scripts/e67_fig_mr_subnet_ft.py
"""
import json
import shutil
import statistics as st
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from e55_fig_export import add, rdp  # noqa: E402

FD = ROOT / "runs_e67/_final/figdata"
TEX = FD / "tex"
LAB = "SUBNET（直達あり）"


def main():
    J = json.loads((ROOT / "runs_e67/_final/mr_subnet_ft_tables.json").read_text())
    x = J["rows"]["val"]
    med = st.median(x["test_N"])
    i = int(np.argmin([abs(v - med) for v in x["test_N"]]))
    run = ROOT / "runs_e67/mrdamper" / x["cond"] / f"s{x['seeds'][i]}"
    err = x["test_N"][i]
    bk = FD / f"before_subnet_ft_fig_{time.strftime('%Y%m%d_%H%M')}"
    (bk / "tex").mkdir(parents=True, exist_ok=True)
    for n in ("mr_pred_subnet.tex", "mr_err_subnet.tex", "mr_zoom_subnet.tex"):
        if (TEX / n).exists():
            shutil.copy2(TEX / n, bk / "tex" / n)
    shutil.copy2(FD / "mr_pred_summary.json", bk / "mr_pred_summary.json")
    d = np.load(ROOT / "data/mrdamper/data.npz")
    F = d["F"]; ts = 0.005; t = np.arange(len(F)) * ts
    yh = np.load(run / "yhat.npy").ravel()
    ty = t[-len(yh):]; Fy = F[-len(yh):]
    w = ty >= 10.0
    key = "subnet"
    with open(TEX / f"mr_pred_{key}.tex", "w") as f:
        j = rdp(ty[w], yh[w], 0.012, 1.0)
        add(f, f"mrP{key}", ty[w][j], yh[w][j], fy="{:.4g}")
    with open(TEX / f"mr_err_{key}.tex", "w") as f:
        e = yh[w] - Fy[w]
        j = rdp(ty[w], e, 0.012, 0.7)
        add(f, f"mrE{key}", ty[w][j], e[j], fy="{:.4g}")
    z = (ty >= 13.0) & (ty < 14.0)
    with open(TEX / f"mr_zoom_{key}.tex", "w") as f:
        add(f, f"mrZ{key}", ty[z], yh[z], fx="{:.3f}", fy="{:.4g}")
    info = json.loads((FD / "mr_pred_summary.json").read_text())
    info[key] = {"model": LAB, "run": str(run.relative_to(ROOT)), "test_rmse": err, "median": med,
                 "rmse_check_last1499": float(np.sqrt(np.mean((yh[-1499:] - Fy[-1499:]) ** 2))), "n_yhat": int(len(yh))}
    info["_backup_subnet_ft"] = str(bk.relative_to(ROOT))
    (FD / "mr_pred_summary.json").write_text(json.dumps(info, ensure_ascii=False, indent=1))
    print(key, info[key])
    print("前のものは", bk.relative_to(ROOT))


if __name__ == "__main__":
    main()
