#!/usr/bin/env python3
"""E67 の閉ループの評価（scripts/e67_closed_jobs.py が積んだ E58 の評価）を，原稿の表 tab:supp-closed と同じまとめ方で表にする（11-26 夜）.

  python scripts/e67_closed_table.py [<条件のフォルダ> ...]      # 省けば runs_e67/_closed/*/* の全部
条件のフォルダは <...>/<データ>/<条件>，その下の s*/e58_closed.json と s*/e58_closed_port.json を読む（run のフォルダでもよい。
原稿の値の再現の確かめに runs_gpu/boucwen_v1_1p/<条件> を渡せる）.
列（seed の中央値（最小〜最大），%）：run の中の条件の rel_rms_x2 の中央値（発散・反復の失敗の条件を除く）。正解は連続時間でつないだ
真の系（標本値の接続は rel_rms_x2_cont，ポートは groups.cont）。scripts/e58_summarize_coupling.py・e58_table.py と同じ定義。
  強制（forced，24 条件），荷重と除荷（pulse，6 条件），硬い構造（forced_k3，8 条件）
  発散：発散か反復の失敗の条件の数（標本 / ポート，seed × 全 70 条件の合計）
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GROUPS = ("free", "free_k3", "forced", "forced_k3", "pulse")


def mr(v):
    v = [100 * x for x in v if x is not None and np.isfinite(x)]
    if not v:
        return "–"
    f = lambda x: f"{x:.3g}"
    return f"{f(np.median(v))}（{f(min(v))}〜{f(max(v))}）"


def one(cdir: Path):
    S = {g: [] for g in GROUPS}; P = {g: [] for g in GROUPS}; bad_s = bad_p = 0; ns = npo = 0; port = None
    for s in sorted(cdir.glob("s*")):
        fs, fp = s / "e58_closed.json", s / "e58_closed_port.json"
        if fs.exists():
            js = json.loads(fs.read_text()); ns += 1
            for g in GROUPS:
                gs = js.get("groups", {}).get(g)
                if gs:
                    S[g].append(gs.get("rel_rms_x2_cont_median")); bad_s += gs["n_diverged"] + gs["n_iter_fail"]
        if fp.exists():
            jp = json.loads(fp.read_text())
            port = jp.get("port_capable", True) if port is None else port
            if jp.get("port_capable", True) and "groups" in jp:
                npo += 1
                for g in GROUPS:
                    gc = jp["groups"].get("cont", {}).get(g)
                    if gc:
                        P[g].append(gc.get("rel_rms_x2_median")); bad_p += gc["n_diverged"] + gc["n_iter_fail"]
    return {"n_sample": ns, "n_port": npo, "port": port,
            "forced_s": mr(S["forced"]), "forced_p": mr(P["forced"]) if npo else "–",
            "pulse_s": mr(S["pulse"]), "pulse_p": mr(P["pulse"]) if npo else "–",
            "k3_s": mr(S["forced_k3"]), "k3_p": mr(P["forced_k3"]) if npo else "–",
            "bad": f"{bad_s}/{bad_p if npo else '–'}"}


def main():
    dirs = [Path(x) for x in sys.argv[1:]] or [Path(x) for x in sorted(glob.glob(str(ROOT / "runs_e67/_closed/*/*")))]
    print("| データ | 条件 | seed（標本/ポート） | 強制 標本 | 強制 ポート | 荷重と除荷 標本 | 荷重と除荷 ポート | 硬い構造 標本 | 硬い構造 ポート | 発散（標本/ポート） |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for d in dirs:
        if not d.is_dir() or d.name.startswith("_"):
            continue
        r = one(d)
        if not r["n_sample"] and not r["n_port"]:
            continue
        print(f"| {d.parent.name.replace('boucwen_', '')} | {d.name[:70]} | {r['n_sample']}/{r['n_port']} | {r['forced_s']} | {r['forced_p']} | "
              f"{r['pulse_s']} | {r['pulse_p']} | {r['k3_s']} | {r['k3_p']} | {r['bad']} |")


if __name__ == "__main__":
    main()
