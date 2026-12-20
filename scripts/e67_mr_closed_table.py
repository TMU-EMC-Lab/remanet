#!/usr/bin/env python3
"""E67 の MR ダンパの閉ループ（scripts/e67_mr_closed_jobs.py の結果）を，原稿の表 tab:mr-closed と同じ定義で表にする（11-26 夜）.

  python scripts/e67_mr_closed_table.py                       # runs_e67/_mr_closed/* と runs_e67/_mr_cyc/* の全部
  python scripts/e67_mr_closed_table.py --check <閉ループのフォルダ>:<鍵>[:<mr112 の json>] ...   # 古い結果で定義を確かめる
列（seed 0〜9）
  超過・持続・発散：scripts/tab_mr_closed_loop.py の model_stats と同じ（168 配置のどれかで起きた seed の数）。速度の 0 は「model」
    （速度の中心を物理の 0 にした型では「phys」と同じ行。学習の平均を中心にした型は原稿の注 a と同じくその 0 でつなぐ）
  最大比：自由振動の配置での max E_s / E_s(0)（1 以下は <1）
  負の仕事：周期入力 112 通り × seed の，周期定常の行のうち仕事が負の行の数 / 周期定常の行の数（summarize_cyclework_reeval.group_stats の
    n_neg_steady / n_steady。原稿の数え方）
RemaNet（名前 remanet）に超過の配置があれば，その seed と配置を全部書き出す.
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import tab_mr_closed_loop as T  # noqa: E402
from summarize_cyclework_reeval import group_stats, model_rows  # noqa: E402

ORDER = ["remanet", "dmlp", "phnn_dg", "phnn_rk4", "ddm", "ren", "pi", "preisach", "subnet", "gru", "lstm", "narx"]
LABEL = {"remanet": "RemaNet（sq，0.01）", "dmlp": "DMLP", "phnn_dg": "pH NN（離散勾配）", "phnn_rk4": "pH NN（RK4）",
         "ddm": "散逸的な射影", "ren": "受動 REN", "pi": "PI 型", "preisach": "Preisach 型", "subnet": "SUBNET",
         "gru": "GRU", "lstm": "LSTM", "narx": "NARX"}


def closed(d: Path, key: str, seeds=range(10)):
    st = T.model_stats(d, key, "model", seeds)
    rf = st["ratio_free"]
    exc = []
    for s in seeds:
        f = d / f"res_{key}_s{s}.json"
        if f.exists():
            for r in json.loads(f.read_text())["rows"]:
                if r["zero"] == "model" and r["D_max_norm"] is not None and r["D_max_norm"] > T.TOL_D:
                    exc.append({"seed": s, **{k: r[k] for k in ("kind", "f", "R", "v0_frac", "P0", "D_max_norm")}})
    return st, ("<1" if rf is None or rf <= 1.0 else f"{rf:.3g}"), exc


def cyc(f: Path):
    if not f or not f.exists():
        return "--"
    m = json.loads(f.read_text())["model"]
    t = model_rows(m["seeds"])
    g = group_stats(t, np.ones_like(t["isf"], bool))
    return f"{g['n_neg_steady']}/{g['n_steady']}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", nargs="*", default=None)
    a = ap.parse_args()
    print("| モデル | seed | 超過 | 持続 | 発散 | 最大比 | 負の仕事 |")
    print("|---|---|---|---|---|---|---|")
    if a.check is not None:
        for c in a.check:
            p = c.split(":")
            st, rt, _ = closed(Path(p[0]), p[1])
            print(f"| {p[0].split('/')[-1]}:{p[1]} | {st['n_seeds']} | {st['n_A']} | {st['n_C']} | {st['n_div']} | {rt} | {cyc(Path(p[2]) if len(p) > 2 else None)} |")
        return
    names = sorted((Path(x).name for x in glob.glob(str(ROOT / "runs_e67/_mr_closed/*"))),
                   key=lambda n: (ORDER.index(n.replace("_f", "")) if n.replace("_f", "") in ORDER else 99, n))
    for n in names:
        d = ROOT / "runs_e67/_mr_closed" / n
        keys = {Path(f).name[4:Path(f).name.rindex("_s")] for f in glob.glob(str(d / "res_*_s*.json"))}
        if len(keys) != 1:
            print("鍵が 1 つでない", n, keys); continue
        key = keys.pop()
        st, rt, exc = closed(d, key)
        cf = sorted(glob.glob(str(ROOT / "runs_e67/_mr_cyc" / n / "mr112_*.json")))
        print(f"| {LABEL.get(n.replace('_f', ''), n)}{'（f）' if n.endswith('_f') else ''} | {st['n_seeds']} | {st['n_A']} | {st['n_C']} | "
              f"{st['n_div']} | {rt} | {cyc(Path(cf[0])) if cf else '--'} |")
        if n.startswith("remanet") and exc:
            print(f"!! RemaNet の超過 {len(exc)} 配置：", json.dumps(exc, ensure_ascii=False))


if __name__ == "__main__":
    main()
