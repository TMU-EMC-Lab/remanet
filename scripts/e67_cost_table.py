#!/usr/bin/env python3
"""E67：計算量と推論時間の表（原稿の表 tab:supp-cost と同じまとめ方。11-29）.

  python scripts/e67_cost_table.py [runs_e67/_timing]
演算の数＝ops_<データ>_e67.json の eager の matmul_flops + elementwise_elems（掛け算と足し算を別に数え，ほかの関数は要素ごとに 1 回），
時間＝time_<データ>_e67.json の us_per_step（交互に測った 3 回の中央値）。変種は compile_analytic（pH NN の RK4），compile，compile_nosimd
（REN は compile が失敗する）の順に最初にあるもの。演算の数は同じ変種の eager（解析的な版は eager_analytic）.
"""
import json
import sys
from pathlib import Path

D = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "runs_e67" / "_timing")
for kind, tf, of in (("bw", "time_bw_all_e67.json", "ops_bw_e67.json"), ("mr", "time_mr_e67.json", "ops_mr_e67.json")):
    if not (D / tf).exists():
        print(f"\n{kind}：{tf} がまだない"); continue
    T = json.loads((D / tf).read_text())["models"]
    O = json.loads((D / of).read_text())["models"] if (D / of).exists() else {}
    print(f"\n## {kind}\n\n| 行 | ラベル | パラメータ数 | 演算の数 | 時間 [µs/刻み] | 使った変種 |\n|---|---|---|---|---|---|")
    for k, v in T.items():
        var = v.get("variants", {})
        use, t = None, None
        for n in ("compile_analytic", "compile", "compile_nosimd"):      # 原稿と同じ順（pH NN の RK4 は解析的な勾配の版）
            x = var.get(n) or {}
            if isinstance(x.get("us_per_step"), (int, float)):
                use, t = n, float(x["us_per_step"]); break
        ovs = (O.get(k) or {}).get("variants") or {}
        ov = ovs.get("eager_analytic") if "analytic" in (use or "") and ovs.get("eager_analytic") else ovs.get("eager") or {}
        ov = {} if "failed" in ov else ov
        ops = (ov.get("matmul_flops") or 0) + (ov.get("elementwise_elems") or 0) if ov else None
        info = v.get("info") or {}
        print(f"| {k} | {v.get('label', '')} | {info.get('n_params_model', '–')} | {ops:.2g} | {t:.3g} | {use} |" if ops and t else
              f"| {k} | {v.get('label', '')} | {info.get('n_params_model', '–')} | {ops} | {t} | {use} |")
