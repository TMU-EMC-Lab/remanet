#!/usr/bin/env python3
"""E67：MR ダンパの時間の測り直し（jobs/E67_timing_b.sh mr）の表（11-30，読むだけ）.

runs_e67/_timing/b/time_mr_b.json（1 刻みの時間）と ops_mr_b.json（演算の数）から，モデルごとに測った形をすべてと，
最も速い形（誤差が保存の値と合うもの）を並べる。出力：runs_e67/_final/mr_timing_valsel.md と .json。
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
B = ROOT / "runs_e67" / "_timing" / "b"


def main():
    T = json.loads((B / "time_mr_b.json").read_text())
    O = json.loads((B / "ops_mr_b.json").read_text())
    L = ["# MR ダンパの 1 刻みの推論時間と演算の数（検証誤差で選んだ設定，自動生成：scripts/e67_timing_b_table.py）", "",
         f"条件：{T['conditions']}。計算機は serverA（単一コア固定，nice 10，deepSI の venv）。seed 0 の重み。"
         "演算の数は 1 刻みあたり（積和は行列積の積和の数，要素は要素ごとの演算の要素数，演算は計算の op の数）。", "",
         "| 鍵 | モデル | パラメータ数 | 最も速い形 | 時間 [µs/刻み] | 積和 | 要素 | 演算 | 全 op | 測った形と時間 |", "|---|---|---|---|---|---|---|---|---|---|"]
    J = {}
    for k, m in T["models"].items():
        vs = {n: v for n, v in m["variants"].items() if isinstance(v.get("us_per_step"), (int, float)) and v["us_per_step"] == v["us_per_step"]}
        if not vs:
            continue
        best = min(vs, key=lambda n: vs[n]["us_per_step"])
        om = (O["models"].get(k) or {}).get("variants", {})
        okey = "eager_analytic" if "eager_analytic" in om else "eager" if "eager" in om else None
        ov = om.get(okey) or {}
        f = lambda x: "–" if x is None else f"{x:.0f}"   # noqa: E731
        allv = "，".join(f"{n} {v['us_per_step']:.1f}" for n, v in vs.items())
        L.append(f"| {k} | {m.get('label', k)} | {(m.get('info') or {}).get('n_params', '–')} | {best} | {vs[best]['us_per_step']:.1f} | {f(ov.get('matmul_flops'))} | "
                 f"{f(ov.get('elementwise_elems'))} | {f(ov.get('compute_ops'))} | {f(ov.get('all_ops'))} | {allv} |")
        J[k] = {"label": m.get("label", k), "run": m.get("run"), "n_params": (m.get("info") or {}).get("n_params"), "best": best, "us_per_step": vs[best]["us_per_step"],
                "us_by_variant": {n: v["us_per_step"] for n, v in vs.items()}, "ops_variant": okey,
                "ops": {x: ov.get(x) for x in ("matmul_flops", "elementwise_elems", "compute_ops", "all_ops", "flopcounter")}}
    L += ["", "演算の数は eager の形（RK4 の pH NN は解析的な勾配の形 eager_analytic。自動微分の形は数えられなかった）。", ""]
    if "e67v_rema" in J and "e67v_subnet" in J:
        r, s = J["e67v_rema"], J["e67v_subnet"]
        L.append(f"RemaNet / SUBNET：時間 {r['us_per_step'] / s['us_per_step']:.2f} 倍，パラメータ数 {r['n_params'] / s['n_params']:.2f} 倍，"
                 f"積和 {r['ops']['matmul_flops'] / s['ops']['matmul_flops']:.2f} 倍")
    if "e67v_rema" in J and "e67v_rema_none" in J:
        r, n = J["e67v_rema"], J["e67v_rema_none"]
        L.append(f"RemaNet / 緩和なし：時間 {r['us_per_step']:.1f} / {n['us_per_step']:.1f} µs，パラメータ数 {r['n_params']} / {n['n_params']}")
    out = ROOT / "runs_e67" / "_final" / "mr_timing_valsel"
    out.with_suffix(".md").write_text("\n".join(L) + "\n")
    out.with_suffix(".json").write_text(json.dumps({"conditions": T["conditions"], "models": J}, ensure_ascii=False, indent=1))
    print("\n".join(L))




def bw_train():
    """ベンチマーク（Bouc–Wen の 1 周期）の時間の測り直し（jobs/E67_timing_b.sh bw・train）の表.
    出力：runs_e67/_final/timing_bw_train.md と .json。"""
    Tb = json.loads((B / "time_bw_b.json").read_text())
    Tt = json.loads((B / "train_b.json").read_text())
    us = {k: {n: v.get("us_per_step") for n, v in m["variants"].items()} for k, m in Tb["models"].items()}
    call = us["floor"]["compile"]
    none_, path_ = us["prop_none"]["compile"], us["prop_path"]["compile"]
    V = Tt["variants"]
    sp = {k: v["s_per_iter"] for k, v in V.items()}
    rs = Tt["ratio_prop_sample_over_subnet"]; rt = Tt["ratio_prop_trainpy_over_subnet"]
    L = ["# ベンチマーク（Bouc–Wen の 1 周期）の推論と学習の時間（自動生成：scripts/e67_timing_b_table.py，jobs/E67_timing_b.sh bw・train）", "",
         f"推論：{Tb['conditions']}。学習：{Tt['conditions']}。serverA（単一コア固定，nice 10，deepSI の venv），seed 0 の重み。", "",
         "## 推論（1 刻み）", "",
         "| 鍵 | モデル | パラメータ数 | eager [µs/刻み] | compile [µs/刻み] |", "|---|---|---|---|---|"]
    for k, m in Tb["models"].items():
        info = m.get("info") or {}
        f = lambda x: "–" if x is None or x != x else f"{x:.1f}"   # noqa: E731
        L.append(f"| {k} | {m.get('label', k)} | {info.get('n_params_model', info.get('n_params', '–'))} | {f(us[k].get('eager'))} | {f(us[k].get('compile'))} |")
    L += ["", f"- コンパイル済みの関数を 1 回呼ぶ時間（floor の compile，ほぼ計算しない関数）：{call:.1f} µs",
          f"- 緩和による推論時間の増加（compile）：緩和なし {none_:.1f} µs → 緩和あり {path_:.1f} µs（{100 * (path_ / none_ - 1):.1f}% 増）", "",
          "## 学習の 1 反復", "",
          f"提案：{Tt['run_prop'].split('/runs_e67/')[-1]}（形 {Tt.get('prop_shape')}）。SUBNET：{Tt['run_subnet'].split('/batch_io_oscillator_sysid/')[-1]}。", "",
          "| 形 | 内容 | 1 反復 [s] | 順伝播・逆伝播・更新 [s] |", "|---|---|---|---|"]
    for k, v in V.items():
        L.append(f"| {k} | {v.get('label', k)} | {v['s_per_iter']:.4f} | {', '.join(f'{x:.4f}' for x in v['fwd_bwd_opt'])} |")
    L += ["", "比（提案 / SUBNET）：", "", "| SUBNET の形 | 提案：1 標本の関数とエンコーダを compile（prop_sample） | 提案：train.py のまま（prop_trainpy） |", "|---|---|---|"]
    L += [f"| {k} | {rs[k]:.1f} | {rt[k]:.1f} |" for k in rs]
    L += ["", f"- 原稿の「18 倍・23 倍」は prop_sample（{sp['prop_sample']:.3f} s）を SUBNET の module の形で割った値：128 × 100（区間 128 本 × 長さ 100）で "
          f"{rs['subnet_module_128x100']:.1f} 倍，256 × 50 で {rs['subnet_module_256x50']:.1f} 倍。", ""]
    out = ROOT / "runs_e67" / "_final" / "timing_bw_train"
    J = {"infer_us": us, "call_us": call, "relax_none_us": none_, "relax_path_us": path_, "relax_increase": path_ / none_ - 1,
         "train_s_per_iter": sp, "ratio_prop_sample_over_subnet": rs, "ratio_prop_trainpy_over_subnet": rt,
         "run_prop": Tt["run_prop"], "run_subnet": Tt["run_subnet"], "prop_shape": Tt.get("prop_shape"),
         "manuscript_18x": {"prop": "prop_sample", "subnet": "subnet_module_128x100", "ratio": rs["subnet_module_128x100"]},
         "manuscript_23x": {"prop": "prop_sample", "subnet": "subnet_module_256x50", "ratio": rs["subnet_module_256x50"]}}
    out.with_suffix(".md").write_text("\n".join(L) + "\n")
    out.with_suffix(".json").write_text(json.dumps(J, ensure_ascii=False, indent=1))
    print("\n".join(L))


if __name__ == "__main__":
    main()
    bw_train()
