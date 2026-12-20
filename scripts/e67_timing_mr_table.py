#!/usr/bin/env python3
"""E67：MR ダンパでの学習 1 反復の時間の表（runs_e67/_final/timing_mr_train.md と .json，11-30）.

入力：runs_e67/_timing/mr_train/train_mr.json（scripts/e67_timing_mr_train.py，jobs/E67_timing_mr.sh），
ベンチマークの runs_e67/_final/timing_bw_train.json（比べるため），各 run の result.json（学習全体の壁時計の時間）.
  python scripts/e67_timing_mr_table.py
"""
from __future__ import annotations

import collections
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R67 = ROOT / "runs_e67"
T = json.loads((R67 / "_timing" / "mr_train" / "train_mr.json").read_text())
BW = json.loads((R67 / "_final" / "timing_bw_train.json").read_text())
V = json.loads((R67 / "_final" / "mr_valsel_tables.json").read_text())
FT = json.loads((R67 / "_final" / "mr_subnet_ft_tables.json").read_text())
VROW = {r["pk"]: r for r in V["rows"]}
BWREMA = "boucwen_v1_1p/phhyst_n_path-2_dg_iters-2_energy_fix-True_sym-True_input_interp-quadratic_relax-path_g_max-10_switch-sq_switch_eps-0.01_n_hyst-1_width-8_lr3e-03"
BWSUB = "boucwen_v1_1p/subnet_deepsi_nx10_h64_na20_lr3e-04_E67"


def f(x, d=4):
    return "–" if x is None else f"{x:.{d}f}"


def seeds_of(cond):
    out = {}
    for p in sorted((R67 / cond).glob("s*/result.json")):
        out[p.parent.name] = json.loads(p.read_text())
    return out


def wall(cond, key="train_time_s", stacked_host=False):
    """stacked_host：まとめた学習（args.stacked）の計算機を使う（仕上げの run は Adam の段の args を写しているので使わない）."""
    rs = seeds_of(cond)
    v = [r[key] for r in rs.values() if isinstance(r.get(key), (int, float))]
    hosts = collections.Counter(str(r.get("host") or ((r.get("args", {}).get("stacked") or {}).get("host") if stacked_host else None)
                                    or "記録なし") for r in rs.values())
    return {"cond": cond, "n_seeds": len(rs), "n_with_time": len(v), "median_s": statistics.median(v) if v else None,
            "min_s": min(v) if v else None, "max_s": max(v) if v else None, "hosts": dict(hosts)}


def main():
    sv = T["variants"]
    L = T["lbfgs"]
    lines = ["# MR ダンパでの学習の時間（自動生成：scripts/e67_timing_mr_train.py と scripts/e67_timing_mr_table.py，jobs/E67_timing_mr.sh）", "",
             "ベンチマークの学習の時間（timing_bw_train.md の「学習の 1 反復」，jobs/E67_timing_b.sh train）と同じ条件："
             "1 スレッド，float64（SUBNET は学習と同じ float32 も），torch.compile（dynamic=False），compile の時間（初めの 2 反復）は除く，"
             "形を交互に測った 3 回の中央値（各回 5 反復の平均）。serverA（単一コア固定，nice 10，deepSI の venv），seed 0 の重み。", "",
             f"- RemaNet：{T['run_rema']}（検証誤差で選んだ設定。形 {T['rema_shape']}）",
             f"- SUBNET の既定の形：{T['run_subnet_default']}（{T['subnet_shape']['subnet_default']}）",
             f"- 同時刻の入力を加えた SUBNET：{T['run_subnet_ft']}（{T['subnet_shape']['subnet_ft']}）", "",
             "## Adam の 1 反復", "",
             "RemaNet は scripts/mrdamper.py の 1 反復のまま（200 点の区間 16 本，損失 → 逆伝播 → 勾配の大きさの切り詰め → Adam → 学習率の更新）。"
             "SUBNET は deepSI の fit の 1 反復と同じ（50 点の区間 256 本，過去 20 点でエンコーダ，AdamW）。", "",
             "| 形 | 内容 | 1 反復 [s] | 順伝播・逆伝播・更新 [s] | 準備（compile を含む）[s] |", "|---|---|---|---|---|"]
    for k, v in sv.items():
        if "failed" in v:
            lines.append(f"| {k} | {v['label']} | 失敗 | {v['failed'][:120]} | – |")
            continue
        lines.append(f"| {k} | {v['label']} | {f(v['s_per_iter'])} | {', '.join(f(z) for z in v['fwd_bwd_opt'])} | {f(v.get('warmup_s'), 1)} |")
    lines += ["", f"- RemaNet の区間の初期状態の回し直し（25 反復ごと，1600 点を勾配なしで回す。学習に用いた形）：1 回 {f(T['rema_refresh_s'])} s，"
              f"反復あたり {f(T['rema_refresh_per_iter_s'])} s。上の 1 反復の時間には入れていない", ""]
    rt = T.get("ratio_rema_trainpy_over_subnet", {})
    re_ = T.get("ratio_rema_eager_over_subnet", {})
    lines += ["比（RemaNet ／ SUBNET，Adam の 1 反復）：", "", "| SUBNET の形 | RemaNet：学習に用いた形（rema_trainpy） | RemaNet：eager（rema_eager，参考） |", "|---|---|---|"]
    for k in rt:
        lines.append(f"| {k} | {rt[k]:.2f} | {re_.get(k, float('nan')):.2f} |")
    bwr = BW["ratio_prop_trainpy_over_subnet"]
    lines += ["", f"- 参考：ベンチマーク（1 周期）では，学習に用いた形の RemaNet（{BW['train_s_per_iter']['prop_trainpy']:.4f} s）が SUBNET の "
              + "，".join(f"{k} の {v:.1f} 倍" for k, v in bwr.items()) + "だった（timing_bw_train.md）",
              "- MR の 1 反復の比が小さいのは，MR の RemaNet が速度を入力とする形で，小刻み（サブステップ）もニュートン法の反復もないためと考えられる。"
              "1 反復で回す標本の数は RemaNet が 16 × 200 = 3200，SUBNET が 256 × 50 = 12800（ほかに過去 20 点のエンコーダ）", ""]
    lines += ["## L-BFGS の 1 巡（max_iter 20）", "",
              "学習と同じ L-BFGS（lr 1，history 50，strong Wolfe）と同じ損失（当てはめの区間 [0, 1600) を全長で回し，[50, 1600) の二乗誤差の平均）。float64。"
              "RemaNet は Adam の段の最良の重み（best_adam.pt）から，SUBNET は Adam の段の重み（best_state.pt）から始める。"
              "続けて回した巡のうち，1 巡目（compile を含む）を除いた巡の中央値。巡ごとに損失の評価の回数が違うので，評価 1 回あたりも示す。", "",
              "| モデル | 1 巡 [s] | 評価 1 回 [s] | 巡ごとの（時間 [s]，評価の回数） |", "|---|---|---|---|"]
    for k, v in L.items():
        if "failed" in v:
            lines.append(f"| {k} | 失敗 | – | {v['failed'][:120]} |")
            continue
        lines.append(f"| {v['label']} | {f(v['s_per_round_median'], 2)} | {f(v['s_per_eval_median'], 4)} | "
                     + "，".join(f"({r['s']:.2f}, {r['n_eval']})" for r in v["rounds"]) + " |")
    rl = T.get("ratio_lbfgs_rema_over_subnet", {})
    if rl:
        lines += ["", "比（RemaNet ／ SUBNET，L-BFGS）：", "", "| SUBNET の形 | 1 巡 | 評価 1 回 |", "|---|---|---|"]
        for k, v in rl.items():
            lines.append(f"| {k} | {v['per_round']:.2f} | {v['per_eval']:.2f} |")

    # ---- 学習全体の壁時計の時間（result.json の記録）
    rema_mr = "mrdamper/" + VROW["rema_mr_sq_e001"]["val"]["cond"]
    sub_mr = "mrdamper/" + VROW["subnet_mr"]["val"]["cond"]
    ft_mr = "mrdamper/" + FT["rows"]["val"]["cond"]
    W = {
        "mr_rema": {"label": "MR：RemaNet（Adam 3000 反復 ＋ L-BFGS 20 巡，1 つの run）", "total": wall(rema_mr), "adam": wall(rema_mr, "adam_time_s")},
        "mr_subnet_default": {"label": "MR：SUBNET の既定の形（deepSI の Adam 3000 反復 ＋ L-BFGS 20 巡）", "total": wall(sub_mr),
                              "adam": wall(sub_mr, "adam_time_s"), "lbfgs": wall(sub_mr, "finetune_time_s")},
        "mr_subnet_ft": {"label": "MR：同時刻の入力を加えた SUBNET（同上）", "total": wall(ft_mr),
                         "adam": wall(ft_mr, "adam_time_s"), "lbfgs": wall(ft_mr, "finetune_time_s")},
        "bw_rema": {"label": "ベンチマーク（1 周期）：RemaNet（Adam 100 エポック → 続き 150 エポック → L-BFGS 30 巡）",
                    "adam1": wall(BWREMA + "_E67", stacked_host=True), "adam2": wall(BWREMA + "_E67cont", stacked_host=True), "lbfgs": wall(BWREMA + "_E67cont_lbfgs")},
        "bw_subnet": {"label": "ベンチマーク（1 周期）：SUBNET（deepSI の Adam 150000 反復 → L-BFGS 30 巡）",
                      "adam": wall(BWSUB), "lbfgs": wall(BWSUB + "_lbfgs")},
    }
    lines += ["", "## 参考：学習全体の壁時計の時間（各 run の result.json の記録）", "",
              "1 seed あたりの時間の，seed にわたる中央値（括弧は最小〜最大）。計算機は seed ごとに違い，ほかの計算と CPU を分け合っていたので，上の 1 反復の測定ほど条件はそろっていない。", "",
              "| 学習 | 段 | seed の数 | 中央値 [s] | 範囲 [s] | 計算機（seed の数） |", "|---|---|---|---|---|---|"]
    for k, w in W.items():
        for st, x in w.items():
            if st == "label":
                continue
            name = {"total": "全体", "adam": "Adam", "lbfgs": "L-BFGS", "adam1": "Adam（100 エポック）", "adam2": "Adam（続き 150 エポック）"}[st]
            if x["median_s"] is None:
                lines.append(f"| {w['label']} | {name} | {x['n_seeds']} | 記録なし | – | – |")
            else:
                lines.append(f"| {w['label']} | {name} | {x['n_with_time']} | {x['median_s']:.0f} | {x['min_s']:.0f}〜{x['max_s']:.0f} | "
                             + "，".join(f"{h}（{n}）" for h, n in x["hosts"].items()) + " |")
    lines += ["",
              "- MR の RemaNet は Adam と L-BFGS を 1 つの run で回し，result.json に全体（train_time_s）と Adam の段（adam_time_s）を残している。L-BFGS の段は差で，中央値どうしの差は "
              f"{W['mr_rema']['total']['median_s'] - W['mr_rema']['adam']['median_s']:.0f} s。どれも CPU の 1 スレッド。"
              "上で測った 1 巡の時間の 20 倍より長いのは，巡ごとの検証（3499 点の自由走行）と，計算機の違い・ほかの計算との CPU の分け合いが入るためと考えられる。"
              "Adam の段にも 50 反復ごとの検証と 25 反復ごとの回し直しが入る",
              "- MR の SUBNET は，deepSI の Adam の段（元の run）と L-BFGS の段（_lbfgs の run）の和を _lbfgs の result.json の train_time_s に書いている。どれも CPU の 1 スレッド",
              "- ベンチマークの RemaNet の Adam の 2 つの段は，10 seed を 1 枚の GPU（A100）でまとめて学習した（result.json の args.stacked）。train_time_s は 10 本をまとめた時間で，全 seed で同じ値。1 seed あたりの時間は記録なし（10 で割った値は目安にしかならない）",
              "- ベンチマークの RemaNet の L-BFGS の段は CPU の 1 スレッドで seed ごとに回した（jobs/E67_README.md の仕上げの割り当てでは serverC）。result.json に計算機の名前はない",
              "- ベンチマークの SUBNET は CPU の 1 スレッドで seed ごとに回した。L-BFGS の段（jobs/E67_README.md の仕上げの割り当てでは serverB）の result.json に計算機の名前はない",
              "- ベンチマークの値は学習の段の構成（反復の数，データの長さ，GPU と CPU）が MR と違うので，MR の値と直接は比べられない"]
    md = "\n".join(lines) + "\n"
    out = {"source": "runs_e67/_timing/mr_train/train_mr.json", "timing": T, "wall_clock": W,
           "bw_reference": {"prop_trainpy_s": BW["train_s_per_iter"]["prop_trainpy"], "ratio_prop_trainpy_over_subnet": bwr}}
    (R67 / "_final" / "timing_mr_train.md").write_text(md)
    (R67 / "_final" / "timing_mr_train.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str))
    print(md)


if __name__ == "__main__":
    main()
