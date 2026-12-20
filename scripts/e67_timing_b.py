#!/usr/bin/env python3
"""E67：平滑化を入れた形（E67 の設定）で，推論と学習の時間を scripts/time_uniform.py のまま測り直すための入口（11-30）.

原稿の補足の「呼び出しの時間（23〜25 µs）」「緩和による推論時間の増加（Bouc–Wen 12%，MR 79 → 84 µs）」「学習 1 反復の時間の比（19 倍，23 倍）」
と，MR ダンパの行（検証誤差で選び直した設定。SUBNET は L-BFGS を掛けた run）を測る。time_uniform.py は変えず，読み込む run の表だけを
差し替えてから main() を呼ぶ（測り方・条件・出力の形は同じ）。
  bw    ：BW_PROP を E67 の 1 周期の RemaNet（仕上げの前，seed 0）と，その緩和なしの型（_E67ablcont，seed 0）に替える。--only-prop と --floor で
  train ：同じ BW_PROP["prop_path"]（E67 の RemaNet）で学習 1 反復（SUBNET は time_uniform.py のまま，既定の形と同じ形）
  mr    ：MR_MODELS を空にし，E67_MR を検証誤差で選び直した設定（runs_e67/_mr_valsel/valsel.json の report_cond，seed 0）と，
          選び直した主の緩和なしの型（scripts/e67_valsel_ablation.py の none，seed 0）に替えて --e67 で
  python scripts/e67_timing_b.py bw --only-prop --floor --out runs_e67/_timing/b/time_bw_b.json
  python scripts/e67_timing_b.py train --out runs_e67/_timing/b/train_b.json
  python scripts/e67_timing_b.py mr --e67 --floor --out runs_e67/_timing/b/time_mr_b.json   （--count で演算の数）
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT))
import time_uniform as TU  # noqa: E402

R67 = ROOT / "runs_e67"
BWC = "phhyst_n_path-2_dg_iters-2_energy_fix-True_sym-True_input_interp-quadratic"
BW_REMA = R67 / "boucwen_v1_1p" / f"{BWC}_relax-path_g_max-10_switch-sq_switch_eps-0.01_n_hyst-1_width-8_lr3e-03_E67cont" / "s0"
BW_NONE = R67 / "boucwen_v1_1p" / f"{BWC}_relax-none_switch-sq_switch_eps-0.01_n_hyst-1_width-8_lr3e-03_E67ablcont" / "s0"
TU.BW_PROP = {"prop_none": ("RemaNet（E67，緩和なし，1 周期，仕上げの前）", str(BW_NONE)),
              "prop_path": ("RemaNet（E67，sq ε 0.01，1 周期，仕上げの前）", str(BW_REMA))}

V = json.loads((R67 / "_mr_valsel" / "valsel.json").read_text())
MR = [("rema_mr_sq_e001", "e67v_rema", "RemaNet（検証誤差で選んだ設定，形 1）", "hyst"),
      ("phnn_mr", "e67v_phnn_rk4", "pH NN（RK4，検証誤差で選んだ設定，形 1）", "rk4"),
      ("phnn_dg_mr", "e67v_phnn_dg", "pH NN（離散勾配，検証誤差で選んだ設定，形 1）", "dg"),
      ("ren_p_mr", "e67v_ren", "受動 REN（検証誤差で選んだ設定，形 1）", "ren"),
      ("dmlp", "e67v_dmlp", "DMLP（検証誤差で選んだ設定，形 1）", "dmlp"),
      ("subnet_mr", "e67v_subnet", "SUBNET（検証誤差で選んだ設定，L-BFGS あり，形 1）", "subnet")]
MAP, E67_MR = {}, []
for pk, key, label, kind in MR:
    c = (V.get(pk) or {}).get("report_cond")
    if c and (R67 / "mrdamper" / c / "s0" / "result.json").exists():
        MAP[pk] = R67 / "mrdamper" / c / "s0"; E67_MR.append((pk, key, label, kind))
    else:
        print("選び直しの結果がない（測らない）：", pk, flush=True)
try:
    import e67_valsel_ablation as VA
    nc = VA.conds()[5]["none"][0]
    if (R67 / "mrdamper" / nc / "s0" / "result.json").exists():
        MAP["v_none"] = R67 / "mrdamper" / nc / "s0"
        E67_MR.insert(1, ("v_none", "e67v_rema_none", "RemaNet の緩和なし（検証誤差で選んだ主の設定）", "hyst"))
except Exception as e:                                               # noqa: BLE001
    print("緩和なしの型が読めない：", e, flush=True)
TU.MR_MODELS = []
TU.E67_MR = E67_MR
TU.e67_run = lambda pk: MAP[pk]

if __name__ == "__main__":
    print("BW_PROP", TU.BW_PROP, flush=True)
    print("E67_MR", {k: str(MAP[k]) for k, *_ in E67_MR}, flush=True)
    TU.main()
