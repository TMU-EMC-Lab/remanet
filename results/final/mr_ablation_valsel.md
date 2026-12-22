# MR ダンパ：設計要素を外した型（自動生成：scripts/e67_valsel_ablation.py table）

主の設定を検証誤差で選び直した RemaNet（hystport_relax-path_switch-sq_switch_eps-0.01_n_hyst-2_g_max-100_vzero_lr3e-03_E67v）にして学習し直したもの（論文で報告する設定）と，テスト誤差で選んだ設定（hystport_relax-path_switch-sq_switch_eps-0.01_n_hyst-4_g_max-10_vzero_lr3e-03）のもの（選び方への感度を見るための参考）。試験誤差と検証誤差は 30 seed の中央値（最小〜最大）[N]。閉ループと負の仕事は seed 0〜9（scripts/e67_mr_closed_table.py と同じ定義）。残る力は速度 0 で 1000 s 保持したあとの力の残り（scripts/e55_ablation.py の mr_hold と同じ：seed ごとの中央値，その seed の中央値（最小〜最大））。

## 主の設定を検証誤差で選んだもの（論文で報告する設定）

| 型 | 条件 | パラメータ数 | seed | 試験誤差 [N] | 検証誤差 [N] | 超過 | 持続 | 発散 | 最大比 | 負の仕事 | 残る力（seed） |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 主（RemaNet） | hystport_relax-path_switch-sq_switch_eps-0.01_n_hyst-2_g_max-100_vzero_lr3e-03_E67v | 593 | 30 | 4.65（4.4〜5.77） | 4.19（3.58〜5.02） | 0 | 0 | 0 | <1 | 0/1106 | 1（1〜1）（10） |
| 緩和なし | hystport_relax-none_switch-sq_switch_eps-0.01_n_hyst-2_vzero_lr3e-03_E67vabl | 495 | 30 | 8.43（8.16〜13.3） | 6.98（6.77〜8.87） | 0 | 0 | 0 | <1 | 0/1056 | 1（1〜1）（10） |
| 静止でも正の緩和率 | hystport_relax-input_switch-sq_switch_eps-0.01_n_hyst-2_vzero_lr3e-03_E67vabl | 593 | 30 | 4.66（4.34〜6.44） | 3.7（3.39〜5.49） | 0 | 0 | 0 | <1 | 0/1084 | 0.525（0.205〜0.669）（10） |
| 順序なし | hystport_relax-path_switch-sq_switch_eps-0.01_n_hyst-2_g_max-100_hyst-free_vzero_lr3e-03_E67vabl | 593 | 30 | 5.43（4.62〜6.74） | 4.88（3.53〜5.67） | 7 | 0 | 0 | 1.3 | 0/1078 | 1（1〜1）（10） |
| 2 次の蓄積関数 | hystport_relax-path_switch-sq_switch_eps-0.01_n_hyst-2_g_max-100_storage-quad_vzero_lr3e-03_E67vabl | 575 | 30 | 4.62（4.36〜4.82） | 4.01（3.53〜4.62） | 0 | 0 | 0 | <1 | 0/1120 | 1（1〜1）（10） |
| |z| だけの緩和 | hystport_relax-zpath_switch-sq_switch_eps-0.01_n_hyst-2_g_max-100_vzero_lr3e-03_E67vabl | 592 | 30 | 6.34（5.5〜8.14） | 5.75（5.01〜6.98） | 0 | 0 | 0 | <1 | 0/1107 | 1（1〜1）（10） |

## 主の設定をテスト誤差で選んだもの（参考）

| 型 | 条件 | パラメータ数 | seed | 試験誤差 [N] | 検証誤差 [N] | 超過 | 持続 | 発散 | 最大比 | 負の仕事 | 残る力（seed） |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 主（RemaNet） | hystport_relax-path_switch-sq_switch_eps-0.01_n_hyst-4_g_max-10_vzero_lr3e-03_E67v | 813 | 30 | 4.72（4.3〜5.46） | 4.28（3.68〜5.38） | 0 | 0 | 0 | <1 | 0/1110 | 1（1〜1）（10） |
| 緩和なし | hystport_relax-none_switch-sq_switch_eps-0.01_n_hyst-4_vzero_lr3e-03_E67abl | 649 | 30 | 9.42（8.3〜12.3） | 8.07（6.69〜8.67） | 0 | 0 | 0 | <1 | 0/1021 | 1（1〜1）（10） |
| 静止でも正の緩和率 | hystport_relax-input_switch-sq_switch_eps-0.01_n_hyst-4_vzero_lr3e-03_E67abl | 813 | 30 | 4.52（3.96〜5.6） | 3.92（3.42〜4.61） | 0 | 0 | 0 | <1 | 0/1116 | 0.527（0.394〜0.626）（10） |
| 順序なし | hystport_relax-path_switch-sq_switch_eps-0.01_n_hyst-4_g_max-10_hyst-free_vzero_lr3e-03_E67abl | 813 | 30 | 5.2（4.32〜12） | 4.17（3.81〜5.88） | 6 | 0 | 0 | 1.26 | 0/1063 | 1（1〜1）（10） |
| 2 次の蓄積関数 | hystport_relax-path_switch-sq_switch_eps-0.01_n_hyst-4_g_max-10_storage-quad_vzero_lr3e-03_E67abl | 777 | 30 | 4.8（4.47〜5.34） | 4.26（3.7〜5.51） | 0 | 0 | 0 | <1 | 0/1119 | 1（1〜1）（10） |
| |z| だけの緩和 | hystport_relax-zpath_switch-sq_switch_eps-0.01_n_hyst-4_g_max-10_vzero_lr3e-03_E67abl | 815 | 30 | 5.99（5〜6.86） | 5.71（4.77〜6.95） | 0 | 0 | 0 | <1 | 0/1051 | 1（1〜1）（10） |

