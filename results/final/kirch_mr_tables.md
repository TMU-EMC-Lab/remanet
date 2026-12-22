# Kirchgässner の等価回路の型（E67 の手順，MR ダンパ）と今のモデル

scripts/e67_kirch.py（学習・選択・評価）と scripts/e67_kirch_table.py（この表）。数は中央値（最小〜最大）。まだない値は「–」。

## 乱数パラメータの試験（kirch_passive の保証の確かめ）

| 型 | play の数 | 振幅の倍率 | モデル | 破れたモデル | 破れた刻み | 刻み | 相対の破れの最大 | H < 0 の刻み | 非有限 |
|---|---|---|---|---|---|---|---|---|---|
| kirch_passive | 6 | 1 | 200 | 0 | 0 | 1024000 | 0 | 0 | 0 |
| kirch_passive | 6 | 3 | 200 | 0 | 0 | 1024000 | 0 | 0 | 0 |
| kirch_passive | 6 | 10 | 200 | 0 | 0 | 1024000 | 0 | 0 | 0 |
| kirch_passive | 48 | 1 | 200 | 0 | 0 | 1024000 | 0 | 0 | 0 |
| kirch_passive | 48 | 3 | 200 | 0 | 0 | 1024000 | 0 | 0 | 0 |
| kirch_passive | 48 | 10 | 200 | 0 | 0 | 1024000 | 0 | 0 | 0 |
| kirch_passive_viscous | 6 | 1 | 200 | 0 | 0 | 1024000 | 0 | 0 | 0 |
| kirch_passive_viscous | 6 | 3 | 200 | 0 | 0 | 1024000 | 0 | 0 | 0 |
| kirch_passive_viscous | 6 | 10 | 200 | 0 | 0 | 1024000 | 0 | 0 | 0 |
| kirch_passive_viscous | 48 | 1 | 200 | 0 | 0 | 1024000 | 0 | 0 | 0 |
| kirch_passive_viscous | 48 | 3 | 200 | 0 | 0 | 1024000 | 0 | 0 | 0 |
| kirch_passive_viscous | 48 | 10 | 200 | 0 | 0 | 1024000 | 0 | 0 | 0 |

破れ：ΔH − s(y − y0)Δq > 1e-09 × max(|H_k|, |H_(k+1)|, |供給|)。

## MR ダンパ

| モデル | 保証 | 設定（置き場） | パラメータ | 検証誤差 [N] | 試験誤差 [N]（報告用） | 閉ループ 超過 / 持続 / 発散の seed（物理のゼロ） | 最大比 | D_tot の最大 | 負の仕事 / 定常の数 | 仕事の最小（正規化） | 残る力 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| RemaNet（検証誤差で選んだ設定） | あり | hystport_relax-path_switch-sq_switch_eps-0.01_n_hyst-2_g_max-100_vzero_lr3e-03_E67v | 593 | 4.19（3.58〜5.02） | 4.65（4.4〜5.77）（30 本） | 0/0/0（10 seed） | <1 | -1.45e-06 | 0 / 1106 | 0.332 | 1（1〜1） |
| 受動 REN（検証誤差で選んだ設定） | あり | ren_passive_n_x-16_n_v-64_act-tanh_lr3e-02_E67v | 9637 | 4.32（3.62〜4.73） | 5.13（4.43〜5.69）（30 本） | 0/0/0（10 seed） | <1 | 1.18 | 0 / 1120 | 0.537 | – |
| PI 型（重み非負） | あり | pi_port_nonneg-True_n_ops-64_vzero_lr1e-02_E67v | 469 | 7.71（6.59〜7.86） | 8.49（8.17〜8.7）（30 本） | 0/0/0（10 seed） | <1 | – | 0 / 1120 | 0.728 | 1（1〜1） |
| 等価回路（フィードバックなし，受動的） | あり（1 標本ごと） | kirch_passive_n_play-48_viscous-True_vzero_lr1e-02_E67v | 109 | 7.38（7.17〜7.4） | 8.5（8.48〜8.81）（30 本） | 0/0/0（10 seed） | <1 | -9.03e-06 | 0 / 1120 | 0.744 | 1（0.998〜1） |
| 等価回路（Kirchgässner の古典の回路） | なし | kirch_classical_n_play-12_viscous-True_vzero_lr3e-03_E67v | 52 | 7.49（7.27〜8.78） | 10.9（10.5〜12.3）（30 本） | 0/0/0（10 seed） | <1 | – | 0 / 560 | 0.0038 | 1（0.997〜1） |
| 等価回路（Kirchgässner のゲインスケジュール） | なし | kirch_hyper_hidden-32_viscous-True_vzero_lr1e-02_E67v | 1733 | 4.83（4.35〜5.26） | 9.6（7.5〜12.3）（30 本） | 10/1/2（10 seed） | 24.5 | – | 35 / 479 | -0.844 | 0.847（0.754〜0.951） |

閉ループ：超過は D / E_ref > 1e-6 の配置がある seed，持続は自励した配置がある seed（scripts/tab_mr_closed_loop.py と同じ数え方）。D_tot は自分の蓄積関数を含めた収支（保証のある型は ≤ 0 のはず。蓄積関数の換算のないモデルは「–」）。

> **注記（公開にあたって追記）**：受動 REN の行の D_tot = 1.18 は，受動 REN の不等式の破れではない。
> - この表は，どのモデルも**物理のゼロ**（V = 0）で構造につないだ結果である。受動 REN は学習の区間の平均の速度（0.086 cm/s）を中心に学習しており，保証はこの平均を 0 とした速度について成り立つ。物理のゼロでつなぐと，保証の不等式の供給と構造がする仕事が一致しないので，D_tot ≤ 0 は成り立つとは限らない。
> - 論文の Table 6 と Table S8 は，受動 REN を学習の区間の平均でつないだ結果である。受動 REN 自身の不等式の残差が 1e-6 を超えた試行は，1 ステップ・累積とも 0 件である。物理のゼロでつないだときも 0 件である（`mr_one_step_residuals.md`）。
> - PI 型（重み非負）の D_tot の「–」は，この表を作ったときに蓄積関数の換算を与えていなかったためである。残差は `mr_one_step_residuals.md` にある。

等価回路（フィードバックなし，受動的）（kirch_passive）の選択（検証誤差 val_rmse）：段 済み，1 段目の最良 kirch_passive_n_play-48_viscous-True_vzero_lr3e-03，延長 ['kirch_passive_n_play-96_viscous-True_vzero_lr3e-03']，上位 5 の 10 本の中央値：kirch_passive_n_play-48_viscous-True_vzero_lr3e-03 7.384，kirch_passive_n_play-24_viscous-True_vzero_lr1e-02 7.38，kirch_passive_n_play-48_viscous-False_vzero_lr1e-03 7.41，kirch_passive_n_play-96_viscous-True_vzero_lr3e-03 7.381，kirch_passive_n_play-48_viscous-True_vzero_lr1e-02 7.377。選んだ設定 kirch_passive_n_play-48_viscous-True_vzero_lr1e-02

等価回路（Kirchgässner の古典の回路）（kirch_classical）の選択（検証誤差 val_rmse）：段 済み，1 段目の最良 kirch_classical_n_play-12_viscous-True_vzero_lr3e-03，延長 []，上位 5 の 10 本の中央値：kirch_classical_n_play-12_viscous-True_vzero_lr3e-03 7.372，kirch_classical_n_play-6_viscous-False_vzero_lr1e-03 7.38，kirch_classical_n_play-12_viscous-False_vzero_lr3e-03 7.457，kirch_classical_n_play-6_viscous-True_vzero_lr1e-03 7.397，kirch_classical_n_play-12_viscous-True_vzero_lr1e-03 7.393。選んだ設定 kirch_classical_n_play-12_viscous-True_vzero_lr3e-03

等価回路（Kirchgässner のゲインスケジュール）（kirch_hyper）の選択（検証誤差 val_rmse）：段 済み，1 段目の最良 kirch_hyper_hidden-32_viscous-True_vzero_lr1e-02，延長 ['kirch_hyper_hidden-32_viscous-True_vzero_lr3e-02']，上位 5 の 10 本の中央値：kirch_hyper_hidden-32_viscous-True_vzero_lr1e-02 4.545，kirch_hyper_hidden-32_viscous-True_vzero_lr3e-02 4.593，kirch_hyper_hidden-32_viscous-False_vzero_lr1e-02 4.584，kirch_hyper_hidden-64_viscous-True_vzero_lr3e-03 4.835，kirch_hyper_hidden-64_viscous-True_vzero_lr1e-02 4.843。選んだ設定 kirch_hyper_hidden-32_viscous-True_vzero_lr1e-02
