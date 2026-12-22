# 重みを非負にした PI 型（E67 の手順）と今の PI 型

scripts/e67_pi_nonneg.py（学習・選択・評価）と scripts/e67_pi_nonneg_table.py（この表）。中央値（最小〜最大）。

## 乱数パラメータの試験（保証の確かめ）

| 型 | 経路の分割 | 振幅の倍率 | モデル | 破れたモデル | 破れた刻み | 刻み | 相対の破れの最大 | 非有限 |
|---|---|---|---|---|---|---|---|---|
| osc_dg | n_path 1 | scale 1 | 200 | 0 | 0 | 1023600 | -3.93e-05 | 0 |
| osc_dg | n_path 1 | scale 3 | 200 | 0 | 0 | 1023600 | -3.99e-05 | 0 |
| osc_dg | n_path 1 | scale 10 | 200 | 0 | 0 | 1023600 | -1.77e-08 | 0 |
| osc_dg | n_path 2 | scale 1 | 200 | 0 | 0 | 1023600 | -3.94e-05 | 0 |
| osc_dg | n_path 2 | scale 3 | 200 | 0 | 0 | 1023600 | -3.98e-05 | 0 |
| osc_dg | n_path 2 | scale 10 | 200 | 0 | 0 | 1023600 | -2.31e-07 | 0 |
| osc_verlet | n_path 1 | scale 1 | 50 | 0 | 0 | 255900 | -7.9e-05 | 0 |
| osc_verlet | n_path 1 | scale 3 | 50 | 14 | 469 | 255900 | 0.111 | 0 |
| osc_verlet | n_path 1 | scale 10 | 50 | 41 | 22986 | 202367 | 1.78 | 15 |
| osc_verlet | n_path 2 | scale 1 | 50 | 0 | 0 | 255900 | -7.93e-05 | 0 |
| osc_verlet | n_path 2 | scale 3 | 50 | 14 | 463 | 255900 | 0.11 | 0 |
| osc_verlet | n_path 2 | scale 10 | 50 | 41 | 21914 | 198921 | 1.48 | 15 |
| port | n_path 1 | scale 1 | 200 | 0 | 0 | 1024000 | 0 | 0 |
| port | n_path 1 | scale 3 | 200 | 0 | 0 | 1024000 | 0 | 0 |
| port | n_path 1 | scale 10 | 200 | 2 | 10 | 1024000 | 3.25e-05 | 0 |
| port | n_path 2 | scale 1 | 200 | 0 | 0 | 1024000 | 0 | 0 |
| port | n_path 2 | scale 3 | 200 | 0 | 0 | 1024000 | 0 | 0 |
| port | n_path 2 | scale 10 | 200 | 2 | 10 | 1024000 | 3.25e-05 | 0 |
| port_spring | n_path 1 | scale 1 | 200 | 0 | 0 | 1024000 | 0 | 0 |
| port_spring | n_path 1 | scale 3 | 200 | 0 | 0 | 1024000 | 0 | 0 |
| port_spring | n_path 1 | scale 10 | 200 | 2 | 11 | 1024000 | 1.03e-05 | 0 |
| port_spring | n_path 2 | scale 1 | 200 | 0 | 0 | 1024000 | 0 | 0 |
| port_spring | n_path 2 | scale 3 | 200 | 0 | 0 | 1024000 | 0 | 0 |
| port_spring | n_path 2 | scale 10 | 200 | 2 | 11 | 1024000 | 1.03e-05 | 0 |

> **注記（公開にあたって追記）**：
> - `osc_verlet` は，重みが**非負**の PI 型を，エネルギーの補正なしの陽的な Verlet 法で進めた版である。重みの符号に制約のない PI 型の結果ではない。破れは更新の式によるもので，同じ重みの条件でも離散勾配とエネルギーの補正を使う `osc_dg` では 0 件である。
> - `port` と `port_spring`（速度入力）の相対の値は，v = r·ΔS − s(y − F₀)Δq を max(|r·ΔS|, |s(y − F₀)Δq|) で割ったものである。蓄積 S は分母に入れていない。
> - 倍率 10 の 2/200 モデル（10〜11 刻み）の値は，浮動小数点の丸めである。確認の結果は `pi_nonneg_abs_check.json`（`python scripts/e67_pi_nonneg_check.py abs`）にある。
>   - 相対の値が最大（3.25e-5）の刻みでの絶対値は 1.4e-23 である。破れとされた全刻みでの絶対値の最大は，`port` で 5.2e-22，`port_spring` で 1.3e-21 である。
>   - 丸めは供給の y − F₀ の引き算で生じる。最大の刻みでは |F₀| ≈ 8 に対して |y − F₀| ≈ 3e-11 しかない。どの刻みの絶対値も，この引き算の丸めの目安 ε·|F₀|·|Δq|（ε = 2⁻⁵²）の 0.5 倍以下である。
>   - F₀ を引かずに供給を r·f·Δq として直接計算すると，同じ 200 モデルで破れは 0 件になる。
>   - この刻みでは S も r·ΔS と同じくらい小さいので，S を分母に加えても相対の値はほとんど変わらない（3.25e-5 が 3.0e-5 になる）。

## Bouc–Wen 1 周期

重み非負の選択：1 段目の最良 pi_osc_nonneg-True_conservative-dg_dg_iters-2_energy_fix-True_input_interp-quadratic_n_ops-64_lr3e-03，延長 ['pi_osc_nonneg-True_conservative-dg_dg_iters-2_energy_fix-True_input_interp-quadratic_n_ops-128_lr3e-03', 'pi_osc_nonneg-True_conservative-dg_dg_iters-2_energy_fix-True_input_interp-quadratic_n_ops-64_lr1e-02']，上位 5 の 10 本の中央値（best_val_rmse）：n_ops-64_lr3e-03 0.0001067，n_ops-64_n_path-2_lr3e-03 0.0001065，n_ops-64_lr1e-02 0.0001067，n_ops-32_lr3e-03 0.0001064，n_ops-64_n_path-2_lr3e-04 0.0001065。選んだ設定 pi_osc_nonneg-True_conservative-dg_dg_iters-2_energy_fix-True_input_interp-quadratic_n_ops-32_lr3e-03（10 本の中央値 0.00010641756547529683）

| モデル | 段 | 設定（置き場） | パラメータ | seed | multisine [µm] | sinesweep [µm] | 強制 標本 | 強制 ポート | 荷重と除荷 標本 | 荷重と除荷 ポート | 硬い構造 標本 | 硬い構造 ポート | 発散 | ポートのエネルギーの超過の最大 / 破れた行 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 今の PI 型（Verlet，重みは自由） | 前 | pi_osc_input_interp-quadratic_n_ops-32_lr3e-03_E67cont | 742 | 10 | 103（101〜105） | 57.6（44.5〜70.2） | 34.6（30.5〜43.9） | 39.1（33.8〜53.7） | 11.4（8.4〜12.3） | 11.5（8.42〜12.3） | 83.1（73〜100） | 72.3（56.3〜92） | 0/0 | 16.8 / 428 |
| 今の PI 型（Verlet，重みは自由） | 後 | pi_osc_input_interp-quadratic_n_ops-32_lr3e-03_E67cont_lbfgs | 742 | 10 | 102（101〜104） | 58.9（51.3〜71.3） | 31.1（26.4〜38.2） | 35.7（34.1〜40.9） | 11.5（9.31〜30.8） | 11.5（9.33〜21） | 74.3（68.4〜106） | 62.1（53.8〜108） | 0/0 | 5.13 / 420 |
| PI 型（重み非負，dg＋energy_fix） | 前 | pi_osc_nonneg-True_conservative-dg_dg_iters-2_energy_fix-True_input_interp-quadratic_n_ops-32_lr3e-03_E67cont | 742 | 10 | 104（103〜105） | 58.7（50.2〜64.4） | 25.7（23.5〜27.5） | 27.6（25.6〜31.5） | 9.62（3.81〜12.1） | 9.6（4.82〜12.1） | 58.5（56.3〜72.5） | 47（45〜51.8） | 7/0 | 5.27e-17 / 0 |
| PI 型（重み非負，dg＋energy_fix） | 後 | pi_osc_nonneg-True_conservative-dg_dg_iters-2_energy_fix-True_input_interp-quadratic_n_ops-32_lr3e-03_E67cont_lbfgs | 742 | 10 | 102（101〜103） | 55.6（48.4〜66.3） | 23（21.6〜26.4） | 26.4（25.2〜30） | 7.9（5.15〜10.8） | 8.72（5.14〜10.8） | 57.8（56.8〜72.3） | 44.4（42.6〜50.2） | 5/0 | 1.6e-17 / 0 |

ポートのエネルギー：e58_closed_port.json の energy_groups の max_excess_over_bound（max_t (E_tot − E_tot(0) − W)/S。≤ 0 が受動的）の最大と，1e-10 を超えた行の数。今の PI 型の energy() は振動子の部分だけ（作用素の蓄積を含まない）なので，その行の値は境界の確かめにならない。重み非負の型は作用素の蓄積関数 Σ w z²/2 を含む（json の port.energy の札は台本の型の判定のままで oscillator_only と出る）。

## Bouc–Wen 記憶の系

重み非負の選択：1 段目の最良 pi_osc_nonneg-True_conservative-dg_dg_iters-2_energy_fix-True_input_interp-quadratic_n_ops-64_n_path-2_lr3e-04，延長 ['pi_osc_nonneg-True_conservative-dg_dg_iters-2_energy_fix-True_input_interp-quadratic_n_ops-128_n_path-2_lr3e-04', 'pi_osc_nonneg-True_conservative-dg_dg_iters-2_energy_fix-True_input_interp-quadratic_n_ops-64_n_path-2_lr1e-04']，上位 5 の 10 本の中央値（best_val_rmse）：n_ops-64_n_path-2_lr3e-04 0.0001604，n_ops-8_n_path-2_lr3e-03 0.0001669，n_ops-16_n_path-2_lr3e-04 0.0001683，n_ops-8_lr3e-03 0.0001637，n_ops-32_lr3e-04 0.000163。選んだ設定 pi_osc_nonneg-True_conservative-dg_dg_iters-2_energy_fix-True_input_interp-quadratic_n_ops-64_n_path-2_lr3e-04（10 本の中央値 0.00016035628533529132）

| モデル | 段 | 設定（置き場） | パラメータ | seed | interp | lowfreq | stop | step | amp50 | amp70 | arrow | 静止：比 | 静止した数 | 単体（接続の台本） | サンプルの接続 | 閉ループ 強制 標本/ポート | 硬い構造 標本/ポート | 発散 | ポートのエネルギーの超過の最大 / 破れた行 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 今の PI 型（Verlet，重みは自由） | 前 | pi_osc_input_interp-quadratic_n_ops-64_lr3e-03_E67cont | 806 | 10 | 191（175〜204） | 151（145〜582） | 150（138〜305） | 1.58e+03（1.57e+03〜1.66e+03） | 347（338〜365） | 550（527〜602） | 351（326〜381） | 0.465（0.131〜30.7） | 17/20 | – | – | 51.2（46.6〜67.6） / 50.3（45.5〜65.6） | 86.8（80.2〜105） / 74（67.5〜101） | 0/0 | 56.9 / 379 |
| 今の PI 型（Verlet，重みは自由） | 後 | pi_osc_input_interp-quadratic_n_ops-64_lr3e-03_E67cont_lbfgs | 806 | 10 | 182（175〜209） | 162（143〜3.1e+03） | 156（133〜220） | 1.56e+03（1.45e+03〜1.58e+03） | 349（340〜354） | 553（541〜668） | 346（343〜7.02e+03） | 0.542（0.198〜49.7） | 18/20 | – | – | 49.1（44.4〜60.3） / 47.4（43.6〜59.5） | 94.7（86.9〜180） / 81.9（68.7〜174） | 0/0 | 61.6 / 432 |
| PI 型（重み非負，dg＋energy_fix） | 前 | pi_osc_nonneg-True_conservative-dg_dg_iters-2_energy_fix-True_input_interp-quadratic_n_ops-64_n_path-2_lr3e-04_E67cont | 806 | 10 | 192（185〜197） | 145（136〜171） | 153（144〜163） | 1.6e+03（1.59e+03〜1.64e+03） | 351（334〜357） | 562（531〜584） | 358（344〜367） | 0.428（0.229〜0.488） | 20/20 | 0.428（0.229〜0.488），0/20 | 0.428（0.225〜0.499），0/60 | 40.6（32.7〜72.3） / 37.4（32.1〜68.3） | 86.2（76.6〜101） / 71.7（59.4〜99） | 0/0 | 2.01e-18 / 0 |
| PI 型（重み非負，dg＋energy_fix） | 後 | pi_osc_nonneg-True_conservative-dg_dg_iters-2_energy_fix-True_input_interp-quadratic_n_ops-64_n_path-2_lr3e-04_E67cont_lbfgs | 806 | 10 | 179（174〜186） | 154（137〜177） | 138（124〜152） | 1.57e+03（1.57e+03〜1.62e+03） | 349（330〜352） | 550（532〜574） | 352（336〜362） | 0.551（0.371〜0.678） | 20/20 | 0.551（0.371〜0.678），0/20 | 0.552（0.366〜0.685），0/60 | 36.6（32.6〜42.8） / 34.5（31.8〜40.1） | 87.4（76〜113） / 71.8（60.1〜99.8） | 0/0 | 4.63e-18 / 0 |

ポートのエネルギー：e58_closed_port.json の energy_groups の max_excess_over_bound（max_t (E_tot − E_tot(0) − W)/S。≤ 0 が受動的）の最大と，1e-10 を超えた行の数。今の PI 型の energy() は振動子の部分だけ（作用素の蓄積を含まない）なので，その行の値は境界の確かめにならない。重み非負の型は作用素の蓄積関数 Σ w z²/2 を含む（json の port.energy の札は台本の型の判定のままで oscillator_only と出る）。

## MR ダンパ

| モデル | 設定（置き場） | パラメータ | 試験誤差 [N]（報告用） | 閉ループ 超過 / 持続 / 発散の seed（物理のゼロ） | 最大比 | 負の仕事 / 定常の数 | 仕事の最小（正規化） | 残る力 |
|---|---|---|---|---|---|---|---|---|
| 今の PI 型（試験誤差で選んだ設定，参考） | pi_port_n_ops-64_vzero_lr3e-03_E67v | 469 | 8.25（7.96〜11.8）（30 本） | 0/0/0（10 seed） | <1 | 0 / 1120 | 0.712 | 1（1〜1） |
| 今の PI 型（検証誤差で選んだ設定） | pi_port_n_ops-32_vzero_lr3e-02_E67v | 405 | 8.29（8.02〜8.48）（30 本） | 0/0/0（10 seed） | <1 | 0 / 1120 | 0.838 | 1（1〜1） |
| PI 型（重み非負，速度の中心は物理の 0） | pi_port_nonneg-True_n_ops-64_vzero_lr1e-02_E67v | 469 | 8.49（8.17〜8.7）（30 本） | 0/0/0（10 seed） | <1 | 0 / 1120 | 0.728 | 1（1〜1） |

MR の重み非負の選択（検証誤差 val_rmse）：1 段目の最良 pi_port_nonneg-True_n_ops-32_n_path-2_vzero_lr1e-02，延長 ['pi_port_nonneg-True_n_ops-32_n_path-2_vzero_lr3e-02']，上位 5 の 10 本の中央値：pi_port_nonneg-True_n_ops-32_n_path-2_vzero_lr1e-02 7.7，pi_port_nonneg-True_n_ops-16_vzero_lr1e-02 7.747，pi_port_nonneg-True_n_ops-64_vzero_lr1e-02 7.689，pi_port_nonneg-True_n_ops-32_vzero_lr1e-02 7.724，pi_port_nonneg-True_n_ops-64_vzero_lr3e-03 7.733。選んだ設定 pi_port_nonneg-True_n_ops-64_vzero_lr1e-02
