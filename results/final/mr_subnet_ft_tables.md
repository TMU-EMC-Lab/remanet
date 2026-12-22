# MR ダンパ：SUBNET の直達あり（y_k = h(x_k, u_k)，feedthrough=True）の行（自動生成：scripts/e67_subnet_ft.py table）

手順は今の SUBNET と同じ（24 設定 × seed 100〜102 → 延長 → 上位 5 × seed 103〜109 → 10 本の中央値。Adam 3000 反復＋L-BFGS）。値は報告の 30 seed（0〜29）の中央値（最小〜最大）[N]。閉ループは seed 0〜9（168 配置，float64，代数ループはニュートン法と二分法，許容 1e-13）。列の定義は mr_valsel_tables.md と同じ。

| モデル | 選び方 | 設定 | パラメータ数 | seed | 試験誤差 [N] | 検証誤差 [N] | 超過 | 持続 | 発散 | 最大比 | 負の仕事 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SUBNET（直達あり） | 検証誤差 | subnet_deepsi_nx10_h64_na20_lr3e-03_ft_E67v_lbfgs | 10703 | 30 | 4.46（3.6〜7.23） | 2.89（2.69〜3.17） | 10 | 6 | 5 | 54.8 | 7/1120 |
|  | テスト誤差 | subnet_deepsi_nx16_h128_na50_lr1e-03_ft_E67v_lbfgs | 40131 | 30 | 4.34（3.2〜8.33） | 2.96（2.78〜3.25） | 10 | 6 | 5 | 102 | 4/1120 |

## 閉ループのゼロごと（seed 0〜9 のうち，起きた seed の数）

| 選び方 | ゼロ | 超過 | 持続 | 発散 | 最大比（自由振動） |
|---|---|---|---|---|---|
| val | 学習の平均のゼロ | 10 | 6 | 5 | 54.8 |
| val | 物理的なゼロ | 8 | 3 | 5 | 4.41 |
| test | 学習の平均のゼロ | 10 | 6 | 5 | 102 |
| test | 物理的なゼロ | 9 | 6 | 5 | 105 |

## 推論時間（serverA の 1 コア，scripts/e67_timing_b.py と同じ測り方，seed 0）

> **注記（公開にあたって追記）**：論文の Table 9 と Table S12 の SUBNET (current input) は，e67v_subnet_ft の行（109.8 µs）である。ほかのモデルの論文の値は `mr_timing_valsel.md` にある。

| 鍵 | 最も速い形 | 時間 [µs/刻み] | 測った形と時間 |
|---|---|---|---|
| e67v_rema | compile | 81.4 | old_eager 2411.3，eager 1264.3，compile 81.4 |
| e67v_subnet | compile | 101.4 | eager 153.1，compile 101.4 |
| e67v_subnet_ft | compile | 109.8 | eager 181.1，compile 109.8 |
| floor | eager | 13.6 | eager 13.6，compile 26.8 |
