
## bw

| 行 | ラベル | パラメータ数 | 演算の数 | 時間 [µs/刻み] | 使った変種 |
|---|---|---|---|---|---|
| prop_none | 提案（緩和なし，E39cont） | 1026 | 1e+05 | 443 | compile |
| prop_path | 提案（静止で 0 の緩和，g_max 10，E55cont） | 1379 | 1.1e+05 | 493 | compile |
| phnn_rk4 | pH NN（RK4，状態 3） | 2075 | 1.8e+04 | 383 | compile_analytic |
| phnn_dg | pH NN（離散勾配，状態 3，補正あり，速度の出力） | 2075 | 3.1e+04 | 197 | compile |
| ren_contract | 縮小 REN（状態 16，64） | 9715 | 7.2e+03 | 93.2 | compile_nosimd |
| ren_passive | 受動 REN（状態 16，64） | 9637 | 7.2e+03 | 96.2 | compile_nosimd |
| e67_rema | RemaNet（E67，sq ε 0.01，1 周期の最終の設定） | 443 | 3.7e+04 | 452 | compile |
| e67_phnn_rk4 | pH NN（RK4，E67 の選んだ大きさ） | 4555 | 3.9e+04 | 606 | compile_analytic |
| e67_phnn_dg | pH NN（離散勾配，E67 の選んだ大きさ） | 9047 | 1.3e+05 | 490 | compile |
| e67_ren_contract | 縮小 REN（E67 の選んだ大きさ） | 38371 | 2.8e+04 | 144 | compile_nosimd |
| e67_ren_passive | 受動 REN（E67 の選んだ大きさ） | 9637 | 7.2e+03 | 145 | compile_nosimd |
| subnet | SUBNET（既定の大きさ，150k 反復） | 10638 | 2.1e+04 | 93.5 | compile |
| e67_subnet | SUBNET（E67 の選んだ大きさ） | 10638 | 2.1e+04 | 94.6 | compile |

## mr

> **注記（公開にあたって追記）**：この節の行は，**テスト誤差**で設定を選んだときの計測で，論文の表には使っていない。論文の MR ダンパの推論時間（Table 9，Table S12）は，検証誤差で選んだ設定の計測で，`mr_timing_valsel.md` にある（SUBNET (current input) は `mr_subnet_ft_tables.md`）。上の `bw` の節の `e67_` の行は論文の値である。

| 行 | ラベル | パラメータ数 | 演算の数 | 時間 [µs/刻み] | 使った変種 |
|---|---|---|---|---|---|
| prop_input | 提案（静止で正の緩和） | – | 5.7e+03 | 82.2 | compile |
| ren | 受動 REN（4，16） | – | 5.5e+02 | 58.5 | compile_nosimd |
| subnet | SUBNET（既定の大きさ，3000 反復） | – | 2.1e+04 | 88.9 | compile |
| e67_rema | RemaNet（E67，sq ε 0.01，形 1） | – | 5.9e+03 | 82 | compile |
| e67_phnn_rk4 | pH NN（RK4，E67 の選んだ大きさ，形 1） | – | 8.4e+03 | 132 | compile_analytic |
| e67_phnn_dg | pH NN（離散勾配，E67 の選んだ大きさ，形 1） | – | 3.4e+04 | 208 | compile |
| e67_ren | 受動 REN（E67 の選んだ大きさ，形 1） | – | 5.6e+02 | 62.8 | compile_nosimd |
| e67_dmlp | DMLP（E67 の選んだ大きさ，形 1） | – | 2.8e+03 | 56 | compile |
| e67_subnet | SUBNET（E67 の選んだ大きさ，形 1） | – | 2.1e+04 | 89.7 | compile |
