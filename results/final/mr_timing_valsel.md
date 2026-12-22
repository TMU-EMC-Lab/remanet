# MR ダンパの 1 刻みの推論時間と演算の数（検証誤差で選んだ設定，自動生成：scripts/e67_timing_b_table.py）

条件：1 スレッド，float64，推論はバッチ 1・勾配なし，torch.compile（dynamic=False）は 1 標本の関数に，compile の時間は除く，交互に測った 3 回の中央値。計算機は serverA（単一コア固定，nice 10，deepSI の venv）。seed 0 の重み。演算の数は 1 刻みあたり（積和は行列積の積和の数，要素は要素ごとの演算の要素数，演算は計算の op の数）。

> **注記（公開にあたって追記）**：論文の Table 9 と Table S12 の MR ダンパの列は，この表の値である。SUBNET (current input)（10,703 パラメータ，109.8 µs）は `mr_subnet_ft_tables.md` にある。この表の e67v_subnet は既定の SUBNET（直達なし）である。

| 鍵 | モデル | パラメータ数 | 最も速い形 | 時間 [µs/刻み] | 積和 | 要素 | 演算 | 全 op | 測った形と時間 |
|---|---|---|---|---|---|---|---|---|---|
| e67v_rema | RemaNet（検証誤差で選んだ設定，形 1） | 593 | compile | 80.6 | 3283 | 908 | 259 | 313 | old_eager 2388.1，eager 1202.5，compile 80.6 |
| e67v_rema_none | RemaNet の緩和なし（検証誤差で選んだ主の設定） | 495 | compile | 74.6 | 3105 | 882 | 250 | 301 | old_eager 2341.6，eager 1178.2，compile 74.6 |
| e67v_phnn_rk4 | pH NN（RK4，検証誤差で選んだ設定，形 1） | 2041 | compile_analytic | 146.3 | 18876 | 1179 | 189 | 343 | old_eager 2198.8，eager 1818.9，eager_analytic 1176.8，compile_analytic 146.3，compile 1342.6 |
| e67v_phnn_dg | pH NN（離散勾配，検証誤差で選んだ設定，形 1） | 846 | compile | 194.1 | 13232 | 1549 | 441 | 688 | old_eager 2407.8，eager 2382.8，compile 194.1 |
| e67v_ren | 受動 REN（検証誤差で選んだ設定，形 1） | 9637 | compile_nosimd | 138.8 | 5011 | 2212 | 136 | 714 | old_eager 1367.7，eager 1314.6，compile_nosimd 138.8，eager_func 1409.9，compile_func 2459.7 |
| e67v_dmlp | DMLP（検証誤差で選んだ設定，形 1） | 5942 | eager | 49.0 | 2632 | 132 | 13 | 20 | old_eager 105.4，eager 49.0，compile 57.3 |
| e67v_subnet | SUBNET（検証誤差で選んだ設定，L-BFGS あり，形 1） | 2878 | compile | 88.8 | 5614 | 139 | 18 | 33 | eager 140.0，compile 88.8 |
| floor | 下限の目安（ほぼ計算しない関数） | – | eager | 12.5 | – | – | – | – | eager 12.5，compile 22.5 |

演算の数は eager の形（RK4 の pH NN は解析的な勾配の形 eager_analytic。自動微分の形は数えられなかった）。

RemaNet / SUBNET：時間 0.91 倍，パラメータ数 0.21 倍，積和 0.58 倍
RemaNet / 緩和なし：時間 80.6 / 74.6 µs，パラメータ数 593 / 495
