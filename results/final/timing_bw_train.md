# ベンチマーク（Bouc–Wen の 1 周期）の推論と学習の時間（自動生成：scripts/e67_timing_b_table.py，jobs/E67_timing_b.sh bw・train）

推論：1 スレッド，float64，推論はバッチ 1・勾配なし，torch.compile（dynamic=False）は 1 標本の関数に，compile の時間は除く，交互に測った 3 回の中央値。学習：1 スレッド，float64，torch.compile（dynamic=False）は 1 標本の関数に，compile の時間は除く，交互に測った 3 回の中央値。serverA（単一コア固定，nice 10，deepSI の venv），seed 0 の重み。

## 推論（1 刻み）

| 鍵 | モデル | パラメータ数 | eager [µs/刻み] | compile [µs/刻み] |
|---|---|---|---|---|
| prop_none | RemaNet（E67，緩和なし，1 周期，仕上げの前） | 330 | 19177.1 | 411.4 |
| prop_path | RemaNet（E67，sq ε 0.01，1 周期，仕上げの前） | 443 | 19815.2 | 457.4 |
| subnet | SUBNET（既定の大きさ，150k 反復） | 10638 | 140.2 | 91.5 |
| floor | 下限の目安（ほぼ計算しない関数） | – | 13.3 | 24.0 |

- コンパイル済みの関数を 1 回呼ぶ時間（floor の compile，ほぼ計算しない関数）：24.0 µs
- 緩和による推論時間の増加（compile）：緩和なし 411.4 µs → 緩和あり 457.4 µs（11.2% 増）

## 学習の 1 反復

提案：boucwen_v1_1p/phhyst_n_path-2_dg_iters-2_energy_fix-True_sym-True_input_interp-quadratic_relax-path_g_max-10_switch-sq_switch_eps-0.01_n_hyst-1_width-8_lr3e-03_E67cont/s0（形 {'batch': 128, 'T': 100, 'n_lag': 50, 'sample_steps': 12800}）。SUBNET：runs/boucwen_v1_1p/subnet_deepsi_default_150k/s0。

| 形 | 内容 | 1 反復 [s] | 順伝播・逆伝播・更新 [s] |
|---|---|---|---|
| prop_trainpy | 提案：train.py のまま（model.step を compile） | 1.0936 | 0.4915, 0.6004, 0.0017 |
| prop_sample | 提案：1 標本の関数とエンコーダを compile | 1.4734 | 0.8788, 0.5907, 0.0015 |
| prop_eager | 提案：eager（参考） | 8.6676 | 3.2106, 5.4709, 0.0055 |
| subnet_module_256x50 | SUBNET（module，256 × 50） | 0.0649 | 0.0261, 0.0376, 0.0012 |
| subnet_eager_256x50 | SUBNET（eager，256 × 50） | 0.0774 | 0.0359, 0.0403, 0.0013 |
| subnet_whole_256x50 | SUBNET（whole，256 × 50） | 0.0548 | 0.0195, 0.0341, 0.0012 |
| subnet_module_128x100 | SUBNET（module，128 × 100） | 0.0812 | 0.0346, 0.0454, 0.0012 |
| subnet_eager_128x100 | SUBNET（eager，128 × 100） | 0.0950 | 0.0427, 0.0509, 0.0013 |

比（提案 / SUBNET）：

| SUBNET の形 | 提案：1 標本の関数とエンコーダを compile（prop_sample） | 提案：train.py のまま（prop_trainpy） |
|---|---|---|
| subnet_module_256x50 | 22.7 | 16.9 |
| subnet_eager_256x50 | 19.0 | 14.1 |
| subnet_whole_256x50 | 26.9 | 20.0 |
| subnet_module_128x100 | 18.1 | 13.5 |
| subnet_eager_128x100 | 15.5 | 11.5 |

- 原稿の「18 倍・23 倍」は prop_sample（1.473 s）を SUBNET の module の形で割った値：128 × 100（区間 128 本 × 長さ 100）で 18.1 倍，256 × 50 で 22.7 倍。

