# MR ダンパでの学習の時間（自動生成：scripts/e67_timing_mr_train.py と scripts/e67_timing_mr_table.py，jobs/E67_timing_mr.sh）

ベンチマークの学習の時間（timing_bw_train.md の「学習の 1 反復」，jobs/E67_timing_b.sh train）と同じ条件：1 スレッド，float64（SUBNET は学習と同じ float32 も），torch.compile（dynamic=False），compile の時間（初めの 2 反復）は除く，形を交互に測った 3 回の中央値（各回 5 反復の平均）。serverA（単一コア固定，nice 10，deepSI の venv），seed 0 の重み。

- RemaNet：runs_e67/mrdamper/hystport_relax-path_switch-sq_switch_eps-0.01_n_hyst-2_g_max-100_vzero_lr3e-03_E67v/s0（検証誤差で選んだ設定。形 {'batch': 16, 'T': 200, 'sample_steps': 3200, 'refresh': 25, 'lr': 0.003, 'n_params': 593}）
- SUBNET の既定の形：runs_e67/mrdamper/subnet_deepsi_nx6_h32_na20_lr3e-03_E67v/s0（{'batch': 256, 'T': 50, 'nb': 20, 'na': 20, 'nx': 6, 'hidden': 32, 'feedthrough': False, 'lr': 0.003, 'n_params': 5690}）
- 同時刻の入力を加えた SUBNET：runs_e67/mrdamper/subnet_deepsi_nx10_h64_na20_lr3e-03_ft_E67v/s0（{'batch': 256, 'T': 50, 'nb': 20, 'na': 20, 'nx': 10, 'hidden': 64, 'feedthrough': True, 'lr': 0.003, 'n_params': 18547}）

## Adam の 1 反復

RemaNet は scripts/mrdamper.py の 1 反復のまま（200 点の区間 16 本，損失 → 逆伝播 → 勾配の大きさの切り詰め → Adam → 学習率の更新）。SUBNET は deepSI の fit の 1 反復と同じ（50 点の区間 256 本，過去 20 点でエンコーダ，AdamW）。

| 形 | 内容 | 1 反復 [s] | 順伝播・逆伝播・更新 [s] | 準備（compile を含む）[s] |
|---|---|---|---|---|
| rema_trainpy | RemaNet：学習に用いた形（mrdamper.py --compile，_parts を compile） | 0.1400 | 0.0657, 0.0733, 0.0010 | 93.8 |
| rema_eager | RemaNet：eager（参考） | 0.9712 | 0.3352, 0.6201, 0.0014 | 2.1 |
| subnet_default_eager_fp64 | SUBNET，既定の形（eager，fp64，256 × 50） | 0.0392 | 0.0191, 0.0192, 0.0009 | 0.1 |
| subnet_default_module_fp64 | SUBNET，既定の形（module，fp64，256 × 50） | 0.0347 | 0.0160, 0.0178, 0.0009 | 34.5 |
| subnet_default_eager_fp32 | SUBNET，既定の形（eager，fp32，256 × 50） | 0.0260 | 0.0120, 0.0131, 0.0009 | 0.1 |
| subnet_default_module_fp32 | SUBNET，既定の形（module，fp32，256 × 50） | 0.0220 | 0.0101, 0.0110, 0.0009 | 33.6 |
| subnet_ft_eager_fp64 | SUBNET，同時刻の入力あり（eager，fp64，256 × 50） | 0.0803 | 0.0370, 0.0420, 0.0012 | 0.2 |
| subnet_ft_module_fp64 | SUBNET，同時刻の入力あり（module，fp64，256 × 50） | 0.0669 | 0.0265, 0.0394, 0.0011 | 30.1 |
| subnet_ft_eager_fp32 | SUBNET，同時刻の入力あり（eager，fp32，256 × 50） | 0.0460 | 0.0212, 0.0236, 0.0012 | 0.1 |
| subnet_ft_module_fp32 | SUBNET，同時刻の入力あり（module，fp32，256 × 50） | 0.0382 | 0.0153, 0.0218, 0.0011 | 29.7 |

- RemaNet の区間の初期状態の回し直し（25 反復ごと，1600 点を勾配なしで回す。学習に用いた形）：1 回 0.1429 s，反復あたり 0.0057 s。上の 1 反復の時間には入れていない

比（RemaNet ／ SUBNET，Adam の 1 反復）：

| SUBNET の形 | RemaNet：学習に用いた形（rema_trainpy） | RemaNet：eager（rema_eager，参考） |
|---|---|---|
| subnet_default_eager_fp64 | 3.57 | 24.76 |
| subnet_default_module_fp64 | 4.03 | 27.95 |
| subnet_default_eager_fp32 | 5.38 | 37.32 |
| subnet_default_module_fp32 | 6.38 | 44.23 |
| subnet_ft_eager_fp64 | 1.74 | 12.10 |
| subnet_ft_module_fp64 | 2.09 | 14.51 |
| subnet_ft_eager_fp32 | 3.04 | 21.09 |
| subnet_ft_module_fp32 | 3.67 | 25.44 |

- 参考：ベンチマーク（1 周期）では，学習に用いた形の RemaNet（1.0936 s）が SUBNET の subnet_module_256x50 の 16.9 倍，subnet_eager_256x50 の 14.1 倍，subnet_whole_256x50 の 20.0 倍，subnet_module_128x100 の 13.5 倍，subnet_eager_128x100 の 11.5 倍だった（timing_bw_train.md）
- MR の 1 反復の比が小さいのは，MR の RemaNet が速度を入力とする形で，小刻み（サブステップ）もニュートン法の反復もないためと考えられる。1 反復で回す標本の数は RemaNet が 16 × 200 = 3200，SUBNET が 256 × 50 = 12800（ほかに過去 20 点のエンコーダ）

## L-BFGS の 1 巡（max_iter 20）

学習と同じ L-BFGS（lr 1，history 50，strong Wolfe）と同じ損失（当てはめの区間 [0, 1600) を全長で回し，[50, 1600) の二乗誤差の平均）。float64。RemaNet は Adam の段の最良の重み（best_adam.pt）から，SUBNET は Adam の段の重み（best_state.pt）から始める。続けて回した巡のうち，1 巡目（compile を含む）を除いた巡の中央値。巡ごとに損失の評価の回数が違うので，評価 1 回あたりも示す。

| モデル | 1 巡 [s] | 評価 1 回 [s] | 巡ごとの（時間 [s]，評価の回数） |
|---|---|---|---|
| RemaNet（学習に用いた形，_parts を compile） | 25.58 | 1.1120 | (101.06, 22)，(26.26, 24)，(25.58, 23)，(23.40, 21) |
| subnet_default（eager，fp64） | 8.03 | 0.3822 | (8.18, 22)，(8.03, 21)，(8.76, 22)，(7.92, 21) |
| subnet_ft（eager，fp64） | 8.61 | 0.3914 | (8.53, 22)，(8.20, 21)，(9.21, 22)，(8.61, 22) |

比（RemaNet ／ SUBNET，L-BFGS）：

| SUBNET の形 | 1 巡 | 評価 1 回 |
|---|---|---|
| subnet_default | 3.19 | 2.91 |
| subnet_ft | 2.97 | 2.84 |

## 参考：学習全体の壁時計の時間（各 run の result.json の記録）

1 seed あたりの時間の，seed にわたる中央値（括弧は最小〜最大）。計算機は seed ごとに違い，ほかの計算と CPU を分け合っていたので，上の 1 反復の測定ほど条件はそろっていない。

| 学習 | 段 | seed の数 | 中央値 [s] | 範囲 [s] | 計算機（seed の数） |
|---|---|---|---|---|---|
| MR：RemaNet（Adam 3000 反復 ＋ L-BFGS 20 巡，1 つの run） | 全体 | 30 | 1967 | 1588〜4739 | io（8），serverD（17），serverE（5） |
| MR：RemaNet（Adam 3000 反復 ＋ L-BFGS 20 巡，1 つの run） | Adam | 30 | 1073 | 816〜2539 | io（8），serverD（17），serverE（5） |
| MR：SUBNET の既定の形（deepSI の Adam 3000 反復 ＋ L-BFGS 20 巡） | 全体 | 30 | 301 | 255〜669 | serverD（23），serverE（6），serverM（1） |
| MR：SUBNET の既定の形（deepSI の Adam 3000 反復 ＋ L-BFGS 20 巡） | Adam | 30 | 98 | 84〜208 | serverD（23），serverE（6），serverM（1） |
| MR：SUBNET の既定の形（deepSI の Adam 3000 反復 ＋ L-BFGS 20 巡） | L-BFGS | 30 | 204 | 166〜461 | serverD（23），serverE（6），serverM（1） |
| MR：同時刻の入力を加えた SUBNET（同上） | 全体 | 30 | 468 | 415〜493 | serverA（30） |
| MR：同時刻の入力を加えた SUBNET（同上） | Adam | 30 | 245 | 194〜251 | serverA（30） |
| MR：同時刻の入力を加えた SUBNET（同上） | L-BFGS | 30 | 232 | 216〜250 | serverA（30） |
| ベンチマーク（1 周期）：RemaNet（Adam 100 エポック → 続き 150 エポック → L-BFGS 30 巡） | Adam（100 エポック） | 10 | 10477 | 10477〜10477 | serverA（10） |
| ベンチマーク（1 周期）：RemaNet（Adam 100 エポック → 続き 150 エポック → L-BFGS 30 巡） | Adam（続き 150 エポック） | 10 | 14628 | 14628〜14628 | serverA（10） |
| ベンチマーク（1 周期）：RemaNet（Adam 100 エポック → 続き 150 エポック → L-BFGS 30 巡） | L-BFGS | 10 | 86945 | 84393〜89396 | 記録なし（10） |
| ベンチマーク（1 周期）：SUBNET（deepSI の Adam 150000 反復 → L-BFGS 30 巡） | Adam | 10 | 9866 | 3551〜14022 | serverD（4），serverM（3），serverA（2），serverC（1） |
| ベンチマーク（1 周期）：SUBNET（deepSI の Adam 150000 反復 → L-BFGS 30 巡） | L-BFGS | 10 | 1093 | 1060〜1125 | 記録なし（10） |

- MR の RemaNet は Adam と L-BFGS を 1 つの run で回し，result.json に全体（train_time_s）と Adam の段（adam_time_s）を残している。L-BFGS の段は差で，中央値どうしの差は 894 s。どれも CPU の 1 スレッド。上で測った 1 巡の時間の 20 倍より長いのは，巡ごとの検証（3499 点の自由走行）と，計算機の違い・ほかの計算との CPU の分け合いが入るためと考えられる。Adam の段にも 50 反復ごとの検証と 25 反復ごとの回し直しが入る
- MR の SUBNET は，deepSI の Adam の段（元の run）と L-BFGS の段（_lbfgs の run）の和を _lbfgs の result.json の train_time_s に書いている。どれも CPU の 1 スレッド
- ベンチマークの RemaNet の Adam の 2 つの段は，10 seed を 1 枚の GPU（A100）でまとめて学習した（result.json の args.stacked）。train_time_s は 10 本をまとめた時間で，全 seed で同じ値。1 seed あたりの時間は記録なし（10 で割った値は目安にしかならない）
- ベンチマークの RemaNet の L-BFGS の段は CPU の 1 スレッドで seed ごとに回した（jobs/E67_README.md の仕上げの割り当てでは serverC）。result.json に計算機の名前はない
- ベンチマークの SUBNET は CPU の 1 スレッドで seed ごとに回した。L-BFGS の段（jobs/E67_README.md の仕上げの割り当てでは serverB）の result.json に計算機の名前はない
- ベンチマークの値は学習の段の構成（反復の数，データの長さ，GPU と CPU）が MR と違うので，MR の値と直接は比べられない
