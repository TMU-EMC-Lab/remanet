# E67：Bouc–Wen の物理モデル（boucwen_phys）の学習し直し（自動生成：scripts/e67_phys.py table）

値は seed の中央値（最小〜最大）。閉ループは % で，定義は scripts/e67_closed_table.py（強制 24 条件，荷重と除荷 6，硬い構造 8，発散は seed × 70 条件の合計（標本 / ポート））。
記憶の系の接続は scripts/check_memory_baselines.py（e67_paper_aggregates の summarize_sampled と同じ数え方）。

## boucwen_v1_1p

選んだ設定：boucwen_phys_lin_init-False_lr1e-03（学習率 0.001，線形モデルからの初期化 なし，選択用 10 seed の検証の中央値 8.395 µm）。1 段目の最良 boucwen_phys_lr1e-03，延長 None，上位 5 ['boucwen_phys_lr1e-03', 'boucwen_phys_lr3e-03', 'boucwen_phys_lin_init-False_lr1e-03', 'boucwen_phys_lin_init-False_lr3e-03', 'boucwen_phys_lr3e-04']

探索の候補（1 段目の 3 seed の中央値，絞り込みの 10 seed の中央値 [µm]，失敗の seed）：

| 設定 | 格子 | 3 seed | 10 seed | 失敗（選択用 100〜109） |
|---|---|---|---|---|
| boucwen_phys_lr1e-04 | 延長 | 62.827 | – | 0 |
| boucwen_phys_lin_init-False_lr1e-04 | 延長 | – | – | s100：val never finite；s103：val never finite；s104：val never finite |
| boucwen_phys_lr3e-04 | 格子 | 8.406 | 8.405 | 0 |
| boucwen_phys_lin_init-False_lr3e-04 | 格子 | 237.174 | – | s100：val never finite；s103：val never finite；s104：val never finite |
| boucwen_phys_lr1e-03 | 格子 | 8.387 | 8.397 | 0 |
| boucwen_phys_lin_init-False_lr1e-03 | 格子 | 8.398 | 8.395 | s100：val never finite；s103：val never finite；s104：val never finite |
| boucwen_phys_lr3e-03 | 格子 | 8.392 | 8.400 | 0 |
| boucwen_phys_lin_init-False_lr3e-03 | 格子 | 8.403 | 8.404 | s100：val never finite；s103：val never finite；s104：val never finite |
| boucwen_phys_lr1e-02 | 延長 | 8.466 | – | 0 |
| boucwen_phys_lin_init-False_lr1e-02 | 延長 | 8.486 | – | s100：val never finite；s103：val never finite；s104：val never finite |

| 段 | seed | multisine [µm] | sinesweep [µm] | 強制 標本 | 強制 ポート | 荷重と除荷 標本 | 荷重と除荷 ポート | 硬い構造 標本 | 硬い構造 ポート | 発散 |
|---|---|---|---|---|---|---|---|---|---|---|
| 仕上げの前 | 9 | 46.4（2.27〜668）（有限でない 1） | 74.5（2.96〜666） | 37.8（7.54〜317） | 37.7（0.788〜334） | 14.9（0.0792〜46） | 14.9（0.0433〜46） | 60.5（58.3〜360） | 65.8（2.44〜447） | 5/1 |
|  | 失敗 | s8：11-29 18:42:23 FAIL stage1 "failed": "val never finite" |
| 仕上げのあと | 9 | 2.26（2.24〜668）（有限でない 1） | 2.8（2.5〜655） | 7.31（7.2〜206） | 0.523（0.404〜210） | 0.464（0.118〜39.1） | 0.366（0.0577〜39.1） | 58.9（58.4〜147） | 3.05（2.73〜147） | 4/0 |
|  | 失敗 | s8：11-29 18:42:23 FAIL stage1 "failed": "val never finite" |

## boucwen_mem_v1

選んだ設定：boucwen_phys_lr3e-04（学習率 0.0003，線形モデルからの初期化 あり，選択用 10 seed の検証の中央値 8.248 µm）。1 段目の最良 boucwen_phys_lr3e-04，延長 boucwen_phys_lr1e-04，上位 5 ['boucwen_phys_lr3e-04', 'boucwen_phys_lr1e-03', 'boucwen_phys_lin_init-False_lr1e-03', 'boucwen_phys_lr3e-03', 'boucwen_phys_lin_init-False_lr3e-03']

探索の候補（1 段目の 3 seed の中央値，絞り込みの 10 seed の中央値 [µm]，失敗の seed）：

| 設定 | 格子 | 3 seed | 10 seed | 失敗（選択用 100〜109） |
|---|---|---|---|---|
| boucwen_phys_lr1e-04 | 延長 | 80.158 | – | 0 |
| boucwen_phys_lin_init-False_lr1e-04 | 延長 | 375.875 | – | s100：val never finite；s103：val never finite |
| boucwen_phys_lr3e-04 | 格子 | 8.249 | 8.248 | 0 |
| boucwen_phys_lin_init-False_lr3e-04 | 格子 | 24.554 | – | s100：val never finite；s103：val never finite |
| boucwen_phys_lr1e-03 | 格子 | 8.255 | 8.273 | 0 |
| boucwen_phys_lin_init-False_lr1e-03 | 格子 | 8.261 | 8.265 | s100：val never finite；s103：val never finite |
| boucwen_phys_lr3e-03 | 格子 | 8.427 | 8.428 | 0 |
| boucwen_phys_lin_init-False_lr3e-03 | 格子 | 8.488 | 8.416 | s100：val never finite；s103：val never finite |
| boucwen_phys_lr1e-02 | 延長 | 491.247 | – | 0 |
| boucwen_phys_lin_init-False_lr1e-02 | 延長 | 11.006 | – | s100：val never finite；s103：val never finite |

| 段 | seed | interp | lowfreq | stop | step | amp50 | amp70 | arrow | 静止：比 | 静止 | 強制 標本 | 強制 ポート | 荷重と除荷 標本 | 荷重と除荷 ポート | 硬い構造 標本 | 硬い構造 ポート | 発散 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 仕上げの前 | 10 | 2.64（2.48〜3.08） | 3.9（2.04〜203） | 1.93（1.79〜2.22） | 32（21.4〜1.66e+03） | 5.95（5.36〜6.29） | 18.3（13.9〜22.8） | 4.56（4.22〜5.05） | 0.998（-0.0658〜1） | 20/20 | 3.69（3.53〜220） | 0.389（0.248〜210） | 0.109（0.03〜25.9） | 0.111（0.0318〜45.4） | 81.3（81.1〜260） | 5.61（4.89〜217） | 12/2 |
|  | サンプルの接続 | 比 0.996（-0.0662〜1），静止 40/60，超過の seed 10/10，発散 2/60；硬い構造 (3, 3)：自励の seed 10/10，残る振動の中央値 354 µm（真 0.0012 µm），上界に対する超過の最大 285 | | | | | | | | | | | | | | | | |
| 仕上げのあと | 10 | 2.56（2.39〜2.67） | 3.83（2.04〜203） | 1.92（1.79〜2.37） | 30.9（21.4〜1.66e+03） | 5.63（5.22〜6.29） | 17.9（13.9〜21.9） | 4.23（4.21〜4.59） | 0.999（-0.0658〜1） | 20/20 | 3.57（3.53〜220） | 0.261（0.231〜210） | 0.103（0.0598〜25.9） | 0.0995（0.0223〜45.4） | 81.6（81.2〜260） | 6.6（4.89〜217） | 12/2 |
|  | サンプルの接続 | 比 0.996（-0.0662〜1.01），静止 40/60，超過の seed 10/10，発散 2/60；硬い構造 (3, 3)：自励の seed 10/10，残る振動の中央値 365 µm（真 0.0012 µm），上界に対する超過の最大 285 | | | | | | | | | | | | | | | | |

