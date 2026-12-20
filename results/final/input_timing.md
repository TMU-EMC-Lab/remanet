# 開ループの試験で，出力 y_k が入力のどの時刻まで使うか（実装のとおり）

コードを読んで確かめた（計算はしていない）。添字はデータの標本の番号で，y_k はデータの y[k] と比べる予測である。

## 結論

- 出力より先の入力（y_k の予測に u_{k+1}）を使うモデルはない。Bouc–Wen でも MR ダンパでも，どのモデルも y_k は u_k までか u_{k−1} までである。
- RemaNet（Bouc–Wen）は y_k が u_k まで。原稿の x_{k+1} = F(x_k, u_{k−1}, u_k, u_{k+1})，y_{k+1} = b q_{k+1} + y0 は，データの y[k+1] と比べる予測であり，添字は実装と合っている。
- u_{k−1} までしか使わないのは，SUBNET（両方のデータ）と，Bouc–Wen の受動 REN（ren_passive_vel）の 2 つである。ほかはすべて u_k まで使う。
- MR の RemaNet は y_k = s r (c Δq_k + f̄_k) + F0，Δq_k = g u_k で，u_k まで使う。u_k は標本 k から k+1 までの区間で一定の速度として扱っている。記録の速度が瞬時値か区間の平均かは，データの出どころの説明には書かれていない。

## 回し方（全モデルに共通）

- Bouc–Wen（`oscsysid/train.py` の simulate，`scripts/train_stacked.py` の simulate_shared，`scripts/eval_lit.py` の free_run，`scripts/eval_hyst.py` の rollout。どれも同じ順）
  - 各 k で，まず ŷ_k = output(x_k, u_k) を出し，y[k] と比べる。
  - 次に x_{k+1} = step(x_k, u_k, u_{k+1}) とする。u_{k+1} を渡すのは `uses_next_input` が真のモデル（線形・2 次の補間）だけで，ほかは step(x_k, u_k)。
  - よって ŷ_k が使う入力は，output が直接見る u_k と，x_k を作った step（x_{k−1} → x_k）が見た入力までである。補間する型でも，x_{k−1} → x_k の step が見る最も新しい入力は u_k である。
  - 初期状態：学習・検証と記憶の系の試験では，エンコーダが実測の u[0..n_lag−1]，y[0..n_lag−1]（n_lag = 50）から x_{n_lag} を推定し，k = n_lag から予測する。文献の試験（eval_lit）は「入力 0・出力 0」の履歴から始める。
  - 2 次の補間の型は u_{k−1} を状態の最後に持ち回る。最初の 1 歩の u_{k−1} は，エンコーダが出した状態の値（推定値）である。
- MR ダンパ（`scripts/mrdamper.py` の run。閉ループ以外の評価もこれ）
  - 各 k で ŷ_k = output(x_k, u_k)，x_{k+1} = step(x_k, u_k)。状態 0 から始める（当てはめの損失は 50 点目から）。
  - どのモデルも次の入力は使わない（`uses_next_input` は偽）。標本の間の入力は u_k で一定（0 次ホールド）である。

## Bouc–Wen（力 → 変位）

| モデル | (1) ŷ_k が使う最も新しい入力 | (2) 標本の間の入力の再構成 | (3) 根拠 |
|---|---|---|---|
| RemaNet（phhyst） | u_k | 2 次（u_{k−1}, u_k, u_{k+1} を通る式で区間 [k, k+1] を補間） | `models.PHHyst._u_at`・`step`（u_{k−1} は状態の最後）。output="position"：ŷ_k = Bᵀq_k + y_bias（x_k だけ） |
| 内部変数の発展則を学習する型（phhyst_mlpz） | u_k | 2 次（条件名の input_interp-quadratic） | `greybox.PHHystMLPz`（PHHyst を継承。出力は Bᵀq + b） |
| PI 型（pi_osc） | u_k | 2 次 | `opnn._OpOsc`（PHHyst を継承，位置の出力） |
| 非負の PI 型（pi_osc nonneg） | u_k | 2 次 | 同上（条件名の input_interp-quadratic） |
| Preisach 型（preisach_osc） | u_k | 2 次 | 同上 |
| 物理モデル（boucwen_phys） | u_k | 2 次（既定 input_interp="quadratic"） | `phys.BoucWenPhys._u_at`・`step`，ŷ_k = Y_k + y0 |
| pH NN（RK4，phnn） | u_k | 線形（u_k と u_{k+1}。RK4 の中間の段は平均） | `models.PHNN.step`（input_interp="linear"）。出力は general（Cx + MLP(x)，直達なし） |
| pH NN（離散勾配，phnn_dg） | u_k | 線形 | `phnn_dg.PHNNDG`（input_interp="linear"，出力は既定の general） |
| 状態空間 NN（ssnn） | u_k | なし（step(x_k, u_k)） | `models.SSNN.output` = Cx + Du + MLP([x; u])（直達あり） |
| GRU，LSTM | u_k | なし | `rnn_cells.RNN`：h_{k+1} = cell(u_k, h_k)，ŷ_k = W[h_k; u_k] + b（直達あり） |
| NARX | u_k | なし | `narx.NARX`（nk = 0）：回帰ベクトル [ŷ_{k−1..k−na}, u_k, u_{k−1..k−nb}] |
| 縮小 REN（ren_contract） | u_k | なし | `ren.RENContract`：ŷ_k = C2 x_k + D21 w_k + D22 u_k（w_k も u_k に依存） |
| 受動 REN（ren_passive_vel） | **u_{k−1}** | なし | `ren.RENPassiveVel`：ŷ_k = q_k + b，q_{k+1} = q_k + g v_k，v_k は u_k に依存。ŷ_k は q_k だけを見る |
| SUBNET（deepSI，subnet_deepsi） | **u_{k−1}** | なし | `scripts/deepsi_subnet.py`（feedthrough=False，lookahead=False）：ŷ_k = h(x_k)，x_{k+1} = f(x_k, u_k)。エンコーダは u_{k−nb..k−1}，y_{k−na..k−1} |

### RemaNet の添字の確かめ

- 学習（train_stacked の simulate_shared）と評価（eval_lit，eval_hyst）は同じ順である。ループの k で ŷ_k = Bᵀq_k + y_bias を y[k] と比べてから，x_{k+1} = step(x_k, u_k, u_{k+1}) とする。
- この step の 2 次の補間は，状態に持ち回った u_{k−1} と u_k，u_{k+1} を使う。よって原稿の「x_{k+1} = F(x_k, u_{k−1}, u_k, u_{k+1})，y_{k+1} = b q_{k+1} + y0」の y_{k+1} は，データの y[k+1] と比べる予測にあたる。
- ŷ_{k+1} が使う最も新しい入力は u_{k+1} で，u_{k+2} は使わない。y_k の予測に u_{k+1} を使っている箇所はない。

### データの注記（Bouc–Wen）

- 学習データは公式と同じ作り方（15 kHz で積分し，`scipy.signal.decimate`（30 次 FIR，2·2·5）で 750 Hz に間引く。`scripts/boucwen_sim.py`）で作った。公式の検証データを相対 3e-13 で再現する。
- `decimate` の FIR は既定で位相のずれのない（前後対称の）フィルタである。また入力は周期的な帯域制限の補間で 15 kHz に上げている。このため，データの y[k] は厳密には t_k より少し後の連続時間の値も含む。これはベンチマークの作り方によるもので，モデルの側の入力の使い方とは別である。

## MR ダンパ（速度 → 力）

| モデル | (1) ŷ_k が使う最も新しい入力 | (2) 標本の間の入力の再構成 | (3) 根拠 |
|---|---|---|---|
| RemaNet（hystport） | u_k | 0 次ホールド（区間 [k, k+1] の速度を u_k で一定とし，Δq_k = g u_k） | `models.HystPort._parts`：ŷ_k = s r (c Δq_k + Σ w_j f̄_j(z_k, w_j Δq_k)) + F0。f̄ は q_k → q_{k+1} の割線の力 |
| PI 型・非負の PI 型（pi_port） | u_k | 0 次ホールド（Δq_k = g u_k） | `opnn._OpPort._parts`：ŷ_k = s e^{log_r}(softplus(c) Δq_k + f̄) + y0 |
| Preisach 型（preisach_port） | u_k | 0 次ホールド | 同上 |
| DMLP | u_k | なし（離散時間の写像） | `dmlp.DMLP`：ŷ_k = s(C x_k + D u_k) + F₀（D > 0 の直達） |
| pH NN（離散勾配，phnn_dg_port） | u_k | 0 次ホールド（input_interp="zoh"） | `phnn_mr.PHNNDGPort`：x_k → x_{k+1} を u_k で解いた離散の出力 ȳ_k を使い，ŷ_k = s r (ȳ_k + d u_k) + F₀ |
| pH NN（RK4，phnn_port） | u_k | 0 次ホールド | `phnn_mr.PHNNPort`：ŷ_k = s r (G(x_k)ᵀ∇H(x_k) + d u_k) + F₀（d u_k の直達） |
| Okamoto らのモデル（ddm_port） | u_k | 0 次ホールド（前進 Euler） | `ddm_port.DDMPort`：ŷ_k = s r (h(x_k) + d u_k) + F₀（feedthrough の既定は真） |
| 受動 REN（ren_passive） | u_k | なし | `ren.RENPassive`：ŷ_k = s r y_REN(x_k, u_k) + F₀（D22 と w_k を通して u_k に依存） |
| GRU，LSTM | u_k | なし | `mrdamper.RNN`（rnn_cells.RNN と同じ形）：ŷ_k = W[h_k; u_k] + b |
| NARX | u_k | なし | `narx.NARX`（nk = 0） |
| SUBNET（deepSI） | **u_{k−1}** | なし | `scripts/deepsi_subnet.py`（h に直達なし）。閉ループの SubnetWrap も feedthrough なしを確かめている |
| Spencer らのモデル（mr_spencer） | u_k | 0 次ホールド（区間の中で速度一定。X は厳密に X + w τ） | `phys.MRSpencer.output`：w = u_k + u0 を出力の式で直接使う |
| Bouc–Wen＋粘性（mr_boucwen） | u_k | 0 次ホールド | `phys.MRBoucWen.output`：F = c0 w + α h（+ k0 X），w = u_k + u0 |

### MR の速度の標本 u_k

- データは System Identification Toolbox の mrdamper.mat（速度 V [cm/s]，力 F [N]，Ts = 5 ms，3499 点）で，同じ値の別の配布元とも一致する。記録は標本ごとに 1 つの値で，瞬時値か区間の平均かは出どころの説明に書かれていない。
- 実装は，どのモデルでも u_k を区間 [t_k, t_{k+1}] で一定の速度として扱い，その区間に対応する力を ŷ_k として実測の F_k と比べる。
- RemaNet では ŷ_k が「q_k から q_{k+1} = q_k + g u_k までの割線の力」と粘性の項 c Δq_k でできている。つまり u_k を，標本 k から始まる区間の速度として読んでいる。
