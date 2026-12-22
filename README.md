# RemaNet: Discrete-Time Passive Neural Hysteresis Models With Rest-State Retention and Relaxation

This repository provides the code, synthetic data-generation scripts, per-trial verification records, hyperparameter selection logs, and aggregated results for:

> T. Sakai, R. Oshio, and Y. Suzuki, "Discrete-Time Passive Neural Hysteresis Models With Rest-State Retention and Relaxation," submitted to *IEEE Access*, 2026.

The authors are with the Graduate School of Systems Design, Tokyo Metropolitan University.

- Repository: <https://github.com/TMU-EMC-Lab/remanet>

## Repository Structure

```text
oscsysid/        Core Python package: RemaNet and all compared models, data utilities, training loop
scripts/         Data generation, training, L-BFGS finishing, closed-loop & rest evaluation, verification
tests/           Unit tests for models, discrete-time passivity, rest-state preservation, and data handling
data/            Dataset preparation guide (data/README.md); no third-party data are bundled
results/
  per_trial/     Per-seed and per-trial CSV/CSV.GZ records directly verifying Tables 5 and 6
  final/         Aggregated JSON and Markdown tables backing Tables 5–9 and Tables S5–S12 (Japanese logs; legend below)
  selection/     Hyperparameter search candidates, per-setting medians, and chosen settings (Tables S3–S4)
  run_args/      Exact training arguments for every reported model, ablation, and reference (seed 0)
```

### Naming Conventions in the Code

- The Python package is named `oscsysid` (oscillator system identification); all training commands and recorded `run_args` use this package name.
- **RemaNet** is implemented as `phhyst` under force input (Bouc–Wen benchmark and memory system) and `hystport` under velocity input (MR damper), with the smooth loading/unloading switch `"switch": "sq", "switch_eps": 0.01`.
- Script prefixes (`e67_*`, `e58_*`, `e55_*`) reflect internal experiment series; `e67_*` corresponds to the final unified-selection experiments reported in the paper.
- In `results/selection/`, the final validation-selected MR damper settings reported in Tables 6 and S4 are recorded in `mr_valsel.json` (plus `pinn_state.json`, `kirch_state.json`, and `results/final/mr_subnet_ft_tables.json`); `mrdamper__*__v.final.json` store the earlier test-selection sensitivity search logs.
- Inline comments and docstrings in the research scripts are predominantly in Japanese.

### Reading the Result Notes (`results/final/*.md`)

Most of these files are auto-generated research logs in Japanese, kept with their original numbers. The JSON files next to them hold the same values. Key terms:

| Japanese | English | Japanese | English |
|---|---|---|---|
| 検証誤差 | validation error | 試験誤差 / テスト誤差 | test error |
| 超過 | excess of structural energy (Exc.) | 持続 | growing oscillation (Osc.) |
| 発散 | divergence (Div.) | 最大比 | peak energy ratio |
| 負の仕事 | negative-work cycles | 破れ | violation of the passivity inequality |
| 標本 / サンプルで接続 | sampled coupling | ポートで接続 | port coupling |
| 1 次 / 2 次（補間） | linear / quadratic interpolation | 静止 | at rest after unloading |
| 物理のゼロ | physical zero velocity | 学習の平均のゼロ | estimation-segment mean velocity |
| 提案 | proposed model (RemaNet) | 受動 REN | passive REN |
| PI 型（重み非負） | PI model with nonnegative weights | 直達あり | current input (feedthrough) |
| 順序なし | without the slope constraint | 緩和なし | without relaxation |
| 仕上げ（前 / 後） | L-BFGS finishing (before / after) | 刻み | time step |
| 台本 | script | 注記 | note added for this release |

Some logs also contain earlier or diagnostic runs. The paper uses the following:

- **MR damper settings** are selected by validation error (`検証誤差` rows of `mr_valsel_tables.md`). Rows selected by test error are a sensitivity diagnostic only; this includes the MR search table in Section 3 of `e67_paper_aggregates.md` and the `mr` section of `e67_cost_table.md`.
- **Sampled coupling** uses linear input interpolation (`sample_linear_tables.md`). The quadratic-interpolation results in `e67_paper_aggregates.md` (for example, 40/60 at rest for RemaNet) are an earlier test.

## Quick Verification (No GPU or Datasets Required)

Verify every cell of **Table 5** (Bouc–Wen 1-period open-loop and closed-loop accuracy and failure counts) and **Table 6** (MR damper open-loop RMSE and closed-loop energy-excess counts) directly from the per-trial records in `results/per_trial/` using only the Python standard library:

```bash
python3 scripts/e67_per_trial_check.py results/per_trial
```

Expected output ends with `Mismatched cells: 0` (exit code 0).

The counts of trials that violate each model's own passivity inequality on the MR damper (Table S8 and the closed-loop text) can be checked in the same way. The command compares the bundled aggregate `results/final/mr_one_step_residuals.json` with the paper and with the structure-side maxima of the per-trial records:

```bash
python3 scripts/e67_mr_one_step_residuals.py check
```

Expected output ends with `Mismatches: 0`.

## Environment Setup

Most models were trained and evaluated with Python 3.11, PyTorch 2.1.2 (CUDA 11.8 on GPUs; CPU wheels on CPU-only machines), NumPy 1.26.4, SciPy 1.11.4, and Matplotlib. SUBNET uses official `deepSI==0.4.4`, which requires PyTorch 2.5.1 in a separate virtual environment; inference timing in Table 9 and Table S12 was measured uniformly on CPU under PyTorch 2.5.1.

```bash
# Main environment (most models)
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
deactivate

# Separate environment for SUBNET (official deepSI)
python3.11 -m venv .venv-deepsi && source .venv-deepsi/bin/activate
pip install -r requirements-deepsi.txt
deactivate

# Activate the main environment before running ordinary commands
source .venv/bin/activate
```

- **Okamoto & Kojima dissipative projection (`oscsysid/ddm_port.py`)**: imports their external MIT-licensed repository (not bundled). Clone <https://github.com/kojima-r/DeepDissipativeModel> at commit `e8013e0e4ce260c2d7cbabdb0207c32301dff54e` into `external/DeepDissipativeModel` (or set `DDM_REPO`). Requires `torchdiffeq` and `omegaconf` (listed in `requirements.txt`).
- Several training runs use `torch.compile` on CPU, which requires a C++ compiler (tested with g++ 11).
- Run all commands from the repository root.

Batch-generation scripts read optional environment variables (`REMANET_ROOT`, `REMANET_PYTHON`, `DEEPSI_PYTHON`, `DDM_PYTHON`, `SCIPY_PYTHONPATH`, `COMPILE_PYTHONPATH`, `EXTRA_PYTHONPATH`) that default to `.`, `python`, or empty for standalone execution.

## Data Preparation

No datasets are included in this repository (see [`data/README.md`](data/README.md) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)):

```bash
# 1. Bouc-Wen benchmark (download from https://doi.org/10.4121/12967592, CC BY-SA 4.0)
python scripts/make_boucwen.py v1 --src "<benchmark folder>/Test signals/Validation signals"
python scripts/make_subset.py --src boucwen_v1 --name boucwen_v1_1p --n-train 1 --len 8192 --val-len 8192

# 2. Memory system (deterministic synthetic Bouc-Wen with 1/10 linear stiffness; not included in 'all')
python scripts/make_boucwen.py mem

# 3. Linear initializations used by state-space baselines
python scripts/fit_linear_init.py --data boucwen_v1_1p --n-x 3
python scripts/fit_linear_init.py --data boucwen_v1_1p --n-x 4
python scripts/fit_linear_init.py --data boucwen_mem_v1 --n-x 3
python scripts/fit_linear_init.py --data boucwen_mem_v1 --n-x 4

# 4. MR damper (MATLAB System Identification Toolbox mrdamper.mat; not redistributed)
python -I scripts/make_mrdamper.py <path/to/mrdamper.mat>
```

## Reproducing Training and Evaluation

The paper reports seeds `0–9` on the Bouc–Wen systems and seeds `0–29` on the MR damper (with seeds `0–9` used in closed-loop MR tests), after hyperparameter selection on seeds `100–109`. Exact arguments for every reported model, ablation, and reference are stored in `results/run_args/<dataset>/<run>.json` (seed 0; other seeds differ only in `seed`).

### 1. Bouc–Wen Benchmark and Memory System

Each PyTorch model runs 100 Adam epochs followed by 150 continuation epochs from the best validation checkpoint, then full-length L-BFGS finishing (30 rounds × 20 iterations, zero tolerances, keeping the best validation checkpoint). The single-seed command pattern is:

```bash
python -m oscsysid.train --data boucwen_v1_1p --model phhyst   --model-kw '{"n_path":2,"dg_iters":2,"energy_fix":true,"sym":true,"input_interp":"quadratic","relax":"path","g_max":10,"switch":"sq","switch_eps":0.01,"n_hyst":1,"width":8}'   --n-x 2 --n-lag 50 --T 100 --double --compile --seed 0 --lr 3e-3 --epochs 100   --out runs_e67/boucwen_v1_1p/<run>_E67/s0
python -m oscsysid.train ... --epochs 150   --init runs_e67/boucwen_v1_1p/<run>_E67/s0   --out runs_e67/boucwen_v1_1p/<run>_E67cont/s0
python scripts/e67_lbfgs_pilot.py runs_e67/boucwen_v1_1p/<run>_E67cont/s0   --rounds 30 --max-iter 20 --suffix _lbfgs --tol-grad 0 --tol-change 0 --snap-round 20 --nan-safe
python scripts/eval_lit.py 'runs_e67/boucwen_v1_1p/<run>_E67cont_lbfgs/s*' -P 1
```

On GPUs, `scripts/train_stacked.py` trains all 10 seeds of one configuration in parallel via `torch.vmap` (matching single-seed training up to floating-point rounding; recorded `"stacked": true` in `results/run_args/`). SUBNET is trained in `.venv-deepsi` with `scripts/deepsi_subnet.py` (150,000 iterations) and finished with `scripts/e67_lbfgs_subnet.py`.

### 2. MR Damper

The validation-selected RemaNet setting reported in Tables 6 and S4 is trained via:

```bash
python scripts/mrdamper.py --model hystport   --model-kw '{"relax":"path","switch":"sq","switch_eps":0.01,"n_hyst":2,"g_max":100}'   --vel-center zero --seed 0 --lr 3e-3 --compile --tag _vzero_lr3e-03_E67v --out-root runs_e67
```

This fits on samples 50–1599, selects the best checkpoint on samples 1600–1999 (3000 Adam iterations + 20 L-BFGS rounds), and evaluates on the test segment (samples 2000–3498). The Kirchgässner equivalent-circuit variants use `scripts/e67_kirch.py`.

**SUBNET (default).** Train with `scripts/deepsi_subnet.py --data mrdamper` and finish with `scripts/e67_lbfgs_subnet_mr.py`, both in `.venv-deepsi`. Its output depends only on past inputs, so `scripts/mr_closed_loop.py` handles it directly.

**SUBNET (current input).** This is the SUBNET of Table 6 and of the MR damper columns of Table 9. Its output map also receives the current input, `y_k = h(x_k, u_k)`. The SUBNET loader in `scripts/mr_closed_loop.py` accepts only models without feedthrough (`assert ... not a.feedthrough`), so run its closed-loop, periodic-input, and timing evaluations through `scripts/e67_subnet_ft.py`:

```bash
# in .venv-deepsi
RUN=subnet_deepsi_nx10_h64_na20_lr3e-03_ft_E67v
python scripts/deepsi_subnet.py --data mrdamper --feedthrough --seed 0 --cfg nx10_h64_na20_lr3e-03_ft_E67v \
  --nx 10 --na 20 --nb 20 --layers 2 --hidden 64 --n-its 3000 --val-freq 100 --lr 3e-3 --out-root runs_e67
python scripts/e67_lbfgs_subnet_mr.py runs_e67/mrdamper/$RUN/s0                       # writes ${RUN}_lbfgs/s0
python scripts/e67_subnet_ft.py closed --model subnet_ft --cond ${RUN}_lbfgs --roots runs_e67 --seed 0 \
  --out runs_e67/_mr_closed/subnet_ft_val                                             # closed loop (seeds 0-9)
python scripts/e67_subnet_ft.py cyc mr112 --only 3 --cond ${RUN}_lbfgs --roots runs_e67 \
  --out runs_e67/_mr_cyc/subnet_ft_val                                                # periodic inputs (needs seeds 0-9)
```

`python scripts/e67_subnet_ft.py timing --cond ${RUN}_lbfgs mr --e67 --floor --out <file>.json` measures the inference time; it also loads the seed-0 runs of RemaNet and SUBNET (default). The selected model has 10,703 parameters and takes 109.8 µs per sample (`results/final/mr_subnet_ft_tables.md`).

### 3. Closed-Loop, Rest-State, Passivity, and Timing Evaluation

| Evaluation | Script(s) |
|---|---|
| Bouc–Wen closed-loop references (run once per dataset) | `scripts/e58_eval_closed.py --prepare <data>` |
| Bouc–Wen sampled coupling (linear interpolation) & port coupling | `scripts/e58_eval_closed.py`, `scripts/e67_eval_closed_linear.py`, `scripts/e58_eval_closed_port.py` |
| Memory system loading/unloading/rest (standalone & coupled) | `scripts/e58_eval_rest.py`, `scripts/check_memory_baselines.py`, `scripts/check_port_memory.py` |
| MR damper closed-loop, periodic work, & zero-velocity hold | `scripts/mr_closed_loop.py`, `scripts/cyclework_reeval.py mr112 --out <dir>`, `scripts/e55_small_hold.py mr`, `scripts/e67_check_cycle_storage.py` |
| MR damper one-step & cumulative passivity residuals | `scripts/mr_closed_loop.py` (records them per trial), `scripts/e67_mr_one_step_residuals.py` |
| Random-parameter & truncated-iteration passivity checks | `scripts/stress_random_params.py`, `scripts/e55_iter_cut.py`, `scripts/e67_pi_nonneg_check.py`, `scripts/e67_kirch_check.py` |
| Operation counts, inference time, & training time | `scripts/time_uniform.py`, `scripts/e67_timing_b.py`, `scripts/e67_timing_mr_train.py` |

## Mapping to Paper Tables

### Main Paper

| Item | Label | Primary Result / Source File(s) |
|---|---|---|
| Table 1 | `tab:models` | Model comparison summary (implementations in `oscsysid/`) |
| Table 2 | `tab:data` | Dataset splits (`scripts/make_boucwen.py`, `scripts/make_mrdamper.py`) |
| Table 3 | `tab:search-grid` | Search grids (`scripts/make_e66_jobs.py`, `scripts/e67_plan.py`, `results/selection/`) |
| Table 4 | `tab:training` | Training hyperparameters (`results/run_args/`) |
| Table 5 | `tab:closed-acc` | `results/per_trial/bw_{open_trials.csv,closed_trials.csv.gz}`, `results/final/sample_linear_tables.json`, `e67_final_tables.json`, `pi_nonneg_tables.json`, `phys_table.json` |
| Table 6 | `tab:mr-closed` | `results/per_trial/mr_{open_trials.csv,closed_trials.csv.gz}`, `results/final/mr_valsel_tables.json`, `pi_nonneg_tables.json`, `kirch_mr_tables.json`, `mr_subnet_ft_tables.json`; passivity residuals quoted in the text: `mr_one_step_residuals.json` |
| Table 7 | `tab:bw-memory` | `results/final/e67_final_tables.json`, `sample_linear_tables.json`, `memconn_linear_nonconv.json`, `pi_nonneg_tables.json`, `e67_paper_aggregates.json` |
| Table 8 | `tab:ablation` | `results/final/e67_final_tables.json`, `sample_linear_tables.json`, `mr_ablation_valsel.json`; residual counts without the slope constraint: `mr_one_step_residuals.json` |
| Table 9 | `tab:model-cost` | MR damper: `results/final/mr_timing_valsel.json`, and `mr_subnet_ft_tables.json` for SUBNET (current input). Bouc–Wen: `e67_cost_table.md` (section `bw`, rows `e67_*`) |

### Supplementary Material

| Item | Label | Primary Result / Source File(s) |
|---|---|---|
| Table S1 | `tab:net-params` | RemaNet MLP specifications (`oscsysid/models.py`) |
| Table S2 | `tab:hyper` | Training and implementation settings (`results/run_args/`) |
| Tables S3–S4 | `tab:supp-search`, `tab:supp-search-mr` | `results/selection/` (`mr_valsel.json` for MR), `results/final/e67_paper_aggregates.json`, `pi_nonneg_tables.json`, `kirch_mr_tables.json` |
| Fig. S1 | `fig:supp-errors` | Per-seed open-loop RMSE distributions (`results/per_trial/bw_open_trials.csv`, `results/per_trial/mr_open_trials.csv`) |
| Tables S5–S6 | `tab:supp-closed`, `tab:supp-closed-rest` | `results/per_trial/bw_closed_trials.csv.gz`, `results/final/sample_linear_tables.json`, `e67_final_tables.json`, `pi_nonneg_tables.json`, `bw_subnet_ft_tables.json` |
| Tables S7–S8 | `tab:mr-accuracy`, `tab:supp-mr-models` | `results/final/mr_valsel_tables.json`, `mr_closed_diag_valsel.json`, `mr_subnet_ft_tables.json`, `pi_nonneg_tables.json`, `kirch_mr_tables.json`, `extra_checks_cycle_storage.json`, `extra_checks_pi_neg_weights.json`; one-step and cumulative residuals of Table S8: `mr_one_step_residuals.json` |
| Table S9 | `tab:supp-kirch` | `results/final/kirch_mr_tables.json`, `results/final/kirch_random_check.json` |
| Table S10 | `tab:supp-bw-memory` | `results/final/e67_final_tables.json`, `sample_linear_tables.json`, `pi_nonneg_tables.json`, `rest_mechanism.json` |
| Table S11 | `tab:supp-ablation` | `results/final/e67_final_tables.json`, `sample_linear_tables.json`, `mr_ablation_valsel.json` |
| Table S12 | `tab:supp-cost` | MR damper: `results/final/mr_timing_valsel.json`, and `mr_subnet_ft_tables.json` for SUBNET (current input). Bouc–Wen: `e67_cost_table.md` (section `bw`, rows `e67_*`). Parameter counts of the models without timing: `mr_valsel_tables.json` (MR damper), `e67_paper_aggregates.json` (Bouc–Wen and memory systems), `pi_nonneg_tables.json`, `bw_subnet_ft_tables.json`. Training times in the text: `timing_bw_train.json`, `timing_mr_train.json` |
| Text | – | Random-parameter check of the PI model with nonnegative weights: `results/final/pi_nonneg_random_check.json`, `pi_nonneg_abs_check.json` (size of the rounding errors), `pi_nonneg_tables.md` |

## Tests

```bash
pip install pytest
python -m pytest -q tests
```

Some tests train small networks or build short reference rollouts; run them in the `.venv` environment with PyTorch, NumPy, and SciPy installed.

## Notes and Limitations

- Trained model checkpoints (`.pt`) are not included; `results/per_trial/`, `results/final/`, `results/selection/`, and `results/run_args/` contain the full numerical outputs and training configurations.
- Scripts that regenerate `results/final/` from raw run directories expect the directory naming produced by the search (`runs_e67/...`, documented in `results/run_args/` and `results/selection/`).
- Some orchestration scripts (`scripts/e67_plan.py`, `scripts/make_e66_jobs.py`, `scripts/e67_finish_feed.py`, `scripts/e67_ablation_jobs.py`, `scripts/e67_closed_jobs.py`) reference an internal lab job queue (`e66_queue`, `e66_wait_notice`) that is not included; their search grids, selection logic, and command builders are preserved for reference.
- A few legacy optional branches inside evaluation scripts (`gp_narx` in `cyclework_reeval.py`, `mr_closed_loop.py`, `stress_cycle_work.py`; `summarize_e55` and `e55_type3_stats` in `e55_lab_fig.py`) reference exploratory non-paper modules not included here and are not executed along the paper's reproduction paths.
- Hardware architecture, CUDA version, and CPU thread counts can slightly affect the last digits of newly trained runs.

## License

MIT License (see [`LICENSE`](LICENSE)). Third-party datasets and external packages follow their own licenses (see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)).
