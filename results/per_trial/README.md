# Per-Trial Results

This directory contains the per-seed and per-trial records used to verify Tables 5 and 6 of the paper directly from trial-level values.

## Files

| File | Rows | Contents |
|---|---:|---|
| `bw_open_trials.csv` | 1,788 | Open-loop test errors on the Bouc–Wen benchmark (`boucwen_v1_1p`; auxiliary `boucwen_v1_5p`, not used in the paper) and the memory system (`boucwen_mem_v1`), including all compared models, physical reference, and ablations. |
| `bw_closed_trials.csv.gz` | 45,360 | Closed-loop trials on the Bouc–Wen systems (70 configurations per seed: 24 forced + 8 stiff forced + 24 free + 8 stiff free + 6 pulse), covering both sampled coupling (`connection=sample`, linear inter-sample input interpolation for substepped models) and port coupling (`connection=port`). |
| `mr_open_trials.csv` | 1,280 | Open-loop test and validation RMSE on the MR damper (30 seeds for all learned models and MR ablations; 10 seeds for the two physical models), covering validation-selected (`selection=val`), test-selected sensitivity (`selection=test`), and fixed physical (`selection=fixed`) runs. |
| `mr_closed_trials.csv.gz` | 147,840 | Closed-loop trials on the MR damper (168 configurations × 10 seeds per model and setting: 48 forced excitation `kind=exc` + 120 free vibration `kind=free`), covering `selection=val`/`test`/`fixed` and both `zero=model` and `zero=phys` velocity-zero checks. |

## Verification

Run from the repository root (Python standard library only, no third-party dependencies):

```bash
python3 scripts/e67_per_trial_check.py results/per_trial
```

The script recomputes every cell of Table 5 (Bouc–Wen 1-period open-loop and closed-loop accuracy, plus failure counts) and Table 6 (MR damper open-loop RMSE and closed-loop energy-excess / sustained-oscillation counts, selecting `selection=val` for learned models, `selection=fixed` for Spencer et al., and `zero=model`) and checks them against the reported paper values (`Mismatched cells: 0`).

## Column Reference

- **`bw_open_trials.csv`**: `data`, `model_en`, `model_key`, `run_cond`, `seed`, `test` (`multisine` and `sinesweep` for the official Bouc–Wen benchmark protocol omitting the initial transient; `amp50`, `amp70`, `arrow`, `interp`, `lowfreq`, `step`, `stop` for the memory system), `rmse_um`.
- **`bw_closed_trials.csv.gz`**: `data`, `model_en`, `model_key`, `run_cond`, `seed`, `connection` (`sample` or `port`), `sample_interp`, `test` (`forced`, `forced_k3`, `free`, `free_k3`, `pulse`), `k2`, `m2`, `struct_freq_hz`, `level_A`, `force_amp_N`, `n_samples`, `status` (`ok`, `diverged`, or `not_converged`), `rel_rms_err_x2_pct`.
- **`mr_open_trials.csv`**: `model_en`, `model_key`, `selection` (`val`, `test`, or `fixed`), `run_cond`, `seed`, `test_rmse_N`, `val_rmse_N`.
- **`mr_closed_trials.csv.gz`**: `model_en`, `model_key`, `selection`, `closed_set`, `seed`, `zero` (`model`: each model's own zero-velocity operating point where passivity holds—physical `V = 0` for `--vel-center zero` models, training mean `V = 0.086 cm/s` for mean-centered models, or learned offset `w = 0` for Spencer/Bouc–Wen; `phys`: physical `V = 0` for sensitivity testing; Table 6 uses `zero=model`), `kind` (`exc` for forced excitation or `free` for free vibration), `freq_hz`, `mass_ratio_R`, `v0_frac`, `v0_m_s`, `P0_N`, `m_kg`, `k_N_m`, `E_s0_J`, `W_ext_abs_J`, `D_max_over_Eref`, `energy_ratio_free`, `excess` (1 if `D_max_over_Eref > 1e-6`), `v_rms_prev_m_s`, `v_rms_end_m_s`, `growing_oscillation`, `alive`, `diverged`.
