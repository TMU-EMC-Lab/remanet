# MR damper closed loop: one-step and cumulative residuals of each model's own passivity inequality

Source of the residual counts in Table S8 and of the corresponding values in the main text. Script and definitions: `scripts/e67_mr_one_step_residuals.py`.

- One-step residual: b_k = C [E(x_{k+1}) − E(x_k)] − C s (y_k − F_0) u_k. Cumulative residual: B_k = Σ_{i≤k} b_i.
- Both are divided by the reference energy E_ref(k). A trial counts when its maximum exceeds 1e-6.
- 10 trained models × 168 configurations = 1,680 trials per model, at the velocity reference of Table S8.
- Structure-side excess: (structural energy − initial energy − external work) / E_ref, the quantity behind the Exc. column of Table 6. It is not the residual of the model's inequality.

| Model | Max. b_k / E_ref | Max. b_k [J] | Trials with b_k > 1e-6 (models) | Max. B_k / E_ref | Trials with B_k > 1e-6 (models) | Max. structure-side excess |
|---|---|---|---|---|---|---|
| RemaNet | 2.21e-16 | 1.78e-15 | 0 (0) | -1.45e-06 | 0 (0) | -3.6e-06 |
| Passive REN | 2.18e-16 | 1.78e-15 | 0 (0) | -6.29e-07 | 0 (0) | -3.83e-06 |
| DMLP | 1.97e-16 | 1.78e-15 | 0 (0) | -1.25e-06 | 0 (0) | -2.64e-06 |
| pH NN (discrete gradient + correction) | 1.04e-14 | 8.88e-16 | 0 (0) | -1.05e-06 | 0 (0) | 0.227 |
| PI model (nonnegative weights) | 2.2e-16 | 3.55e-15 | 0 (0) | -6.19e-12 | 0 (0) | -1.47e-05 |
| pH NN (RK4) | 0.163 | 0.0213 | 884 (10) | 4.87 | 182 (5) | 3.66 |
| Okamoto et al. | 1.05e+08 | 5.29e+08 | 1,680 (10) | 1.06e+08 | 1,533 (10) | 1.35e+03 |
| RemaNet without the slope constraint | 0.103 | 0.0193 | 1,629 (10) | 12.4 | 603 (9) | 0.302 |

Passive REN coupled at the physical zero instead of the estimation-segment mean: max. b_k / E_ref -1.27e-09, max. B_k / E_ref -3.35e-06, trials above 1e-6: 0 and 0.

Samples solved by the jump handler: pH NN (discrete gradient + correction) 3,701 samples, max. b_k / E_ref 3.85e-15; RemaNet without the slope constraint 7 samples, max. b_k / E_ref -0.00148.

## Notes

- Provenance: these are the aggregated values of a recomputation of the closed-loop runs with the one-step residual recorded. The per-trial residuals are not bundled. `scripts/mr_closed_loop.py` now records the same quantities; on three trained models it gave identical per-trial values to the code used for this recomputation.
- The recomputation reproduced the closed-loop results in `results/per_trial/` for every model except that of Okamoto et al. For that model some trials grow to 10^6–10^8 times E_ref and are sensitive to rounding: the cumulative count is 1,533 here (the value in the paper) and 1,550 in the earlier run, and the number of trials with structure-side excess is 1,176 here and 1,208 in the earlier run. The sets of trained models concerned are the same in both runs. Among the other models, the maximum structure-side excess of a trial differs by at most 2.4e-7 of E_ref between the two runs (discrete-gradient pH NN; at most 2e-13 for the rest). The jump handler of the discrete-gradient pH NN solved 3,701 samples here and 3,645 in the earlier run, which is the count quoted in the supplement.
- The positive one-step maxima of RemaNet, passive REN, DMLP, the discrete-gradient pH NN, and the PI model with nonnegative weights (at most 1.0e-14 of E_ref, 3.6e-15 J) are rounding errors of the difference B_k − B_{k−1}.
- PI model with nonnegative weights: storage S = Σ_j w_j z_j²/2 and C = 0.01 (r/g) σ_F σ_V Δt. `pi_nonneg_tables` and `kirch_mr_tables` were generated before this conversion was added to `scripts/mr_closed_loop.py` and therefore show no D_tot value for this model.
