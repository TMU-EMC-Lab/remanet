# Data

No datasets are included in this repository. Each preparation script writes `data/<name>/data.npz` and `data/<name>/config.json`.

| Dataset | Purpose | Command |
|---|---|---|
| `boucwen_v1` | Bouc–Wen benchmark source set | `python scripts/make_boucwen.py v1 --src "<benchmark folder>/Test signals/Validation signals"` |
| `boucwen_v1_1p` | Bouc–Wen benchmark, 1 training period (main text) | `python scripts/make_subset.py --src boucwen_v1 --name boucwen_v1_1p --n-train 1 --len 8192 --val-len 8192` |
| `boucwen_mem_v1` | Memory system (linear stiffness reduced to 1/10) | `python scripts/make_boucwen.py mem` |
| `mrdamper` | Measured magnetorheological (MR) damper | `python -I scripts/make_mrdamper.py <path/to/mrdamper.mat>` |

`scripts/make_boucwen_5p.py` creates an optional auxiliary set, `boucwen_v1_5p` (5 training periods). It is not used in the paper or the supplement; a few records in `results/` still refer to it.

Models that use linear initialization also require `data/<name>/linear_init_n<n_x>.json`, generated via:

```bash
python scripts/fit_linear_init.py --data boucwen_v1_1p --n-x 3
python scripts/fit_linear_init.py --data boucwen_v1_1p --n-x 4
python scripts/fit_linear_init.py --data boucwen_mem_v1 --n-x 3
python scripts/fit_linear_init.py --data boucwen_mem_v1 --n-x 4
```

## Bouc–Wen Benchmark

Introduced in J.-P. Noël and M. Schoukens, "Hysteretic benchmark with a dynamic nonlinearity" (2016), with the official dataset deposited on 4TU.ResearchData (2020) under the **CC BY-SA 4.0** license:

- Download: <https://doi.org/10.4121/12967592>

We do not redistribute the benchmark `.mat` files. `scripts/boucwen_sim.py` is an independent Python implementation of the published benchmark differential equations (reproducing the official validation signals to ~3e-13 relative error). Running `make_boucwen.py v1 --src ...` copies the official test `.mat` signals into `data/raw/BoucWen/`.

## Memory System (`boucwen_mem_v1`)

`boucwen_mem_v1` is generated deterministically by `scripts/make_boucwen.py mem` (seed 1; note that `make_boucwen.py all` does **not** run `mem`, so run `mem` explicitly). It uses the benchmark Bouc–Wen equations with linear stiffness reduced from 50,000 N/m to 5,000 N/m so that substantial residual displacements persist after unloading.

Reference SHA-256 checksums of the files generated with the NumPy/SciPy versions in `requirements.txt`:

- `data/boucwen_mem_v1/data.npz`: `db4bd0da4a3c221ae90b7f4f32093f0e50c0b1fff36d996592a36655faf28c86`
- `data/boucwen_mem_v1/config.json`: `c9dd864ff18499337e6768cac942821b6a83aaeff46ffd0f3948bd91c4dcf8ff`

## MR Damper (`mrdamper`)

The measured velocity–force record is `mrdamper.mat` from the MATLAB System Identification Toolbox (MathWorks; originally measured at Keio University by A. Sano and J. Wang). It is distributed with MATLAB under MathWorks' license and is not redistributed here. Locate it with `which mrdamper.mat` in MATLAB and pass its path to `scripts/make_mrdamper.py`.
