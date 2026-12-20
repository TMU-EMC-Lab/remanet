# Third-Party Notices

This repository is licensed under the MIT License (see `LICENSE`). It interacts with external datasets, packages, and published model formulations that are subject to their own terms:

1. **Bouc–Wen Benchmark Dataset**
   - Benchmark paper: J.-P. Noël and M. Schoukens, "Hysteretic benchmark with a dynamic nonlinearity," 2016.
   - Dataset deposit: 4TU.ResearchData, 2020, <https://doi.org/10.4121/12967592>.
   - License: Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0).
   - Status: Not redistributed. `scripts/boucwen_sim.py` is an independent Python implementation of the published benchmark equations.

2. **Magnetorheological (MR) Damper Dataset (`mrdamper.mat`)**
   - Source: MATLAB System Identification Toolbox (MathWorks); measurements originally reported in J. Wang, A. Sano, T. Chen, and B. Huang, "Identification of Hammerstein systems without explicit parameterisation of non-linearity," *Int. J. Control*, vol. 82, no. 5, pp. 937–952, 2009.
   - License: Proprietary (MathWorks MATLAB license).
   - Status: Not redistributed (`mrdamper.mat` is not included).

3. **DeepDissipativeModel (Okamoto & Kojima)**
   - Repository: <https://github.com/kojima-r/DeepDissipativeModel> (commit `e8013e0e4ce260c2d7cbabdb0207c32301dff54e`).
   - License: MIT License.
   - Status: External dependency cloned by the user into `external/DeepDissipativeModel` (or configured via `DDM_REPO`); not bundled here.

4. **deepSI (SUBNET) and nonlinear_benchmarks**
   - Packages: `deepSI==0.4.4` (Beintema et al., 2023; <https://github.com/MaartenSchoukens/deepSI>) and `nonlinear_benchmarks==0.1.2` (<https://github.com/GerbenBeintema/nonlinear_benchmarks>).
   - Status: External dependencies installed via `requirements-deepsi.txt`; not bundled here.

5. **Equivalent-Circuit Hysteresis Formulation (Kirchgässner, 2026)**
   - Citation: W. Kirchgässner, arXiv:2611.02222, 2026; reference repository <https://github.com/wkirgsn/ferrite-bh-circuit>.
   - Upstream license: MIT License.
   - Status: `oscsysid/kirch.py` is an independent PyTorch re-implementation aligned with the published equations and reference configuration (`compact_m.py`, `hyper_m.py`), adapted from magnetic B–H modeling to velocity–force damper modeling together with our passive feedback-free variant (`KirchPassivePort`) and smooth convex saturation potential. No upstream source files are redistributed here.
