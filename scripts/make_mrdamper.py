#!/usr/bin/env python3
"""Convert the MATLAB System Identification Toolbox MR damper record (mrdamper.mat) to this repository's format.

Source data: experimental test at Keio University (A. Sano, J. Wang; velocity V [cm/s], damping force F [N],
Ts = 0.005 s, 3499 samples). Standard benchmark split: first 2000 samples for estimation, remaining 1499
samples for free-run simulation testing.

mrdamper.mat is distributed with MATLAB (MathWorks) and is not redistributed here. Run with your own copy:
  python -I scripts/make_mrdamper.py <path/to/mrdamper.mat> [--name mrdamper]
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import scipy.io as sio

ROOT = Path(__file__).resolve().parents[1]
N_EST = 2000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mat", type=Path, help="Path to MATLAB System Identification Toolbox mrdamper.mat")
    ap.add_argument("--name", default="mrdamper")
    a = ap.parse_args()
    m = sio.loadmat(a.mat, squeeze_me=True)
    if "V" not in m or "F" not in m:
        raise ValueError(
            "Expected variables 'V' and 'F' from MATLAB System Identification Toolbox mrdamper.mat."
        )
    V = np.ravel(m["V"]).astype(float)
    Fo = np.ravel(m["F"]).astype(float)
    Ts = float(m.get("Ts", 0.005))
    src = "mrdamper.mat (MATLAB System Identification Toolbox)"
    assert len(V) == len(Fo) == 3499 and np.isfinite(V).all() and np.isfinite(Fo).all(), (len(V), len(Fo))
    out = ROOT / "data" / a.name
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "data.npz", V=V, F=Fo)
    cfg = {
        "kind": "mrdamper",
        "name": a.name,
        "Ts": Ts,
        "n_est": N_EST,
        "u": "velocity V [cm/s]",
        "y": "damping force F [N]",
        "source": src,
        "sha256_mat": hashlib.sha256(a.mat.read_bytes()).hexdigest(),
        "mean_FV_train": float(np.mean(Fo[:N_EST] * V[:N_EST])),
        "split": "estimation [0, 2000), test [2000, 3499) via continuous free-run simulation",
    }
    (out / "config.json").write_text(json.dumps(cfg, indent=1, ensure_ascii=False))
    print(json.dumps(cfg, ensure_ascii=False, indent=1))
    print(
        "V: mean %.3f std %.3f  F: mean %.3f std %.3f  test F std %.3f"
        % (V.mean(), V.std(), Fo.mean(), Fo.std(), Fo[N_EST:].std())
    )


if __name__ == "__main__":
    main()
