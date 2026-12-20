#!/usr/bin/env python3
"""Bouc–Wen ベンチマーク（Noël & Schoukens，doi:10.4121/12967592）の Python 版シミュレータ.

公式は MATLAB の暗号化ファイル（BoucWen_NewmarkIntegration.p）で学習データを作る。ここでは説明書の式と
パラメータ，Newmark 法（a = 0.5，b = 0.25，c = 0.5，Newton 法），15 kHz での積分，decimate（30 次 FIR，2·2·5）を
そのまま書き直した。公式の検証データ（multisine）を相対 3e-13 で再現することを確かめてある（--check）。

  m ÿ + c ẏ + k y + z = u,   ż = α ẏ − β (γ |ẏ| z + δ ẏ |z|)   （ν = 1）

  python scripts/boucwen_sim.py --check <BoucWenFiles のあるフォルダ>
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import scipy.io as sio
import scipy.signal as ss

M, C, K, AL, BE, GA, DE = 2.0, 10.0, 5e4, 5e4, 1e3, 0.8, -1.1
FS, UP = 750, 20


PARAMS_BENCH = {"m": M, "c": C, "k": K, "alpha": AL, "beta": BE, "gamma": GA, "delta": DE}


def newmark(u_int: np.ndarray, h: float = 1 / (FS * UP)) -> np.ndarray:
    """15 kHz の入力から，同じ刻みの変位を返す（初期条件 0）."""
    return newmark_states(u_int, h)[:, 0]


def newmark_states(u_int: np.ndarray, h: float = 1 / (FS * UP), params: dict | None = None) -> np.ndarray:
    """15 kHz の入力から，同じ刻みの状態 (y, ẏ, z) を返す（形 (N, 3)，初期条件 0）. 1 列目は newmark と同じ.
    params を与えると，ベンチマークと違うパラメータ（m, c, k, alpha, beta, gamma, delta）で回す."""
    P = PARAMS_BENCH | (params or {})
    M, C, K, AL, BE, GA, DE = (P[k] for k in ("m", "c", "k", "alpha", "beta", "gamma", "delta"))
    _zdot = lambda v, z: AL * v - BE * (GA * abs(v) * z + DE * v * abs(z))
    y = v = z = 0.0
    a = (u_int[0] - K * y - C * v - z) / M
    out = np.empty((len(u_int), 3))
    for i in range(len(u_int)):
        out[i] = y, v, z
        if i + 1 == len(u_int):
            break
        u1, zd0 = u_int[i + 1], _zdot(v, z)
        a1, z1 = a, z
        for _ in range(20):
            v1 = v + h / 2 * (a + a1); y1 = y + h * v + h * h / 4 * (a + a1)
            r1 = M * a1 + K * y1 + C * v1 + z1 - u1
            r2 = z1 - z - h / 2 * (zd0 + _zdot(v1, z1))
            sv, sz = np.sign(v1), np.sign(z1)
            dzd_dv = AL - BE * (GA * sv * z1 + DE * abs(z1)); dzd_dz = -BE * (GA * abs(v1) + DE * v1 * sz)
            J = np.array([[M + K * h * h / 4 + C * h / 2, 1.0], [-h / 2 * dzd_dv * h / 2, 1 - h / 2 * dzd_dz]])
            d = np.linalg.solve(J, [r1, r2]); a1 -= d[0]; z1 -= d[1]
            if abs(d[0]) < 1e-12 and abs(d[1]) < 1e-14:
                break
        y, v = y + h * v + h * h / 4 * (a + a1), v + h / 2 * (a + a1)
        z, a = z1, a1
    return out


def decimate(y: np.ndarray) -> np.ndarray:
    for r in (2, 2, 5):
        y = ss.decimate(y, r, n=30, ftype="fir")
    return y


def upsample_periodic(u: np.ndarray, up: int = UP) -> np.ndarray:
    """周期的な帯域制限信号を FFT で up 倍に補間する（公式の例はマルチサインを 15 kHz で直接作る）."""
    N = len(u); U = np.fft.rfft(u)
    Ui = np.zeros(N * up // 2 + 1, complex); Ui[:len(U)] = U * up
    return np.fft.irfft(Ui, N * up)


def check(folder: Path) -> float:
    B = folder / "BoucWenFiles" / "Test signals" / "Validation signals"
    ld = lambda n: np.asarray(list(sio.loadmat(B / n).values())[-1]).ravel().astype(float)
    u, y = ld("uval_multisine.mat"), ld("yval_multisine.mat")
    N, P = len(u), 3
    yd = decimate(newmark(np.tile(upsample_periodic(u), P + 1)))[: P * N]
    e = float(np.sqrt(((yd[(P - 1) * N:] - y) ** 2).mean()) / y.std())
    print(f"公式の検証データ（multisine）との相対 RMSE：{e:.2e}")
    return e


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", type=Path, required=True, help="BoucWenFiles を展開したフォルダ")
    check(ap.parse_args().check)
