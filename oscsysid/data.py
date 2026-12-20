"""強制 Duffing 振動子のデータ生成.

系（質量 m）：
  q' = p / m
  p' = −k·q − k3·q³ − d(t)·p / m + F(t),   d(t) = c0 + c1·i(t)
  入力 F（力）と i（減衰の指令，0〜1。MR ダンパの電流に相当）は 0 次ホールド。出力は変位 y = q（＋観測雑音）

データの種類：
  A（damp_const）：c1 = 0。入力は F だけ（Silverbox に近い）
  B（damp_input）：c1 > 0。入力は (F, i)。入力で減衰が変わる

学習・検証・内挿の試験は同じ大きさのマルチサイン。外挿の試験は Silverbox の「矢」にならい，
帯域制限した雑音の振幅を 0 から学習の amp_arrow 倍まで直線的に上げる。
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class DuffingConfig:
    m: float = 1.0
    k: float = 1.0
    k3: float = 1.0
    c0: float = 0.1
    c1: float = 0.0          # 0 なら減衰一定（A），> 0 なら入力で変わる（B）
    Ts: float = 0.1          # 標本化周期（ω0 = 1 なので 1 周期に約 63 点）
    substeps: int = 20       # 1 標本の間の RK4 の分割数（参照解の精度用）
    f_lo: float = 0.02       # マルチサインの帯域 [Hz]
    f_hi: float = 0.4
    F_rms: float = 0.2       # 学習時の力の RMS
    amp_arrow: float = 2.0   # 外挿の試験で，力の振幅を学習の何倍まで上げるか
    snr_db: float | None = 40.0
    n_train: int = 5         # 学習用の実現の本数
    n_len: int = 8192        # 1 実現の長さ
    n_transient: int = 1000  # 捨てる過渡の長さ
    i_hold: tuple[float, float] = (2.0, 10.0)  # 減衰の指令を保つ時間の範囲 [s]
    seed: int = 0
    extra: dict = field(default_factory=dict)

    @property
    def n_inputs(self) -> int:
        return 1 if self.c1 == 0 else 2


def multisine(n: int, Ts: float, f_lo: float, f_hi: float, rms: float, rng) -> np.ndarray:
    """振幅が平らで位相がランダムなマルチサイン（周期 n 点）。RMS を rms にそろえる."""
    f = np.fft.rfftfreq(n, Ts)
    X = np.zeros(len(f), complex)
    band = (f >= f_lo) & (f <= f_hi)
    X[band] = np.exp(2j * np.pi * rng.random(band.sum()))
    x = np.fft.irfft(X, n)
    return x * rms / x.std()


def bandlimited_noise(n: int, Ts: float, f_lo: float, f_hi: float, rng) -> np.ndarray:
    """帯域制限したガウス雑音（周波数領域で切る）。RMS 1."""
    w = rng.normal(size=n)
    W = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, Ts)
    W[(f < f_lo) | (f > f_hi)] = 0
    x = np.fft.irfft(W, n)
    return x / x.std()


def damper_command(n: int, Ts: float, hold: tuple[float, float], rng) -> np.ndarray:
    """減衰の指令 i ∈ [0, 1]：ランダムな時間だけ一定の値を保つ階段状の信号."""
    out = np.empty(n)
    t = 0
    while t < n:
        L = max(1, int(rng.uniform(*hold) / Ts))
        out[t:t + L] = rng.random()
        t += L
    return out


def simulate(cfg: DuffingConfig, u: np.ndarray, x0=(0.0, 0.0)) -> np.ndarray:
    """入力 u（形 (N, n_inputs)，0 次ホールド）で RK4 を回し，標本時刻の状態 (N, 2) を返す（x[k] は u[k] を加える前）."""
    def rhs(x, F, i):
        q, p = x
        d = cfg.c0 + cfg.c1 * i
        return np.array([p / cfg.m, -cfg.k * q - cfg.k3 * q**3 - d * p / cfg.m + F])

    h = cfg.Ts / cfg.substeps
    x = np.array(x0, float)
    out = np.empty((len(u), 2))
    for kk in range(len(u)):
        out[kk] = x
        F = u[kk, 0]
        i = u[kk, 1] if u.shape[1] > 1 else 0.0
        for _ in range(cfg.substeps):
            k1 = rhs(x, F, i); k2 = rhs(x + h / 2 * k1, F, i)
            k3 = rhs(x + h / 2 * k2, F, i); k4 = rhs(x + h * k3, F, i)
            x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return out


def _make_input(cfg: DuffingConfig, kind: str, rng) -> np.ndarray:
    n = cfg.n_len + cfg.n_transient
    if kind == "multisine":
        F = multisine(n, cfg.Ts, cfg.f_lo, cfg.f_hi, cfg.F_rms, rng)
    elif kind == "arrow":
        ramp = np.linspace(0, 1, n)
        # 学習のマルチサインの最大振幅（RMS の約 4 倍）に対して，終端付近の最大振幅が amp_arrow 倍になるように
        ref_peak = 4.0 * cfg.F_rms
        F = bandlimited_noise(n, cfg.Ts, cfg.f_lo, cfg.f_hi, rng) * ramp
        F *= cfg.amp_arrow * ref_peak / np.abs(F[-n // 10:]).max()
    else:
        raise ValueError(kind)
    cols = [F]
    if cfg.n_inputs == 2:
        cols.append(damper_command(n, cfg.Ts, cfg.i_hold, rng))
    return np.stack(cols, 1)


def make_dataset(cfg: DuffingConfig) -> dict[str, dict[str, np.ndarray]]:
    """学習（n_train 本）・検証・内挿の試験・外挿の試験（矢）を作る。各要素は u, y, x（真の状態）."""
    rng = np.random.default_rng(cfg.seed)
    plan = [("train", "multisine")] * cfg.n_train + [("val", "multisine"), ("test_interp", "multisine"), ("test_arrow", "arrow")]
    ds: dict[str, list] = {}
    noise_std = None
    for split, kind in plan:
        u = _make_input(cfg, kind, rng)
        x = simulate(cfg, u)
        u, x = u[cfg.n_transient:], x[cfg.n_transient:]
        y = x[:, :1].copy()
        if cfg.snr_db is not None:
            if noise_std is None:  # 雑音の大きさは最初の学習データの出力で決め，全区間で同じにする
                noise_std = y.std() / 10 ** (cfg.snr_db / 20)
            y = y + rng.normal(0, noise_std, y.shape)
        ds.setdefault(split, []).append({"u": u, "y": y, "x": x})
    return {s: {k: np.stack([r[k] for r in v]) for k in ("u", "y", "x")} for s, v in ds.items()}


def save_dataset(cfg: DuffingConfig, ds, root: Path, name: str) -> Path:
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / "data.npz", **{f"{s}_{k}": v for s, dd in ds.items() for k, v in dd.items()})
    (d / "config.json").write_text(json.dumps(asdict(cfg), indent=2, ensure_ascii=False))
    return d


def load_dataset(root: Path, name: str):
    d = root / name
    z = np.load(d / "data.npz")
    ds: dict[str, dict] = {}
    for key in z.files:
        s, k = key.rsplit("_", 1)
        ds.setdefault(s, {})[k] = z[key]
    raw = json.loads((d / "config.json").read_text())
    # 実測（x なし）と Bouc–Wen（x は (y, ẏ, z)）・Maxwell-slip（x は (y, ẏ, f_h)）は設定を dict のまま返す
    if raw.get("kind") in ("silverbox", "boucwen", "emps", "f16", "maxslip"):
        return raw, ds
    cfg = DuffingConfig(**{k: (tuple(v) if k == "i_hold" else v) for k, v in raw.items()})
    return cfg, ds
