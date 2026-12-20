#!/usr/bin/env python3
"""Bouc–Wen ベンチマーク（Noël & Schoukens，doi:10.4121/12967592）のデータセットを，このリポジトリの形式で作る.

シミュレータは scripts/boucwen_sim.py（公式の検証データを相対 3e-13 で再現）。15 kHz で Newmark 積分し，
decimate（30 次 FIR，2·2·5）で 750 Hz に落とす。単位は SI（u は N，y は m）。x は真の状態 (y, ẏ, z) を同じく 750 Hz に
落としたもの（雑音なし）。

  boucwen_v1（ベンチマークの標準）
    train：multisine（5〜150 Hz，RMS 50 N，N = 8192，ランダム位相）8 本。1 周期を過渡として捨てた定常の 1 周期
    val  ：同じ作り方で 2 本。train・val の出力には雑音（0〜375 Hz，RMS 8e-6 m）を足す。入力は無雑音
    test_interp  ：公式の uval/yval_multisine（無雑音）
    test_sinesweep：公式の uval/yval_sinesweep（無雑音）
  boucwen_mem_v1：boucwen_extrap_v1 と同じ作り方で，ばねだけ k = 5000（ベンチマークの 1/10）。入力を止めた後に
    変位が残る（RMS の約半分）ので，記憶（多安定）を持たないモデルとの差が出る
  boucwen_extrap_v1（範囲の外への外挿を見る）
    train / val：RMS 20〜35 N（本ごとに一様乱数）の multisine，8 本 / 2 本。雑音は v1 と同じ絶対量
    test_interp：RMS 30 N の multisine（定常の 1 周期）
    test_amp50, test_amp70：RMS 50 N，70 N の multisine（定常の 1 周期，振幅の外挿）
    test_arrow：5〜150 Hz の帯域制限雑音の振幅を 0 から直線的に上げる（32768 点）。終端付近（最後の 1/10）の
                |u| の最大が，学習の |u| の最大の 2 倍。arrow_extrap_start は真の |y| が学習の最大を初めて超える点
    test_stop ：multisine（RMS 30 N）4096 点のあと入力 0 を 4096 点（残留変位）
    test_lowfreq：2〜5 Hz の正弦 3 本の和，|u| の最大 120 N（はじめの 0.25 s は余弦で立ち上げる），8192 点
    test_step ：±40 N を 0.5〜2 s ごとに切り替える（符号は交互，最初の符号はランダム），8192 点
    multisine 以外の試験は初期状態 0 から始め，過渡を捨てない。いずれも無雑音

  .venv/bin/python scripts/make_boucwen.py all --src <BoucWenFiles/Test signals/Validation signals のフォルダ>
  （公式の .mat は data/raw/BoucWen/ にコピーする。一度コピーすれば --src は要らない）
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import scipy.io as sio

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from boucwen_sim import AL, BE, C, DE, FS, GA, K, M, UP, decimate, newmark_states, upsample_periodic  # noqa: E402
from oscsysid.data import bandlimited_noise, multisine  # noqa: E402

TS = 1.0 / FS
N = 8192                 # multisine の 1 周期（ベンチマークの N）
BAND = (5.0, 150.0)      # 励振の帯域 [Hz]
NOISE_RMS = 8e-6         # 出力雑音の RMS [m]（8e-3 mm）。750 Hz では 0〜375 Hz が全帯域なので白色ガウス雑音
PAD = 512                # 非周期の試験：decimate の終端の影響を除くため，余分に積分して捨てる点数（750 Hz）
RAW = ROOT / "data" / "raw" / "BoucWen"
OFFICIAL = ["uval_multisine", "yval_multisine", "uval_sinesweep", "yval_sinesweep"]
PARAMS = {"m": M, "c": C, "k": K, "alpha": AL, "beta": BE, "gamma": GA, "delta": DE, "nu": 1}


def _simulate(u_int: np.ndarray, params: dict | None = None) -> np.ndarray:
    """15 kHz の入力 → 750 Hz に落とした状態 (y, ẏ, z)，形 (len(u_int) / UP, 3)."""
    x = newmark_states(u_int, params=params)
    return np.stack([decimate(x[:, j]) for j in range(3)], 1)


def _job_multisine(rms: float, rng) -> dict:
    """定常の 1 周期：3 周期ぶん積分し，1 周期目を過渡，3 周期目を decimate の端の影響よけとして捨てる."""
    u = multisine(N, TS, *BAND, rms, rng)
    return {"u": u, "u_int": np.tile(upsample_periodic(u), 3), "keep": slice(N, 2 * N)}


def _job_aperiodic(u_int: np.ndarray, n: int) -> dict:
    """初期状態 0 から積分し，先頭の n 点を使う（u_int は (n + PAD)·UP 点）."""
    assert len(u_int) == (n + PAD) * UP
    return {"u": u_int[::UP][:n].copy(), "u_int": u_int, "keep": slice(0, n)}


def _run(jobs: list[tuple[str, dict]], workers: int, params: dict | None = None) -> dict[str, dict[str, np.ndarray]]:
    with Pool(workers) as pool:
        xs = pool.map(partial(_simulate, params=params), [j["u_int"] for _, j in jobs])
    ds: dict[str, list] = {}
    for (split, j), x in zip(jobs, xs):
        ds.setdefault(split, []).append({"u": j["u"][:, None], "x": x[j["keep"]]})
    out = {}
    for s, v in ds.items():
        x = np.stack([r["x"] for r in v])
        out[s] = {"u": np.stack([r["u"] for r in v]), "x": x, "y": x[..., :1].copy()}
    return out


def _add_noise(ds, splits, rng):
    for s in splits:
        ds[s]["y"] = ds[s]["y"] + rng.normal(0.0, NOISE_RMS, ds[s]["y"].shape)


def _save(name: str, ds, cfg: dict) -> Path:
    d = ROOT / "data" / name
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / "data.npz", **{f"{s}_{k}": v for s, dd in ds.items() for k, v in dd.items()})
    (d / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False))
    return d


def _base_cfg(seed: int) -> dict:
    return {"kind": "boucwen", "Ts": TS, "fs": FS, "fs_integration": FS * UP, "params": PARAMS, "seed": seed,
            "init_window": 50, "x_columns": ["y", "ydot", "z"], "band_hz": list(BAND),
            "noise": {"rms_m": NOISE_RMS, "band_hz": [0.0, FS / 2], "splits": ["train", "val"]},
            "decimation": "scipy.signal.decimate(n=30, ftype='fir') を 2, 2, 5 の順に",
            "integration": "Newmark（a=0.5, b=0.25, c=0.5）＋Newton，15 kHz，初期状態 0（scripts/boucwen_sim.py）"}


def load_official() -> dict[str, np.ndarray]:
    return {n: np.asarray(list(sio.loadmat(RAW / f"{n}.mat").values())[-1], float).ravel() for n in OFFICIAL}


def make_v1(seed: int, workers: int):
    rng = np.random.default_rng(seed)
    rms = 50.0
    jobs = [("train", _job_multisine(rms, rng)) for _ in range(8)] + [("val", _job_multisine(rms, rng)) for _ in range(2)]
    ds = _run(jobs, workers)
    _add_noise(ds, ["train", "val"], np.random.default_rng([seed, 1]))
    off = load_official()
    ds["test_interp"] = {"u": off["uval_multisine"][None, :, None], "y": off["yval_multisine"][None, :, None]}
    ds["test_sinesweep"] = {"u": off["uval_sinesweep"][None, :, None], "y": off["yval_sinesweep"][None, :, None]}
    cfg = _base_cfg(seed) | {
        "name": "boucwen_v1", "N": N, "train_rms_N": [rms] * 8, "val_rms_N": [rms] * 2,
        "splits": {"train": "multisine RMS 50 N，定常の 1 周期 ×8，出力に雑音",
                   "val": "multisine RMS 50 N，定常の 1 周期 ×2，出力に雑音",
                   "test_interp": "公式 uval/yval_multisine（無雑音，x なし）",
                   "test_sinesweep": "公式 uval/yval_sinesweep（無雑音，x なし）"}}
    d = _save("boucwen_v1", ds, cfg)
    # 公式の値がそのまま入っているか
    z = np.load(d / "data.npz")
    for s, n in (("test_interp", "multisine"), ("test_sinesweep", "sinesweep")):
        ok = np.array_equal(z[f"{s}_u"].ravel(), off[f"uval_{n}"]) and np.array_equal(z[f"{s}_y"].ravel(), off[f"yval_{n}"])
        print(f"{s}：公式の uval/yval_{n} と完全一致 = {ok}")
        assert ok
    return d


def make_extrap(seed: int, workers: int, name: str = "boucwen_extrap_v1", params: dict | None = None):
    """params を与えると，ベンチマークと違うパラメータの系で同じ作り方のデータを作る（boucwen_mem_v1：k = 5000）."""
    rng = np.random.default_rng(seed)
    rms_tr = rng.uniform(20.0, 35.0, 8); rms_va = rng.uniform(20.0, 35.0, 2)
    jobs = [("train", _job_multisine(r, rng)) for r in rms_tr] + [("val", _job_multisine(r, rng)) for r in rms_va]
    jobs += [("test_interp", _job_multisine(30.0, rng)), ("test_amp50", _job_multisine(50.0, rng)),
             ("test_amp70", _job_multisine(70.0, rng))]
    u_tr_max = max(np.abs(j["u"]).max() for s, j in jobs if s == "train")

    # 矢：帯域制限雑音 × 0 から直線的に上がる包絡（15 kHz で作り，750 Hz の u はその標本）
    n_ar, amp_arrow = 4 * N, 2.0
    L = (n_ar + PAD) * UP
    w = bandlimited_noise(L, TS / UP, *BAND, rng) * (np.arange(L) / (n_ar * UP))
    w *= amp_arrow * u_tr_max / np.abs(w[: n_ar * UP : UP][-n_ar // 10:]).max()
    jobs.append(("test_arrow", _job_aperiodic(w, n_ar)))

    # 止める：multisine 4096 点のあと入力 0
    n_on = N // 2
    u_on = multisine(n_on, TS, *BAND, 30.0, rng)
    jobs.append(("test_stop", _job_aperiodic(np.concatenate([upsample_periodic(u_on), np.zeros((N - n_on + PAD) * UP)]), N)))

    # 低周波・大振幅：2〜5 Hz の正弦 3 本の和，最初の 0.25 s は余弦で立ち上げる
    L = (N + PAD) * UP
    t = np.arange(L) * TS / UP
    f_lf, ph_lf = rng.uniform(2.0, 5.0, 3), rng.uniform(0, 2 * np.pi, 3)
    lf = np.sin(2 * np.pi * f_lf[:, None] * t + ph_lf[:, None]).sum(0)
    lf *= np.where(t < 0.25, 0.5 - 0.5 * np.cos(np.pi * t / 0.25), 1.0)
    lf *= 120.0 / np.abs(lf[: N * UP]).max()
    jobs.append(("test_lowfreq", _job_aperiodic(lf, N)))

    # ステップ：±40 N を 0.5〜2 s ごとに切り替える（750 Hz の格子で切り替え，15 kHz では 0 次ホールド）
    st = np.empty(N + PAD)
    sgn, k = rng.choice([-1.0, 1.0]), 0
    while k < len(st):
        Lk = int(rng.uniform(0.5, 2.0) / TS)
        st[k:k + Lk] = 40.0 * sgn
        sgn, k = -sgn, k + Lk
    jobs.append(("test_step", _job_aperiodic(np.repeat(st, UP), N)))

    ds = _run(jobs, workers, params)
    _add_noise(ds, ["train", "val"], np.random.default_rng([seed, 1]))
    y_tr_max = float(np.abs(ds["train"]["x"][..., 0]).max())
    over = np.nonzero(np.abs(ds["test_arrow"]["x"][0, :, 0]) > y_tr_max)[0]
    start = int(over[0]) if len(over) else None
    cfg = _base_cfg(seed) | {
        "name": name, "params": PARAMS | (params or {}), "N": N, "train_rms_N": rms_tr.tolist(), "val_rms_N": rms_va.tolist(),
        "train_u_absmax": float(u_tr_max), "train_y_true_absmax": y_tr_max,
        "arrow": {"n": n_ar, "amp_ratio_u": amp_arrow, "u_peak_end": float(amp_arrow * u_tr_max),
                  "ref": "最後の 1/10 の |u| の最大 = amp_ratio_u × 学習の |u| の最大"},
        "arrow_extrap_start": start,
        "stop": {"n_on": n_on, "rms_N": 30.0},
        "lowfreq": {"freqs_hz": f_lf.tolist(), "phases": ph_lf.tolist(), "peak_N": 120.0, "fade_in_s": 0.25},
        "step": {"level_N": 40.0, "hold_s": [0.5, 2.0]},
        "pad_aperiodic": PAD,
        "splits": {"train": "multisine RMS 20〜35 N，定常の 1 周期 ×8，出力に雑音",
                   "val": "multisine RMS 20〜35 N，定常の 1 周期 ×2，出力に雑音",
                   "test_interp": "multisine RMS 30 N，定常の 1 周期",
                   "test_amp50": "multisine RMS 50 N，定常の 1 周期",
                   "test_amp70": "multisine RMS 70 N，定常の 1 周期",
                   "test_arrow": "帯域制限雑音 × 直線の包絡，初期状態 0",
                   "test_stop": "multisine 4096 点 → 入力 0 を 4096 点，初期状態 0",
                   "test_lowfreq": "2〜5 Hz の正弦 3 本，ピーク 120 N，初期状態 0",
                   "test_step": "±40 N のステップ，初期状態 0"}}
    return _save(name, ds, cfg)


def summarize(name: str):
    z = np.load(ROOT / "data" / name / "data.npz")
    cfg = json.loads((ROOT / "data" / name / "config.json").read_text())
    splits = list(dict.fromkeys(k.rsplit("_", 1)[0] for k in z.files))
    print(f"\n== {name} ==")
    print(f"{'split':16s} {'本数':>4s} {'長さ':>6s} {'|u|max[N]':>10s} {'y RMS[mm]':>10s} {'max|y|[mm]':>11s} {'max|z|[N]':>10s} {'雑音':>4s}")
    for s in splits:
        u, y = z[f"{s}_u"], z[f"{s}_y"]
        zmax = f"{np.abs(z[f'{s}_x'][..., 2]).max():10.1f}" if f"{s}_x" in z.files else f"{'-':>10s}"
        noisy = "あり" if s in cfg["noise"]["splits"] else "なし"
        print(f"{s:16s} {u.shape[0]:4d} {u.shape[1]:6d} {np.abs(u).max():10.1f} {1e3 * np.sqrt((y**2).mean()):10.4f} "
              f"{1e3 * np.abs(y).max():11.4f} {zmax} {noisy:>4s}")
    if "arrow_extrap_start" in cfg:
        print(f"test_arrow の外挿の開始点：{cfg['arrow_extrap_start']}（全 {z['test_arrow_u'].shape[1]} 点）")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["v1", "extrap", "mem", "all"])
    ap.add_argument("--src", type=Path, help="公式の Validation signals のフォルダ（data/raw/BoucWen/ にコピーする）")
    ap.add_argument("--seed-v1", type=int, default=0)
    ap.add_argument("--seed-extrap", type=int, default=1)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    if a.src is not None:
        RAW.mkdir(parents=True, exist_ok=True)
        for n in OFFICIAL:
            shutil.copy2(a.src / f"{n}.mat", RAW / f"{n}.mat")
    names = []
    if a.which in ("v1", "all"):
        make_v1(a.seed_v1, a.workers); names.append("boucwen_v1")
    if a.which in ("extrap", "all"):
        make_extrap(a.seed_extrap, a.workers); names.append("boucwen_extrap_v1")
    if a.which == "mem":                                 # 記憶（残留変位）を見る：ばねを 1/10（k = 5000）にすると，
        make_extrap(a.seed_extrap, a.workers, "boucwen_mem_v1", {"k": 5000.0})   # 入力を止めた後に RMS の約半分の変位が残る
        names.append("boucwen_mem_v1")
    for n in names:
        summarize(n)
