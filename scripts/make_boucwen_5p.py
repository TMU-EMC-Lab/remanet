#!/usr/bin/env python3
"""boucwen_v1 から，文献の「5 周期」と同じ作りの学習データ boucwen_v1_5p を作る（E58，11-17）.

Bouc–Wen ベンチマークで 40960 点（5 周期）を学習に使う論文（dynoNet など）は，1 つの multisine を 5 周期続けた記録を使う。
定常では同じ入力と同じ無雑音の出力が繰り返され，周期ごとに違うのは出力の雑音だけである。そこで
  学習：boucwen_v1 の学習の 1 本目（boucwen_v1_1p と同じ入力）を 5 本並べる。1 本目の出力は boucwen_v1_1p と同じ雑音つきの出力，
        2〜5 本目は無雑音の出力（x の 1 列目）に同じ大きさ（RMS 8e-6 m，白色）の別の雑音を足す（乱数 [seed, 5]）。
  検証・試験：boucwen_v1 と同じ。
とする。1 周期との違いは雑音が平均される分だけで，入力の種類は増えない（config.json に書く）。

  python scripts/make_boucwen_5p.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
N_PERIODS = 5


def main():
    src, dst = ROOT / "data" / "boucwen_v1", ROOT / "data" / "boucwen_v1_5p"
    d = dict(np.load(src / "data.npz"))
    cfg = json.loads((src / "config.json").read_text())
    rms = float(cfg["noise"]["rms_m"])
    rng = np.random.default_rng([int(cfg["seed"]), 5])
    u0, x0, y0 = d["train_u"][0], d["train_x"][0], d["train_y"][0]
    ys = [y0] + [x0[:, :1] + rng.normal(0.0, rms, y0.shape) for _ in range(N_PERIODS - 1)]
    d["train_u"] = np.stack([u0] * N_PERIODS); d["train_x"] = np.stack([x0] * N_PERIODS); d["train_y"] = np.stack(ys)
    cfg["name"] = "boucwen_v1_5p"
    cfg["train_rms_N"] = cfg["train_rms_N"][:1] * N_PERIODS
    cfg["splits"]["train"] = ("multisine RMS 50 N，boucwen_v1 の学習の 1 本目（boucwen_v1_1p と同じ入力）の定常の 5 周期。1 周期目の出力は "
                              "boucwen_v1_1p と同じ，2〜5 周期目は無雑音の出力に同じ大きさの別の雑音。文献の 40960 点（1 実現 × 5 周期）にそろえる")
    cfg["source"] = "boucwen_v1（scripts/make_boucwen_5p.py）"
    dst.mkdir(parents=True, exist_ok=True)
    np.savez(dst / "data.npz", **d)
    (dst / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False))
    e = [float(np.sqrt(np.mean((d["train_y"][i, :, 0] - x0[:, 0]) ** 2))) for i in range(N_PERIODS)]
    print({k: v.shape for k, v in d.items()}); print("雑音の RMS（周期ごと）:", [f"{v:.3e}" for v in e])


if __name__ == "__main__":
    main()
