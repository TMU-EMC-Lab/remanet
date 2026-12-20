#!/usr/bin/env python3
"""既存のデータセットから，学習・検証のデータを減らした派生のデータセットを作る（データの量を減らしたときの精度を見る）.

  .venv/bin/python scripts/make_subset.py --src boucwen_v1_1p --name boucwen_v1_L2048 --len 2048
  学習：各系列の先頭 --len 点（--n-train 本）。検証：各系列の先頭 --val-len 点（既定は --len と同じ，--n-val 本）。
  試験の分割はそのまま写す。config.json に元のデータセットと切り方を書く.

boucwen_v1_1p（学習 1 周期 8192 点）も，boucwen_v1 から --n-train 1 --len 8192 --val-len 8192 で作ったものと同じ
（10-14 に確認。当時は手で作った）。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--len", type=int, required=True)
    ap.add_argument("--val-len", type=int, default=None)
    ap.add_argument("--n-train", type=int, default=None)
    ap.add_argument("--n-val", type=int, default=None)
    ap.add_argument("--offset", type=int, default=0, help="学習・検証の各系列を切り出す始点（既定は先頭）。切り出す場所で結果が変わらないかを見る")
    ap.add_argument("--val-train", action="store_true", help="検証に学習と同じ記録を使う（学習以外のデータを一切使わない）")
    a = ap.parse_args()
    src, dst = ROOT / "data" / a.src, ROOT / "data" / a.name
    z = np.load(src / "data.npz")
    vl = a.val_len or a.len
    out = {}
    for key in z.files:
        x = z[key]
        if key.startswith("train_"):
            out[key] = x[:a.n_train, a.offset:a.offset + a.len]
        elif key.startswith("val_"):
            out[key] = x[:a.n_val, a.offset:a.offset + vl]
        else:
            out[key] = x
    if a.val_train:                                              # 選択も学習の記録だけで行う（文献の上位が別の検証データを
        for k in ("u", "y", "x"):                                # 使ったか書いていないので，公平のための版）
            if f"train_{k}" in out:
                out[f"val_{k}"] = out[f"train_{k}"].copy()
        vl = a.len
    cfg = json.loads((src / "config.json").read_text())
    n_tr, n_va = out["train_u"].shape[0], out["val_u"].shape[0]
    cfg["name"] = a.name
    at = "先頭" if a.offset == 0 else f"{a.offset} 点目から"
    cfg["derived_from"] = {"src": a.src, "train": f"{n_tr} 本 × {at} {a.len} 点", "val": f"{n_va} 本 × {at} {vl} 点",
                           "offset": a.offset, "script": "scripts/make_subset.py"}
    cfg.setdefault("splits", {})["train"] = f"{a.src} の学習の{at} {a.len} 点 × {n_tr} 本"
    cfg["splits"]["val"] = "学習と同じ記録（学習以外のデータを使わない）" if a.val_train else f"{a.src} の検証の{at} {vl} 点 × {n_va} 本"
    dst.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst / "data.npz", **out)
    (dst / "config.json").write_text(json.dumps(cfg, indent=1, ensure_ascii=False))
    print(dst, {k: v.shape for k, v in out.items() if not k.startswith("test")})


if __name__ == "__main__":
    main()
