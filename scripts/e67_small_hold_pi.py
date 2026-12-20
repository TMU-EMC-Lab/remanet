#!/usr/bin/env python3
"""E67：PI 型（PIPort）の「残る力」の試験を scripts/e55_small_hold.py のまま回すための入口（11-29 夜）.

mr_closed_loop.TorchWrap は F₀（出力のずれ y0）を HystPort などの決まった型にしか設定せず，PIPort では None のまま
になる（e55_small_hold の mr が F0 = N(float(W.y0)) で止まる）。PIPort の出力は sign·r·f + y0 なので，HystPort と同じく
y0 = model.y0 を入れてから，e55_small_hold.py をそのまま（同じ引数で）呼ぶ。評価の台本は変えない.
  python scripts/e67_small_hold_pi.py mr --key pi --cond <cond> --seed 0 --roots runs_e67 --out runs_e67/_mr_hold
"""
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT))
import mr_closed_loop as CL  # noqa: E402

_orig = CL.TorchWrap.__init__


def _init(self, *a, **k):
    _orig(self, *a, **k)
    if self.y0 is None and self.cls == "PIPort" and getattr(self.m, "y0", None) is not None:
        self.y0 = float(self.m.y0)


CL.TorchWrap.__init__ = _init
sys.argv = [str(ROOT / "scripts" / "e55_small_hold.py")] + sys.argv[1:]
runpy.run_path(str(ROOT / "scripts" / "e55_small_hold.py"), run_name="__main__")
