#!/usr/bin/env python3
"""E67：Kirchgässner の等価回路の型（oscsysid/kirch.py）を，今の評価のスクリプトのまま回すための入口（12-07）.

mr_closed_loop.TorchWrap は F₀（出力の偏り y0）と蓄積関数の換算 C を決まった型にしか設定しない。Kirch の型では None のままで，
e55_small_hold の mr が F0 = N(float(W.y0)) で止まり，閉ループでは自分の蓄積関数を含めた収支 D_tot が記録されない。
ここで TorchWrap.__init__ を包んで次を入れてから，評価のスクリプトをそのまま（同じ引数で）呼ぶ。評価のスクリプトは変えない。
  KirchPassivePort：y0 = model.y0，C = 0.01·(1/g)·σ_F·σ_V·Δt [J]
    （s(y − y0)Δq ≥ ΔH，Δq = g·u なので，正規化した供給 s(y − y0)u の和 ≥ ΔH/g。HystPort の C で r = 1 としたもの）
  KirchClassicalPort，KirchHyperPort：y0 = model.y0，C = None（蓄積関数の保証はない）

  python scripts/e67_kirch_wrap.py closed --model gru --cond <cond> --roots runs_e67 --seed 0 --out runs_e67/_mr_closed/<札>
  python scripts/e67_kirch_wrap.py hold mr --key kirch_passive --cond <cond> --seed 0 --roots runs_e67 --out runs_e67/_mr_hold

closed：scripts/mr_closed_loop.py の main()。ここで import したモジュールの main() を呼ぶ（runpy でファイルを実行し直すと，
  新しい名前空間に包む前の TorchWrap が作られて，上の設定が効かない）。--model gru は条件を --cond で差し替えるための鍵で，
  結果は res_gru_s<seed>.json に出る（PI 型と同じ使い方）
hold：scripts/e55_small_hold.py を runpy で実行する（中で import mr_closed_loop するので，包んだ TorchWrap が使われる）
周期入力の仕事（scripts/cyclework_reeval.py mr112 --only 0 --cond <cond>）は，この入口なしでそのまま動く
  （型の名前で分かれるのは蓄積関数の収支の記録だけで，Kirch の型はその対象に入らない。仕事 W の値は同じ計算）
"""
import runpy
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT))
import mr_closed_loop as CL  # noqa: E402

KIRCH = ("KirchPassivePort", "KirchClassicalPort", "KirchHyperPort")
_orig = CL.TorchWrap.__init__


def _init(self, run, st, *a, **k):
    _orig(self, run, st, *a, **k)
    if self.cls in KIRCH:
        self.y0 = float(self.m.y0)
        if self.cls == "KirchPassivePort":
            self.C = 0.01 * (1.0 / float(torch.exp(self.m.log_g))) * st["ys"] * st["us"] * CL.DT
        else:
            self.C = None


_init._kirch = True
if not getattr(CL.TorchWrap.__init__, "_kirch", False):
    CL.TorchWrap.__init__ = _init


def main(argv):
    if not argv or argv[0] not in ("closed", "hold"):
        raise SystemExit("使い方：e67_kirch_wrap.py closed <mr_closed_loop.py の引数> ｜ hold <e55_small_hold.py の引数>")
    cmd, rest = argv[0], argv[1:]
    if cmd == "closed":
        sys.argv = [str(ROOT / "scripts" / "mr_closed_loop.py")] + rest
        CL.main()
    else:
        sys.argv = [str(ROOT / "scripts" / "e55_small_hold.py")] + rest
        runpy.run_path(str(ROOT / "scripts" / "e55_small_hold.py"), run_name="__main__")


if __name__ == "__main__":
    main(sys.argv[1:])
