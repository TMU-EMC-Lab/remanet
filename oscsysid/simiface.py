"""学習済みのモデルを，評価の台本から同じ形で回すための入口（E58，11-17）.

比較相手には，train.py で学習するモデル（状態空間の形）のほかに，公式のコードで学習するモデル（deepSI の SUBNET）が入る。開ループ・閉ループ・静止の試験は，どのモデルも次の Sim だけを通して回す。

  sim = load_sim(run_dir)                 # run_dir/result.json の args.model で振り分ける
  s = sim.init(u_hist, y_hist)            # 元の単位。u_hist: (B, n_lag, n_u)，y_hist: (B, n_lag, 1)。静止から始めるなら 0 を渡す
  y_k = sim.output(s, u_k)                # (B, 1)。時刻 k の出力（u_k を入れる前の状態から決まる）
  s = sim.step(s, u_k, u_next)            # (B, n_u)。u_next は次の時刻の入力（標本の間の入力を補間するモデルが使う。使わないモデルは無視）

決まり：
  ・単位は元の単位（Bouc–Wen は u [N]，y [m]。MR ダンパは u [cm/s]，y [N]），float64，先頭の軸はバッチ。勾配は要らない（torch.no_grad の中で呼ぶ）。
  ・状態 s の中身はモデルごとに自由（テンソルでも辞書でもよい）。評価の台本は中を見ない。ただし sim.clone(s) で写しを作れること
    （閉ループの台本が，つなぎ目の反復で同じ状態から step をやり直すため）。
  ・step は u_k と u_next だけで決まる（乱数や外の状態を持たない）。同じ (s, u_k, u_next) には同じ答えを返す。
  ・新しい種類のモデルは，自分のモジュールに Sim を継いだクラスを書き，register_sim("モデル名", 関数(run_dir) -> Sim) で登録する。
    登録するモジュールの名前を SIM_MODULES に足す（load_sim が import する）。
"""
from __future__ import annotations

import os  # noqa: E401
import copy
import importlib
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SIM_MODULES: list[str] = ["oscsysid.ext_subnet"]          # Sim を登録するモジュール。足したら 1 つずつ書く
_REG: dict = {}


def register_sim(model_name: str, factory):
    _REG[model_name] = factory


class Sim:
    n_lag: int = 0
    n_u: int = 1
    uses_next_input: bool = False

    def init(self, u_hist, y_hist):
        raise NotImplementedError

    def step(self, s, u_k, u_next=None):
        raise NotImplementedError

    def output(self, s, u_k):
        raise NotImplementedError

    def clone(self, s):
        return s.clone() if torch.is_tensor(s) else copy.deepcopy(s)

    @torch.no_grad()
    def simulate(self, u, y_hist=None):
        """u: (B, L, n_u)，y_hist: (B, n_lag, 1)（なければ 0）。返り値 (B, L − n_lag, 1)：時刻 n_lag 以降の出力."""
        u = torch.as_tensor(np.asarray(u), dtype=torch.float64)
        B, L = u.shape[:2]
        yh = torch.zeros(B, self.n_lag, 1, dtype=torch.float64) if y_hist is None else torch.as_tensor(np.asarray(y_hist), dtype=torch.float64)
        s = self.init(u[:, :self.n_lag], yh)
        out = []
        for k in range(self.n_lag, L):
            out.append(self.output(s, u[:, k]))
            s = self.step(s, u[:, k], u[:, min(k + 1, L - 1)])
        return torch.stack(out, 1)


class TrainSim(Sim):
    """train.py で学習したモデル（oscsysid.train の MODELS，エンコーダつき，正規化した単位）を元の単位で回す."""

    def __init__(self, run_dir):
        import sys
        sys.path.insert(0, str(ROOT / "scripts"))
        from eval_hyst import load_run
        self.args, self.cfg, self.ds, self.norm, self.model, self.enc = load_run(Path(run_dir))
        self.n_lag = int(self.args["n_lag"]); self.n_u = self.ds["train"]["u"].shape[-1]
        self.uses_next_input = bool(getattr(self.model, "uses_next_input", False))
        # E59：学習済みの重みのまま，評価のときだけ入力の入れ方を替える（OSC_INPUT_MODE=core か core_mid。PHHyst の離散勾配型だけ）。
        # 結果は必ず --out-dir で別の場所に書く（run のフォルダの既存の評価を上書きしない）
        import os
        mode = os.environ.get("OSC_INPUT_MODE")
        if mode and hasattr(self.model, "input_mode") and getattr(self.model, "conservative", "") == "dg":
            assert mode in ("split", "core", "core_mid"), mode
            self.model.input_mode = mode
        t = lambda v: torch.tensor(np.asarray(v, dtype=float), dtype=torch.float64)
        self.um, self.us, self.ym, self.ys = t(self.norm.um), t(self.norm.us), t(self.norm.ym), t(self.norm.ys)

    def _u(self, u):
        return (torch.as_tensor(u, dtype=torch.float64) - self.um) / self.us

    @torch.no_grad()
    def init(self, u_hist, y_hist):
        return self.enc(self._u(u_hist), (torch.as_tensor(y_hist, dtype=torch.float64) - self.ym) / self.ys)

    @torch.no_grad()
    def step(self, s, u_k, u_next=None):
        if self.uses_next_input:
            return self.model.step(s, self._u(u_k), self._u(u_k if u_next is None else u_next))
        return self.model.step(s, self._u(u_k))

    @torch.no_grad()
    def output(self, s, u_k):
        return self.model.output(s, self._u(u_k))[:, :1] * self.ys + self.ym


def run_model_name(res: dict):
    """result.json の中身からモデルの名前。train.py と外部の学習の台本は args.model に書く。scripts/deepsi_subnet.py
    （公式の SUBNET）は書かないので，settings.impl が deepSI で始まれば "subnet_deepsi"（oscsysid.ext_subnet）とする."""
    name = res.get("args", {}).get("model")
    if name is None and str(res.get("settings", {}).get("impl", "")).startswith("deepSI"):
        name = "subnet_deepsi"
    return name


def load_sim(run_dir) -> Sim:
    run_dir = Path(run_dir)
    for m in SIM_MODULES:
        try:
            importlib.import_module(m)
        except ModuleNotFoundError as e:
            if e.name != m:                                       # そのモジュール自体が無いときだけ飛ばす（中の import の失敗は隠さない）
                raise
    name = run_model_name(json.loads((run_dir / "result.json").read_text()))
    if name in _REG:
        return _REG[name](run_dir)
    return TrainSim(run_dir)
