"""公式の SUBNET（deepSI 0.4.4，scripts/deepsi_subnet.py で学習した run）を Sim で回す（E58，11-18）.

モデル（deepSI の SUBNET，正規化した単位。deepSI の SUBNET.forward と同じ順）：
  x_0 = encoder(u_{−nb..−1}, y_{−na..−1})，y_k = h(x_k)（--feedthrough の版は h(x_k, u_k)），x_{k+1} = f(x_k, u_k)
  f，h，エンコーダは deepSI の MLP_res_net。scripts/deepsi_subnet.py の build で同じ網を作り，best_state.pt を読む
  （deepSI が要る。import は Sim を作るときだけなので，deepSI のない Python でもこのモジュールは読める）。
init：履歴（n_lag 点）の最後の nb 点の入力と最後の na 点の出力をエンコーダに渡す。deepsi_subnet.py の encoder_run_at
  （train.py と同じ試験の点）と同じ。0 の履歴（物理の 0）なら deepsi_subnet.py の free_run（静止から。文献の手順）と同じ。
  n_lag は result.json の args.n_lag（既定 50。deepsi_subnet.py の trainpy の手順と同じ）。
正規化：result.json の norm（学習データの平均・標準偏差，deepsi_subnet.py が書いた値）。u_n = (u − um)/us，y = y_n·ys + ym。
精度：網は学習・評価と同じ float32 で回す（状態 s は float32 の (B, nx)）。入力は float64 で正規化してから float32 にし
  （deepsi_subnet.py と同じ順），出力は float64 にして元の単位へ戻す。
対応しない版：--lookahead（エンコーダの履歴の最後の組に，履歴の外の入力 u_{n_lag} が要る），入力が 2 チャンネル以上。

  sim = load_sim("runs/boucwen_v1_5p/subnet_deepsi_default_150k/s0")   # simiface.SIM_MODULES に "oscsysid.ext_subnet" を足してある
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from .simiface import ROOT, Sim, register_sim

MODEL_NAME = "subnet_deepsi"     # deepsi_subnet.py の result.json は args.model を書かないので，simiface.run_model_name がこの名前を付ける


class SubnetSim(Sim):
    def __init__(self, run_dir):
        self.run_dir = Path(run_dir)
        res = json.loads((self.run_dir / "result.json").read_text())
        a = argparse.Namespace(**{"lookahead": False, "feedthrough": False, "layers": 2, "hidden": 64, "n_lag": 50, **res["args"]})
        nrm = res.get("norm", {})
        if a.lookahead:
            raise NotImplementedError("--lookahead の SUBNET には対応していない（エンコーダの履歴に u_{n_lag} が要る）")
        if int(nrm.get("n_u", 1)) != 1:
            raise NotImplementedError("入力が 1 チャンネルの SUBNET だけに対応")
        sys.path.insert(0, str(ROOT / "scripts"))
        import deepsi_subnet as D                      # deepSI を読む（学習と同じ build で網を作る）
        D.LOOKAHEAD, D.N_U = False, 1
        rng = torch.get_rng_state()
        model = D.build(a)                             # build は torch.manual_seed(seed) を呼ぶので，乱数の状態を戻す
        torch.set_rng_state(rng)
        model.load_state_dict(torch.load(self.run_dir / "best_state.pt", map_location="cpu", weights_only=True))
        self.m = model.eval()
        for p in self.m.parameters():
            p.requires_grad_(False)
        self.na, self.nb, self.nx, self.feedthrough = int(self.m.na), int(self.m.nb), int(self.m.nx), bool(a.feedthrough)
        self.n_lag, self.n_u, self.uses_next_input = int(a.n_lag), 1, False
        if self.n_lag < max(self.na, self.nb):
            raise ValueError(f"n_lag = {self.n_lag} が履歴の長さ max(na, nb) = {max(self.na, self.nb)} より短い")
        self.um, self.us = float(nrm["umean"]), float(nrm["ustd"])
        self.ym, self.ys = float(nrm["ymean"]), float(nrm["ystd"])

    def _u(self, u):
        """元の単位の入力（(..., 1) か (...,)）→ 正規化した float32（deepSI の "scalar"：最後の軸なし）."""
        u = torch.as_tensor(u, dtype=torch.float64)
        if u.shape[-1:] == (1,):
            u = u[..., 0]
        return ((u - self.um) / self.us).float()

    @torch.no_grad()
    def init(self, u_hist, y_hist):
        un = self._u(u_hist)                                                  # (B, n_lag)
        yn = (torch.as_tensor(y_hist, dtype=torch.float64)[..., 0] - self.ym) / self.ys
        L = un.shape[1]
        return self.m.encoder(un[:, L - self.nb:].contiguous(), yn[:, L - self.na:].float().contiguous())

    @torch.no_grad()
    def step(self, s, u_k, u_next=None):
        return self.m.f(s, self._u(u_k))

    @torch.no_grad()
    def output(self, s, u_k):
        y = self.m.h(s, self._u(u_k)) if self.feedthrough else self.m.h(s)  # (B,)
        return y.double()[:, None] * self.ys + self.ym


register_sim(MODEL_NAME, SubnetSim)
