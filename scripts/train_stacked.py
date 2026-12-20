#!/usr/bin/env python3
"""同じ条件のモデルを seed の数だけまとめて 1 つの計算で学習する（E58 の GPU の検討，11-17）.

oscsysid.train と同じ手順を seed ごとに独立に行う。違うのは，N 本のパラメータを先頭の軸に積み（torch.func.stack_module_state），
1 本分の計算を torch.func.vmap で N 本に広げること。小さなモデルでは 1 回の演算が小さすぎて GPU が遊ぶので，
N 本を 1 回の演算で回すと 1 反復の時間がほぼ N によらない。GPU では 1 反復（前向き・逆伝播・Adam）を CUDA グラフに
取り込み，演算ごとの起動の手間も省く。

seed ごとに train.py と同じにしていること：
  - 初期値：torch.manual_seed(seed) のあとでモデル → エンコーダの順に作る（train.py と同じ乱数の並び）。--init は best.pt から。
  - ミニバッチ：np.random.default_rng(seed)（--init なら [seed, 1]）で train.py の batches() と同じ順に乱数を引く（同じ区間の並び）。
  - 損失・Adam（lr，β，ε は torch の既定。foreach=False の 1 テンソルずつの式と同じ順の演算），損失が有限でない反復は
    その seed だけ更新しない（Adam の状態も進めない。n_bad に数える）。
  - エポックごとに検証の RMSE（元の単位）で最良を選び，best.pt を保存。best_ep{25,50,100,150}.pt，history_partial.json，
    最後に最良の重みで試験を評価して result.json・history.json・<split>_yhat.npy を書く（train.py と同じ形・同じ置き場）。
違い（丸めの範囲）：まとめた演算（bmm など）は 1 本ずつの演算と足し算の順が違うことがあり，結果は丸めの桁で違う。
  学習は丸めの差を広げうるので，seed ごとの曲線は途中から離れうる（手順としては同じ）。

  python scripts/train_stacked.py --data boucwen_v1_1p --model ssnn --n-x 3 --model-kw '{"width":15}' --tag _nx3_E55 \\
      --n-lag 50 --T 100 --double --seeds 0-9 --epochs 100 --device cuda:0 --fuse
学習率の違う設定もまとめる（E66，11-24）：--lrs 3e-4,1e-3,3e-3 --out-tmpl 'runs_e66/<data>/<cond>_lr{lr}_E66s1/s{seed}'
  （--lrs × --seeds の全部の組を 1 つの計算にする。学習率はメンバーごとに Adam の中だけで使う。{lr} は lr_tag(lr) の文字）
  続き（train.py --init と同じ）：--init 'runs/boucwen_v1_1p/<cond>_E55/s{seed}' --tag _E55cont --epochs 150
  計測だけ：--bench-iters 20（学習の反復の時間を測って終わる。何も書かない）

--fuse：1 標本の計算を make_fx で (N, ...) の普通の演算に展開し，torch.compile（inductor，GPU は Triton）で融合する。
  PHHyst のように 1 標本が数千の小さな演算になるモデルでは必須（融合なしでは 1 反復が 128 万回の起動になり，CUDA グラフにも
  載らない）。初回の compile は PHHyst で 5〜10 分。CUDA グラフ（既定で使う。--no-graph で外す）と組み合わせる。
vmap に乗るモデル（11-17 に scripts/check_stacked_equiv.py で 1 本ずつと損失・勾配が丸めの範囲で一致）：phhyst，phhyst_mlpz，
  phnn_dg，boucwen_phys，ssnn。乗らないもの：phnn（step の中の torch.autograd.grad），ren_*（自前の autograd.Function と
  data_ptr の鍵のキャッシュ），wh_nn（data_ptr の鍵のキャッシュ）。これらは vmap に合う書き方の版が要る（未実装）。
serverA の注意：user の全スレッド数が上限 4096（ulimit -u の soft）に近く，compile の子プロセス（ptxas・g++）の fork が
  失敗する（"ptxas failed with error code -1"）。起動する前に ulimit -u 100000（hard の範囲で自分のプロセスだけ）。
記憶（float64，バッチ 128，--fuse）：PHHyst は 1 本あたり約 0.63 GB（11-18 に serverA で N = 50 が 32 GB，N = 75 が 47 GB）。
  80 GB の A100 で N = 75 は動き，N = 100 は CUDA グラフの取り込みでメモリが足りずに落ちた。40 GB の A100 では N ≈ 40 までが目安
  （未確認）。torch.utils.checkpoint は torch 2.1 の compile と組み合わせると失敗したので入れていない。
初回の compile の時間は N とともに延びる（PHHyst で N = 10 は約 7 分，N = 75 は約 26 分。serverA の CPU が混んでいたとき）。
1 枚の GPU に MPS で N = 10 を 4 本重ねると，1 本の反復は 0.82 s → 1.19 s（処理量は 1 本のときの約 2.8 倍）だったが，4 本中 2 本が
  検証の CUDA グラフの取り込みでメモリ不足で落ちた（GPU のメモリには余りがあった。11-18）。1 枚には 1 プロセスで N を大きくする方が速く，安全。
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.func import functional_call, stack_module_state, vmap

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from oscsysid.data import load_dataset  # noqa: E402
from oscsysid.models import MODELS, Encoder, n_params  # noqa: E402
from oscsysid.train import Normalizer, WARMUP, simulate  # noqa: E402

CKPT_EPOCHS = (25, 50, 100, 150)


def lr_tag(lr: float) -> str:
    """学習率の札（E66）：1e-3 → '1e-03'，3e-4 → '3e-04'（出力先の名前に使う）."""
    return f"{lr:.0e}" if float(f"{lr:.0e}") == lr else repr(lr)


def parse_seeds(s: str) -> list[int]:
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-"); out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


class Pair(nn.Module):
    """モデルとエンコーダを 1 つにまとめる。forward(..., mode=) で学習の損失・初期状態・1 標本（出力と更新）を返す."""

    def __init__(self, model, enc, n_lag):
        super().__init__()
        self.model, self.enc, self.n_lag = model, enc, n_lag
        self.nxt = getattr(model, "uses_next_input", False)

    def forward(self, *a, mode):
        if mode == "loss":                                       # train.py の 1 反復の損失と同じ式
            u, y = a
            yh = simulate(self.model, self.enc, u, y, self.n_lag)
            return ((yh - y[:, self.n_lag:])**2).mean()
        if mode == "enc":
            return self.enc(*a)
        if mode == "out_step":                                   # simulate の 1 標本（出力 → 更新）
            x, u, un = a
            yk = self.model.output(x, u)
            return yk, (self.model.step(x, u, un) if self.nxt else self.model.step(x, u))
        raise ValueError(mode)


class StackedAdam:
    """N 本の独立な Adam（torch.optim.Adam の foreach=False・amsgrad なし・重み減衰なしと同じ式）.
    step(ok)：ok[i] が False の seed は，パラメータも m・v・反復の回数も変えない（train.py が更新を飛ばすのと同じ）."""

    def __init__(self, params: list[torch.Tensor], n: int, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, wd=0.0):
        self.wd = wd                                             # E66：> 0 なら AdamW（torch.optim.AdamW の foreach=False と同じ：先に p ← p(1 − lr·wd)）
        # lr：数（全員同じ）か，長さ n の列（メンバーごと。E66）。torch の Adam と同じく step_size = lr / (1 − β₁ᵗ)
        lr_t = torch.as_tensor(lr, dtype=torch.float64, device=params[0].device)
        self.params, self.lr, (self.b1, self.b2), self.eps = params, (lr_t.expand(n).clone() if lr_t.dim() == 0 else lr_t), betas, eps
        self.m = [torch.zeros_like(p) for p in params]
        self.v = [torch.zeros_like(p) for p in params]
        self.t = torch.zeros(n, dtype=torch.float64, device=params[0].device)

    @torch.no_grad()
    def step(self, ok: torch.Tensor):
        self.t.add_(ok.to(self.t.dtype))
        t = torch.clamp(self.t, min=1.0)                         # 一度も更新していない seed の 0 割りを避ける（その seed は ok=False で変えない）
        bc1 = 1 - self.b1 ** t
        bc2s = torch.sqrt(1 - self.b2 ** t)
        step_size = self.lr / bc1
        for p, m, v in zip(self.params, self.m, self.v):
            g = p.grad
            if g is None:                                        # 使われないパラメータ（torch の Adam も飛ばす）
                continue
            sh = (-1,) + (1,) * (p.dim() - 1)
            okb = ok.view(sh)
            g = torch.where(okb, g, torch.zeros_like(g))
            m_new = m.lerp(g, 1 - self.b1)
            v_new = v * self.b2 + (1 - self.b2) * g * g
            denom = (v_new.sqrt() / bc2s.view(sh).to(p.dtype)).add_(self.eps)
            pw = p * (1 - self.lr * self.wd).view(sh).to(p.dtype) if self.wd > 0 else p
            p_new = pw - step_size.view(sh).to(p.dtype) * m_new / denom
            m.copy_(torch.where(okb, m_new, m)); v.copy_(torch.where(okb, v_new, v))
            p.copy_(torch.where(okb, p_new, p))


class SeedRng:
    """seed ごとの np.random.Generator で，train.py の batches() と同じ順に区間の (記録, 始点) を引く."""

    def __init__(self, seeds, init: bool, R, Nlen, n_lag, T, batch, lengths):
        # 同じ seed のメンバー（学習率だけ違う）は，それぞれ自分の生成器を持つ（train.py の 1 本ずつと同じ並び）
        self.rngs = [np.random.default_rng([s, 1] if init else s) for s in seeds]
        self.R, self.Nlen, self.n_lag, self.T, self.batch, self.lengths = R, Nlen, n_lag, T, batch, lengths

    def draw(self):
        rs, ss = [], []
        for rng in self.rngs:
            if self.lengths is None:
                r = rng.integers(0, self.R, self.batch)
                s = rng.integers(0, self.Nlen - self.n_lag - self.T, self.batch)
            else:
                n_win = np.asarray(self.lengths) - self.n_lag - self.T
                r = rng.choice(self.R, self.batch, p=n_win / n_win.sum())
                s = (rng.random(self.batch) * n_win[r]).astype(int)
            rs.append(r); ss.append(s)
        return np.stack(rs), np.stack(ss)


class Stacked:
    """N 本のパラメータと，vmap した損失・検証の関数・CUDA グラフをまとめたもの."""

    def __init__(self, pairs: list[Pair], device, use_graph: bool, eval_chunk: int = 256, fuse: bool = False):
        self.N = len(pairs)
        self.dev = torch.device(device)
        self.use_graph = use_graph and self.dev.type == "cuda"
        self.eval_chunk = eval_chunk
        self.fuse = fuse
        self.n_lag = pairs[0].n_lag
        self._fused_fns = {}
        self.tmpl = copy.deepcopy(pairs[0]).to(self.dev)
        P, Bf = stack_module_state(pairs)
        self.P = {k: v.detach().to(self.dev).requires_grad_(True) for k, v in P.items()}
        self.Bf = {k: v.to(self.dev) for k, v in Bf.items()}
        self.P_det = {k: v.detach() for k, v in self.P.items()}  # 評価用（同じ記憶域。勾配なしなので融合の関数を最良の重みと共有できる）
        self.keys = list(self.P)

        def call(mode):
            def f(p, b, *a):
                return functional_call(self.tmpl, (p, b), a, {"mode": mode})
            return f
        self.vloss = vmap(call("loss"), in_dims=(0, 0, 0, 0))
        self.venc = vmap(call("enc"), in_dims=(0, 0, None, None))         # 検証・試験：入力は全 seed で共通
        self.vos = vmap(call("out_step"), in_dims=(0, 0, 0, None, None))
        self.venc_b = vmap(call("enc"), in_dims=(0, 0, 0, 0))              # 学習（--fuse）：入力も seed ごと
        self.vos_b = vmap(call("out_step"), in_dims=(0, 0, 0, 0, 0))
        self._eval_graphs = {}

    # --- 融合（--fuse）：make_fx で vmap を (N, ...) の普通の演算のグラフに展開し，torch.compile（inductor）で 1 標本を融合 ---
    def _fused(self, key, train: bool, P, x, u, un):
        if key not in self._fused_fns:
            from torch.fx.experimental.proxy_tensor import make_fx
            was = self.tmpl.training
            self.tmpl.train(train)
            f = self.vos_b if u.dim() == 3 else self.vos
            gm = make_fx(f)(P, self.Bf, x, u, un)
            self.tmpl.train(was)
            self._fused_fns[key] = torch.compile(gm, dynamic=False)
        return self._fused_fns[key]

    def _loss_fused(self, ub, yb):
        """vloss と同じ値（seed ごとの (B, T, n_y) の平均二乗誤差）を，融合した 1 標本の関数で."""
        n_lag, L = self.n_lag, ub.shape[2]
        x = self.venc_b(self.P, self.Bf, ub[:, :, :n_lag], yb[:, :, :n_lag])
        us = [ub[:, :, k].clone() for k in range(L)]            # 区間の view ではなく写しを渡す（融合の関数の入力の形をそろえる）
        f = self._fused(("train",), True, self.P, x, us[n_lag], us[n_lag + 1])
        ys = []
        for k in range(n_lag, L):
            yk, x = f(self.P, self.Bf, x, us[k], us[min(k + 1, L - 1)])
            ys.append(yk)
        yh = torch.stack(ys, 2)
        return ((yh - yb[:, :, n_lag:])**2).mean(dim=(1, 2, 3))

    # --- 学習 ---
    def setup_train(self, u_tr, y_tr, n_lag, T, batch, lr, wd=0.0):
        self.u_tr = torch.as_tensor(u_tr, device=self.dev); self.y_tr = torch.as_tensor(y_tr, device=self.dev)
        self.ar = torch.arange(n_lag + T, device=self.dev)
        self.r_buf = torch.zeros(self.N, batch, dtype=torch.long, device=self.dev)
        self.s_buf = torch.zeros(self.N, batch, dtype=torch.long, device=self.dev)
        self.opt = StackedAdam([self.P[k] for k in self.keys], self.N, lr=lr, wd=wd)
        self.acc_loss = torch.zeros(self.N, dtype=torch.float64, device=self.dev)
        self.acc_bad = torch.zeros(self.N, dtype=torch.long, device=self.dev)
        self.graph = None

    def _iter_body(self):
        idx = self.s_buf.unsqueeze(-1) + self.ar                 # (N, B, n_lag + T)
        rr = self.r_buf.unsqueeze(-1).expand_as(idx)
        ub, yb = self.u_tr[rr, idx], self.y_tr[rr, idx]          # (N, B, L, ·)：train.py の batches() と同じ値
        losses = self._loss_fused(ub, yb) if self.fuse else self.vloss(self.P, self.Bf, ub, yb)   # (N,)
        losses.sum().backward()                                  # 独立なので，seed i の勾配は loss_i の勾配
        ok = torch.isfinite(losses)
        self.opt.step(ok)
        with torch.no_grad():
            self.acc_loss.add_(torch.where(ok, losses.detach(), torch.zeros_like(losses)))
            self.acc_bad.add_((~ok).long())

    def _zero_grad(self):
        for p in self.P.values():
            p.grad = None

    def train_iter(self, r: np.ndarray, s: np.ndarray):
        self.r_buf.copy_(torch.as_tensor(r), non_blocking=False); self.s_buf.copy_(torch.as_tensor(s))
        if not self.use_graph:
            self._zero_grad(); self._iter_body(); return
        if self.graph is None:
            self._capture()
        self.graph.replay()

    def _capture(self):
        """1 反復を CUDA グラフに取り込む。取り込みの前に別のストリームで 3 回回すと Adam が 3 回進んでしまうので，
        温めは状態を写してから行い，終わったら戻す."""
        saved = ({k: v.detach().clone() for k, v in self.P.items()}, [m.clone() for m in self.opt.m],
                 [v.clone() for v in self.opt.v], self.opt.t.clone(), self.acc_loss.clone(), self.acc_bad.clone())
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                self._zero_grad(); self._iter_body()
        torch.cuda.current_stream().wait_stream(s)
        self._zero_grad()
        torch.cuda.empty_cache()                                 # 温めで確保したままの記憶を返す（取り込みは別の記憶の池を使うので，
                                                                 # 返さないと N が大きいとき 2 倍要る）
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._iter_body()
        torch.cuda.synchronize()
        with torch.no_grad():                                    # 温めと取り込みで進んだ分を戻す（取り込みの中は実行されないが念のため）
            for k, v in saved[0].items():
                self.P[k].copy_(v)
            for a, b in zip(self.opt.m, saved[1]): a.copy_(b)
            for a, b in zip(self.opt.v, saved[2]): a.copy_(b)
            self.opt.t.copy_(saved[3]); self.acc_loss.copy_(saved[4]); self.acc_bad.copy_(saved[5])
        self.graph = g

    def pop_epoch_stats(self):
        tl, nb = self.acc_loss.cpu().numpy().copy(), self.acc_bad.cpu().numpy().copy()
        self.acc_loss.zero_(); return tl, nb

    # --- 評価（全長の自由走行。入力は全 seed で共通）---
    @torch.no_grad()
    def simulate_shared(self, u: torch.Tensor, y: torch.Tensor, n_lag: int, P=None) -> torch.Tensor:
        """u, y: (R, L, ·)（正規化）。返り値 (N, R, L − n_lag, n_y)。train.py の simulate と同じ順に出力 → 更新."""
        which = "cur" if P is None else "other"
        P = self.P_det if P is None else P
        self.tmpl.eval()
        u = u.to(self.dev); y = y.to(self.dev)
        R, L = u.shape[:2]
        x = self.venc(P, self.Bf, u[:, :n_lag], y[:, :n_lag])      # (N, R, n_x)
        n_out = L - n_lag
        vos = self.vos
        if self.fuse:
            vos = self._fused(("eval", R), False, P, x, u[:, n_lag], u[:, min(n_lag + 1, L - 1)])
        if not self.use_graph:
            outs = []
            for k in range(n_lag, L):
                yk, x = vos(P, self.Bf, x, u[:, k], u[:, min(k + 1, L - 1)])
                outs.append(yk)
            self.tmpl.train()
            return torch.stack(outs, 2)
        # CUDA グラフ：K 標本ずつ取り込んで繰り返す。最後の端は入力の最後の値で埋める（捨てる出力にしか効かない）
        K = self.eval_chunk
        n_ch = -(-n_out // K)
        up = torch.cat([u[:, n_lag:], u[:, -1:].expand(R, n_ch * K + 1 - n_out, u.shape[-1])], 1)   # (R, n_ch·K + 1, n_u)
        key = (R, K, u.shape[-1], which if which == "cur" else id(P))
        if key not in self._eval_graphs:
            st = {"x": x.clone(), "u": up[:, :K + 1].clone()}

            def body():
                xx, ys = st["x"], []
                for j in range(K):
                    yk, xx = vos(P, self.Bf, xx, st["u"][:, j], st["u"][:, j + 1])
                    ys.append(yk)
                st["y"] = torch.stack(ys, 2); st["x1"] = xx
            s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                body()
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                body()
            self._eval_graphs[key] = (g, st)
        g, st = self._eval_graphs[key]
        out = torch.empty(self.N, R, n_ch * K, st["y"].shape[-1], dtype=u.dtype, device=self.dev)
        st["x"].copy_(x)
        for c in range(n_ch):
            st["u"].copy_(up[:, c * K:c * K + K + 1])
            g.replay()
            out[:, :, c * K:(c + 1) * K] = st["y"]
            st["x"].copy_(st["x1"])
        self.tmpl.train()
        return out[:, :, :n_out]

    def state_dicts(self, i: int, P=None):
        """seed i の {"model": ..., "enc": ...}（CPU，train.py の best.pt と同じ形）."""
        P = self.P if P is None else P
        sd = {"model": {}, "enc": {}}
        keep = getattr(self, "keep", None)
        for src in (P, self.Bf):
            for k, v in src.items():
                if keep is not None and k not in keep:           # 保存しないバッファ（--var の属性）は書かない
                    continue
                head, rest = k.split(".", 1)
                sd[head][rest] = v[i].detach().cpu().clone()
        return sd


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="phsplit", choices=list(MODELS))
    ap.add_argument("--model-kw", default="{}")
    ap.add_argument("--n-x", type=int, default=2)
    ap.add_argument("--n-lag", type=int, default=20)
    ap.add_argument("--T", type=int, default=100)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.0, help="E66：> 0 なら AdamW（train.py の --wd と同じ）")
    ap.add_argument("--lrs", default=None, help="E66：学習率の列（例 3e-4,1e-3,3e-3）。--seeds との全部の組をまとめる。なければ --lr だけ")
    ap.add_argument("--var", default=None, help="E66：モデルの数の属性 1 つをメンバーごとに変える（例 g_max=10,100）。"
                    "各メンバーはその値の model-kw で作り（初期値も 1 本ずつと同じ），属性はメンバーごとの値として計算に渡す。"
                    "--out-tmpl の {var} を値に置き換える。値で計算の形が変わらない属性（PHHyst・HystPort の g_max）だけに使う")
    ap.add_argument("--out-tmpl", default=None, help="E66：メンバーの出力先の型（{lr} と {seed} を置き換える）。--out-root より優先")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--iters-per-epoch", type=int, default=100)
    ap.add_argument("--seeds", default="0", help="例：0-9 または 0,3,5")
    ap.add_argument("--out-root", default=None, help="既定は runs/<data>/<cond><tag>/s<seed>（train.py と同じ）")
    ap.add_argument("--tag", default="")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--double", action="store_true")
    ap.add_argument("--compile", action="store_true", help="記録のためだけ（train.py の args と同じにする）。まとめた計算では使わない")
    ap.add_argument("--init", default=None, help="続きの学習：runs/<data>/<cond>/s{seed} の形（{seed} を seed に置き換える）")
    ap.add_argument("--no-graph", action="store_true", help="CUDA グラフを使わない（確認用）")
    ap.add_argument("--fuse", action="store_true", help="1 標本を make_fx＋torch.compile で融合する（GPU の起動の数を減らす）")
    ap.add_argument("--eval-chunk", type=int, default=256)
    ap.add_argument("--threads", type=int, default=int(os.environ.get("OSC_THREADS", "1")))
    ap.add_argument("--bench-iters", type=int, default=0, help="> 0 なら学習の反復の時間だけ測って終わる")
    ap.add_argument("--bench-eval", type=int, default=0, help="> 0 なら検証の全長の時間も測る（回数）")
    args = ap.parse_args(argv)

    torch.set_num_threads(args.threads)
    if args.double:
        torch.set_default_dtype(torch.float64)
    fdt = np.float64 if args.double else np.float32
    seeds = parse_seeds(args.seeds)
    lrs = [float(x) for x in args.lrs.split(",")] if args.lrs else [args.lr]
    if len(lrs) > 1 and not args.out_tmpl:
        raise SystemExit("--lrs を複数にするときは --out-tmpl（{lr} を含む）が要る")
    cfg, ds = load_dataset(ROOT / "data", args.data)
    norm = Normalizer(ds["train"]["u"], ds["train"]["y"])
    u_tr, y_tr = norm.u(ds["train"]["u"]).astype(fdt), norm.y(ds["train"]["y"]).astype(fdt)
    fin = np.isfinite(u_tr[..., 0])
    lengths = None if fin.all() else fin.sum(1)
    n_u, n_y = u_tr.shape[-1], y_tr.shape[-1]
    kw = json.loads(args.model_kw)
    cond = f"{args.model}{'_' + '_'.join(f'{k}-{v}' for k, v in kw.items()) if kw else ''}{args.tag}"
    out_root = Path(args.out_root) if args.out_root else ROOT / "runs" / args.data / cond

    var_name, var_vals = None, [None]
    if args.var:
        var_name, vs = args.var.split("=", 1)
        var_vals = [json.loads(v) for v in vs.split(",")]
        if not args.out_tmpl or "{var}" not in args.out_tmpl:
            raise SystemExit("--var には {var} を含む --out-tmpl が要る")
    pairs, outs, todo, todo_lr, todo_kw = [], [], [], [], []
    for lr_i, vv, s in [(l, v, s) for l in lrs for v in var_vals for s in seeds]:
        kw_i = dict(kw)
        if var_name is not None:
            kw_i[var_name] = vv
        out = (Path(args.out_tmpl.format(lr=lr_tag(lr_i), seed=s, var=vv)) if args.out_tmpl else out_root / f"s{s}")
        if not out.is_absolute():
            out = ROOT / out
        if (out / "result.json").exists() and not args.force and not args.bench_iters:
            print(f"skip (done): {out}"); continue
        torch.manual_seed(s)                                     # train.py と同じ順：モデル → (線形の初期値) → エンコーダ
        model = MODELS[args.model](n_u, n_y, **({"n_x": args.n_x} if args.model in ("blackbox", "ssnn") else {}), **kw_i)
        if getattr(model, "lin_init", False):
            li = json.loads((ROOT / "data" / args.data / f"linear_init_n{model.n_x}.json").read_text())
            model.init_linear(li["A"], li["B"], li["C"], li["D"])
        enc = Encoder(n_u, n_y, model.n_x, args.n_lag)
        if args.init:
            ck = torch.load(ROOT / args.init.format(seed=s, lr=lr_tag(lr_i), var=vv) / "best.pt", map_location="cpu")
            model.load_state_dict(ck["model"]); enc.load_state_dict(ck["enc"])
        if var_name is not None:                                 # 数の属性を保存しないバッファにする（vmap でメンバーごとの値になる。
            v0 = getattr(model, var_name)                        # best.pt には入れない：state_dicts で持続のキーだけ書く）
            if isinstance(v0, torch.Tensor) or not isinstance(v0, (int, float)):
                raise SystemExit(f"--var {var_name}：数の属性でない（{type(v0).__name__}）")
            delattr(model, var_name)
            model.register_buffer(var_name, torch.tensor(float(v0), dtype=torch.get_default_dtype()), persistent=False)
        pairs.append(Pair(model, enc, args.n_lag)); outs.append(out); todo.append(s); todo_lr.append(lr_i); todo_kw.append(kw_i)
    if not pairs:
        return
    N = len(pairs)
    n_model, n_enc = n_params(pairs[0].model), n_params(pairs[0].enc)
    if args.fuse and str(args.device).startswith("cuda") and torch.cuda.get_device_capability(torch.device(args.device))[0] < 7:
        # E66（11-24）：P100（計算能力 6.0）などは Triton が使えないので融合を外す（vmap ＋ CUDA グラフのまま。args.json の fuse に false が残る）
        print("この GPU は計算能力 < 7.0 で Triton が使えないので --fuse を外す", flush=True)
        args.fuse = False
    st = Stacked(pairs, args.device, use_graph=not args.no_graph, eval_chunk=args.eval_chunk, fuse=args.fuse)
    st.keep = {"model." + k for k in pairs[0].model.state_dict()} | {"enc." + k for k in pairs[0].enc.state_dict()}
    del pairs
    st.setup_train(u_tr, y_tr, args.n_lag, args.T, args.batch, todo_lr, wd=args.wd)
    rng = SeedRng(todo, bool(args.init), u_tr.shape[0], u_tr.shape[1], args.n_lag, args.T, args.batch, lengths)
    sync = (lambda: torch.cuda.synchronize(st.dev)) if st.dev.type == "cuda" else (lambda: None)
    t_val_u = torch.as_tensor(norm.u(ds["val"]["u"]).astype(fdt)); t_val_y = torch.as_tensor(norm.y(ds["val"]["y"]).astype(fdt))

    def val_rmse(P=None):
        yh = st.simulate_shared(t_val_u, t_val_y, args.n_lag, P).cpu().numpy()          # (N, R, L', n_y)
        yh = norm.y_inv(yh)
        err = yh - ds["val"]["y"][None, :, args.n_lag:]
        return np.sqrt((err**2).reshape(N, -1).mean(1)), yh

    if args.bench_iters:
        t0 = time.time(); r, s_ = rng.draw(); st.train_iter(r, s_); sync(); t_first = time.time() - t0
        t0 = time.time(); r, s_ = rng.draw(); st.train_iter(r, s_); sync(); t_second = time.time() - t0
        t_draw = 0.0; t0 = time.time()
        for _ in range(args.bench_iters):
            ta = time.time(); r, s_ = rng.draw(); t_draw += time.time() - ta
            st.train_iter(r, s_)
        sync(); dt = (time.time() - t0) / args.bench_iters
        tl, nb = st.pop_epoch_stats()
        mem = torch.cuda.max_memory_allocated(st.dev) / 2**30 if st.dev.type == "cuda" else float("nan")
        res = {"N": N, "model": args.model, "device": args.device, "graph": st.use_graph, "fuse": args.fuse, "threads": args.threads,
               "s_per_iter": dt, "draw_s_per_iter": t_draw / args.bench_iters, "first_iter_s": t_first, "second_iter_s": t_second,
               "max_mem_GiB": mem, "mean_loss": float(np.mean(tl / (args.bench_iters + 2))), "n_bad": int(nb.sum())}
        if args.bench_eval:
            val_rmse(); sync(); t0 = time.time()
            for _ in range(args.bench_eval):
                v, _ = val_rmse()
            sync(); res["val_s"] = (time.time() - t0) / args.bench_eval
            res["val_steps"] = int(t_val_u.shape[1] - args.n_lag)
            res["val_rmse_median"] = float(np.median(v))
        print("BENCH " + json.dumps(res), flush=True)
        return

    targs = []
    import socket
    dev_name = torch.cuda.get_device_name(st.dev) if st.dev.type == "cuda" else f"cpu x{args.threads}"
    for s, lr_i, kw_i, out in zip(todo, todo_lr, todo_kw, outs):
        out.mkdir(parents=True, exist_ok=True)
        a = {"data": args.data, "model": args.model, "model_kw": json.dumps(kw_i, separators=(",", ":")) if var_name else args.model_kw,
             "n_x": args.n_x, "n_lag": args.n_lag,
             "T": args.T, "batch": args.batch, "device": "cpu", "lr": lr_i, "epochs": args.epochs,
             "iters_per_epoch": args.iters_per_epoch, "seed": s, "out": None, "tag": args.tag, "force": args.force,
             "double": args.double, "compile": args.compile, "chunks": 1, "wd": args.wd,
             "init": args.init.format(seed=s, lr=lr_tag(lr_i), var=kw_i.get(var_name)) if args.init else None,
             "stacked": {"n": N, "seeds": todo, "lrs": todo_lr, "device": args.device, "graph": st.use_graph,
                         "device_name": dev_name, "host": socket.gethostname().split(".")[0], "fuse": args.fuse,
                         "var": args.var}}
        (out / "args.json").write_text(json.dumps(a, ensure_ascii=False)); targs.append(a)

    best = np.full(N, np.inf); hist = [[] for _ in range(N)]; t0 = time.time(); n_bad = np.zeros(N, dtype=int)
    best_P = {k: v.detach().clone() for k, v in st.P.items()}
    has_best = np.zeros(N, dtype=bool)

    def take_best(mask):
        m = torch.as_tensor(mask, device=st.dev)
        with torch.no_grad():
            for k, v in st.P.items():
                best_P[k].copy_(torch.where(m.view((-1,) + (1,) * (v.dim() - 1)), v.detach(), best_P[k]))

    if args.init:
        v0, _ = val_rmse()
        best = v0.copy()
        take_best(np.ones(N, dtype=bool)); has_best[:] = True
        for i in range(N):
            hist[i].append({"epoch": -1, "train": None, "val_rmse": float(v0[i]), "n_bad": 0})
            torch.save(st.state_dicts(i), outs[i] / "best.pt")
    for ep in range(args.epochs):
        for _ in range(args.iters_per_epoch):
            r, s_ = rng.draw()
            st.train_iter(r, s_)
        tl, nb = st.pop_epoch_stats(); n_bad = nb
        val, _ = val_rmse()
        imp = val < best                                         # NaN は False（train.py と同じ）
        if imp.any():
            take_best(imp)
        for i in range(N):
            hist[i].append({"epoch": ep, "train": float(tl[i]) / args.iters_per_epoch, "val_rmse": float(val[i]), "n_bad": int(n_bad[i])})
            if imp[i]:
                best[i] = val[i]; has_best[i] = True
                torch.save(st.state_dicts(i), outs[i] / "best.pt")
            if ep + 1 in CKPT_EPOCHS and (outs[i] / "best.pt").exists():
                shutil.copyfile(outs[i] / "best.pt", outs[i] / f"best_ep{ep + 1}.pt")
                (outs[i] / "history_partial.json").write_text(json.dumps(hist[i]))
        print(f"ep {ep:4d} train(med) {np.median(tl) / args.iters_per_epoch:.4e} val_rmse(med) {np.nanmedian(val):.4e} "
              f"improved {int(imp.sum())}/{N} ({time.time() - t0:.0f}s)", flush=True)

    t_train = time.time() - t0
    # E67（11-25）：試験の評価の前に，学習と検証の CUDA グラフの記憶を返す。記憶の系の RemaNet の群（18 本）が，学習を終えたあと
    # 試験の split ごとに取り込む評価のグラフの記憶が積み重なり，40 GB の GPU で落ちていた。計算は変わらない（試験の評価のグラフは
    # もともと split ごとに取り込み直していた。学習のグラフはこのあと使わない）
    if st.dev.type == "cuda":
        st.graph = None; st._eval_graphs.clear(); torch.cuda.synchronize(st.dev); torch.cuda.empty_cache()
    y_std = float(np.nanstd(ds["train"]["y"]))
    res = [None] * N
    for i in range(N):
        if not has_best[i]:
            (outs[i] / "result.json").write_text(json.dumps({"args": targs[i], "failed": "val never finite", "n_bad": int(n_bad[i])}))
            print(f"failed: val never finite (seed {todo[i]})")
            continue
        res[i] = {"args": targs[i], "n_params_model": n_model, "n_params_enc": n_enc, "best_val_rmse": float(best[i]),
                  "train_time_s": t_train, "n_bad_batches": int(n_bad[i]), "stacked_n": N}
    for split in sorted(k for k in ds if k.startswith("test")):
        tu = torch.as_tensor(norm.u(ds[split]["u"]).astype(fdt)); ty = torch.as_tensor(norm.y(ds[split]["y"]).astype(fdt))
        yh_all = norm.y_inv(st.simulate_shared(tu, ty, args.n_lag, best_P).cpu().numpy())
        if st.dev.type == "cuda":                               # E67：split ごとのグラフを返す（次の split で取り込み直す）
            st._eval_graphs.clear(); torch.cuda.empty_cache()
        ref = ds[split]["x"][..., :1] if "x" in ds[split] else ds[split]["y"]
        for i in range(N):
            if res[i] is None:
                continue
            yh = yh_all[i]
            err = (yh - ds[split]["y"][:, args.n_lag:])
            rmse = float(np.sqrt((err**2).mean()))
            res[i][f"{split}_rmse"], res[i][f"{split}_nrmse"] = rmse, rmse / y_std
            e = yh - ref[:, args.n_lag:]
            res[i][f"{split}_rmse_after_warmup"] = float(np.sqrt((e[:, WARMUP:]**2).mean()))
            if split == "test_arrow":
                start = cfg.get("arrow_extrap_start", None) if isinstance(cfg, dict) else None
                start = (start or int(ref.shape[1] * 0.75)) - args.n_lag
                res[i]["test_arrow_extrap_rmse"] = float(np.sqrt((e[:, start:]**2).mean()))
                res[i]["test_arrow_noextrap_part_rmse"] = float(np.sqrt((e[:, :start]**2).mean()))
            np.save(outs[i] / f"{split}_yhat.npy", yh)
    for i in range(N):
        if res[i] is None:
            continue
        (outs[i] / "result.json").write_text(json.dumps(res[i], indent=2, ensure_ascii=False))
        (outs[i] / "history.json").write_text(json.dumps(hist[i]))
    print(f"done {N} seeds in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
