"""E58 の評価の台本（e58_eval_open・e58_eval_closed・e58_eval_rest・e58_summarize）が共有する部品（11-17）.

  ・データの統計：学習データの u・y の平均と標準偏差（oscsysid.train.Normalizer と同じ式）。外の構造の物理の値と
    荷重の大きさはこれで決める（モデルによらない。train.py のモデルでは既存の正規化した単位の試験と同じ値になる）
  ・BoucWenTruth：真の Bouc–Wen 系（scripts/boucwen_sim.py と同じ式，パラメータは data/<data>/config.json）を Sim の形で回す。
    1 標本を n_sub 個の小刻みの古典的な RK4 で積分し，標本の間の入力は 1 次ホールド（u_k から u_{k+1} へ直線）。状態 (y, ẏ, z)，静止（0）から
  ・rk4_coupled：真の系と外の質量・ばねを連続時間のままつないだ 5 状態の系の RK4（標本でつなぐことの誤差を見るための参照）
  ・run_tasks：Sim で入力の列を回す（開ループ。既定ではすべての列を 1 つのバッチに。時間は最長の列の長さで決まる）
  ・出力の置き場：--out-dir は run のパス <data>/<条件>/<seed> をまねる（省けば run のフォルダ）。参照解は <ref-dir>/<data>/ に
    設計の鍵（sha1）つきで置き，ファイルの鍵（flock）で 1 つのプロセスだけが作る
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from oscsysid.data import load_dataset  # noqa: E402
from oscsysid.simiface import Sim, run_model_name  # noqa: E402

STOP_TAIL = 2048            # 静止の窓（論文の停止の試験・check_memory_baselines と同じ）
WARMUP = 300                # oscsysid.train.WARMUP と同じ


# ---------------------------------------------------------------------------------------------------------------- データ
def data_stats(data: str) -> dict:
    """学習データの統計（train.Normalizer と同じ nan* の式）と，真の系のパラメータ・刻み."""
    cfg, ds = load_dataset(ROOT / "data", data)
    u, y = ds["train"]["u"], ds["train"]["y"]
    n_u = u.shape[-1]
    st = {"data": data, "um": float(np.nanmean(u.reshape(-1, n_u), 0)[0]), "us": float(np.nanstd(u.reshape(-1, n_u), 0)[0]),
          "ym": float(np.nanmean(y.reshape(-1, 1), 0)[0]), "ys": float(np.nanstd(y.reshape(-1, 1), 0)[0]),
          "y_std_train": float(np.nanstd(y)), "u_absmax": float(np.nanmax(np.abs(u[..., 0]))), "n_u": int(n_u),
          "ts": float(cfg["Ts"]) if isinstance(cfg, dict) else float(cfg.Ts)}
    if "x" in ds["train"]:
        st["y_true_absmax"] = float(np.nanmax(np.abs(ds["train"]["x"][..., 0])))
    if isinstance(cfg, dict) and cfg.get("kind") == "boucwen":
        st["params"] = {k: float(cfg["params"][k]) for k in ("m", "c", "k", "alpha", "beta", "gamma", "delta")}
        if float(cfg["params"].get("nu", 1)) != 1.0:
            raise ValueError("nu ≠ 1 の Bouc–Wen には対応していない")
    return st


def run_info(run: Path) -> dict:
    res = json.loads((run / "result.json").read_text())
    a = res.get("args", {})
    return {"data": a.get("data", run.parent.parent.name), "model": run_model_name(res), "failed": res.get("failed"), "result": res}


def out_file(run: Path, out_dir, name: str) -> Path:
    """<out_dir>/<data>/<条件>/<seed>/<name>（out_dir が None なら <run>/<name>）."""
    run = Path(run)
    d = run if out_dir is None else Path(out_dir) / run.parent.parent.name / run.parent.name / run.name
    d.mkdir(parents=True, exist_ok=True)
    return d / name


def ref_root(run: Path, out_dir, ref_dir) -> Path:
    """参照解の置き場：--ref-dir，なければ <out_dir>/_e58_ref，それもなければ run の上の runs/_e58_ref."""
    if ref_dir is not None:
        return Path(ref_dir)
    if out_dir is not None:
        return Path(out_dir) / "_e58_ref"
    return Path(run).resolve().parents[2] / "_e58_ref"


def design_key(obj) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=float).encode()).hexdigest()[:12]


def cached(path: Path, build):
    """path が無ければ build() で作る（flock で 1 つのプロセスだけ。書き込みは一時ファイル → 名前の付け替え）."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return
    with open(path.with_suffix(".lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            if not path.exists():
                build(path)
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)


def dump(path: Path, obj):
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False))
    tmp.replace(path)


def say(*a):
    print(*a, flush=True)


def set_threads():
    torch.set_num_threads(int(os.environ.get("OSC_THREADS", os.environ.get("OMP_NUM_THREADS", "1"))))


# ---------------------------------------------------------------------------------------------------------------- 真の系
def _bw(P):
    return P["m"], P["c"], P["k"], P["alpha"], P["beta"], P["gamma"], P["delta"]


def bw_rk4_sample(y, v, z, u0, u1, P, ts, n):
    """1 標本（長さ ts）を n 個の小刻みの RK4 で。入力は u0 から u1 へ直線（1 次ホールド）。配列は (B,) の numpy."""
    m, c, k, al, be, ga, de = _bw(P)
    h = ts / n; du = u1 - u0

    def f(y, v, z, u):
        return v, (u - c * v - k * y - z) / m, al * v - be * (ga * np.abs(v) * z + de * v * np.abs(z))
    for j in range(n):
        ua, um, ub = u0 + du * (j / n), u0 + du * ((j + 0.5) / n), u0 + du * ((j + 1) / n)
        a1, b1, c1 = f(y, v, z, ua)
        a2, b2, c2 = f(y + 0.5 * h * a1, v + 0.5 * h * b1, z + 0.5 * h * c1, um)
        a3, b3, c3 = f(y + 0.5 * h * a2, v + 0.5 * h * b2, z + 0.5 * h * c2, um)
        a4, b4, c4 = f(y + h * a3, v + h * b3, z + h * c3, ub)
        y = y + h / 6 * (a1 + 2 * a2 + 2 * a3 + a4)
        v = v + h / 6 * (b1 + 2 * b2 + 2 * b3 + b4)
        z = z + h / 6 * (c1 + 2 * c2 + 2 * c3 + c4)
    return y, v, z


class BoucWenTruth(Sim):
    """真の Bouc–Wen 系（物理の単位：u [N]，y [m]）。状態は (B, 3) の (y, ẏ, z)。履歴によらず静止（0）から始める.
    step は 1 標本を n_sub 個の小刻みの RK4 で積分し，標本の間の入力は u_k から u_{k+1} への直線（1 次ホールド）."""
    n_lag = 1
    n_u = 1
    uses_next_input = True

    def __init__(self, params: dict, ts: float, n_sub: int = 20):
        self.P, self.ts, self.n_sub = dict(params), float(ts), int(n_sub)

    def init(self, u_hist, y_hist):
        return torch.zeros(np.asarray(u_hist).shape[0], 3, dtype=torch.float64)

    def output(self, s, u_k):
        return s[:, :1].clone()

    def step(self, s, u_k, u_next=None):
        x = s.numpy()
        u0 = torch.as_tensor(u_k, dtype=torch.float64).numpy()[:, 0]
        u1 = u0 if u_next is None else torch.as_tensor(u_next, dtype=torch.float64).numpy()[:, 0]
        y, v, z = bw_rk4_sample(x[:, 0], x[:, 1], x[:, 2], u0, u1, self.P, self.ts, self.n_sub)
        return torch.from_numpy(np.stack([y, v, z], 1))


def rk4_coupled(P, ts, n_sub, n_steps, k_o, m_o, x2_0, force_fine):
    """真の系 ─ ばね k_o ─ 質量 m_o（減衰なし）を連続時間のまま RK4 で（刻み ts/n_sub）。状態 (y, ẏ, z, x2, ẋ2)，y = ẏ = z = 0，
    x2 = x2_0，ẋ2 = 0 から。外力 force_fine(i)：時刻 i·ts/(2 n_sub) の外力（(B,) の numpy）。返り値 y, x2, v2：標本の時刻の値 (B, n_steps + 1)."""
    m, c, k, al, be, ga, de = _bw(P)
    B = len(k_o); h = ts / n_sub
    y = np.zeros(B); v = np.zeros(B); z = np.zeros(B); x2 = np.array(x2_0, float).copy(); v2 = np.zeros(B)
    Y, X2, V2 = (np.empty((B, n_steps + 1)) for _ in range(3))
    Y[:, 0], X2[:, 0], V2[:, 0] = y, x2, v2

    def f(y, v, z, x2, v2, F):
        s = k_o * (x2 - y)
        return v, (s - c * v - k * y - z) / m, al * v - be * (ga * np.abs(v) * z + de * v * np.abs(z)), v2, (F - s) / m_o
    for i in range(n_steps):
        for j in range(n_sub):
            g0 = 2 * (i * n_sub + j)
            Fa, Fm, Fb = force_fine(g0), force_fine(g0 + 1), force_fine(g0 + 2)
            d1 = f(y, v, z, x2, v2, Fa)
            d2 = f(y + 0.5 * h * d1[0], v + 0.5 * h * d1[1], z + 0.5 * h * d1[2], x2 + 0.5 * h * d1[3], v2 + 0.5 * h * d1[4], Fm)
            d3 = f(y + 0.5 * h * d2[0], v + 0.5 * h * d2[1], z + 0.5 * h * d2[2], x2 + 0.5 * h * d2[3], v2 + 0.5 * h * d2[4], Fm)
            d4 = f(y + h * d3[0], v + h * d3[1], z + h * d3[2], x2 + h * d3[3], v2 + h * d3[4], Fb)
            y = y + h / 6 * (d1[0] + 2 * d2[0] + 2 * d3[0] + d4[0]); v = v + h / 6 * (d1[1] + 2 * d2[1] + 2 * d3[1] + d4[1])
            z = z + h / 6 * (d1[2] + 2 * d2[2] + 2 * d3[2] + d4[2]); x2 = x2 + h / 6 * (d1[3] + 2 * d2[3] + 2 * d3[3] + d4[3])
            v2 = v2 + h / 6 * (d1[4] + 2 * d2[4] + 2 * d3[4] + d4[4])
        Y[:, i + 1], X2[:, i + 1], V2[:, i + 1] = y, x2, v2
    return Y, X2, V2


def rk4_alone(P, ts, n_sub, n_steps, force_fine, B):
    """真の系だけに力 force_fine(i)（時刻 i·ts/(2 n_sub)）を直接かける。返り値 y：(B, n_steps + 1)."""
    y = np.zeros(B); v = np.zeros(B); z = np.zeros(B)
    m, c, k, al, be, ga, de = _bw(P)
    h = ts / n_sub
    Y = np.empty((B, n_steps + 1)); Y[:, 0] = 0.0

    def f(y, v, z, u):
        return v, (u - c * v - k * y - z) / m, al * v - be * (ga * np.abs(v) * z + de * v * np.abs(z))
    for i in range(n_steps):
        for j in range(n_sub):
            g0 = 2 * (i * n_sub + j)
            ua, um, ub = force_fine(g0), force_fine(g0 + 1), force_fine(g0 + 2)
            a1, b1, c1 = f(y, v, z, ua)
            a2, b2, c2 = f(y + 0.5 * h * a1, v + 0.5 * h * b1, z + 0.5 * h * c1, um)
            a3, b3, c3 = f(y + 0.5 * h * a2, v + 0.5 * h * b2, z + 0.5 * h * c2, um)
            a4, b4, c4 = f(y + h * a3, v + h * b3, z + h * c3, ub)
            y = y + h / 6 * (a1 + 2 * a2 + 2 * a3 + a4); v = v + h / 6 * (b1 + 2 * b2 + 2 * b3 + b4)
            z = z + h / 6 * (c1 + 2 * c2 + 2 * c3 + c4)
        Y[:, i + 1] = y
    return Y


# ---------------------------------------------------------------------------------------------------------------- 荷重の形
def pulse_shape(t, ts, ramp, hold):
    """check_port_memory.load_shape と同じ：sin² で 0 → 1（ramp 標本），1（hold 標本），cos² で 1 → 0（ramp 標本），以後 0."""
    t = np.asarray(t, dtype=float)
    tr, th = ramp * ts, hold * ts
    up = np.sin(0.5 * np.pi * np.clip(t / tr, 0.0, 1.0))**2
    down = np.cos(0.5 * np.pi * np.clip((t - tr - th) / tr, 0.0, 1.0))**2
    s = np.where(t < tr + th, up, down)
    return np.where((t < 0) | (t >= 2 * tr + th), 0.0, s)


# ---------------------------------------------------------------------------------------------------------------- 開ループ
@torch.no_grad()
def run_tasks(sim: Sim, tasks: list[dict], merge_tol: float = float("inf")) -> list[np.ndarray]:
    """tasks[i] = {"u": (L,) 入力, "u_hist": (n_lag,), "y_hist": (n_lag,)}（物理の単位）。履歴で init し，入力の列を回した出力 (L,) を返す。
    時刻 k の出力は u_k を入れる前の状態から（Sim.simulate と同じ），step の u_next は u_{k+1}（最後は u_{L−1}）。
    長さの比が 1 + merge_tol 以内の列は 1 つのバッチにまとめる（短い列は最後の値をくり返して埋め，埋めた部分の出力は捨てる。
    因果的なので埋めた部分は前の出力に効かない）。既定はすべてを 1 つのバッチに：小さなモデルの step は 1 回の呼び出しの手間で
    時間が決まり（提案の PHHyst は 1 スレッドで B = 1 でも 70 でも約 25 ms），かかる時間は列の長さの和でなく最長の長さで決まる."""
    order = sorted(range(len(tasks)), key=lambda i: len(tasks[i]["u"]))
    out: list = [None] * len(tasks)
    groups, cur = [], []
    for i in order:
        if cur and len(tasks[i]["u"]) > (1 + merge_tol) * len(tasks[cur[0]]["u"]):
            groups.append(cur); cur = []
        cur.append(i)
    if cur:
        groups.append(cur)
    for g in groups:
        L = max(len(tasks[i]["u"]) for i in g)
        U = np.stack([np.concatenate([tasks[i]["u"], np.full(L - len(tasks[i]["u"]), tasks[i]["u"][-1])]) for i in g])
        Uh = np.stack([tasks[i]["u_hist"] for i in g]); Yh = np.stack([tasks[i]["y_hist"] for i in g])
        U = torch.as_tensor(U, dtype=torch.float64)[..., None]
        s = sim.init(torch.as_tensor(Uh, dtype=torch.float64)[..., None], torch.as_tensor(Yh, dtype=torch.float64)[..., None])
        Y = torch.empty(len(g), L, dtype=torch.float64)
        for k in range(L):
            Y[:, k] = sim.output(s, U[:, k])[:, 0]
            s = sim.step(s, U[:, k], U[:, min(k + 1, L - 1)])
        Y = Y.numpy()
        for j, i in enumerate(g):
            out[i] = Y[j, :len(tasks[i]["u"])].copy()
    return out


def rms(x):
    x = np.asarray(x, float)
    return float(np.sqrt(np.mean(x**2))) if x.size and np.isfinite(x).all() else float("inf")


def fnum(v):
    """JSON に書く数（numpy の数を Python の数に）."""
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    return v
