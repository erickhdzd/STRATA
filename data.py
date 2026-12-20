"""Dataset generation, caching and preprocessing.

``build_dataset`` simulates every scenario of a profile (in parallel when
possible), stores each split as a compressed ``.npz`` under ``cache/`` and
returns ready-to-use ``Split`` objects: scaled telemetry, monitor graphs and
the list of aligned endpoints shared by every model.

Splits
    train / val / test   in-distribution, disjoint simulations and seeds
    ood_*                independently generated out-of-distribution sets
    cov8 / cov4          the *test* simulations replayed with fewer monitors
    test_normal          extra normal-only simulations, to measure false alarms with tight intervals
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from config import (
    CACHE_DIR,
    CLASS_ID,
    CLASS_TO_FAMILY_ID,
    CLASSES,
    DATA_SEED,
    M_MAX,
    REGIMES_OOD,
    Profile,
)
from simulator import sample_scenario, simulate

SIM_VERSION = "2.1"          # bump to invalidate cached datasets after changing the simulator


# --------------------------------------------------------------------------
# Containers
# --------------------------------------------------------------------------
@dataclass
class Split:
    name: str
    G: np.ndarray                 # [S, L, Fg]  raw global telemetry
    X: np.ndarray                 # [S, L, M, Fn] raw per-monitor telemetry
    adj: np.ndarray               # [S, M, M]   monitor graph
    mask: np.ndarray              # [S, M]      valid monitor slots
    y: np.ndarray                 # [S, L]      class per observation (-1 = ignored)
    node_y: np.ndarray            # [S, L, M]   affected monitors
    meta: list[dict]
    Gs: np.ndarray | None = None  # scaled copies (float32)
    Xs: np.ndarray | None = None
    ep_sim: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    ep_end: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    ep_y: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    exposure: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), np.int16))   # [S, L] adversarial actions
    ep_exposed: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))         # see ``make_endpoints``

    @property
    def n_sims(self) -> int:
        return int(self.G.shape[0])

    @property
    def sim_cls(self) -> np.ndarray:
        return np.array([CLASS_ID[m["cls"]] for m in self.meta], dtype=np.int64)

    @property
    def onset(self) -> np.ndarray:
        """Index of the first attack observation of every simulation (-1 if none)."""
        return np.array([int(np.ceil(m["t0"])) - 1 if m["t0"] >= 0 else -1 for m in self.meta],
                        dtype=np.int64)

    def subset(self, keep: np.ndarray, name: str | None = None) -> Split:
        """New split with only the simulations selected by the boolean mask."""
        idx = np.flatnonzero(keep)
        remap = -np.ones(self.n_sims, dtype=np.int64)
        remap[idx] = np.arange(len(idx))
        ep = keep[self.ep_sim]
        return Split(name or self.name, self.G[idx], self.X[idx], self.adj[idx], self.mask[idx],
                     self.y[idx], self.node_y[idx], [self.meta[i] for i in idx],
                     None if self.Gs is None else self.Gs[idx], None if self.Xs is None else self.Xs[idx],
                     remap[self.ep_sim[ep]], self.ep_end[ep], self.ep_y[ep],
                     exposure=self.exposure[idx], ep_exposed=self.ep_exposed[ep])


@dataclass
class Scaler:
    """Signed-log transform followed by robust standardization (train only)."""
    g_center: np.ndarray
    g_scale: np.ndarray
    x_center: np.ndarray
    x_scale: np.ndarray
    clip: float = 8.0

    @staticmethod
    def _symlog(a: np.ndarray) -> np.ndarray:
        return np.sign(a) * np.log1p(np.abs(a))

    @staticmethod
    def _stats(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        med = np.median(a, axis=0)
        q1, q3 = np.percentile(a, [25, 75], axis=0)
        scale = (q3 - q1) / 1.349
        std = a.std(axis=0)
        scale = np.where(scale < 1e-6, std, scale)
        scale = np.where(scale < 1e-6, 1.0, scale)
        return med.astype(np.float32), scale.astype(np.float32)

    @classmethod
    def fit(cls, train: Split) -> Scaler:
        g = cls._symlog(train.G.reshape(-1, train.G.shape[-1]).astype(np.float64))
        x = cls._symlog(train.X.transpose(0, 2, 1, 3)[train.mask].astype(np.float64))   # [valid, L, Fn]
        x = x.reshape(-1, x.shape[-1])
        gc, gs = cls._stats(g)
        xc, xs = cls._stats(x)
        return cls(gc, gs, xc, xs)

    def apply(self, split: Split) -> None:
        g = (self._symlog(split.G) - self.g_center) / self.g_scale
        split.Gs = np.clip(g, -self.clip, self.clip).astype(np.float32)
        x = (self._symlog(split.X) - self.x_center) / self.x_scale
        x = np.clip(x, -self.clip, self.clip).astype(np.float32)
        x[~np.broadcast_to(split.mask[:, None, :, None], x.shape)] = 0.0     # padded slots stay at zero
        split.Xs = x

    def raw_z(self, g_raw: np.ndarray) -> np.ndarray:
        """Robust z-scores of raw global telemetry (used to verbalize symptoms)."""
        return (self._symlog(g_raw) - self.g_center) / self.g_scale


# --------------------------------------------------------------------------
# Plan and generation
# --------------------------------------------------------------------------
NORMAL_SEED_BASE = 20_000_000      # seed offset of the normal-only test set (far from every other split)


def split_names(profile: Profile) -> list[str]:
    extra = ["test_normal"] if profile.n_normal > 0 else []
    return ["train", "val", "test"] + REGIMES_OOD + [f"cov{m}" for m in profile.coverage] + extra


def _plan(profile: Profile) -> dict[str, list[tuple]]:
    """Jobs of every split: (class, seed, regime, n_monitors)."""
    plan: dict[str, list[tuple]] = {}
    sizes = {"train": profile.n_train, "val": profile.n_val, "test": profile.n_test}
    sizes.update({r: profile.n_ood for r in REGIMES_OOD})
    base = {name: (i + 1) * 1_000_000 for i, name in enumerate(["train", "val", "test"] + REGIMES_OOD)}
    for name, n in sizes.items():
        regime = "id" if name in ("train", "val", "test") else name
        plan[name] = [(c, DATA_SEED + base[name] + 10_000 * ci + i, regime, M_MAX)
                      for ci, c in enumerate(CLASSES) for i in range(n)]
    for m in profile.coverage:            # same test trajectories, fewer vantage points
        plan[f"cov{m}"] = [(c, s, r, m) for (c, s, r, _) in plan["test"]]
    if profile.n_normal > 0:              # normal operation only: false alarms with tight intervals
        plan["test_normal"] = [("NORMAL", DATA_SEED + NORMAL_SEED_BASE + i, "id", M_MAX)
                               for i in range(profile.n_normal)]
    return plan


def _job(args: tuple) -> dict:
    cls, seed, regime, n_mon, length, grace = args
    return simulate(sample_scenario(cls, seed, regime, length=length, n_mon=n_mon, grace=grace))


def _cache_dir(profile: Profile):
    key = json.dumps([SIM_VERSION, DATA_SEED, profile.n_train, profile.n_val, profile.n_test,
                      profile.n_ood, profile.length, profile.grace, list(profile.coverage), profile.n_normal])
    return CACHE_DIR / f"{profile.name}_{hashlib.sha256(key.encode()).hexdigest()[:10]}"


def _stack(name: str, results: list[dict]) -> Split:
    return Split(name,
                 np.stack([r["G"] for r in results]), np.stack([r["X"] for r in results]),
                 np.stack([r["adj"] for r in results]), np.stack([r["mask"] for r in results]),
                 np.stack([r["y"] for r in results]), np.stack([r["node_y"] for r in results]),
                 [r["meta"] for r in results], exposure=np.stack([r["exposure"] for r in results]))


def _save(split: Split, path) -> None:
    np.savez_compressed(path, G=split.G, X=split.X, adj=split.adj, mask=split.mask, y=split.y,
                        node_y=split.node_y, meta=np.array(json.dumps(split.meta)), exposure=split.exposure)


def _load(name: str, path) -> Split:
    with np.load(path, allow_pickle=False) as z:
        return Split(name, z["G"], z["X"], z["adj"], z["mask"], z["y"], z["node_y"],
                     json.loads(str(z["meta"])), exposure=z["exposure"])


def n_workers(requested: int) -> int:
    if requested and requested > 0:
        return requested
    return max(1, min(8, os.cpu_count() or 1))


def generate(profile: Profile, workers: int = 0, force: bool = False, log=print) -> dict[str, Split]:
    """Simulate (or load from cache) every split of ``profile``."""
    plan = _plan(profile)
    cdir = _cache_dir(profile)
    cdir.mkdir(parents=True, exist_ok=True)
    out: dict[str, Split] = {}
    todo = [n for n in plan if force or not (cdir / f"{n}.npz").exists()]
    if todo:
        jobs = [(name, i, job + (profile.length, profile.grace))
                for name in todo for i, job in enumerate(plan[name])]
        log(f"[data] simulating {len(jobs)} scenarios for splits {todo} "
            f"with {n_workers(workers)} process(es)")
        t0 = time.time()
        args = [j[2] for j in jobs]
        results: list[dict] = []
        nw = n_workers(workers)
        if nw > 1:
            try:
                with ProcessPoolExecutor(max_workers=nw) as pool:
                    for k, r in enumerate(pool.map(_job, args, chunksize=4)):
                        results.append(r)
                        if (k + 1) % 200 == 0:
                            log(f"[data]   {k + 1}/{len(jobs)} ({time.time() - t0:.0f}s)")
            except (OSError, RuntimeError) as exc:                 # e.g. restricted environments
                log(f"[data] parallel generation failed ({exc!r}); falling back to one process")
                results = []
        if len(results) != len(jobs):
            results = []
            for k, a in enumerate(args):
                results.append(_job(a))
                if (k + 1) % 200 == 0:
                    log(f"[data]   {k + 1}/{len(jobs)} ({time.time() - t0:.0f}s)")
        pos = 0
        for name in todo:
            n = len(plan[name])
            split = _stack(name, results[pos:pos + n])
            pos += n
            _save(split, cdir / f"{name}.npz")
            out[name] = split
        log(f"[data] simulation finished in {time.time() - t0:.0f}s; cached in {cdir.name}")
    for name in plan:
        if name not in out:
            out[name] = _load(name, cdir / f"{name}.npz")
    return {name: out[name] for name in plan}


# --------------------------------------------------------------------------
# Preprocessing
# --------------------------------------------------------------------------
def make_endpoints(split: Split, window: int, stride: int) -> None:
    """Aligned endpoints: last observation of every window, shared by all models."""
    ends = np.arange(window - 1, split.y.shape[1], stride)
    sim = np.repeat(np.arange(split.n_sims), len(ends))
    end = np.tile(ends, split.n_sims)
    lab = split.y[sim, end].astype(np.int64)
    keep = lab >= 0
    split.ep_sim, split.ep_end, split.ep_y = sim[keep], end[keep], lab[keep]
    # An attack endpoint is "exposed" when the adversary acted on the network inside its window.  In the
    # rest no block has been released yet; they are not invisible, because a withholding adversary
    # takes its hash power off the public chain and the public block rate drops.
    total = np.concatenate([np.zeros((split.n_sims, 1), np.int64), np.cumsum(split.exposure, axis=1)], axis=1)
    acted = total[split.ep_sim, split.ep_end + 1] - total[split.ep_sim, split.ep_end + 1 - window]
    split.ep_exposed = (split.ep_y == 0) | (acted > 0)


def prepare(splits: dict[str, Split], profile: Profile) -> Scaler:
    scaler = Scaler.fit(splits["train"])
    for s in splits.values():
        scaler.apply(s)
        make_endpoints(s, profile.window, profile.stride)
    return scaler


def build_dataset(profile: Profile, workers: int = 0, force: bool = False,
                  log=print) -> tuple[dict[str, Split], Scaler]:
    splits = generate(profile, workers, force, log)
    scaler = prepare(splits, profile)
    return splits, scaler


def endpoint_matrix(split: Split, g_idx: list[int]) -> np.ndarray:
    """Telemetry of the endpoint observation only (input of static models)."""
    if split.Gs is None:
        raise ValueError("The 'split.Gs' attribute cannot be None.")
    return split.Gs[split.ep_sim, split.ep_end][:, g_idx]


def window_stats(split: Split, g_idx: list[int], window: int, chunk: int = 8192) -> np.ndarray:
    """Summary statistics of every window: mean, std, min, max, last, trend."""
    if split.Gs is None:
        raise ValueError("The 'split.Gs' attribute cannot be None.")
    off = np.arange(-window + 1, 1)
    out = np.empty((len(split.ep_sim), 6 * len(g_idx)), dtype=np.float32)
    g = split.Gs[:, :, g_idx]
    half = window // 2
    for a in range(0, len(split.ep_sim), chunk):
        s = split.ep_sim[a:a + chunk]
        e = split.ep_end[a:a + chunk]
        w = g[s[:, None], e[:, None] + off[None, :]]                 # [n, W, F]
        out[a:a + chunk] = np.concatenate([
            w.mean(1), w.std(1), w.min(1), w.max(1), w[:, -1],
            w[:, half:].mean(1) - w[:, :half].mean(1)], axis=1)
    return out


def summary_rows(splits: dict[str, Split]) -> list[dict]:
    """Per split and class: simulations, endpoints and attack endpoints."""
    rows = []
    for name, s in splits.items():
        sim_cls = s.sim_cls
        ep_scn = sim_cls[s.ep_sim]
        for ci, c in enumerate(CLASSES):
            rows.append({"split": name, "scenario": c, "simulations": int((sim_cls == ci).sum()),
                         "endpoints": int((ep_scn == ci).sum()),
                         "attack_endpoints": int(((ep_scn == ci) & (s.ep_y == ci)).sum()) if ci else 0,
                         "normal_endpoints": int(((ep_scn == ci) & (s.ep_y == 0)).sum())})
    return rows


def family_of(y: np.ndarray) -> np.ndarray:
    return np.asarray(CLASS_TO_FAMILY_ID, dtype=np.int64)[y]
