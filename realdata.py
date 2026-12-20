"""Real-data bridge: block headers of real chains.

Why a separate path
-------------------
Public data of real consensus attacks is almost only *canonical block
headers* (height, timestamp, miner, difficulty).  Node-level views, stale
branches and mempools of past incidents were not recorded.  The full STRATA
telemetry therefore cannot be rebuilt for real incidents, but a reduced
"chain view" can, with exactly the same code for simulated and real chains.

What this module does
---------------------
1. ``chain_features``   18 header-only features per block (timing, miners,
                        timestamps, difficulty) + 2 if first-seen times exist.
2. ``build_corpus``     simulates chains, exports their canonical headers and
                        builds the training corpus of the chain-view detector.
3. ``run_study``        trains the detector on simulated headers, measures it
                        on held-out simulated chains (ID and unseen profile)
                        and scores every header file found in ``data_real/``.
4. ``fetch_evm``        downloads headers from any Ethereum-style JSON-RPC
                        endpoint (Ethereum Classic and other PoW forks).

Input format of ``data_real/<name>.csv`` (comma, semicolon or tab separated):
    height | number | id          block height
    timestamp | time              unix seconds, milliseconds or ISO date
    miner | guessed_miner | pool  miner or pool identifier (any string)
    difficulty                    optional
    first_seen | arrival          optional local arrival time (unix seconds)
An optional ``data_real/<name>.json`` gives the target interval and incidents:
    {"target_interval": 13.0,
     "incidents": [{"name": "...", "start_height": 1, "end_height": 2}]}

Optional columns: ``stale`` (published stale/orphan blocks at that height)
and ``suspect`` (1 if the block is attributed to a suspected attacker).

Sources that provide such files (see README.md): Google BigQuery public
crypto datasets (e.g. crypto_ethereum_classic.blocks), Blockchair dumps and
any archive node through JSON-RPC.

Public research datasets (``data_real/sources/<name>/``)
--------------------------------------------------------
``import_sources`` converts them to the format above; ``run_study`` calls it,
so dropping the raw files in place is enough.
    qubic/                 shlee-lab/Qubic-selfish-mining-study (Monero, 2025):
                           main-chain and orphan blocks -> xmr_qubic2025.csv
    block-arrival-times/   bitcoin-data/block-arrival-times: arrival time of
                           every block at several nodes -> btc_arrivals.csv
    stale-blocks/          bitcoin-data/stale-blocks -> stale column of btc_* files
    forks/                 <chain>_<name>_main.csv + <chain>_<name>_stale.csv:
                           both branches of a reorganization (e.g. the Ethereum
                           Classic data kept by Bitquery) -> <chain>_<name>.csv
    kit/                   KIT DSN Bitcoin monitoring snapshots (JSON)
    mempool/               mempool time series or transaction logs (CSV)
The last three also feed ``csv/real_calibration_<profile>.csv`` (real network
versus simulator).  Column names of third-party files are detected by alias;
``sources/<name>/columns.json`` ({"height": "their_column", ...}) overrides.

Command line
------------
    python realdata.py fetch-evm --rpc URL --start 10920000 --end 10950000 --out data_real/etc_aug2020.csv
    python realdata.py import                       # convert everything in data_real/sources/
    python realdata.py inspect data_real/etc_aug2020.csv
"""
from __future__ import annotations

import argparse
import gzip
import itertools
import json
import time
import urllib.request
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from config import CACHE_DIR, CLASS_ID, CSV_DIR, DATA_SEED, ROOT, Profile
from simulator import sample_scenario, simulate

REAL_DIR = ROOT / "data_real"
CHAIN_CLASSES = ["NORMAL", "DS", "SM", "STUB", "MAJ", "TW"]      # attacks visible in canonical headers
K, KL, BASE = 24, 48, 144                                       # short window, long window, baseline
WARMUP = 72                                                     # blocks needed before scoring
FEATURES = ["dt_last", "dt_mean", "dt_std", "dt_min", "burst_frac", "ts_disorder", "rate", "mtp_gap",
            "miner_unique", "miner_top", "miner_hhi", "miner_run", "miner_run_long", "new_miner",
            "luck_max", "luck_min", "diff_change", "hash_change"]
ARRIVAL_FEATURES = ["lag_mean", "lag_max"]
STALE_FEATURES = ["stale_rate", "stale_rate_long", "stale_burst"]
ALL_FEATURES = FEATURES + ARRIVAL_FEATURES + STALE_FEATURES
DIFF_FEATURES = ["diff_change", "hash_change"]
MINER_FEATURES = ["miner_unique", "miner_top", "miner_hhi", "miner_run", "miner_run_long", "new_miner",
                  "luck_max", "luck_min"]
NO_DIFFICULTY = [f for f in FEATURES if f not in DIFF_FEATURES]
SOURCES_DIR = REAL_DIR / "sources"
CALIB_DIR = REAL_DIR / "calibration"


def feature_set(diff: bool = True, arrival: bool = False, stale: bool = False, miner: bool = True) -> list[str]:
    """Features a detector may use, given what a header file actually contains."""
    f = [x for x in FEATURES if (diff or x not in DIFF_FEATURES) and (miner or x not in MINER_FEATURES)]
    return f + (ARRIVAL_FEATURES if arrival else []) + (STALE_FEATURES if stale else [])


def detector_tag(diff: bool, arrival: bool, stale: bool, miner: bool) -> str:
    parts = ["headers"] + (["arrival times"] if arrival else []) + (["stale blocks"] if stale else [])
    tag = " + ".join(parts)
    drop = ([] if diff else ["no difficulty"]) + ([] if miner else ["no miner identity"])
    return tag + (", " + ", ".join(drop) if drop else "")


# Target block interval (seconds) of some PoW chains, used when no sidecar file is given.
TARGET_INTERVAL = {"btc": 600.0, "bch": 600.0, "bsv": 600.0, "btg": 600.0, "ltc": 150.0, "vtc": 150.0,
                   "doge": 60.0, "xmr": 120.0, "etc": 13.0, "ethw": 13.0}

# Incidents whose block range was verified against a public forensic report.
KNOWN_INCIDENTS: dict[str, list[dict[str, Any]]] = {
    "etc": [{"name": "51% attack of 5-6 Aug 2020 (4,236 consecutive blocks by one miner)",
             "start_height": 10935623, "end_height": 10939858,
             "source": "https://bitquery.io/blog/ethereum-classic-attack-8-august-catch-me-if-you-can"}],
}

_ALIASES = {
    "height": ["height", "number", "block_number", "block_height", "id"],
    "timestamp": ["timestamp", "time", "block_timestamp", "block_time", "header_time"],
    "miner": ["miner", "guessed_miner", "pool", "pool_name", "miner_address", "reward_addresses", "coinbase"],
    "difficulty": ["difficulty"],
    "first_seen": ["first_seen", "arrival", "arrival_time", "arrival_timestamp", "received", "seen"],
    "stale": ["stale", "stale_blocks", "orphans", "n_stale", "n_orphans"],
    "suspect": ["suspect", "adversarial", "attacker"],
    "hash": ["hash", "block_hash", "id_hash", "blockhash"],
}


# ==========================================================================
# Loading
# ==========================================================================
def read_frame(path, **options) -> pd.DataFrame:
    """``pandas.read_csv`` that always returns a table (never a chunk reader)."""
    frame = pd.read_csv(path, **options)
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"{path}: expected a table")
    return frame


def col(frame: pd.DataFrame, name: str) -> pd.Series:
    """One column of a table, as a series."""
    data = frame[name]
    if not isinstance(data, pd.Series):
        raise TypeError(f"column {name!r} is not unique")
    return data


def numbers(values) -> np.ndarray:
    """A column as 64-bit floats; anything that is not a number becomes NaN."""
    return np.asarray(pd.to_numeric(values, errors="coerce"), dtype=np.float64)


def rows_where(frame: pd.DataFrame, keep) -> pd.DataFrame:
    """The rows of a table selected by a boolean mask."""
    part = frame.loc[np.asarray(keep, dtype=bool)]
    if not isinstance(part, pd.DataFrame):
        raise TypeError("expected a table")
    return part


def stack(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Tables placed one under the other, with a fresh row index."""
    out = pd.concat(frames, ignore_index=True)
    if not isinstance(out, pd.DataFrame):
        raise TypeError("expected a table")
    return out


def first_column(frame: pd.DataFrame, names: tuple[str, ...]) -> str | None:
    """Name of the first column of ``frame`` called like one of ``names`` (case ignored)."""
    low = {str(c).lower(): c for c in frame.columns}
    for name in names:
        label = low.get(name)
        if isinstance(label, str):
            return label
    return None


def _to_seconds(values: pd.Series) -> np.ndarray:
    """Unix seconds from numbers (seconds or milliseconds) or from date strings."""
    num = numbers(values)
    if np.isfinite(num).mean() > 0.99:
        return num / 1000.0 if np.nanmedian(num) > 1e11 else num       # milliseconds -> seconds
    stamps = np.asarray(pd.to_datetime(values, utc=True, errors="coerce"), dtype="datetime64[ns]")
    seconds = stamps.astype(np.int64) / 1e9
    seconds[np.isnat(stamps)] = np.nan
    return seconds


def _map_columns(raw: pd.DataFrame, aliases: dict, override: dict | None = None) -> dict:
    lower = {str(c).lower().strip().replace(" ", "_").replace("-", "_"): c for c in raw.columns}
    cols = {}
    for key, names in aliases.items():
        for n in names:
            if n in lower:
                cols[key] = lower[n]
                break
    for key, name in (override or {}).items():
        if name in raw.columns:
            cols[key] = name
    return cols


def load_headers(path, override: dict | None = None) -> pd.DataFrame:
    """Read a header file and return the canonical columns sorted by height."""
    raw = read_frame(path, sep=None, engine="python", dtype=str)      # hashes must stay text
    cols = _map_columns(raw, _ALIASES, override)
    missing = [k for k in ("height", "timestamp") if k not in cols]
    if missing:
        raise ValueError(f"{path}: missing column(s) {missing}; found {list(raw.columns)}")
    df = pd.DataFrame({"height": pd.to_numeric(raw[cols["height"]], errors="coerce"),
                       "timestamp": _to_seconds(col(raw, cols["timestamp"]))})
    df["miner"] = raw[cols["miner"]].astype(str).str.strip().str.lower() if "miner" in cols else "unknown"
    df["difficulty"] = numbers(col(raw, cols["difficulty"])) if "difficulty" in cols else np.nan
    df["first_seen"] = _to_seconds(col(raw, cols["first_seen"])) if "first_seen" in cols else np.nan
    df["stale"] = pd.to_numeric(raw[cols["stale"]], errors="coerce") if "stale" in cols else np.nan
    df["suspect"] = pd.to_numeric(raw[cols["suspect"]], errors="coerce") if "suspect" in cols else np.nan
    df["hash"] = raw[cols["hash"]].astype(str).str.strip().str.lower() if "hash" in cols else ""
    df = df.dropna(subset=["height", "timestamp"]).drop_duplicates("height").sort_values("height")
    df["height"] = df["height"].astype(np.int64)
    return df.reset_index(drop=True)


def attach_calibration(df: pd.DataFrame, chain: str, arrival_clock: bool = False) -> pd.DataFrame:
    """Add stale blocks / arrival times imported from public datasets to a header file of that chain."""
    df = df.copy()
    st = CALIB_DIR / f"{chain}_stale_blocks.csv"
    if st.exists() and col(df, "stale").isna().all():
        known = Counter(numbers(col(read_frame(st), "height")).astype(np.int64).tolist())
        lo, hi = min(known), max(known)
        heights = numbers(col(df, "height")).astype(np.int64)
        inside = (heights >= lo) & (heights <= hi)
        df.loc[inside, "stale"] = np.array([float(known.get(h, 0)) for h in heights[inside].tolist()])
    ar = CALIB_DIR / f"{chain}_block_arrivals.csv"
    if ar.exists() and col(df, "first_seen").isna().all() and not arrival_clock:   # needs real header times
        arrivals = read_frame(ar)
        seen = dict(zip(numbers(col(arrivals, "height")).astype(np.int64).tolist()[::-1],
                        numbers(col(arrivals, "first_seen")).tolist()[::-1]))     # first row of a height wins
        df["first_seen"] = [seen.get(h, np.nan) for h in numbers(col(df, "height")).astype(np.int64).tolist()]
    return df


def sidecar(path: Path, df: pd.DataFrame) -> dict:
    """Target interval and incident list of a header file."""
    info: dict = {}
    js = path.with_suffix(".json")
    if js.exists():
        with open(js, encoding="utf-8") as fh:
            info = json.load(fh)
    chain = str(info.get("chain", path.stem.split("_")[0])).lower()
    if "target_interval" not in info:
        info["target_interval"] = TARGET_INTERVAL.get(chain, float(np.median(np.diff(df["timestamp"]))))
    if "incidents" not in info:
        lo, hi = int(col(df, "height").min()), int(col(df, "height").max())
        info["incidents"] = [i for i in KNOWN_INCIDENTS.get(chain, [])
                             if i["end_height"] >= lo and i["start_height"] <= hi]
    info["chain"] = chain
    if "use_miner" not in info:                      # a single label means "no attribution", not a monopoly
        info["use_miner"] = bool(df["miner"].nunique() > 1)
    return info


# ==========================================================================
# Features
# ==========================================================================
def _encode_miners(miner) -> np.ndarray:
    """Integer codes; negative simulator labels (unattributed blocks) stay unique."""
    arr = np.asarray(miner)
    if arr.dtype.kind in "iu":
        codes = arr.astype(np.int64).copy()
        neg = codes < 0
        codes[neg] = -(np.flatnonzero(neg) + 2)
        return codes
    return pd.factorize(pd.Series(arr).astype(str))[0].astype(np.int64)


def chain_features(timestamp, miner, difficulty, target: float, first_seen=None, stale=None) -> pd.DataFrame:
    """Header-only features of every block from trailing windows.

    All times are divided by the target interval so that chains with
    different block times share one scale.  The same function is applied to
    simulated and to real chains."""
    ts = np.asarray(timestamp, dtype=np.float64)
    n = len(ts)
    codes = _encode_miners(miner)
    diff = np.asarray(difficulty, dtype=np.float64)
    has_diff = bool(np.isfinite(diff).all() and (diff > 0).all())
    dt = np.diff(ts, prepend=ts[0]) / target
    out = np.zeros((n, len(ALL_FEATURES)))
    st = None
    if stale is not None and np.isfinite(np.asarray(stale, dtype=np.float64)).all():
        st = np.asarray(stale, dtype=np.float64) > 0          # heights with a published stale block
    lag = None
    if first_seen is not None and np.isfinite(np.asarray(first_seen, dtype=np.float64)).all():
        lag = (np.asarray(first_seen, dtype=np.float64) - ts) / target
    for i in range(n):
        a = max(1, i - K + 1)
        w = dt[a:i + 1] if i >= 1 else np.array([1.0])
        out[i, 0] = dt[i] if i >= 1 else 1.0
        out[i, 1], out[i, 2], out[i, 3] = w.mean(), w.std(), w.min()
        out[i, 4] = (np.abs(w) < 0.05).mean()
        out[i, 5] = (w < 0).mean()
        j = max(0, i - KL)
        out[i, 6] = (i - j) / max((ts[i] - ts[j]) / target, 0.25) if i > j else 1.0
        out[i, 7] = (ts[i] - np.median(ts[max(0, i - 10):i + 1])) / target
        win = codes[max(0, i - K + 1):i + 1]
        cnt = Counter(win.tolist())
        m = len(win)
        out[i, 8] = len(cnt) / m
        out[i, 9] = max(cnt.values()) / m
        out[i, 10] = sum((c / m) ** 2 for c in cnt.values())
        out[i, 11] = _longest_run(win) / m
        long_win = codes[max(0, i - KL + 1):i + 1]
        out[i, 12] = _longest_run(long_win) / len(long_win)
        base = codes[max(0, i - K + 1 - BASE):max(0, i - K + 1)]
        if len(base) >= K:
            known = set(base.tolist())
            out[i, 13] = sum(1 for c in win.tolist() if c not in known) / m
        base_l = codes[max(0, i - KL + 1 - BASE):max(0, i - KL + 1)]
        if len(base_l) >= K:
            share = Counter(base_l.tolist())
            obs = Counter(long_win.tolist())
            z = [(obs.get(c, 0) - len(long_win) * s) / np.sqrt(len(long_win) * s * (1.0 - s))
                 for c, s in ((c, v / len(base_l)) for c, v in share.items()) if 0.05 <= s < 1.0]
            if z:
                out[i, 14], out[i, 15] = min(max(z), 8.0), max(min(z), -8.0)
        if has_diff:
            out[i, 16] = np.log(diff[i] / diff[j])
            out[i, 17] = out[i, 16] + np.log(max(out[i, 6], 1e-3))
        if lag is not None:
            lw = lag[max(0, i - K + 1):i + 1]
            out[i, 18], out[i, 19] = lw.mean(), lw.max()
        if st is not None:
            sw = st[max(0, i - K + 1):i + 1]
            out[i, 20] = sw.mean()
            out[i, 21] = st[max(0, i - KL + 1):i + 1].mean()
            out[i, 22] = _true_run(sw) / len(sw)
    return pd.DataFrame(np.clip(out, -50.0, 50.0), columns=ALL_FEATURES)


def _true_run(flags: np.ndarray) -> int:
    best = run = 0
    for f in flags:
        run = run + 1 if f else 0
        best = max(best, run)
    return best


def _longest_run(codes: np.ndarray) -> int:
    best = run = 1
    for a, b in itertools.pairwise(codes):
        run = run + 1 if a == b else 1
        best = max(best, run)
    return best


# ==========================================================================
# Simulated corpus
# ==========================================================================
def _corpus_job(args: tuple) -> pd.DataFrame:
    cls, seed, regime, length, part = args
    scn = sample_scenario(cls, seed, regime, length=length)
    scn.update(telemetry=False, headers=True)
    r = simulate(scn)
    h = r["headers"]
    f = chain_features(h["timestamp"], h["miner"], h["difficulty"], scn["T"], h["first_seen"], h["stale"])
    keep = h["recorded"] & (np.arange(len(f)) >= WARMUP)
    f = rows_where(f, keep).reset_index(drop=True)
    f["label"] = h["label"][keep]
    f["cls"], f["seed"], f["part"], f["profile"] = cls, seed, part, scn["profile"]
    return f


def build_corpus(profile: Profile, workers: int = 1, force: bool = False, log=print) -> pd.DataFrame:
    """Header features of simulated chains: train / val / test (ID) and test_ood."""
    path = CACHE_DIR / f"chain_view2_{profile.name}.csv.gz"
    if path.exists() and not force:
        return read_frame(path)
    sizes = {"train": max(4, profile.n_train // 2), "val": max(2, profile.n_val // 2),
             "test": max(3, profile.n_test // 2), "test_ood": max(2, profile.n_ood)}
    jobs = []
    for pi, (part, n) in enumerate(sizes.items()):
        regime = "ood_profile" if part == "test_ood" else "id"
        for ci, c in enumerate(CHAIN_CLASSES):
            for i in range(n * (2 if c == "NORMAL" else 1)):
                jobs.append((c, DATA_SEED + 9_000_000 + 100_000 * pi + 5_000 * ci + i, regime,
                             profile.length, part))
    log(f"[real] simulating {len(jobs)} chains for the chain-view corpus")
    frames: list[pd.DataFrame] = []
    if workers > 1:
        try:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                frames = list(pool.map(_corpus_job, jobs, chunksize=4))
        except (OSError, RuntimeError) as exc:            # no process pool on this system
            log(f"[real] parallel run failed ({exc!r}); using one process")
            frames = []
    if not frames:
        frames = [_corpus_job(j) for j in jobs]
    corpus = stack(frames)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    corpus.to_csv(path, index=False)
    return corpus


# ==========================================================================
# Detector
# ==========================================================================
def _alarms(score: np.ndarray, thr: float, k: int = 6, n: int = 12) -> np.ndarray:
    """Alarm when at least ``k`` of the last ``n`` blocks exceed the threshold."""
    hot = (score >= thr).astype(np.int64)
    return np.convolve(hot, np.ones(n, dtype=np.int64))[: len(hot)] >= k


class ChainViewDetector:
    """Gradient boosting on header features: P(block mined under attack)."""

    def __init__(self, features: list[str]):
        self.features = features
        self.threshold = 0.5
        self.model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, max_leaf_nodes=31,
                                                    l2_regularization=1.0, class_weight="balanced",
                                                    random_state=0,
                                                    early_stopping=False)    # always all the iterations

    def fit(self, corpus: pd.DataFrame, target_fpr: float = 0.01) -> ChainViewDetector:
        tr, va = rows_where(corpus, corpus["part"] == "train"), rows_where(corpus, corpus["part"] == "val")
        self.model.fit(tr[self.features].to_numpy(), (tr["label"] != 0).to_numpy())
        quiet = np.sort(self.score(va)[(va["label"] == 0).to_numpy()])
        if len(quiet):
            self.threshold = float(quiet[min(len(quiet) - 1, int(np.ceil((1.0 - target_fpr) * len(quiet))))])
        return self

    def score(self, feats: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.model.predict_proba(feats[self.features].to_numpy()))[:, 1]

    def evaluate(self, part: pd.DataFrame, name: str) -> list[dict[str, Any]]:
        y = (part["label"] != 0).to_numpy()
        prob = self.score(part)
        hot = prob >= self.threshold
        rows: list[dict[str, Any]] = [
            {"set": name, "scope": "ALL", "blocks": len(y), "attack_blocks": int(y.sum()),
             "roc_auc": float(roc_auc_score(y, prob)), "pr_auc": float(average_precision_score(y, prob)),
             "recall": float(hot[y].mean()), "fpr": float(hot[~y].mean()),
             "f1": float(2 * (hot & y).sum() / max(1, hot.sum() + y.sum()))}]
        for c in CHAIN_CLASSES[1:]:
            sel = (part["label"] == CLASS_ID[c]).to_numpy()
            if sel.any():
                chains = part.loc[part["cls"] == c].groupby("seed")
                found = [bool(_alarms(self.score(g), self.threshold)[(g["label"] != 0).to_numpy()].any())
                         for _, g in chains]
                rows.append({"set": name, "scope": c, "blocks": int(sel.sum()), "attack_blocks": int(sel.sum()),
                             "recall": float(hot[sel].mean()), "chains_detected": float(np.mean(found))})
        normal = part.loc[part["cls"] == "NORMAL"].groupby("seed")
        false_alarm = [bool(_alarms(self.score(g), self.threshold).any()) for _, g in normal]
        rows[0]["normal_chains_with_alarm"] = float(np.mean(false_alarm)) if false_alarm else float("nan")
        return rows


def _scope_row(file: str, scope: str, sel: np.ndarray, alarm: np.ndarray, score: np.ndarray,
               heights: np.ndarray, start: int | None = None) -> dict[str, Any]:
    """Outcome of the detector on the blocks selected by ``sel``."""
    hit = np.flatnonzero(sel & alarm)
    return {"file": file, "scope": scope, "blocks": int(sel.sum()), "detected": bool(len(hit)),
            "delay_blocks": int(heights[hit[0]] - start) if len(hit) and start is not None else -1,
            "flagged_blocks": len(hit),
            "share_flagged": float(alarm[sel].mean()) if sel.any() else float("nan"),
            "max_score": float(score[sel].max()) if sel.any() else float("nan")}


def score_file(det: ChainViewDetector, path: Path, df: pd.DataFrame | None = None,
               info: dict | None = None) -> tuple[pd.DataFrame, list[dict]]:
    """Apply a fitted detector to one header file; returns per-block scores and a summary."""
    df = load_headers(path) if df is None else df
    info = sidecar(path, df) if info is None else info
    feats = chain_features(df["timestamp"], df["miner"], df["difficulty"], float(info["target_interval"]),
                           col(df, "first_seen") if col(df, "first_seen").notna().all() else None,
                           col(df, "stale") if col(df, "stale").notna().all() else None)
    out = pd.DataFrame({"height": df["height"], "timestamp": df["timestamp"], "miner": df["miner"]})
    out["score"] = det.score(feats)
    out.loc[: WARMUP - 1, "score"] = 0.0
    out["alarm"] = _alarms(out["score"].to_numpy(), det.threshold)
    out["incident"] = ""
    alarm = out["alarm"].to_numpy()
    score = out["score"].to_numpy()

    heights = out["height"].to_numpy()
    rows = []
    inside = np.zeros(len(out), dtype=bool)
    for inc in info["incidents"]:
        span = (heights >= inc["start_height"]) & (heights <= inc["end_height"])
        inside |= span
        out.loc[span, "incident"] = inc["name"]
        rows.append(_scope_row(path.name, inc["name"], span, alarm, score, heights, int(inc["start_height"])))
    quiet = ~inside
    quiet[:WARMUP] = False
    rows.append(_scope_row(path.name, "outside incidents", quiet, alarm, score, heights))
    if col(df, "suspect").notna().all() and col(df, "suspect").sum() > 0:
        # Weak label: windows in which the attributed pool mined a large share of the blocks.
        share = pd.Series(numbers(col(df, "suspect"))).rolling(K, min_periods=1).mean().to_numpy()
        warm = np.arange(len(out)) >= WARMUP
        out["suspect_share"] = share
        rows.append(_scope_row(path.name, f"suspect pool >= 25% of last {K} blocks", (share >= 0.25) & warm,
                               alarm, score, heights))
        rows.append(_scope_row(path.name, f"suspect pool < 10% of last {K} blocks", (share < 0.10) & warm,
                               alarm, score, heights))
    if col(df, "stale").notna().all() and col(df, "stale").sum() > 0:
        out["stale"] = df["stale"].to_numpy()
    for entry in rows:
        entry.update(chain=info["chain"], target_interval=info["target_interval"], features=len(det.features))
    return out, rows


def export_headers(headers: dict, path: Path) -> None:
    """Write simulated headers in the same CSV format as a real chain export."""
    pd.DataFrame({"height": headers["height"], "timestamp": np.round(headers["timestamp"], 3),
                  "miner": [f"pool-{m}" if m >= 0 else f"unknown-{i}" for i, m in enumerate(headers["miner"])],
                  "difficulty": headers["difficulty"]}).to_csv(path, index=False)


BENCH_SETS = [{"diff": True, "arrival": False, "stale": False, "miner": True},
              {"diff": False, "arrival": False, "stale": False, "miner": True},
              {"diff": True, "arrival": True, "stale": False, "miner": True},
              {"diff": True, "arrival": False, "stale": True, "miner": True},
              {"diff": True, "arrival": False, "stale": True, "miner": False},
              {"diff": False, "arrival": False, "stale": False, "miner": False}]


class DetectorPool:
    """Detectors fitted on demand, one per combination of available header fields."""

    def __init__(self, corpus: pd.DataFrame, log=print):
        self.corpus = corpus
        self.log = log
        self.detectors: dict[str, ChainViewDetector] = {}
        self.bench: list[dict[str, Any]] = []

    def get(self, diff: bool, arrival: bool, stale: bool, miner: bool) -> tuple[str, ChainViewDetector]:
        tag = detector_tag(diff, arrival, stale, miner)
        if tag not in self.detectors:
            det = ChainViewDetector(feature_set(diff, arrival, stale, miner)).fit(self.corpus)
            self.detectors[tag] = det
            top: dict[str, Any] = {}
            for part in ("test", "test_ood"):
                for entry in det.evaluate(rows_where(self.corpus, self.corpus["part"] == part), part):
                    self.bench.append({"detector": tag, "threshold": det.threshold, **entry})
                    if part == "test" and entry["scope"] == "ALL":
                        top = entry
            self.log(f"[real] detector '{tag}': simulated test ROC-AUC {top['roc_auc']:.3f}, "
                     f"recall {top['recall']:.2f} at FPR {top['fpr']:.3f}")
        return tag, self.detectors[tag]


def run_study(profile: Profile, workers: int = 1, force: bool = False, log=print) -> dict:
    """Train on simulated headers, test on simulated headers, score real files."""
    from reproduce import validate_empirical

    official = profile.name == "review"
    if official:
        validate_empirical(allow_missing=True)
    imported = import_sources(log=log, official=official)
    if official:
        if len(imported) != 3 or any(row["status"] != "imported" for row in imported):
            raise RuntimeError("Required empirical import failed.")
        validate_empirical()
    corpus = build_corpus(profile, workers, force, log)
    scored = {}
    pool = DetectorPool(corpus, log)
    for flags in BENCH_SETS:
        pool.get(**flags)

    # an explicit simulated example goes through exactly the same code path as a real file
    ex_dir = CACHE_DIR / "example_headers"
    ex_dir.mkdir(parents=True, exist_ok=True)
    scn = sample_scenario("MAJ", DATA_SEED + 9_900_001, "id", length=profile.length)
    scn["attack"].update(mode="censor", variant="censor")
    scn.update(telemetry=False, headers=True)
    h = simulate(scn)["headers"]
    ex = ex_dir / "simulated_example_majority.csv"
    export_headers(h, ex)
    on = np.flatnonzero(h["label"] != 0)
    with open(ex.with_suffix(".json"), "w", encoding="utf-8") as fh:
        json.dump({"chain": "simulated", "target_interval": scn["T"], "incidents": (
            [{"name": "simulated majority attack", "start_height": int(h["height"][on[0]]),
              "end_height": int(h["height"][on[-1]])}] if len(on) else [])}, fh)

    files = [ex] + (sorted(REAL_DIR.glob("*.csv")) if REAL_DIR.exists() else [])
    if official:
        files = [ex, REAL_DIR / "btc_arrivals.csv", REAL_DIR / "xmr_qubic2025.csv"]
    summary = []
    for path in files:
        try:
            df = load_headers(path)
            info = sidecar(path, df)
            real = path.parent == REAL_DIR
            if real:
                df = attach_calibration(df, info["chain"], info.get("timestamps") == "arrival")
            tag, det = pool.get(diff=bool(df["difficulty"].notna().all() and (df["difficulty"] > 0).all()),
                                arrival=bool(df["first_seen"].notna().all()),
                                stale=bool(df["stale"].notna().all()), miner=bool(info["use_miner"]))
            scores, rows = score_file(det, path, df, info)
        except (ValueError, KeyError, IndexError, OSError) as exc:    # a malformed file must not stop the study
            if official:
                raise RuntimeError(f"Required scoring failed: {path.name}") from exc
            log(f"[real] {path.name}: skipped ({exc})")
            continue
        protocol = "retrospective" if path.name == "xmr_qubic2025.csv" else "reference"
        for entry in rows:
            entry.update(detector=tag, real=real, protocol=protocol, note=str(info.get("note", "")))
        summary += rows
        scored[path.stem] = scores
        scores.to_csv(CSV_DIR / f"real_scores_{path.stem}.csv", index=False)
        log(f"[real] {'REAL' if real else 'simulated example'} {path.name}: {len(scores)} blocks, "
            f"{int(col(scores, 'alarm').sum())} flagged, detector '{tag}'")
        if path.name == "xmr_qubic2025.csv":
            restricted = df.copy()
            for column in ("stale", "suspect", "difficulty", "first_seen"):
                restricted[column] = np.nan
            restricted["miner"] = "unknown"
            restricted_info = dict(info, use_miner=False)
            restricted_tag, restricted_det = pool.get(diff=False, arrival=False, stale=False, miner=False)
            restricted_scores, restricted_rows = score_file(
                restricted_det, path, restricted, restricted_info
            )
            for entry in restricted_rows:
                entry.update(detector=restricted_tag, real=True, protocol="timestamp_only",
                             note="Retrospectively accepted chain; not a live observation stream.")
            summary.extend(restricted_rows)
            scored["xmr_qubic2025_timestamp_only"] = restricted_scores
            restricted_scores.to_csv(CSV_DIR / "real_scores_xmr_qubic2025_timestamp_only.csv", index=False)
    bench = pd.DataFrame(pool.bench)
    bench.to_csv(CSV_DIR / f"real_simulated_benchmark_{profile.name}.csv", index=False)
    pd.DataFrame(summary).to_csv(CSV_DIR / f"real_summary_{profile.name}.csv", index=False)
    calib = calibration(profile, log)
    calib.to_csv(CSV_DIR / f"real_calibration_{profile.name}.csv", index=False)
    n_real = sum(1 for file in files if file.parent == REAL_DIR)
    if n_real == 0:
        log(f"[real] no real header files in {REAL_DIR.name}/ (only the simulated example was scored)")
    return {"bench": bench, "summary": pd.DataFrame(summary), "scores": scored,
            "thresholds": {tag: det.threshold for tag, det in pool.detectors.items()}, "n_real": n_real,
            "calibration": calib, "imported": imported}


# ==========================================================================
# Importers of public research datasets (data_real/sources/<name>/)
# ==========================================================================
_HEX64 = r"^[0-9a-fA-F]{64}$"
_BLOCK_ALIASES = {
    **_ALIASES,
    "height": _ALIASES["height"] + ["block", "blockheight", "block_id"],
    "timestamp": _ALIASES["timestamp"] + ["ts", "block_ts", "date", "datetime", "mined_at"],
    "orphan": ["orphan", "is_orphan", "orphaned", "is_orphaned", "stale", "is_stale", "status", "chain",
               "type", "main_chain", "is_main", "is_main_chain", "canonical", "in_main_chain", "alt"],
    "pool": ["is_qubic", "qubic", "pool", "pool_name", "miner", "attribution", "label", "source", "owner"],
}


def _override(folder: Path) -> dict:
    f = folder / "columns.json"
    if f.exists():
        with open(f, encoding="utf-8") as fh:
            return json.load(fh)
    return {}


def _read_any(path: Path) -> pd.DataFrame:
    """CSV with or without a header row (a numeric first field means there is none)."""
    df = read_frame(path, sep=None, engine="python", dtype=str)
    first = str(df.columns[0]).strip()
    if first.replace(".", "", 1).isdigit():
        df = read_frame(path, sep=None, engine="python", header=None, dtype=str)
    return df


def _truthy(flags: pd.Series, words: tuple[str, ...], negative: tuple[str, ...] = ()) -> np.ndarray:
    """Interpret a flag column: booleans, 0/1, or strings containing one of ``words``."""
    if flags.dtype == bool:
        return np.asarray(flags, dtype=bool)
    num = numbers(flags)
    if np.isfinite(num).all():
        return num > 0
    values = [str(v).lower().strip() for v in flags.tolist()]
    pos = np.array([v in ("true", "yes", "y", "1") or any(w in v for w in words) for v in values], dtype=bool)
    if negative:
        pos &= np.array([not any(w in v for w in negative) for v in values], dtype=bool)
    return pos


def _write_canonical(df: pd.DataFrame, out: Path, info: dict) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    with open(out.with_suffix(".json"), "w", encoding="utf-8") as fh:
        json.dump(info, fh, indent=1)
    return out


# File names of the Qubic study, most complete first (the repository keeps them under data/).
QUBIC_BLOCK_FILES = ("attributed_blocks.csv", "node_observed_blocks.csv", "all_blocks.csv")
QUBIC_PERIOD_FILES = ("candidate_periods.csv", "selfish_mining_runs.csv", "selfish_mining_blocks.csv")


def _first_file(folder: Path, names: tuple[str, ...]) -> Path | None:
    """First file called like one of ``names`` anywhere under ``folder`` (names in order of preference)."""
    for name in names:
        found = sorted(folder.rglob(name))
        if found:
            return found[0]
    return None


def import_qubic(src: Path, out_dir: Path | None = None) -> Path:
    """Monero blocks of the 2025 Qubic campaign (shlee-lab/Qubic-selfish-mining-study).

    The block table (``data/processed/attributed_blocks.csv``, or the raw
    ``data/raw/node_observed_blocks.csv``) holds main-chain and orphan blocks
    with their attribution.  Main-chain blocks become the header file; orphan
    blocks are counted per height (``stale``); Qubic-attributed blocks set
    ``suspect``.  Monero has no public pool identifiers, so miner-identity
    features are switched off for this file."""
    path = src if src.is_file() else _first_file(src, QUBIC_BLOCK_FILES)
    if path is None:
        raise FileNotFoundError(f"none of {', '.join(QUBIC_BLOCK_FILES)} found under {src}")
    folder = src if src.is_dir() else src.parent
    raw = _read_any(path)
    cols = _map_columns(raw, _BLOCK_ALIASES, _override(folder))
    need = [k for k in ("height", "timestamp") if k not in cols]
    if need:
        raise ValueError(f"{path}: cannot find column(s) {need} in {list(raw.columns)}; add columns.json")
    df = pd.DataFrame({"height": pd.to_numeric(raw[cols["height"]], errors="coerce"),
                       "timestamp": _to_seconds(col(raw, cols["timestamp"]))})
    df["hash"] = raw[cols["hash"]].astype(str) if "hash" in cols else ""
    df["difficulty"] = numbers(col(raw, cols["difficulty"])) if "difficulty" in cols else np.nan
    orphan = (_truthy(col(raw, cols["orphan"]), ("orphan", "stale", "alt", "side"), ("main", "canonical"))
              if "orphan" in cols else np.zeros(len(raw), dtype=bool))
    main_flags = ("main_chain", "is_main", "is_main_chain", "canonical", "in_main_chain")
    if "orphan" in cols and str(cols["orphan"]).lower() in main_flags:
        orphan = ~_truthy(col(raw, cols["orphan"]), ("main", "canonical"))
    named = [str(c) for c in raw.columns if "qubic" in str(c).lower()]
    mapped = cols.get("pool")
    suspect = np.zeros(len(raw), dtype=bool)
    if named:
        suspect = _truthy(col(raw, named[0]), ("qubic",))
    elif isinstance(mapped, str):
        suspect = _truthy(col(raw, mapped), ("qubic",))
    df["orphan"], df["suspect"] = orphan, suspect.astype(int)
    df = df.dropna(subset=["height", "timestamp"])
    df["height"] = df["height"].astype(np.int64)
    is_orphan = np.asarray(df["orphan"], dtype=bool)
    main = rows_where(df, ~is_orphan).drop_duplicates(subset=["height"]).sort_values("height").copy()
    lost = Counter(numbers(col(df, "height"))[is_orphan].astype(np.int64).tolist())
    main["stale"] = [lost.get(h, 0) for h in col(main, "height").tolist()]
    main["miner"] = np.where(main["suspect"] > 0, "qubic", "other")
    info = {"chain": "xmr", "target_interval": TARGET_INTERVAL["xmr"], "use_miner": False,
            "incidents": _qubic_incidents(folder, main),
            "source": "https://github.com/shlee-lab/Qubic-selfish-mining-study",
            "note": f"{int(is_orphan.sum())} orphan blocks, "
                    f"{int(numbers(col(main, 'suspect')).sum())} Qubic main-chain blocks; "
                    "orphan coverage is incomplete (see the dataset paper)"}
    # Monero retargets on every block, the simulator once per period: difficulty features would be
    # out of distribution here, so the column is not exported and the detector works without them.
    cols_out = ["height", "timestamp", "miner", "stale", "suspect", "hash"]
    return _write_canonical(main.loc[:, cols_out], (out_dir or REAL_DIR) / "xmr_qubic2025.csv", info)


def _qubic_incidents(folder: Path, main: pd.DataFrame) -> list[dict]:
    """Selfish-mining intervals published with the dataset, when the file gives height or time ranges."""
    for name in QUBIC_PERIOD_FILES:
        f = _first_file(folder, (name,))
        if f is None:
            continue
        try:
            t = _read_any(f)
            starts = ("start_height", "height_start", "start_block", "from_height", "first_height", "start",
                      "start_time", "start_ts", "start_timestamp", "period_start")
            ends = ("end_height", "height_end", "end_block", "to_height", "last_height", "end",
                    "end_time", "end_ts", "end_timestamp", "period_end")
            a, b = first_column(t, starts), first_column(t, ends)
            if a is None or b is None:
                continue
            lo, hi = numbers(col(t, a)), numbers(col(t, b))
            if np.isnan(lo).all():                               # time ranges -> heights
                ta, tb = _to_seconds(col(t, a)), _to_seconds(col(t, b))
                ts, hg = numbers(col(main, "timestamp")), numbers(col(main, "height"))
                lo = hg[np.clip(np.searchsorted(ts, ta), 0, len(hg) - 1)]
                hi = hg[np.clip(np.searchsorted(ts, tb), 0, len(hg) - 1)]
            pairs = [(x, y) for x, y in zip(lo.tolist(), hi.tolist()) if np.isfinite(x) and np.isfinite(y) and y >= x]
            period = first_column(t, ("period",))
            if period is not None:                        # single runs: keep one interval per labeled period
                labels = [str(v).strip() for v in col(t, period).tolist()]
                spans: dict[str, tuple[float, float]] = {}
                for label, x, y in zip(labels, lo.tolist(), hi.tolist()):
                    if label not in ("", "nan", "None") and np.isfinite(x) and np.isfinite(y):
                        first, last = spans.get(label, (x, y))
                        spans[label] = (min(first, x), max(last, y))
                if spans:
                    pairs = sorted(spans.values())
            if not pairs:
                continue
            return [{"name": f"selfish-mining interval {i + 1} (dataset authors)", "start_height": int(x),
                     "end_height": int(y)} for i, (x, y) in enumerate(pairs)]
        except (ValueError, KeyError, OSError, pd.errors.ParserError):
            continue
    return []


def import_fork_pair(main_csv: Path, stale_csv: Path, out_dir: Path | None = None) -> Path:
    """Both branches of a deep reorganization: the winning chain and the discarded one."""
    main, lost = load_headers(main_csv), load_headers(stale_csv)
    both = lost.merge(main[["height", "hash", "miner", "timestamp"]], on="height", how="left", suffixes=("", "_m"))
    same = ((both["hash"] != "") & (both["hash"] == both["hash_m"])) | (
        (both["hash"] == "") & (both["miner"] == both["miner_m"]) & (both["timestamp"] == both["timestamp_m"]))
    lost = rows_where(lost, ~np.asarray(same, dtype=bool))
    if lost.empty:
        raise ValueError(f"{stale_csv.name} has no block that differs from {main_csv.name}")
    discarded = Counter(col(lost, "height").tolist())
    main["stale"] = [discarded.get(h, 0) for h in col(main, "height").tolist()]
    name = main_csv.stem.removesuffix("_main")
    chain = name.split("_")[0].lower()
    info: dict[str, Any] = {
        "chain": chain, "note": "stale column = blocks of the discarded branch",
        "incidents": [{"name": f"reorganization ({len(lost)} discarded blocks)",
                       "start_height": int(min(discarded)), "end_height": int(max(discarded))}]}
    if chain in TARGET_INTERVAL:
        info["target_interval"] = TARGET_INTERVAL[chain]
    keep = ["height", "timestamp", "miner", "stale"] + (["difficulty"] if col(main, "difficulty").notna().all() else [])
    return _write_canonical(main.loc[:, keep], (out_dir or REAL_DIR) / f"{name}.csv", info)


def parse_btc_header(hex80: str) -> dict:
    """Fields of a raw 80-byte Bitcoin block header given as hex."""
    b = bytes.fromhex(hex80.strip())
    if len(b) != 80:
        raise ValueError("a Bitcoin header has 80 bytes")
    return {"version": int.from_bytes(b[0:4], "little"), "prev_hash": b[4:36][::-1].hex(),
            "time": int.from_bytes(b[68:72], "little"), "bits": int.from_bytes(b[72:76], "little")}


def import_stale_blocks(src: Path, chain: str = "btc") -> Path:
    """bitcoin-data/stale-blocks: one row per stale block (height, hash, optional raw header)."""
    path = src if src.is_file() else src / "stale-blocks.csv"
    raw = _read_any(path).fillna("").astype(str)
    height = hash_column = header = None
    for c in raw.columns:                                 # columns are recognized by their content
        v = raw[c].str.strip()
        if height is None and v.str.fullmatch(r"\d{1,8}").mean() > 0.95:
            height = c
        elif hash_column is None and v.str.fullmatch(_HEX64).mean() > 0.95:
            hash_column = c
        elif header is None and v.str.fullmatch(r"[0-9a-fA-F]{160}").mean() > 0.3:
            header = c
    if height is None:
        raise ValueError(f"{path}: no block-height column found")
    out = pd.DataFrame({"height": pd.to_numeric(raw[height], errors="coerce")})
    out["hash"] = raw[hash_column].str.lower() if hash_column is not None else ""
    out["time"] = np.nan
    if header is not None:
        for i, hx in enumerate(raw[header]):
            try:
                out.loc[out.index[i], "time"] = parse_btc_header(hx)["time"]
            except ValueError:
                pass
    out = out.dropna(subset=["height"]).astype({"height": np.int64}).sort_values("height")
    CALIB_DIR.mkdir(parents=True, exist_ok=True)
    dst = CALIB_DIR / f"{chain}_stale_blocks.csv"
    out.to_csv(dst, index=False)
    return dst


def import_arrival_times(src: Path, chain: str = "btc", out_dir: Path | None = None) -> Path:
    """bitcoin-data/block-arrival-times: ``data/<source>.csv`` rows are height, hash, arrival (ms).

    Writes the per-block first arrival and the spread between observers
    (calibration) and a header file whose timestamps are arrival times."""
    folder = src / "data" if (src / "data").is_dir() else src
    frames = []
    for f in sorted(folder.glob("*.csv")):
        t = read_frame(f, header=None, usecols=[0, 1, 2], names=["height", "hash", "arrival"], dtype=str)
        t = rows_where(t, [str(h).isdigit() for h in col(t, "height").tolist()]).copy()
        t["arrival"] = numbers(col(t, "arrival")) / 1000.0
        t["source"] = f.stem
        frames.append(rows_where(t, np.isfinite(numbers(col(t, "arrival")))))
    if not frames:
        raise FileNotFoundError(f"no per-source CSV files in {folder}")
    allr = stack(frames)
    allr["height"] = allr["height"].astype(np.int64)
    seen: dict[tuple[int, str], list[float]] = {}
    for height, block, arrival in zip(col(allr, "height").tolist(), col(allr, "hash").tolist(),
                                      col(allr, "arrival").tolist()):
        seen.setdefault((int(height), str(block)), []).append(float(arrival))
    per = pd.DataFrame([{"height": height, "hash": block, "first_seen": min(times), "n_sources": len(times),
                         "spread": max(times) - min(times)} for (height, block), times in sorted(seen.items())])
    # the block most observers saw first at a height is taken as the chain block; the others are competitors
    per = per.sort_values(["height", "n_sources", "first_seen"], ascending=[True, False, True])
    chainb = per.drop_duplicates(subset=["height"]).sort_values("height").reset_index(drop=True)
    seen_at = Counter(col(per, "height").tolist())
    chainb["competing"] = [seen_at[h] - 1 for h in col(chainb, "height").tolist()]
    CALIB_DIR.mkdir(parents=True, exist_ok=True)
    chainb.to_csv(CALIB_DIR / f"{chain}_block_arrivals.csv", index=False)
    hdr = pd.DataFrame({"height": chainb["height"], "timestamp": chainb["first_seen"].round(3), "miner": "unknown",
                        "stale": chainb["competing"].clip(lower=0), "hash": chainb["hash"]})
    info = {"chain": chain, "target_interval": TARGET_INTERVAL.get(chain, 600.0), "use_miner": False,
            "timestamps": "arrival", "incidents": [],
            "source": "https://github.com/bitcoin-data/block-arrival-times",
            "note": f"timestamps are arrival times at {allr['source'].nunique()} observer nodes, not header "
                    "times; stale = competing blocks seen at the same height; no attack is documented, "
                    "so every alarm in this file counts as a false alarm"}
    return _write_canonical(hdr, (out_dir or REAL_DIR) / f"{chain}_arrivals.csv", info)


def _percentile(values: list[float], q: float) -> float:
    return float(np.percentile(values, q)) if values else float("nan")


def import_kit(src: Path) -> Path:
    """KIT DSN Bitcoin monitoring snapshots: per-peer block relay delay and latency."""
    rows = []
    for f in sorted(set(src.glob("*.json")) | set(src.glob("*.gz"))):
        try:
            if f.suffix == ".gz":
                with gzip.open(f, "rt", encoding="utf-8") as fh:
                    snap = json.load(fh)
            else:
                with open(f, encoding="utf-8") as fh:
                    snap = json.load(fh)
        except (OSError, ValueError, EOFError):           # unreadable or truncated snapshot
            continue
        delay, lat = [], []
        for peer in (snap.values() if isinstance(snap, dict) else []):
            if not isinstance(peer, dict):
                continue
            relay = (peer.get("inv") or {}).get("meandelayblock")
            ping = ((peer.get("latency") or {}).get("btc") or {}).get("median")
            if isinstance(relay, (int, float)) and np.isfinite(relay):
                delay.append(float(relay))
            if isinstance(ping, (int, float)) and np.isfinite(ping):
                lat.append(float(ping))
        if delay or lat:
            rows.append({"snapshot": f.name, "peers": max(len(delay), len(lat)),
                         "block_delay_p50": _percentile(delay, 50), "block_delay_p90": _percentile(delay, 90),
                         "latency_p50": _percentile(lat, 50), "latency_p90": _percentile(lat, 90)})
    if not rows:
        raise FileNotFoundError(f"no readable snapshot in {src}")
    CALIB_DIR.mkdir(parents=True, exist_ok=True)
    dst = CALIB_DIR / "btc_kit_propagation.csv"
    pd.DataFrame(rows).to_csv(dst, index=False)
    return dst


def import_mempool(src: Path) -> Path:
    """Mempool time series (time + pending count / size) or transaction logs (one row per arrival)."""
    rows = []
    for f in sorted(src.glob("*.csv")):
        t = _read_any(f)
        tc = first_column(t, ("time", "timestamp", "ts", "date", "datetime", "received", "first_seen",
                              "arrival_time", "entry_time"))
        if tc is None:
            continue
        ts = _to_seconds(col(t, tc))
        seconds = ts[np.isfinite(ts)].tolist()            # plain Python numbers
        first, last = (min(seconds), max(seconds)) if seconds else (0.0, float("nan"))
        size = first_column(t, ("count", "tx_count", "n_tx", "size", "mempool_size", "vsize", "bytes", "pending"))
        if size is not None:                              # a state series
            v = numbers(col(t, size))
        else:                                             # a transaction log: arrivals per 10 minutes
            v = np.bincount(((np.asarray(seconds) - first) // 600).astype(np.int64)).astype(np.float64)
        v = v[np.isfinite(v)]
        if len(v) < 10:
            continue
        med = float(np.median(v))
        rows.append({"file": f.name, "kind": "state" if size is not None else "arrivals per 10 min",
                     "points": len(v), "median": med, "p99": float(np.percentile(v, 99)),
                     "peak_over_median": float(v.max() / max(med, 1e-9)),
                     "hours": (last - first) / 3600.0})
    if not rows:
        raise FileNotFoundError(f"no usable mempool CSV in {src}")
    CALIB_DIR.mkdir(parents=True, exist_ok=True)
    dst = CALIB_DIR / "mempool_load.csv"
    pd.DataFrame(rows).to_csv(dst, index=False)
    return dst


def import_sources(root: Path = SOURCES_DIR, log=print, official: bool = False) -> list[dict]:
    """Convert every dataset found in ``data_real/sources/``; returns one status row per dataset."""
    status: list[dict] = []
    if not root.exists():
        return status
    plan: list[tuple[str, Any, tuple]] = []               # (dataset, importer, arguments)
    for folder in sorted(item for item in root.iterdir() if item.is_dir()):
        key = folder.name.lower()
        if official and key not in {"qubic", "block-arrival-times", "stale-blocks"}:
            raise ValueError(f"Unexpected empirical source: {folder.name}")
        if "qubic" in key:
            plan.append((folder.name, import_qubic, (folder,)))
        elif "arrival" in key:
            plan.append((folder.name, import_arrival_times, (folder,)))
        elif "stale" in key:
            plan.append((folder.name, import_stale_blocks, (folder,)))
        elif key.startswith("kit") or "snapshot" in key:
            plan.append((folder.name, import_kit, (folder,)))
        elif "mempool" in key:
            plan.append((folder.name, import_mempool, (folder,)))
        elif "fork" in key:
            for winner in sorted(folder.glob("*_main.csv")):
                loser = winner.with_name(winner.name.replace("_main.csv", "_stale.csv"))
                if loser.exists():
                    plan.append((f"{folder.name}/{winner.stem[:-5]}", import_fork_pair, (winner, loser)))
    for dataset, importer, arguments in plan:
        try:
            out = Path(importer(*arguments))
        except (ValueError, KeyError, IndexError, OSError, pd.errors.ParserError) as exc:
            status.append({"dataset": dataset, "status": f"failed: {exc}", "output": ""})
            log(f"[real] {dataset}: not imported ({exc})")
            continue
        shown = out.relative_to(ROOT).as_posix() if ROOT in out.parents else out.name
        status.append({"dataset": dataset, "status": "imported", "output": shown})
        log(f"[real] imported {dataset} -> {shown}")
    return status


def calibration(profile: Profile, log=print) -> pd.DataFrame:
    """Real network measurements next to the simulator's values for the same quantity."""
    rows: list[tuple] = []                 # quantity, real, simulated, unit, source, n_real, note
    sim_stale, sim_p50, sim_p90, sim_arrivals = [], [], [], []
    for i in range(60):                                   # normal operation, Bitcoin-like profile
        if len(sim_stale) == 4:
            break
        scn = sample_scenario("NORMAL", DATA_SEED + 9_950_000 + i, "id", length=profile.length)
        if scn["profile"] != "btc":
            continue
        scn.update(telemetry=False, headers=True)
        r = simulate(scn)
        sim_stale.append(r["meta"]["stale_rate"])
        sim_p50.append(float(np.nanmedian(r["headers"]["spread_p50"])))
        sim_p90.append(float(np.nanmedian(r["headers"]["spread_p90"])))
        sim_arrivals.extend(r["headers"]["observer_arrivals"][r["headers"]["recorded"]])
    f = CALIB_DIR / "btc_stale_blocks.csv"
    if f.exists():
        heights = numbers(col(read_frame(f), "height"))
        recent = int((heights > heights.max() - 100_000).sum())
        rows.append(("stale blocks per block, last 100,000 heights", recent / 100_000.0, float(np.mean(sim_stale)),
                     "fraction", "bitcoin-data/stale-blocks", recent, "crowd-sourced: a lower bound"))
    f = CALIB_DIR / "btc_block_arrivals.csv"
    if f.exists():
        ar = read_frame(f).sort_values("height")
        counts = numbers(col(ar, "n_sources"))
        raw_spread = numbers(col(ar, "spread"))
        rng = np.random.default_rng(7821)
        # Match observer counts (uniform simulated observers, not geographic sites).
        valid_arr = [a[np.isfinite(a)] for a in sim_arrivals]
        max_count = max((len(a) for a in valid_arr), default=0)
        keep = (counts >= 2) & (counts <= max_count) & np.isfinite(raw_spread)
        spread = raw_spread[keep]
        supported, frequency = np.unique(counts[keep].astype(int), return_counts=True)
        matched = []
        if len(supported):
            for a in valid_arr:
                select = np.less_equal(supported, np.int64(len(a)))
                eligible = supported[select]
                if len(eligible):
                    weights = frequency[select].astype(np.float64)
                    probabilities = weights / weights.sum()
                    eligible_counts = np.asarray(eligible, dtype=np.int64)
                    selected_count = rng.choice(
                        eligible_counts,
                        size=1,
                        p=probabilities,
                    )
                    k = int(selected_count.item())
                    matched.append(float(np.ptp(rng.choice(a, size=k, replace=False))))
        if len(spread):
            source = "bitcoin-data/block-arrival-times"
            rows.append(("arrival spread between observers, median", float(np.median(spread)),
                         float(np.median(matched)) if matched else float("nan"), "s", source, len(spread),
                         f"both max-min; count-matched sampling, {len(matched)} simulated blocks; geography unmatched"))
            rows.append(("arrival spread between observers, 90th percentile", float(np.quantile(spread, 0.9)),
                         float(np.quantile(matched, 0.9)) if matched else float("nan"), "s", source, len(spread), "as above"))
        dt = np.diff(numbers(col(ar, "first_seen")))
        dt = dt[(dt > 0) & (dt < 6 * 3600)]
        if len(dt) > 100:
            rows.append(("coefficient of variation of block intervals", float(dt.std() / dt.mean()), 1.0, "ratio",
                         "bitcoin-data/block-arrival-times", len(dt), "simulated value is the exponential ideal"))
    f = CALIB_DIR / "btc_kit_propagation.csv"
    if f.exists():
        k = read_frame(f)
        source = "KIT DSN Bitcoin monitoring"
        rows.append(("per-peer block relay delay, median of snapshots",
                     float(np.median(numbers(col(k, "block_delay_p50")))), float(np.mean(sim_p50)),
                     "as published / s", source, len(k), "the dataset page does not state the unit of the real value"))
        rows.append(("per-peer block relay delay, 90th percentile",
                     float(np.median(numbers(col(k, "block_delay_p90")))), float(np.mean(sim_p90)),
                     "as published / s", source, len(k), "as above"))
    f = CALIB_DIR / "mempool_load.csv"
    if f.exists():
        m = read_frame(f)
        rows.append(("mempool peak over median load", float(np.median(numbers(col(m, "peak_over_median")))),
                     float("nan"), "ratio", "mempool datasets", len(m),
                     "simulated flooding multiplies the low-fee arrival rate; compare by hand"))
    f = REAL_DIR / "xmr_qubic2025.csv"
    if f.exists():
        x = read_frame(f)
        rows.append(("orphan blocks per main-chain block during the Qubic campaign",
                     float(numbers(col(x, "stale")).sum() / max(1, len(x))), float("nan"), "fraction",
                     "Qubic selfish-mining study", len(x), "attack period, not normal operation"))
    if rows:
        log(f"[real] calibration: {len(rows)} quantities compared with the simulator")
    return pd.DataFrame(rows, columns=["quantity", "real", "simulated", "unit", "source", "n_real", "note"])


# ==========================================================================
# Download helper (Ethereum-style JSON-RPC)
# ==========================================================================
def fetch_evm(rpc: str, start: int, end: int, out: str, batch: int = 100, pause: float = 0.2,
              log=print) -> Path:
    """Download block headers ``start..end`` with batched ``eth_getBlockByNumber`` calls."""
    rows = []
    for a in range(start, end + 1, batch):
        hs = range(a, min(a + batch, end + 1))
        payload = [{"jsonrpc": "2.0", "id": h, "method": "eth_getBlockByNumber", "params": [hex(h), False]}
                   for h in hs]
        req = urllib.request.Request(rpc, data=json.dumps(payload).encode("utf-8"),
                                     headers={"Content-Type": "application/json", "User-Agent": "strata/1.0"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        for item in sorted(data if isinstance(data, list) else [data], key=lambda d: d.get("id", 0)):
            b = item.get("result")
            if b:
                rows.append({"height": int(b["number"], 16), "timestamp": int(b["timestamp"], 16),
                             "miner": str(b["miner"]).lower(), "difficulty": int(b["difficulty"], 16),
                             "hash": b["hash"], "parent_hash": b["parentHash"]})
        log(f"[fetch] {len(rows)} blocks")
        time.sleep(pause)
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _cli() -> None:
    ap = argparse.ArgumentParser(description="Real block-header utilities")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch-evm", help="download headers through JSON-RPC")
    f.add_argument("--rpc", required=True)
    f.add_argument("--start", type=int, required=True)
    f.add_argument("--end", type=int, required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--batch", type=int, default=100)
    i = sub.add_parser("inspect", help="summarize a header file")
    i.add_argument("path")
    sub.add_parser("import", help="convert the datasets in data_real/sources/")
    a = ap.parse_args()
    if a.cmd == "fetch-evm":
        print("saved", fetch_evm(a.rpc, a.start, a.end, a.out, a.batch))
    elif a.cmd == "import":
        done = import_sources()
        if not done:
            print(f"nothing found in {SOURCES_DIR} (see README.md, 'Real data')")
    else:
        df = load_headers(a.path)
        info = sidecar(Path(a.path), df)
        dt = np.diff(df["timestamp"])
        print(f"{len(df)} blocks, heights {df['height'].min()}-{df['height'].max()}, "
              f"median interval {float(np.median(dt)):.1f}s (target {info['target_interval']}s), "
              f"{df['miner'].nunique()} miners (identity used: {info['use_miner']}), "
              f"stale blocks: {int(col(df, 'stale').sum()) if col(df, 'stale').notna().all() else 'not given'}, "
              f"arrival times: {bool(df['first_seen'].notna().all())}, "
              f"incidents: {[x['name'] for x in info['incidents']]}")


if __name__ == "__main__":
    _cli()
