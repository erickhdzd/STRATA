"""Training, evaluation, metrics, statistics and experiment stages.

The ``Experiment`` class runs the stages of the study and appends one row
per (stage, task, model, seed, split) to CSV files under ``csv/``.  Finished
runs are skipped when the program is started again, so a long study can be
interrupted and resumed.
"""
from __future__ import annotations

import contextlib
import math
import os
import random
import time
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy import stats as sps

import data as dt
import models as md
import rag
from config import (
    ABLATIONS,
    BOOTSTRAP_SEED,
    CACHE_DIR,
    CLASS_ID,
    CLASSES,
    CLASSICAL_MODELS,
    CSV_DIR,
    GLOBAL_EARLY,
    GLOBAL_FEATURES,
    LOCALIZABLE,
    N_CLASSES,
    NEURAL_BASELINES,
    PROPOSED,
    PROPOSED_RA,
    TASKS,
    VIEWS,
    ZERO_DAY_CLASSES,
    RunConfig,
    feature_indices,
    view_slices,
)
from models import HAS_TORCH

if HAS_TORCH:
    import torch
    import torch.nn.functional as fc

GRAPH_MODELS = {"GCN-GRU", PROPOSED}
WITHHOLDING = ("DS", "SM", "STUB", "MAJ", "FAW")     # attacks that act on the network only now and then
MERGE_SELFISH = np.array([CLASS_ID["SM"] if c == "STUB" else i for i, c in enumerate(CLASSES)], dtype=np.int64)
ALARM_FPR = 0.01          # share of normal validation endpoints allowed above the alarm threshold


def read_frame(path) -> pd.DataFrame:
    """``pandas.read_csv`` that always returns a table (never a chunk reader)."""
    frame = pd.read_csv(path)
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"{path}: expected a table")
    return frame


def scaled(split: dt.Split) -> tuple[np.ndarray, np.ndarray]:
    """Scaled global and per-monitor telemetry of a split (set by ``Scaler.apply``)."""
    if split.Gs is None or split.Xs is None:
        raise ValueError(f"split {split.name!r} has not been scaled")
    return split.Gs, split.Xs


# ==========================================================================
# Metrics
# ==========================================================================
def confusion(y: np.ndarray, pred: np.ndarray, n: int = N_CLASSES) -> np.ndarray:
    return np.bincount(y.astype(np.int64) * n + pred.astype(np.int64), minlength=n * n).reshape(n, n)


def f1_from_cm(cm: np.ndarray) -> np.ndarray:
    tp = np.diag(cm).astype(np.float64)
    den = cm.sum(axis=0) + cm.sum(axis=1)
    return np.divide(2.0 * tp, den, out=np.zeros_like(tp), where=den > 0)


def summary_from_cm(cm: np.ndarray) -> dict[str, float]:
    """Macro-F1 (over classes present), balanced accuracy and multiclass MCC."""
    support = cm.sum(axis=1)
    present = support > 0
    f1 = f1_from_cm(cm)
    rec = np.divide(np.diag(cm), support, out=np.zeros(len(cm)), where=present)
    c, s = float(np.trace(cm)), float(cm.sum())
    pk, tk = cm.sum(axis=0).astype(np.float64), support.astype(np.float64)
    den = math.sqrt(max(s * s - (pk ** 2).sum(), 0.0) * max(s * s - (tk ** 2).sum(), 0.0))
    return {"macro_f1": float(f1[present].mean()) if present.any() else 0.0,
            "bal_acc": float(rec[present].mean()) if present.any() else 0.0,
            "mcc": float((c * s - (pk * tk).sum()) / den) if den > 0 else 0.0}


def ece_score(prob: np.ndarray, y: np.ndarray, bins: int = 15) -> tuple[float, np.ndarray]:
    """Expected calibration error and the reliability table [bins, 3] (conf, acc, share)."""
    conf, pred = prob.max(axis=1), prob.argmax(axis=1)
    edges = np.linspace(0.0, 1.0, bins + 1)
    which = np.clip(np.digitize(conf, edges[1:-1]), 0, bins - 1)
    table = np.zeros((bins, 3))
    for b in range(bins):
        m = which == b
        if m.any():
            table[b] = float(np.mean(conf[m])), float(np.mean(pred[m] == y[m])), float(np.mean(m))
    return float((np.abs(table[:, 0] - table[:, 1]) * table[:, 2]).sum()), table


def compute_metrics(y: np.ndarray, prob: np.ndarray) -> dict[str, float]:
    """Endpoint-level metrics of one model on one split."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    pred = prob.argmax(axis=1)
    cm: NDArray[np.int64] = confusion(y, pred)
    out = summary_from_cm(cm)
    f1 = f1_from_cm(cm)
    for c, name in enumerate(CLASSES):
        out[f"f1_{name}"] = float(f1[c]) if np.sum(cm[c]) > 0 else float("nan")
    roc, ap = [], []
    for c in range(N_CLASSES):
        pos = y == c
        if pos.any() and not pos.all():
            roc.append(roc_auc_score(pos, prob[:, c]))
            ap.append(average_precision_score(pos, prob[:, c]))
    out["roc_auc"] = float(np.mean(roc)) if roc else float("nan")
    out["pr_auc"] = float(np.mean(ap)) if ap else float("nan")
    # attack versus normal
    ya, pa = y != 0, pred != 0
    tp, fp, fn, tn = (ya & pa).sum(), (~ya & pa).sum(), (ya & ~pa).sum(), (~ya & ~pa).sum()
    out["bin_f1"] = float(2 * tp / max(1, 2 * tp + fp + fn))
    out["bin_recall"] = float(tp / max(1, tp + fn))
    out["bin_fpr"] = float(fp / max(1, fp + tn))
    # layer (family) level
    out["family_f1"] = summary_from_cm(confusion(dt.family_of(y), dt.family_of(pred), 5))["macro_f1"]
    out["ece"] = ece_score(prob, y)[0]
    # stubborn mining generalizes selfish mining: the same evaluation with both as one class
    merged: NDArray[np.int64] = confusion(MERGE_SELFISH[y], MERGE_SELFISH[pred])
    sm = CLASS_ID["SM"]
    out["merged_macro_f1"] = summary_from_cm(merged)["macro_f1"]
    out["f1_SM_STUB"] = float(f1_from_cm(merged)[sm]) if np.sum(merged[sm]) > 0 else float("nan")
    return out


def attack_score(prob: np.ndarray) -> np.ndarray:
    """Probability that an endpoint is under any attack."""
    return 1.0 - prob[:, 0].astype(np.float64)


def alarm_threshold(prob_val: np.ndarray, y_val: np.ndarray, target_fpr: float = ALARM_FPR) -> float:
    """Attack-score threshold that lets ``target_fpr`` of the normal validation endpoints through."""
    quiet = np.sort(attack_score(prob_val)[y_val == 0])
    if len(quiet) == 0:
        raise ValueError("Alarm calibration requires normal validation endpoints")
    allowed = int(np.floor(target_fpr * len(quiet)))
    if allowed >= len(quiet):
        return float(quiet[0])
    # Strictly above the last excluded score, including ties.
    return float(np.nextafter(np.float64(quiet[len(quiet) - allowed - 1]), np.inf))


def exposure_metrics(split: dt.Split, pred: np.ndarray) -> dict[str, float]:
    """Quality on the windows in which the adversary has acted on the network.

    ``obs_macro_f1`` leaves out the attack endpoints whose window holds no adversarial action (no
    block has been released yet).  Such windows are not invisible: a withholding adversary takes its
    hash power off the public chain, so the public block rate drops; the signal is only weaker.  The
    two recalls say how often an attack endpoint is classified as some attack, with and without an
    adversarial action in its window."""
    y, exposed = split.ep_y, split.ep_exposed
    attack = y != 0
    seen, hidden = attack & exposed, attack & ~exposed
    flagged = pred != 0
    out = {"obs_macro_f1": summary_from_cm(confusion(y[exposed], pred[exposed]))["macro_f1"],
           "exposed_share": float(seen.sum() / max(1, attack.sum())),
           "exposed_recall": float(flagged[seen].mean()) if seen.any() else float("nan"),
           "hidden_recall": float(flagged[hidden].mean()) if hidden.any() else float("nan")}
    for name in WITHHOLDING:                      # per class: how many windows show the attack, and recall on them
        own = y == CLASS_ID[name]
        shown = own & exposed
        out[f"exposed_share_{name}"] = float(shown.sum() / max(1, own.sum())) if own.any() else float("nan")
        out[f"recall_{name}"] = float((pred[own] == CLASS_ID[name]).mean()) if own.any() else float("nan")
        out[f"recall_exposed_{name}"] = float((pred[shown] == CLASS_ID[name]).mean()) if shown.any() else float("nan")
    return out


def calibrated_metrics(split: dt.Split, prob: np.ndarray, threshold: float) -> dict[str, float]:
    """Alarms at a threshold fixed on validation (``ALARM_FPR`` of the normal endpoints)."""
    y = split.ep_y
    hot = attack_score(prob) >= threshold
    attack, seen = y != 0, (y != 0) & split.ep_exposed
    sc = scenario_metrics(split, prob.argmax(axis=1), hot=hot)
    extra = operational_details(split, hot)
    return {**extra, "cal_threshold": float(threshold),
            "cal_recall": float(hot[attack].mean()) if attack.any() else float("nan"),
            "cal_recall_exposed": float(hot[seen].mean()) if seen.any() else float("nan"),
            "cal_fpr": float(hot[~attack].mean()) if (~attack).any() else float("nan"),
            "cal_det_rate": sc["det_rate"], "cal_delay_median": sc["delay_median"],
            "cal_far_scenario": sc["far_scenario"], "cal_fa_per_1k": sc["fa_per_1k"]}


def alarm_rule(fired: np.ndarray, k: int = 2, n: int = 3) -> np.ndarray:
    """An alarm at every endpoint where at least ``k`` of the last ``n`` endpoints fired."""
    run = np.convolve(fired.astype(np.int64), np.ones(n, dtype=np.int64))[: len(fired)]
    return run >= min(k, n)


def operational_details(split: dt.Split, hot: np.ndarray) -> dict[str, float]:
    """All attack scenarios in denominator, and pre-onset nuisance alarms.

    Reorganization proxy is a visible blocks_removed event, NOT proof of financial harm.
    """
    delays, pre, before, eligible, before_success = [], [], [], [], []
    removed = GLOBAL_FEATURES.index("blocks_removed")
    for s, idx in _by_simulation(split):
        if split.sim_cls[s] == 0:
            continue
        e = split.ep_end[idx]
        onset = split.onset[s]
        alarm = alarm_rule(hot[idx])
        pre.append(bool(np.any(alarm & (e < onset))))
        active = alarm & (split.ep_y[idx] != 0) & (e >= onset)
        first = int(e[active][0]) if active.any() else np.inf
        delays.append(first - onset)
        if split.meta[s]["cls"] == "DS" and "agent_first_success_interval" in split.meta[s]:
            success = split.meta[s]["agent_first_success_interval"]
            before_success.append(first + 1 < success)
        events = np.flatnonzero((split.G[s, :, removed] > 0) & (split.y[s] > 0))
        if len(events):
            eligible.append(s)
            before.append(first < events[0])
    d = np.asarray(delays)
    result = {"cal_pre_onset_far": float(np.mean(pre)) if pre else float("nan"),
              "cal_before_reorg_proxy": float(np.mean(before)) if before else float("nan"),
              "cal_reorg_proxy_n": len(eligible),
              "cal_ds_before_success": float(np.mean(before_success)) if before_success else float("nan"),
              "cal_ds_success_n": len(before_success)}
    for horizon in (4, 8, 12, 16, 24, 32, 48, 64, 96, 128):
        result[f"cal_detect_by_{horizon}"] = float(np.mean(d <= horizon)) if len(d) else float("nan")
    return result


def _by_simulation(split: dt.Split) -> list[tuple[int, np.ndarray]]:
    """Endpoint indices of every simulation, in time order."""
    order = np.lexsort((split.ep_end, split.ep_sim))
    sims, starts = np.unique(split.ep_sim[order], return_index=True)
    bounds = list(starts) + [len(order)]
    return [(int(s), order[bounds[j]:bounds[j + 1]]) for j, s in enumerate(sims)]


def scenario_outcomes(split: dt.Split, hot: np.ndarray, k: int = 2, n: int = 3) -> np.ndarray:
    """Outcome of every simulation: [detected, delay, alarmed] (NaN where it does not apply).

    Attack simulations get ``detected`` (an alarm at or after the onset, on an attack endpoint) and,
    when detected, ``delay`` in target intervals.  Normal simulations get ``alarmed`` (any alarm).
    These rows are what the simulation bootstrap of the operating point resamples."""
    out = np.full((split.n_sims, 3), np.nan)
    sim_cls, onset = split.sim_cls, split.onset
    for s, idx in _by_simulation(split):
        alarm = alarm_rule(hot[idx], k, n)
        if sim_cls[s] == 0:
            out[s, 2] = float(alarm.any())
            continue
        after = alarm & (split.ep_end[idx] >= onset[s]) & (split.ep_y[idx] != 0)
        out[s, 0] = float(after.any())
        if after.any():
            out[s, 1] = float(split.ep_end[idx][int(np.flatnonzero(after)[0])] - onset[s])
    return out


def scenario_metrics(split: dt.Split, pred: np.ndarray, k: int = 2, n: int = 3,
                     hot: np.ndarray | None = None) -> dict[str, float]:
    """Scenario-level view: an alarm is raised when at least ``k`` of the last
    ``n`` endpoints of a simulation are classified as an attack.

    det_rate      attack simulations with an alarm at or after the onset
    det_typed     ... whose first alarm names the right attack
    delay_*       target intervals between onset and first alarm (detected ones)
    far_scenario  normal simulations with at least one alarm
    fa_per_1k     alarms per 1000 endpoints of normal simulations
    fa_per_1k_all alarms per 1000 normal endpoints of every simulation; it also counts the
                  endpoints just after an attack, whose window still contains the attack

    ``hot`` replaces "classified as an attack" by another per-endpoint decision
    (for example a calibrated threshold on the attack score).
    """
    flagged = (pred != 0) if hot is None else hot
    sim_cls, onset = split.sim_cls, split.onset
    det, typed, delays, far = [], [], [], []
    fa = n_norm = fa_quiet = n_quiet = 0
    for s, idx in _by_simulation(split):
        p, e, yy = pred[idx], split.ep_end[idx], split.ep_y[idx]
        alarm = alarm_rule(flagged[idx], k, n)
        fa += int((alarm & (yy == 0)).sum())
        n_norm += int((yy == 0).sum())
        if sim_cls[s] == 0:
            far.append(bool(alarm.any()))
            fa_quiet += int(alarm.sum())
            n_quiet += len(idx)
            continue
        after = alarm & (e >= onset[s]) & (yy != 0)
        det.append(bool(after.any()))
        if after.any():
            first = int(np.flatnonzero(after)[0])
            delays.append(float(e[first] - onset[s]))
            typed.append(bool(p[first] == sim_cls[s]))
        else:
            typed.append(False)
    return {"det_rate": float(np.mean(det)) if det else float("nan"),
            "det_typed": float(np.mean(typed)) if typed else float("nan"),
            "delay_median": float(np.median(delays)) if delays else float("nan"),
            "delay_mean": float(np.mean(delays)) if delays else float("nan"),
            "far_scenario": float(np.mean(far)) if far else float("nan"),
            "fa_per_1k": 1000.0 * fa_quiet / n_quiet if n_quiet else float("nan"),
            "fa_per_1k_all": 1000.0 * fa / max(1, n_norm)}


def localization_metrics(split: dt.Split, score: np.ndarray) -> dict[str, float]:
    """Does the per-monitor score rank the affected monitors first?

    Evaluated on attack endpoints of localizable attacks that have at least
    one affected monitor.  ``score`` is [endpoints, monitors]."""
    from sklearn.metrics import average_precision_score

    truth = split.node_y[split.ep_sim, split.ep_end].astype(bool)
    mask = split.mask[split.ep_sim]
    loc_ids = [CLASS_ID[c] for c in LOCALIZABLE]
    rows = np.flatnonzero(np.isin(split.ep_y, loc_ids) & truth.any(axis=1))
    if len(rows) == 0:
        return {"loc_hit1": float("nan"), "loc_ap": float("nan"), "loc_n": 0, "loc_coverage": 0.0 if np.isin(split.ep_y, loc_ids).any() else float("nan"), "loc_hit1_all": 0.0 if np.isin(split.ep_y, loc_ids).any() else float("nan")}
    s = np.where(mask[rows], score[rows], -np.inf)
    hit = truth[rows, s.argmax(axis=1)].mean()
    ap = [average_precision_score(truth[r][mask[r]], score[r][mask[r]]) for r in rows[:: max(1, len(rows) // 2000)]]
    coverage = len(rows) / int(np.isin(split.ep_y, loc_ids).sum())
    return {"loc_hit1": float(hit), "loc_ap": float(np.mean(ap)), "loc_n": len(rows),
            "loc_coverage": coverage, "loc_hit1_all": float(hit * coverage)}


def heuristic_node_score(split: dt.Split) -> np.ndarray:
    """Baseline locator: scaled height deficit plus not-on-modal-tip flag."""
    x = scaled(split)[1][split.ep_sim, split.ep_end]     # [n, M, Fn]
    return x[:, :, 0] - x[:, :, 2]


# ==========================================================================
# Statistics
# ==========================================================================
def holm(p: np.ndarray) -> np.ndarray:
    """Holm step-down adjusted p-values."""
    p = np.asarray(p, dtype=np.float64)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a), np.asarray(b)
    return float((np.sign(a[:, None] - b[None, :])).mean())


# Critical values of the studentized range / sqrt(2) for the Nemenyi test (alpha = 0.05)
_NEMENYI_Q = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102,
              10: 3.164, 11: 3.219, 12: 3.268, 13: 3.313, 14: 3.354, 15: 3.391, 16: 3.426}


def compare_models(table: pd.DataFrame, reference: str) -> tuple[pd.DataFrame, dict]:
    """Paired comparison across seeds.

    ``table`` has one row per seed and one column per model.  Returns the
    pairwise table (reference versus each model: mean difference, Wilcoxon
    signed-rank p-value, Holm-adjusted p-value, Cliff's delta) and a summary
    with the Friedman test, mean ranks and the Nemenyi critical difference."""
    table = table.dropna(axis=1, how="any")
    models = list(table.columns)
    n, k = table.shape
    ranks = table.rank(axis=1, ascending=False).mean(axis=0)
    info: dict = {"n_seeds": int(n), "n_models": int(k), "mean_rank": ranks.to_dict()}
    if k >= 3 and n >= 2 and float(table.to_numpy().std()) > 0:
        fr = sps.friedmanchisquare(*[table[m].to_numpy() for m in models])
        info.update(friedman_chi2=float(fr.statistic), friedman_p=float(fr.pvalue))
    if k in _NEMENYI_Q:
        info["nemenyi_cd"] = float(_NEMENYI_Q[k] * math.sqrt(k * (k + 1) / (6.0 * n)))
    rows = []
    if reference in models:
        ref = table[reference].to_numpy()
        for m in models:
            if m == reference:
                continue
            diff = ref - table[m].to_numpy()
            if n >= 2 and np.any(diff != 0):
                p = float(sps.wilcoxon(ref, table[m].to_numpy(), zero_method="wilcox").pvalue)
            else:
                p = 1.0
            rows.append({"reference": reference, "model": m, "mean_ref": float(ref.mean()),
                         "mean_model": float(table[m].mean()), "mean_diff": float(diff.mean()),
                         "wins": int((diff > 0).sum()), "n": int(n), "p_wilcoxon": p,
                         "cliffs_delta": cliffs_delta(ref, table[m].to_numpy())})
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = holm(out["p_wilcoxon"].to_numpy())
        out["significant"] = out["p_holm"] < 0.05
    return out, info


def bootstrap_ci(preds: np.ndarray, split: dt.Split, reps: int, seed: int = BOOTSTRAP_SEED, return_draws: bool = False) -> dict:
    """Simulation-cluster bootstrap of the seed-averaged metrics.

    Whole simulations are resampled within each scenario class, so the
    overlapping endpoints of a simulation are never treated as independent.
    ``preds`` is [seeds, endpoints]."""
    rng = np.random.default_rng(seed)
    n_sims = split.n_sims
    sim_cls = split.sim_cls
    cms = np.zeros((len(preds), n_sims, N_CLASSES * N_CLASSES))
    for s, p in enumerate(preds):
        np.add.at(cms[s], (split.ep_sim, split.ep_y * N_CLASSES + p.astype(np.int64)), 1.0)
    weights = np.zeros((reps, n_sims))
    for c in np.unique(sim_cls):
        members = np.flatnonzero(sim_cls == c)
        draw = rng.integers(0, len(members), size=(reps, len(members)))
        np.add.at(weights, (np.repeat(np.arange(reps), len(members)), members[draw].ravel()), 1.0)
    macro = np.zeros((reps, len(preds)))
    per_cls = np.zeros((reps, len(preds), N_CLASSES))
    for s in range(len(preds)):
        cm = (weights @ cms[s]).reshape(reps, N_CLASSES, N_CLASSES)
        tp = np.einsum("rii->ri", cm)
        den = cm.sum(axis=1) + cm.sum(axis=2)
        f1 = np.divide(2.0 * tp, den, out=np.zeros_like(tp), where=den > 0)
        per_cls[:, s] = f1
        macro[:, s] = f1.mean(axis=1)
    m = macro.mean(axis=1)
    pc = per_cls.mean(axis=1)
    out: dict[str, float | np.ndarray] = {
           "macro_f1": float(m.mean()), "macro_f1_lo": float(np.percentile(m, 2.5)),
           "macro_f1_hi": float(np.percentile(m, 97.5))}
    if return_draws:
        out["draws"] = m
    for c, name in enumerate(CLASSES):
        out[f"f1_{name}_lo"] = float(np.percentile(pc[:, c], 2.5))
        out[f"f1_{name}_hi"] = float(np.percentile(pc[:, c], 97.5))
    return out


# ==========================================================================
# PyTorch helpers
# ==========================================================================
def pick_device(name: str = "auto") -> torch.device | None:
    if not HAS_TORCH:
        return None
    if name == "auto":
        if torch.cuda.is_available():
            name = "cuda"
        elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            name = "mps"
        else:
            name = "cpu"
    return torch.device(name)


def configure_torch() -> None:
    """Deterministic settings (the cuBLAS variable is set in ``main.py``)."""
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    with contextlib.suppress(Exception):
        torch.use_deterministic_algorithms(True, warn_only=True)
    with contextlib.suppress(Exception):
        torch.set_float32_matmul_precision("high")


def compiled(model: torch.nn.Module) -> torch.nn.Module:
    """``torch.compile`` of a model, or the model itself when compilation is not available."""
    with contextlib.suppress(Exception):
        faster = torch.compile(model)
        if isinstance(faster, torch.nn.Module):
            return faster
    return model


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    if HAS_TORCH:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


class TensorSplit:
    """A split living on the training device; windows are gathered on the fly."""

    def __init__(self, split: dt.Split, device):
        self.name = split.name
        gs, xs = scaled(split)
        self.G = torch.from_numpy(gs).to(device)
        self.X = torch.from_numpy(xs).to(device)
        self.adj = torch.from_numpy(split.adj.astype(np.float32)).to(device)
        self.mask = torch.from_numpy(split.mask.astype(bool)).to(device)
        self.node_y = torch.from_numpy(split.node_y.astype(np.float32)).to(device)
        self.sim = torch.from_numpy(split.ep_sim.astype(np.int64)).to(device)
        self.end = torch.from_numpy(split.ep_end.astype(np.int64)).to(device)
        self.y = torch.from_numpy(split.ep_y.astype(np.int64)).to(device)
        self.n = len(split.ep_y)

    def batch(self, idx, g_cols, v_cols, offsets, nodes: bool):
        sim, end = self.sim[idx], self.end[idx]
        t_idx = end.unsqueeze(1) + offsets.unsqueeze(0)                    # [B, W]
        g = self.G[sim.unsqueeze(1), t_idx].index_select(2, g_cols)        # [B, W, Fg]
        if not nodes:
            return g, None, None, None
        x = self.X[sim.unsqueeze(1), t_idx].index_select(3, v_cols)        # [B, W, M, Fn]
        return g, x, self.adj[sim], self.mask[sim]


def _amp(device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def supcon_loss(z, y, temperature: float = 0.1):
    """Supervised contrastive loss (Khosla et al., 2020) on unit vectors."""
    sim = (z @ z.t()) / temperature
    eye = torch.eye(len(y), dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(eye, -1e9)
    pos = (y.unsqueeze(0) == y.unsqueeze(1)) & ~eye
    logp = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    n_pos = pos.sum(dim=1)
    valid = n_pos > 0
    if not bool(valid.any()):
        return z.sum() * 0.0
    per = -torch.where(pos, logp, torch.zeros_like(logp)).sum(dim=1)
    return (per[valid] / n_pos[valid].to(per.dtype)).mean()


def class_weights(y: np.ndarray, device):
    """Square-root inverse-frequency weights, mean one over the classes present."""
    cnt = np.bincount(y, minlength=N_CLASSES).astype(np.float64)
    w = np.zeros(N_CLASSES)
    w[cnt > 0] = np.sqrt(cnt.sum() / (N_CLASSES * cnt[cnt > 0]))
    w[cnt > 0] /= w[cnt > 0].mean()
    return torch.tensor(w, dtype=torch.float32, device=device)


def train_neural(model, name: str, tr: TensorSplit, va: TensorSplit, y_val: np.ndarray, cfg, seed: int,
                 device, g_cols, v_cols, amp: bool, supcon_w: float = 0.0, node_w: float = 0.0) -> dict:
    """AdamW + cosine schedule with warm-up, early stopping on validation Macro-F1."""
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    total = max(1, math.ceil(tr.n / cfg.batch_size) * cfg.epochs)
    warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, s / total))))
    use_amp = bool(amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=True) if use_amp else None
    offsets = torch.arange(-cfg.window + 1, 1, device=device)
    cw = class_weights(tr.y.cpu().numpy(), device)
    pos_w = torch.tensor(4.0, device=device)
    gen = torch.Generator()
    gen.manual_seed(seed)
    nodes = name in GRAPH_MODELS
    best, best_state, bad, epochs_run = -1.0, None, 0, 0
    t0 = time.time()
    for _ in range(cfg.epochs):
        epochs_run += 1
        model.train()
        perm = torch.randperm(tr.n, generator=gen).to(device)
        for a in range(0, tr.n, cfg.batch_size):
            idx = perm[a:a + cfg.batch_size]
            g, x, adj, mask = tr.batch(idx, g_cols, v_cols, offsets, nodes)
            y = tr.y[idx]
            with _amp(device, use_amp):
                out = md.forward(model, g, x, adj, mask)
            loss = fc.cross_entropy(out["logits"].float(), y, weight=cw, label_smoothing=cfg.label_smoothing)
            if supcon_w > 0 and "z" in out:
                loss = loss + supcon_w * supcon_loss(out["z"].float(), y)
            if node_w > 0 and out.get("node_logits") is not None:
                target = tr.node_y[tr.sim[idx], tr.end[idx]]
                loss = loss + node_w * fc.binary_cross_entropy_with_logits(
                    out["node_logits"].float()[mask], target[mask], pos_weight=pos_w)
            opt.zero_grad(set_to_none=True)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()
        f1 = rag.macro_f1(y_val, predict_neural(model, name, va, cfg, device, g_cols, v_cols, amp)["prob"].argmax(1))
        if f1 > best + 1e-4:
            best, bad = f1, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return {"train_s": time.time() - t0, "epochs": epochs_run, "val_f1": best}


def predict_neural(model, name: str, td: TensorSplit, cfg, device, g_cols, v_cols, amp: bool) -> dict:
    """Class probabilities, unit embeddings and optional node scores / gates."""
    model.eval()
    offsets = torch.arange(-cfg.window + 1, 1, device=device)
    nodes = name in GRAPH_MODELS
    keys: dict[str, list] = {"prob": [], "emb": [], "node": [], "gate": []}
    bs = 4 * cfg.batch_size
    with torch.no_grad():
        for a in range(0, td.n, bs):
            idx = torch.arange(a, min(a + bs, td.n), device=device)
            g, x, adj, mask = td.batch(idx, g_cols, v_cols, offsets, nodes)
            with _amp(device, amp):
                out = md.forward(model, g, x, adj, mask)
            keys["prob"].append(torch.softmax(out["logits"].float(), dim=-1).cpu())
            keys["emb"].append(fc.normalize(out["emb"].float(), dim=-1).cpu())
            if out.get("node_logits") is not None:
                keys["node"].append(torch.sigmoid(out["node_logits"].float()).cpu())
            if out.get("gate") is not None:
                keys["gate"].append(out["gate"].float().cpu())
    return {k: torch.cat(v).numpy() for k, v in keys.items() if v}


# ==========================================================================
# Experiment
# ==========================================================================
def _safe(name: str) -> str:
    return name.replace("/", "-").replace(" ", "_").replace("+", "p")


class Experiment:
    def __init__(self, rc: RunConfig, splits: dict[str, dt.Split], scaler: dt.Scaler, log=print):
        self.rc, self.cfg, self.log = rc, rc.profile, log
        self.splits, self.scaler = splits, scaler
        self.eval_names = [n for n in splits if n not in ("train", "val")]
        self.device = pick_device(rc.device)
        if HAS_TORCH:
            configure_torch()
        self._td: dict[str, TensorSplit] = {}
        self.kb = rag.KnowledgeBase()
        self.pred_dir = CACHE_DIR / f"preds_{self.cfg.name}"
        self.pred_dir.mkdir(parents=True, exist_ok=True)
        self.rows: dict[str, list[dict]] = {}
        self._feat_cache: dict[tuple, np.ndarray] = {}

    # ------------------------------------------------------------ bookkeeping
    def _path(self, stage: str):
        return CSV_DIR / f"results_{stage}_{self.cfg.name}.csv"

    def _load(self, stage: str) -> None:
        if stage in self.rows:
            return
        p = self._path(stage)
        self.rows[stage] = [] if (self.rc.force or not p.exists()) else read_frame(p).to_dict("records")

    def _done(self, stage: str, task: str, model: str, seed: int, n_splits: int | None = None) -> bool:
        need = len(self.eval_names) if n_splits is None else n_splits
        hit = sum(1 for r in self.rows[stage]
                  if r["task"] == task and r["model"] == model and int(r["seed"]) == seed)
        return hit >= need

    def _flush(self, stage: str) -> None:
        pd.DataFrame(self.rows[stage]).to_csv(self._path(stage), index=False)

    def training_device(self) -> torch.device:
        """The device of the neural stages (they cannot run without PyTorch)."""
        if self.device is None:
            raise RuntimeError("neural models need PyTorch")
        return self.device

    def td(self, name: str) -> TensorSplit:
        if name not in self._td:
            self._td[name] = TensorSplit(self.splits[name], self.device)
        return self._td[name]

    def _record(self, stage: str, task: str, model: str, seed: int, split: dt.Split, prob: np.ndarray,
                extra: dict | None = None, threshold: float | None = None) -> dict:
        pred = prob.argmax(axis=1).astype(np.int8)
        row: dict[str, Any] = {"stage": stage, "task": task, "model": model, "seed": seed, "split": split.name,
                               "n": len(pred)}
        row.update(compute_metrics(split.ep_y, prob))
        row.update(scenario_metrics(split, pred))
        row.update(exposure_metrics(split, pred))
        if threshold is not None:
            row.update(calibrated_metrics(split, prob, threshold))
            np.save(self.pred_dir / f"{stage}__{task}__{_safe(model)}__{seed}__{split.name}__outcomes.npy",
                    scenario_outcomes(split, attack_score(prob) >= threshold))
        row.update(extra or {})
        self.rows[stage].append(row)
        np.save(self.pred_dir / f"{stage}__{task}__{_safe(model)}__{seed}__{split.name}.npy", pred)
        if threshold is not None:
            np.save(self.pred_dir / f"{stage}__{task}__{_safe(model)}__{seed}__{split.name}__score.npy", attack_score(prob))
        if split.name == "test":
            np.save(self.pred_dir / f"{stage}__{task}__{_safe(model)}__{seed}__reliability.npy",
                    ece_score(prob, split.ep_y)[1])
        return row

    # ------------------------------------------------------------ classical
    def _features(self, split: str, task: str, kind: str, drop: tuple = ()) -> np.ndarray:
        key = (split, task, kind, drop)
        if key not in self._feat_cache:
            g_idx, _ = feature_indices(task, drop)
            s = self.splits[split]
            self._feat_cache[key] = (dt.window_stats(s, g_idx, self.cfg.window) if kind == "window"
                                     else dt.endpoint_matrix(s, g_idx))
        return self._feat_cache[key]

    def run_classical(self, stage: str, task: str, name: str) -> None:
        kind = "window" if name == "HGB-win" else "endpoint"
        seeds = self.cfg.seeds()
        if all(self._done(stage, task, name, s) for s in seeds):
            return
        est0, deterministic = md.build_classical(name, 0, self.cfg)
        ytr = self.splits["train"].ep_y
        fitted: dict[str, tuple[np.ndarray, float]] = {}
        train_s, threshold = 0.0, 0.5
        y_val = self.splits["val"].ep_y
        for seed in seeds:
            if self._done(stage, task, name, seed):
                continue
            if not fitted or not deterministic:
                est = est0 if deterministic else md.build_classical(name, seed, self.cfg)[0]
                t0 = time.time()
                est.fit(self._features("train", task, kind), ytr)
                train_s = time.time() - t0
                threshold = alarm_threshold(md.predict_proba_full(est, self._features("val", task, kind)), y_val)
                fitted = {}
                for sp in self.eval_names:
                    t1 = time.time()
                    prob = md.predict_proba_full(est, self._features(sp, task, kind))
                    fitted[sp] = (prob, 1e6 * (time.time() - t1) / max(1, len(prob)))
            for sp in self.eval_names:
                prob, infer = fitted[sp]
                self._record(stage, task, name, seed, self.splits[sp], prob,
                             {"train_s": train_s, "infer_ms_per_1k": infer, "params": float("nan"),
                              "deterministic": deterministic}, threshold)
            self._flush(stage)
        self._feat_cache = {k: v for k, v in self._feat_cache.items() if k[0] != "train" or k[2] != "window"}
        self.log(f"[{stage}] {task:7s} {name:12s} done")

    # --------------------------------------------------------------- neural
    def _fit(self, task: str, name: str, seed: int, train: str | dt.Split = "train",
             val: str | dt.Split = "val", **kw):
        """Train one neural model and return it with its prediction function."""
        cfg, dev = self.cfg, self.training_device()
        g_idx, v_idx = feature_indices(task)
        seed_everything(seed)
        build_kw = {k: v for k, v in kw.items() if k in ("use_graph", "use_adj", "use_gate", "node_head")}
        model = md.build_neural(name, len(g_idx), len(v_idx), cfg, g_idx=g_idx, **build_kw)
        if self.rc.compile:
            model = compiled(model)
        g_cols = torch.tensor(g_idx, dtype=torch.long, device=dev)
        v_cols = torch.tensor(v_idx, dtype=torch.long, device=dev)
        tr = self.td(train) if isinstance(train, str) else TensorSplit(train, dev)
        va_split = self.splits[val] if isinstance(val, str) else val
        va = self.td(val) if isinstance(val, str) else TensorSplit(val, dev)
        is_strata = name == PROPOSED
        info = train_neural(model, name, tr, va, va_split.ep_y, cfg, seed, dev, g_cols, v_cols, self.rc.amp,
                            supcon_w=kw.get("supcon", cfg.supcon_weight) if is_strata else 0.0,
                            node_w=cfg.node_weight if is_strata and kw.get("node_head", True) else 0.0)
        info["params"] = md.count_parameters(model)

        def predict(split: str | dt.Split) -> dict:
            td = self.td(split) if isinstance(split, str) else TensorSplit(split, dev)
            return predict_neural(model, name, td, cfg, dev, g_cols, v_cols, self.rc.amp)

        return model, predict, info

    def run_neural(self, stage: str, task: str, name: str, seed: int, label: str | None = None,
                   retrieval: bool = False, **kw) -> None:
        """Train, evaluate on every split and, for STRATA, add the retrieval step."""
        label = label or name
        tag_ra = PROPOSED_RA if label == PROPOSED else label      # name of the retrieval-augmented rows
        if self._done(stage, task, tag_ra if retrieval else label, seed):
            return
        t_run = time.time()
        model, predict, info = self._fit(task, name, seed, **kw)
        checkpoint_dir = self.pred_dir / "checkpoints"
        checkpoint_dir.mkdir(exist_ok=True)
        torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "task": task, "architecture": name, "label": label, "seed": seed, "options": kw},
                   checkpoint_dir / f"{stage}__{task}__{_safe(label)}__{seed}.pt")
        val = predict("val")
        threshold = alarm_threshold(val["prob"], self.splits["val"].ep_y)
        outs = {}
        for sp in self.eval_names:
            t1 = time.time()
            outs[sp] = predict(sp)
            info_sp = dict(info, infer_ms_per_1k=1e6 * (time.time() - t1) / max(1, self.splits[sp].ep_y.size))
            outs[sp]["infer_ms_per_1k"] = info_sp["infer_ms_per_1k"]
            if outs[sp].get("node") is not None:
                info_sp.update(localization_metrics(self.splits[sp], outs[sp]["node"]))
            if not retrieval or label == PROPOSED:
                self._record(stage, task, label, seed, self.splits[sp], outs[sp]["prob"], info_sp, threshold)
        if retrieval:
            self._retrieval(stage, task, tag_ra, seed, predict, outs, info, val)
        if stage == "main" and name == PROPOSED and outs["test"].get("gate") is not None:
            self._save_gate(task, seed, outs["test"]["gate"])
        self._flush(stage)
        self.log(f"[{stage}] {task:7s} {label:14s} seed {seed:5d}  val F1 {info['val_f1']:.3f}  "
                 f"{info['epochs']} epochs  {time.time() - t_run:.0f}s")

    def _retrieval(self, stage, task, label, seed, predict, outs, info, val) -> None:
        """Retrieval-augmented prediction: memory = training windows."""
        tr = self.splits["train"]
        y_val = self.splits["val"].ep_y
        mem = rag.Memory.build(predict("train")["emb"], tr.ep_y, self.cfg.memory_cap, seed)
        vs, vi = mem.topk(val["emb"], 32, self.device)
        best = rag.tune_interpolation(val["prob"], mem, vs, vi, y_val)
        threshold = alarm_threshold(rag.augment(val["prob"], mem, vs, vi, best), y_val)
        for sp in self.eval_names:
            t0 = time.perf_counter()
            s, i = mem.topk(outs[sp]["emb"], 32, self.device)
            prob = rag.augment(outs[sp]["prob"], mem, s, i, best)
            retrieval_ms = 1e6 * (time.perf_counter() - t0) / max(1, len(prob))
            extra = dict(info, knn_k=best["k"], knn_tau=best["tau"], knn_lambda=best["lam"],
                         retrieval_ms_per_1k=retrieval_ms, memory_entries=len(mem.y),
                         memory_bytes=sum(a.nbytes for a in (mem.emb, mem.y, mem.w, mem.src)),
                         infer_ms_per_1k=outs[sp]["infer_ms_per_1k"] + retrieval_ms)
            if outs[sp].get("node") is not None:
                extra.update(localization_metrics(self.splits[sp], outs[sp]["node"]))
            self._record(stage, task, label, seed, self.splits[sp], prob, extra, threshold)
            if sp == "test" and stage == "main":
                self._attribution(task, seed, mem, s, i)

    def _save_gate(self, task: str, seed: int, gate: np.ndarray) -> None:
        """Mean weight of every telemetry view per true class (interpretability)."""
        y = self.splits["test"].ep_y
        g_idx, _ = feature_indices(task)
        names = [v for v, s in zip(VIEWS, view_slices(g_idx)) if s]
        rows = [{"task": task, "seed": seed, "cls": CLASSES[c], **{n: float(gate[y == c, j].mean())
                 for j, n in enumerate(names)}} for c in range(N_CLASSES) if (y == c).any()]
        p = CSV_DIR / f"view_gate_{self.cfg.name}.csv"
        self._replace_rows(p, task, seed, rows)

    def _replace_rows(self, path, task: str, seed: int, rows: list[dict]) -> None:
        """Write the rows of one (task, seed) to a CSV file, replacing an earlier run of the same pair."""
        frames = [pd.DataFrame(rows)]
        if path.exists() and not self.rc.force:
            old = read_frame(path)
            stale = np.asarray((old["task"] == task) & (old["seed"] == seed), dtype=bool)
            frames.insert(0, old.loc[~stale])
        pd.concat(frames).to_csv(path, index=False)

    # ---------------------------------------------------------- attribution
    def incident_symptoms(self, split: dt.Split, task: str) -> tuple[list[int], list[dict]]:
        """Symptom tags of every attack simulation (mean deviation over its attack endpoints)."""
        ok = np.array([task == "general" or GLOBAL_EARLY[n] for n in GLOBAL_FEATURES])
        sims, tags = [], []
        z_all = self.scaler.raw_z(split.G[split.ep_sim, split.ep_end])
        for s in np.unique(split.ep_sim[split.ep_y != 0]):
            m = (split.ep_sim == s) & (split.ep_y != 0)
            sims.append(int(s))
            tags.append(rag.symptoms(np.mean(z_all[m], axis=0), ok))
        return sims, tags

    def _attribution(self, task: str, seed: int, mem: rag.Memory, sims: np.ndarray, idxs: np.ndarray) -> None:
        """Rank the knowledge-base cards for every test incident: dense votes of
        the nearest stored incidents, sparse symptom matching, and their fusion."""
        split = self.splits["test"]
        inc, tags = self.incident_symptoms(split, task)
        votes = rag.knn_probs(mem, sims, idxs, 16, 0.1)
        truth, dense, sparse, hybrid = [], [], [], []
        for s, tg in zip(inc, tags):
            m = (split.ep_sim == s) & (split.ep_y != 0)
            v = np.mean(votes[m], axis=0)
            d = [CLASSES[c] for c in np.argsort(-v) if c != 0]
            sp = [c for c, _ in self.kb.rank(tg)]
            truth.append(split.meta[s]["cls"])
            dense.append(d)
            sparse.append(sp)
            hybrid.append(rag.fuse_ranks(d, sp))
        rows = []
        for method, ranked in (("dense (memory)", dense), ("sparse (knowledge base)", sparse),
                               ("hybrid (RRF)", hybrid)):
            rows.append({"task": task, "seed": seed, "method": method, "cls": "ALL",
                         **rag.rank_metrics(ranked, truth)})
            for c in CLASSES[1:]:
                sel = [i for i, t in enumerate(truth) if t == c]
                rows.append({"task": task, "seed": seed, "method": method, "cls": c,
                             **rag.rank_metrics([ranked[i] for i in sel], [truth[i] for i in sel])})
        p = CSV_DIR / f"attribution_{self.cfg.name}.csv"
        self._replace_rows(p, task, seed, rows)

    # ---------------------------------------------------------------- stages
    def stage_main(self) -> None:
        """Every model on both tasks with all training seeds."""
        self._load("main")
        for task in TASKS:
            for name in CLASSICAL_MODELS:
                if name in self.rc.models:
                    self.run_classical("main", task, name)
            if not HAS_TORCH:
                continue
            for name in NEURAL_BASELINES:
                if name in self.rc.models:
                    for seed in self.cfg.seeds():
                        self.run_neural("main", task, name, seed)
            if PROPOSED in self.rc.models:
                for seed in self.cfg.seeds():
                    self.run_neural("main", task, PROPOSED, seed, retrieval=True)
        self._heuristic_localizer()
        self._independent_localizer()

    def _heuristic_localizer(self) -> None:
        rows = [{"split": sp, **localization_metrics(self.splits[sp], heuristic_node_score(self.splits[sp]))}
                for sp in self.eval_names]
        pd.DataFrame(rows).to_csv(CSV_DIR / f"localization_heuristic_{self.cfg.name}.csv", index=False)

    def _independent_localizer(self) -> None:
        """Graph-free supervised localizer on per-monitor causal window statistics."""
        from sklearn.ensemble import HistGradientBoostingClassifier
        def features(
            split: dt.Split,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            _, cols = feature_indices("early")
            _, node_telemetry = scaled(split)
            telemetry = node_telemetry[..., cols]

            mask = split.mask[split.ep_sim]
            endpoint_indices, monitor_indices = np.nonzero(mask)

            chunks: list[np.ndarray] = []
            offsets = np.arange(-self.cfg.window + 1, 1)

            for start in range(0, len(endpoint_indices), 4096):
                endpoint_batch = endpoint_indices[start:start + 4096]
                monitor_batch = monitor_indices[start:start + 4096]

                windows = telemetry[
                    split.ep_sim[endpoint_batch, None],
                    split.ep_end[endpoint_batch, None] + offsets,
                    monitor_batch[:, None],
                ]

                chunks.append(
                    np.concatenate(
                        [
                            windows.mean(axis=1),
                            windows.std(axis=1),
                            windows.min(axis=1),
                            windows.max(axis=1),
                            windows[:, -1],
                        ],
                        axis=1,
                    )
                )

            return (
                np.concatenate(chunks),
                endpoint_indices,
                monitor_indices,
            )
        tr = self.splits["train"]
        x, r, n = features(tr)
        y = tr.node_y[tr.ep_sim[r], tr.ep_end[r], n]
        if len(np.unique(y)) < 2:
            self.log("[localizer] no positive training monitors; baseline skipped")
            return
        est = HistGradientBoostingClassifier(max_iter=self.cfg.hgb_iter, random_state=0)
        est.fit(x, y)
        rows = []
        for sp in self.eval_names:
            s = self.splits[sp]
            x, r, n = features(s)
            score = np.zeros((len(s.ep_y), s.mask.shape[1]), dtype=np.float32)
            score[r, n] = est.predict_proba(x)[:, 1]
            rows.append({"split": sp, **localization_metrics(s, score)})
        pd.DataFrame(rows).to_csv(CSV_DIR / f"localization_independent_{self.cfg.name}.csv", index=False)

    def stage_ablation(self) -> None:
        """Components of STRATA (Early task) and telemetry views (HGB-win)."""
        self._load("ablation")
        if HAS_TORCH and PROPOSED in self.rc.models:
            for label, kw in ABLATIONS.items():
                for seed in self.cfg.seeds():
                    self.run_neural("ablation", "early", PROPOSED, seed, label=label, retrieval=True, **kw)
        # drop one telemetry view at a time (deterministic, one fit per view)
        p = CSV_DIR / f"view_ablation_{self.cfg.name}.csv"
        if p.exists() and not self.rc.force:
            return
        rows = []
        test = self.splits["test"]
        for drop in [()] + [(v,) for v in VIEWS]:
            est, _ = md.build_classical("HGB-win", 0, self.cfg)
            est.fit(self._features("train", "early", "window", drop), self.splits["train"].ep_y)
            prob = md.predict_proba_full(est, self._features("test", "early", "window", drop))
            cm = confusion(test.ep_y, prob.argmax(axis=1))
            f1 = f1_from_cm(cm)
            rows.append({"dropped_view": drop[0] if drop else "none", **summary_from_cm(cm),
                         **{f"f1_{c}": float(f1[i]) for i, c in enumerate(CLASSES)}})
            self._feat_cache = {k: v for k, v in self._feat_cache.items() if not k[3]}
            self.log(f"[ablation] view dropped: {rows[-1]['dropped_view']:11s} Macro-F1 {rows[-1]['macro_f1']:.3f}")
        pd.DataFrame(rows).to_csv(p, index=False)

    def stage_zeroday(self) -> None:
        """Leave-one-attack-out: the held-out attack is never seen in training.

        Reports (a) how often it is still flagged as an attack, (b) the AUROC of
        the retrieval novelty score, (c) knowledge-base attribution from text
        alone and (d) recognition after adding a few labeled incidents to the
        memory, without any gradient step.  (b) and (d) are computed for three
        memories: keyed by the embedding, by the embedding joined with raw window
        statistics (columns ending in ``_hybrid``), and both at once, with their
        votes averaged (``_dual``)."""
        p = CSV_DIR / f"zeroday_{self.cfg.name}.csv"
        done = read_frame(p).to_dict("records") if p.exists() and not self.rc.force else []
        test, train, val = self.splits["test"], self.splits["train"], self.splits["val"]
        task = "early"
        _, tags = self.incident_symptoms(test, task)
        inc_cls = [test.meta[s]["cls"] for s in np.unique(test.ep_sim[test.ep_y != 0])]
        g_stats, _ = feature_indices(task)
        from sklearn.metrics import roc_auc_score

        for held in ZERO_DAY_CLASSES:
            c = CLASS_ID[held]
            sel = [i for i, t in enumerate(inc_cls) if t == held]
            kb_m = rag.rank_metrics([[x for x, _ in self.kb.rank(tags[i])] for i in sel], [held] * len(sel))
            if not HAS_TORCH or PROPOSED not in self.rc.models:
                if not any(r["held_out"] == held and r["seed"] == -1 for r in done):
                    done.append({"held_out": held, "seed": -1, "shots": 0, **{f"kb_{k}": v for k, v in kb_m.items()}})
                continue
            tr_keep, va_keep = train.sim_cls != c, val.sim_cls != c
            tr_in, va_in, tr_out = train.subset(tr_keep), val.subset(va_keep), train.subset(~tr_keep)
            for seed in self.cfg.seeds():
                if any(r["held_out"] == held and int(r["seed"]) == seed for r in done):
                    continue
                _, predict, info = self._fit(task, PROPOSED, seed, train=tr_in, val=va_in)
                emb = {"train": predict(tr_in)["emb"], "added": predict(tr_out)["emb"]}
                v, out = predict(va_in), predict("test")
                pred = out["prob"].argmax(axis=1)
                unseen = test.ep_y == c
                vs_normal = unseen | (test.ep_y == 0)
                known = summary_from_cm(confusion(test.ep_y[~unseen], pred[~unseen]))["macro_f1"]
                base: dict[str, Any] = {"held_out": held, "seed": seed, "val_f1": info["val_f1"],
                                        "unseen_flagged": float((pred[unseen] != 0).mean()), "known_macro_f1": known,
                                        **{f"kb_{k}": val_ for k, val_ in kb_m.items()}}
                att_out = tr_out.ep_y == c
                sims_out = np.unique(tr_out.ep_sim[att_out])
                # Two memories: keyed by the learned embedding alone, and by the embedding joined with
                # raw window statistics (an attack on a view the encoder never needed stays visible).
                stats = {name: dt.window_stats(part, g_stats, self.cfg.window)
                         for name, part in (("train", tr_in), ("added", tr_out), ("val", va_in), ("test", test))}
                keys = {"": {"train": emb["train"], "added": emb["added"], "val": v["emb"], "test": out["emb"]},
                        "_hybrid": {"train": rag.hybrid_key(emb["train"], stats["train"]),
                                    "added": rag.hybrid_key(emb["added"], stats["added"]),
                                    "val": rag.hybrid_key(v["emb"], stats["val"]),
                                    "test": rag.hybrid_key(out["emb"], stats["test"])}}
                rows: dict[int, dict[str, Any]] = {shots: {**base, "shots": shots}
                                                   for shots in (0,) + tuple(self.cfg.shots) if shots <= len(sims_out)}
                picks: dict[int, np.ndarray] = {}
                rng = np.random.default_rng(seed)
                for shots in rows:
                    if shots:
                        picks[shots] = att_out & np.isin(tr_out.ep_sim, rng.choice(sims_out, size=shots, replace=False))
                raw_mem = rag.Memory.build(stats["train"], tr_in.ep_y, self.cfg.memory_cap, seed)
                rv, ri = raw_mem.topk(stats["val"], 32, self.device)
                rk, rt = max(((k, tau) for k in (8, 16, 32) if k <= rv.shape[1] for tau in (.05, .1, .2)),
                             key=lambda pair: rag.macro_f1(va_in.ep_y, rag.knn_probs(raw_mem, rv, ri, *pair).argmax(1)))
                for shots, row in rows.items():
                    memory = raw_mem if not shots else raw_mem.extended(stats["added"][picks[shots]], tr_out.ep_y[picks[shots]])
                    rs, rix = memory.topk(stats["test"], 32, self.device)
                    rp = rag.knn_probs(memory, rs, rix, rk, rt).argmax(1)
                    rcm = confusion(test.ep_y, rp)
                    row["unseen_f1_stats_only"] = float(f1_from_cm(rcm)[c])
                    row["macro_f1_stats_only"] = summary_from_cm(rcm)["macro_f1"]
                memories = {tag: self._memory_votes(key, tr_in.ep_y, tr_out.ep_y, picks, v["prob"], va_in.ep_y, seed)
                            for tag, key in keys.items()}
                memories["_dual"] = self._dual_votes(memories[""], memories["_hybrid"], v["prob"], va_in.ep_y)
                for tag, memory in memories.items():
                    nov = memory["novelty_test"]
                    for row in rows.values():
                        row[f"novelty_auroc_vs_all{tag}"] = float(roc_auc_score(unseen, nov))
                        row[f"novelty_auroc_vs_normal{tag}"] = float(roc_auc_score(unseen[vs_normal], nov[vs_normal]))
                    for shots, row in rows.items():
                        lam = memory["lam"] if shots == 0 else max(0.5, memory["lam"])
                        prob = (1.0 - lam) * out["prob"] + lam * memory["test"][shots]
                        cm = confusion(test.ep_y, prob.argmax(axis=1))
                        row.update({f"macro_f1{tag}": summary_from_cm(cm)["macro_f1"],
                                    f"unseen_f1{tag}": float(f1_from_cm(cm)[c]),
                                    f"unseen_recall{tag}": float(cm[c, c] / max(1, int(np.sum(cm[c]))))})
                done += list(rows.values())
                base = rows[0]
                pd.DataFrame(done).to_csv(p, index=False)
                self.log(f"[zeroday] held-out {held:5s} seed {seed:5d}  flagged {base['unseen_flagged']:.2f}  "
                         f"novelty AUROC {base['novelty_auroc_vs_normal']:.2f} "
                         f"(hybrid {base['novelty_auroc_vs_normal_hybrid']:.2f}, "
                         f"dual {base['novelty_auroc_vs_normal_dual']:.2f})")
        pd.DataFrame(done).to_csv(p, index=False)

    def _memory_votes(self, key: dict[str, np.ndarray], y_train: np.ndarray, y_added: np.ndarray,
                      picks: dict[int, np.ndarray], prob_val: np.ndarray, y_val: np.ndarray,
                      seed: int) -> dict[str, Any]:
        """Votes of one retrieval memory on validation and test, for every number of added incidents."""
        mem = rag.Memory.build(key["train"], y_train, self.cfg.memory_cap, seed)
        vs, vi = mem.topk(key["val"], 32, self.device)
        best = rag.tune_interpolation(prob_val, mem, vs, vi, y_val)
        tau = float(best["tau"])
        ts, ti = mem.topk(key["test"], 32, self.device)
        votes = {0: rag.knn_probs(mem, ts, ti, min(int(best["k"]), ts.shape[1]), tau)}
        for shots, added in picks.items():
            grown = mem.extended(key["added"][added], y_added[added])
            s2, i2 = grown.topk(key["test"], 32, self.device)
            votes[shots] = rag.knn_probs(grown, s2, i2, min(int(best["k"]), s2.shape[1]), tau)
        return {"lam": float(best["lam"]), "test": votes,
                "val": rag.knn_probs(mem, vs, vi, min(int(best["k"]), vs.shape[1]), tau),
                "novelty_val": rag.novelty_score(vs), "novelty_test": rag.novelty_score(ts)}

    @staticmethod
    def _dual_votes(first: dict[str, Any], second: dict[str, Any], prob_val: np.ndarray,
                    y_val: np.ndarray) -> dict[str, Any]:
        """Both memories at once: mean of their votes, novelty as the mean of validation percentiles."""
        votes_val = 0.5 * (first["val"] + second["val"])
        novelty = 0.5 * (rag.novelty_percentile(first["novelty_test"], first["novelty_val"])
                         + rag.novelty_percentile(second["novelty_test"], second["novelty_val"]))
        return {"lam": rag.tune_mixture(prob_val, votes_val, y_val), "val": votes_val,
                "test": {shots: 0.5 * (first["test"][shots] + second["test"][shots]) for shots in first["test"]},
                "novelty_test": novelty}

    def stage_reports(self, n_per_class: int = 1) -> list[dict]:
        """Example incident reports built only from retrieved evidence (sparse
        retrieval; runs with or without PyTorch)."""
        split, task = self.splits["test"], "early"
        inc, tags = self.incident_symptoms(split, task)
        out, seen = [], {}
        for s, tg in zip(inc, tags):
            cls = split.meta[s]["cls"]
            if seen.get(cls, 0) >= n_per_class:
                continue
            seen[cls] = seen.get(cls, 0) + 1
            ranked = self.kb.rank(tg)
            ctx = rag.build_context(self.kb, tg, ranked, pred=ranked[0][0] if ranked[0][1] > 0 else "UNKNOWN",
                                    prob=float("nan"), novelty=float("nan"), neighbors=[])
            text = rag.llm_generate(ctx, self.rc.llm_endpoint, self.rc.llm_model) or rag.render_report(ctx)
            out.append({"simulation": s, "true_class": cls, "top_card": ranked[0][0], "report": text,
                        "grounded": rag.groundedness(text, ctx)})
        return out


def environment_report() -> dict:
    """Versions and hardware, stored next to the results."""
    import platform
    import sys

    import scipy
    import sklearn

    info = {"python": sys.version.split()[0], "platform": platform.platform(),
            "machine": platform.machine(), "processor": platform.processor(),
            "cpu_count": os.cpu_count(), "numpy": np.__version__, "scipy": scipy.__version__,
            "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
            "torch": torch.__version__ if HAS_TORCH else "not installed"}
    if HAS_TORCH:
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["cuda"] = torch.version.cuda
            info["gpu"] = torch.cuda.get_device_name(0)
    return info
