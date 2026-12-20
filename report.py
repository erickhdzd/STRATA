"""Figures and tables of the article, generated from the CSV files in ``csv/``.

Every figure is written as PNG (300 dpi) and PDF into ``figures/``; every
table as Markdown and LaTeX into ``tables/``.  Each item is produced
independently: if the data of one item is missing (for example PyTorch was
not installed, so there are no neural results) the rest is still generated.
"""
from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from scipy import stats

import engine as eg
from config import (
    ABLATIONS,
    ALL_MODELS,
    BOOTSTRAP_SEED,
    CACHE_DIR,
    CLASS_LONG,
    CLASSES,
    CLASSICAL_MODELS,
    CSV_DIR,
    DIVERGING,
    FAMILY,
    FIG_DIR,
    GLOBAL_EARLY,
    GLOBAL_FEATURES,
    GLOBAL_VIEW,
    MODEL_FAMILY,
    N_CLASSES,
    NODE_EARLY,
    NODE_FEATURES,
    PALETTE,
    PROPOSED,
    PROPOSED_RA,
    SEQUENTIAL,
    TAB_DIR,
)
from models import HAS_TORCH
from realdata import col, numbers, read_frame, rows_where

plt.switch_backend("Agg")                  # no display needed (servers, CI, PyCharm)

SEQ = LinearSegmentedColormap.from_list("seq", SEQUENTIAL)
DIV = LinearSegmentedColormap.from_list("div", DIVERGING)
INK, MUTED, GRID = PALETTE["ink"], PALETTE["muted"], PALETTE["grid"]

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 300, "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "figure.facecolor": "white", "axes.facecolor": "white", "pdf.fonttype": 42,
    "legend.frameon": False, "axes.titleweight": "bold", "axes.titlelocation": "left",
})


# ==========================================================================
# Helpers
# ==========================================================================
def _color(model: str) -> str:
    return PALETTE[MODEL_FAMILY.get(model, "proposed")]


def _save(fig, name: str) -> None:
    fig.savefig(FIG_DIR / f"{name}.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def _cell(value, digits: int) -> str:
    if isinstance(value, (float, np.floating)):
        return "" if np.isnan(value) else f"{float(value):.{digits}f}"
    return str(value)


def _tex(text: str) -> str:
    """Escape the characters LaTeX treats as commands."""
    return text.replace("&", r"\&").replace("%", r"\%").replace("_", r"\_").replace("#", r"\#")


def _safe_name(model: str) -> str:
    """File-name form of a model name (same rule as the prediction cache)."""
    return model.replace("/", "-").replace(" ", "_").replace("+", "p")


SPLIT_NAMES = {"test": "In-distribution test", "ood_attack": "Unseen attack strength or policy",
               "ood_network": "Stressed network", "ood_combined": "Unseen attack on a stressed network",
               "ood_stealth": "Stealthier adversary", "ood_profile": "Unseen chain profile (Dogecoin)"}


def _split_name(split: str) -> str:
    return SPLIT_NAMES.get(split, f"{split[3:]} of 16 monitors" if split.startswith("cov") else split)


def _table(df: pd.DataFrame, name: str, caption: str, digits: int = 3) -> None:
    """Write a table as Markdown and LaTeX (booktabs)."""
    cells = [[_cell(v, digits) for v in row] for row in df.itertuples(index=False)]
    head = [str(c) for c in df.columns]
    md = [f"**{caption}**", "", "| " + " | ".join(head) + " |", "|" + "|".join(["---"] * len(head)) + "|"]
    md += ["| " + " | ".join(r) + " |" for r in cells]
    (TAB_DIR / f"{name}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    tex = [r"\begin{table}[t]", r"\centering", rf"\caption{{{_tex(caption)}}}", rf"\label{{tab:{name}}}",
           r"\begin{tabular}{" + "l" * len(head) + "}", r"\toprule",
           " & ".join(_tex(h) for h in head) + r" \\", r"\midrule"]
    tex += [" & ".join(_tex(c) for c in r) + r" \\" for r in cells]
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TAB_DIR / f"{name}.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")


def _read(name: str, profile: str) -> pd.DataFrame | None:
    path = CSV_DIR / f"{name}_{profile}.csv"
    return read_frame(path) if path.exists() else None


def _ci95(sample) -> float:
    """Half-width of the 95% t-interval of the mean across seeds."""
    x = np.asarray(sample, dtype=np.float64)
    x = x[~np.isnan(x)]
    if len(x) < 2 or x.std() == 0:
        return 0.0
    return float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))


def _order(models) -> list[str]:
    names = {str(m) for m in models}
    known = [m for m in ALL_MODELS if m in names]
    return known + sorted(names - set(known))


def _unique(frame: pd.DataFrame, name: str) -> list:
    """Sorted distinct values of a column."""
    return sorted(set(col(frame, name).tolist()))


def _mean(frame: pd.DataFrame, name: str) -> float:
    return float(_finite_mean(numbers(col(frame, name)), 0)) if len(frame) else float("nan")


def _group_mean(frame: pd.DataFrame, by: list[str], columns: list[str]) -> pd.DataFrame:
    """Mean of several columns per group; the group keys become the index."""
    out = frame.groupby(by)[columns].mean()
    if not isinstance(out, pd.DataFrame):
        raise TypeError("expected a table")
    return out


def _mean_ci(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Mean, standard deviation and 95% half-width of a metric per model (rows in display order)."""
    rows = {}
    for model in _order(_unique(df, "model")):
        x = numbers(col(rows_where(df, df["model"] == model), metric))
        rows[model] = {"mean": float(x.mean()), "sd": float(x.std(ddof=1)) if len(x) > 1 else 0.0,
                       "ci": _ci95(x), "n": len(x)}
    return pd.DataFrame.from_dict(rows, orient="index")


def _pm(mean: float, sd: float) -> str:
    return f"{mean:.3f} ± {sd:.3f}"


def _preds(profile: str, stage: str, task: str, model: str, seeds, split: str) -> np.ndarray | None:
    d = CACHE_DIR / f"preds_{profile}"
    files = [d / f"{stage}__{task}__{_safe_name(model)}__{s}__{split}.npy" for s in seeds]
    if not files or not all(f.exists() for f in files):
        return None
    return np.stack([np.load(f) for f in files])


# ==========================================================================
# Static tables: catalogue and features
# ==========================================================================
def tables_static(kb) -> None:
    rows = [{"Class": c, "Attack": CLASS_LONG[c], "Layer": FAMILY[c],
             "Key reference": (kb.by_id[c]["references"] or [""])[0] if c in kb.by_id else ""}
            for c in CLASSES]
    _table(pd.DataFrame(rows), "tab01_attack_catalogue", "Scenario classes and the layer each attack targets.")
    rows = [{"Feature": n, "View": GLOBAL_VIEW[n], "Scope": "global", "Early task": "yes" if GLOBAL_EARLY[n] else "no"}
            for n in GLOBAL_FEATURES]
    rows += [{"Feature": n, "View": "node", "Scope": "per monitor", "Early task": "yes" if NODE_EARLY[n] else "no"}
             for n in NODE_FEATURES]
    _table(pd.DataFrame(rows), "tab02_telemetry", "Telemetry variables by view and task.")


# ==========================================================================
# Figures and tables from results
# ==========================================================================
def fig_validation(profile: str) -> None:
    df = _read("simulator_validation", profile)
    if df is None:
        return
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.0))
    sm = rows_where(df, df["check"] == "selfish_mining_gamma0")
    ax = axes[0]
    ax.plot(sm["alpha"], sm["theory"], color=INK, lw=1.2, label="Eyal-Sirer (gamma = 0)")
    spread = 1.96 * numbers(sm["sd"]) / np.sqrt(np.maximum(numbers(sm["n"]), 1.0))
    ax.errorbar(sm["alpha"], sm["simulated"], yerr=spread, fmt="o",
                ms=5, color=PALETTE["proposed"], capsize=2, label="simulated")
    ax.plot(sm["alpha"], sm["alpha"], color=MUTED, lw=0.8, ls=":", label="honest share")
    ax.set(xlabel="adversary hash share", ylabel="share of main-chain blocks", title="Selfish-mining revenue")
    ax.legend()
    ds = rows_where(df, df["check"] == "double_spend_success")
    ax = axes[1]
    top = max(float(numbers(ds["theory"]).max()), float(numbers(ds["simulated"]).max())) if len(ds) else 0.0
    lim = [0, max(0.05, top * 1.1)]
    ax.plot(lim, lim, color=INK, lw=1.0)
    ax.errorbar(ds["theory"], ds["simulated"], yerr=1.96 * ds["sd"], fmt="o", ms=5, color=PALETTE["proposed"], capsize=2)
    for q, z, expected, observed in zip(numbers(ds["alpha"]).tolist(), numbers(ds["z"]).tolist(),
                                        numbers(ds["theory"]).tolist(), numbers(ds["simulated"]).tolist()):
        ax.annotate(f"q={q:.2f}, z={int(z)}", (expected, observed), fontsize=6,
                    xytext=(4, -8), textcoords="offset points", color=MUTED)
    ax.set(xlabel="closed-form success probability", ylabel="simulated success rate",
           title="Double-spending success", xlim=lim, ylim=lim)
    checks = [str(c) for c in col(df, "check").tolist()]
    st = rows_where(df, [c.startswith("natural_stale_rate") for c in checks])
    ax = axes[2]
    names = [str(c).rsplit("_", 1)[-1] for c in col(st, "check").tolist()]
    rates = (100 * numbers(st["simulated"])).tolist()
    ax.bar(names, rates, color=PALETTE["temporal"], width=0.55)
    for i, rate in enumerate(rates):
        ax.text(i, rate, f"{rate:.2f}%", ha="center", va="bottom", fontsize=8)
    ax.set(xlabel="chain profile", ylabel="stale blocks (%)", title="Natural stale rate (no attack)")
    fig.tight_layout()
    _save(fig, "fig01_simulator_validation")
    _table(df.drop(columns=[c for c in ("mean_interval",) if c in df.columns]), "tab03_simulator_validation",
           "Simulated attacks against their closed-form expectations.", 4)


def fig_dataset(splits: dict, profile: str) -> None:
    summ = _read("dataset_summary", profile)
    if summ is not None:
        _table(summ, "tab04_dataset", "Simulations and aligned endpoints per split and scenario class.")
    if "test" not in splits:
        return
    test = splits["test"]
    show = [c for c in ("SM", "ECL", "TW", "FLOOD") if c in CLASSES]
    feats = ["stale_rate", "hdef_max", "ts_lag_max", "mp_backlog"]
    fig, axes = plt.subplots(len(feats), len(show), figsize=(2.7 * len(show), 1.5 * len(feats)), sharex=True)
    for j, c in enumerate(show):
        sims = np.flatnonzero(test.sim_cls == CLASSES.index(c))
        if len(sims) == 0:
            continue
        s = int(sims[0])
        y = test.y[s]
        on = np.flatnonzero(y > 0)
        for i, f in enumerate(feats):
            ax = axes[i, j]
            ax.plot(test.Gs[s, :, GLOBAL_FEATURES.index(f)], color=PALETTE["temporal"], lw=1.0)
            if len(on):
                ax.axvspan(on[0], on[-1], color=PALETTE["proposed"], alpha=0.12, lw=0)
            if i == 0:
                ax.set_title(CLASS_LONG[c], fontsize=8)
            if j == 0:
                ax.set_ylabel(f, fontsize=7)
            if i == len(feats) - 1:
                ax.set_xlabel("observation (target intervals)")
    fig.suptitle("Scaled telemetry of four test simulations (shaded: attack active)", x=0.01, ha="left",
                 fontsize=10, fontweight="bold")
    fig.tight_layout()
    _save(fig, "fig02_telemetry_examples")


def fig_main(main: pd.DataFrame) -> None:
    test = rows_where(main, main["split"] == "test")
    present = set(_unique(test, "task"))
    tasks = [t for t in ("general", "early") if t in present]
    summary = {t: _mean_ci(rows_where(test, test["task"] == t), "macro_f1") for t in tasks}
    models = _order(_unique(test, "model"))
    fig, ax = plt.subplots(figsize=(6.4, 0.34 * len(models) + 1.2))
    y_pos = np.arange(len(models))[::-1]
    for k, t in enumerate(tasks):
        st = summary[t].reindex(models)
        off = 0.16 if (k == 0 and len(tasks) > 1) else (-0.16 if len(tasks) > 1 else 0.0)
        center, half = numbers(st["mean"]), numbers(st["ci"])
        ax.errorbar(center, y_pos + off, xerr=half, fmt="none", ecolor=MUTED, capsize=2, lw=0.8, zorder=3)
        ax.scatter(center, y_pos + off, s=28, c=[_color(m) for m in models],
                   marker="o" if t == "early" else "s", zorder=4, edgecolors="white", linewidths=0.6)
    ax.set_yticks(y_pos, models)
    ax.set(xlabel="Macro-F1 on test endpoints (mean, 95% CI over seeds)",
           title="Detection quality by model: General (squares) and Early (circles)")
    handles = [Line2D([], [], marker="s", ls="", color=PALETTE[f], label=f) for f in
               ("classical", "static", "temporal", "graph", "proposed")]
    ax.legend(handles=handles, title="model family", loc="lower right")
    _save(fig, "fig03_main_results")

    rows = []
    for m in models:
        row = {"Model": m}
        for t in tasks:
            d = rows_where(test, (test["task"] == t) & (test["model"] == m))
            if len(d) == 0:
                continue
            for metric, label in (("macro_f1", "F1"), ("pr_auc", "PR-AUC"), ("mcc", "MCC")):
                x = numbers(col(d, metric))
                row[f"{t[:3].capitalize()}. {label}"] = _pm(float(x.mean()), float(x.std(ddof=1)) if len(x) > 1 else 0.0)
        rows.append(row)
    _table(pd.DataFrame(rows).fillna(""), "tab05_main_results",
           "Mean and standard deviation across training seeds on aligned test endpoints.")

    d = rows_where(test, test["task"] == "early")
    if len(d) == 0:
        return
    mat = _group_mean(d, ["model"], [f"f1_{c}" for c in CLASSES]).reindex(_order(_unique(d, "model")))
    grid = np.asarray(mat, dtype=np.float64)
    fig, ax = plt.subplots(figsize=(7.2, 0.33 * len(mat) + 1.3))
    im = ax.imshow(grid, cmap=SEQ, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(N_CLASSES), CLASSES)
    ax.set_yticks(range(len(mat)), [str(m) for m in mat.index])
    for i, line in enumerate(grid.tolist()):
        for j, value in enumerate(line):
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=7, color="white" if value > 0.6 else INK)
    ax.grid(False)
    ax.set_title("Per-class F1, early task (mean over seeds)")
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    _save(fig, "fig04_per_class_f1")
    out = mat.reset_index().rename(columns={"model": "Model", **{f"f1_{c}": c for c in CLASSES}})
    _table(out, "tab06_per_class_f1", "Per-class F1 on the early task (test split, mean over seeds).")


def table_observable(main: pd.DataFrame) -> None:
    """Quality on the attack windows in which the adversary acted on the network (early task)."""
    test = rows_where(main, (main["split"] == "test") & (main["task"] == "early"))
    needed = ["obs_macro_f1"] + [f"recall_exposed_{c}" for c in eg.WITHHOLDING]
    if len(test) == 0 or not all(c in test.columns for c in needed):
        return
    share: dict[str, Any] = {"Model": "(share of windows with action)", "Macro-F1, all windows": float("nan"),
                             "Macro-F1, windows with action": _mean(test, "exposed_share")}
    for c in eg.WITHHOLDING:
        share[f"{c} all"] = float("nan")
        share[f"{c} action"] = _mean(test, f"exposed_share_{c}")
    rows = [share]
    for m in _order(_unique(test, "model")):
        x = rows_where(test, test["model"] == m)
        row: dict[str, Any] = {"Model": m, "Macro-F1, all windows": _mean(x, "macro_f1"),
                               "Macro-F1, windows with action": _mean(x, "obs_macro_f1")}
        for c in eg.WITHHOLDING:
            row[f"{c} all"] = _mean(x, f"recall_{c}")
            row[f"{c} action"] = _mean(x, f"recall_exposed_{c}")
        rows.append(row)
    _table(pd.DataFrame(rows), "tab09_observable_windows",
           "Quality on all attack windows and on the windows in which the adversary acted on the network "
           "(released a block, or an attack that acts continuously). The per-class columns are the recall of the "
           "withholding attacks. First row: share of attack windows with adversarial action. Early task, test "
           "split, mean over seeds.")


def _outcomes(profile: str, task: str, model: str, seeds, split: str) -> np.ndarray | None:
    """Per-simulation outcomes at the calibrated threshold, [seeds, simulations, 3] (see ``engine``)."""
    d = CACHE_DIR / f"preds_{profile}"
    files = [d / f"main__{task}__{_safe_name(model)}__{s}__{split}__outcomes.npy" for s in seeds]
    if not files or not all(f.exists() for f in files):
        return None
    return np.stack([np.load(f) for f in files])


def _row_median(a: np.ndarray) -> np.ndarray:
    """Median of every row of a 2-D array, ignoring NaN (NaN for a row without values)."""
    ordered = np.sort(a, axis=1)                      # NaN sorts last
    count = np.isfinite(a).sum(axis=1)
    lo = np.clip((count - 1) // 2, 0, a.shape[1] - 1)[:, None]
    hi = np.clip(count // 2, 0, a.shape[1] - 1)[:, None]
    mid = 0.5 * (np.take_along_axis(ordered, lo, axis=1) + np.take_along_axis(ordered, hi, axis=1))[:, 0]
    return np.where(count > 0, mid, np.nan)


def _finite_mean(a: np.ndarray, axis: int) -> np.ndarray:
    """Mean over ``axis`` ignoring NaN (NaN where there is no value)."""
    values = np.asarray(a, dtype=np.float64)
    ok = np.isfinite(values)
    count = ok.sum(axis=axis)
    total = np.where(ok, values, 0.0).sum(axis=axis)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def _draws(groups: np.ndarray, reps: int, rng: np.random.Generator) -> np.ndarray:
    """Positions resampled with replacement inside every group, [reps, positions]."""
    parts = []
    for g in np.unique(groups):
        members = np.flatnonzero(groups == g)
        parts.append(members[rng.integers(0, len(members), size=(reps, len(members)))])
    return np.concatenate(parts, axis=1)


def _operating_point(attack: np.ndarray, quiet: np.ndarray, draw_attack: np.ndarray,
                     draw_quiet: np.ndarray) -> dict[str, tuple[float, np.ndarray]]:
    """Seed-averaged detection, median delay and share of normal simulations alarmed.

    ``attack`` and ``quiet`` are the outcomes [seeds, simulations, 3] of the attack and of the normal
    simulations; the draws resample simulations (the same draws for every model: paired)."""
    det, delay, alarmed = attack[:, :, 0], attack[:, :, 1], quiet[:, :, 2]
    return {
        "detected": (float(_finite_mean(_finite_mean(det, 1), 0)),
                     _finite_mean(np.stack([_finite_mean(row[draw_attack], 1) for row in det]), 0)),
        "delay": (float(_finite_mean(_row_median(delay), 0)),
                  _finite_mean(np.stack([_row_median(row[draw_attack]) for row in delay]), 0)),
        "alarmed": (float(_finite_mean(_finite_mean(alarmed, 1), 0)),
                    _finite_mean(np.stack([_finite_mean(row[draw_quiet], 1) for row in alarmed]), 0)),
    }


def _interval(point: float, boot: np.ndarray, digits: int) -> str:
    """Point estimate with the 95% percentile interval of its bootstrap distribution."""
    finite = boot[np.isfinite(boot)]
    if not np.isfinite(point) or len(finite) == 0:
        return "n/a"
    lo, hi = np.percentile(finite, [2.5, 97.5])
    return f"{point:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


OPERATING = {"detected": ("Attacks detected", "cal_det_rate", 3), "delay": ("Median delay", "cal_delay_median", 2),
             "alarmed": ("Normal sims alarmed", "cal_far_scenario", 3)}


def _bootstrap_p(diff: np.ndarray, observed: float) -> float:
    """Approximate centered cluster-bootstrap null test, with Monte Carlo correction."""
    diff = diff[np.isfinite(diff)]
    if len(diff) == 0:
        return 1.0
    if not np.isfinite(observed):
        return 1.0
    return float((1 + np.count_nonzero(np.abs(diff - observed) >= abs(observed))) / (len(diff) + 1))


def table_operating_point(main: pd.DataFrame, splits: dict, profile: str, reps: int) -> None:
    """Alarms at the calibrated threshold (early task) with simulation-bootstrap intervals and paired tests."""
    test = rows_where(main, (main["split"] == "test") & (main["task"] == "early"))
    if len(test) == 0 or "cal_det_rate" not in test.columns:
        return
    quiet_split = "test_normal" if "test_normal" in splits else "test"
    quiet_rows = rows_where(main, (main["split"] == quiet_split) & (main["task"] == "early"))
    models = _order(_unique(test, "model"))
    found: dict[str, dict[str, tuple[float, np.ndarray]]] = {}
    if "test" in splits:
        sim_cls = splits["test"].sim_cls
        attack_ids = np.flatnonzero(sim_cls != 0)
        if quiet_split == "test_normal":
            quiet_ids = np.arange(splits["test_normal"].n_sims)
        else:
            quiet_ids = np.flatnonzero(sim_cls == 0)
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        draw_attack = attack_ids[_draws(sim_cls[attack_ids], reps, rng)]
        draw_quiet = quiet_ids[_draws(np.zeros(len(quiet_ids), dtype=np.int64), reps, rng)]
        for m in models:
            seeds = _unique(rows_where(test, test["model"] == m), "seed")
            attack = _outcomes(profile, "early", m, seeds, "test")
            quiet = _outcomes(profile, "early", m, seeds, quiet_split)
            if attack is not None and quiet is not None:
                found[m] = _operating_point(attack, quiet, draw_attack, draw_quiet)
    ref = _reference(test)
    tests: dict[str, dict[str, str]] = {}
    if ref in found and len(found) > 1:
        others = [m for m in found if m != ref]
        tests[ref] = {f"p, {key}": "ref." for key in OPERATING}
        for key in OPERATING:
            raw = np.asarray([_bootstrap_p(found[m][key][1] - found[ref][key][1], found[m][key][0] - found[ref][key][0]) for m in others])
            for m, p_adj in zip(others, eg.holm(raw).tolist()):
                tests.setdefault(m, {})[f"p, {key}"] = f"{p_adj:.4f}"
    rows = []
    for m in models:
        x = rows_where(test, test["model"] == m)
        q = rows_where(quiet_rows, quiet_rows["model"] == m)
        if len(q) == 0:
            q = x
        row: dict[str, Any] = {"Model": m, "Attack endpoints flagged": _mean(x, "cal_recall")}
        for key, (label, column, digits) in OPERATING.items():
            if m in found:
                row[label] = _interval(found[m][key][0], found[m][key][1], digits)
            else:
                row[label] = _mean(q if key == "alarmed" else x, column)
        row["Alarms / 1k in normal sims"] = _mean(q, "cal_fa_per_1k")
        row.update(tests.get(m, {}))
        rows.append(row)
    where = f"{splits['test_normal'].n_sims} normal-only simulations" if quiet_split == "test_normal" \
        else "the normal simulations of the test split"
    _table(pd.DataFrame(rows), "tab08_operating_point",
           "Operating point at the alarm threshold calibrated on validation (1% of normal endpoints exceed it), "
           f"early task. Mean over seeds with 95% simulation-bootstrap intervals; false alarms measured on {where}; "
           f"delay in target intervals. p = approximate centered paired cluster-bootstrap test against {ref}, Holm-corrected over models.")


def table_merged_selfish(main: pd.DataFrame) -> None:
    """Selfish and stubborn mining evaluated as one class (stubborn mining generalizes selfish mining)."""
    test = rows_where(main, (main["split"] == "test") & (main["task"] == "early"))
    if len(test) == 0 or "merged_macro_f1" not in test.columns:
        return
    rows = []
    for m in _order(_unique(test, "model")):
        x = rows_where(test, test["model"] == m)
        rows.append({"Model": m, "Macro-F1": _mean(x, "macro_f1"), "Macro-F1, SM+STUB merged": _mean(x, "merged_macro_f1"),
                     "F1 SM": _mean(x, "f1_SM"), "F1 STUB": _mean(x, "f1_STUB"), "F1 SM+STUB": _mean(x, "f1_SM_STUB")})
    _table(pd.DataFrame(rows), "tab10_merged_selfish_mining",
           "Selfish and stubborn mining evaluated separately and as one class (early task, test split, mean over seeds).")


def _reference(frame: pd.DataFrame) -> str:
    """The retrieval-augmented model when it was trained, otherwise the best model by Macro-F1."""
    models = _unique(frame, "model")
    if PROPOSED_RA in models:
        return PROPOSED_RA
    return str(max(models, key=lambda m: _mean(rows_where(frame, frame["model"] == m), "macro_f1")))


def fig_confusion(main: pd.DataFrame, splits: dict, profile: str) -> None:
    test = rows_where(main, (main["split"] == "test") & (main["task"] == "early"))
    if len(test) == 0 or "test" not in splits:
        return
    model = _reference(test)
    seeds = _unique(rows_where(test, test["model"] == model), "seed")
    preds = _preds(profile, "main", "early", model, seeds, "test")
    if preds is None:
        return
    y = splits["test"].ep_y
    cm = np.sum([eg.confusion(y, p) for p in preds], axis=0).astype(np.float64)
    cm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    im = ax.imshow(cm, cmap=SEQ, vmin=0, vmax=1)
    ax.set_xticks(range(N_CLASSES), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(N_CLASSES), CLASSES)
    for i in range(N_CLASSES):
        for j in range(N_CLASSES):
            if cm[i, j] >= 0.005:
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if cm[i, j] > 0.6 else INK)
    ax.grid(False)
    ax.set(xlabel="predicted", ylabel="true", title=f"Row-normalized confusion, {model}, early task")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    _save(fig, "fig05_confusion_matrix")


def table_statistics(main: pd.DataFrame, splits: dict, profile: str, reps: int) -> None:
    """Macro-F1 with bootstrap intervals and paired tests against the reference model, both tasks in one table."""
    test = rows_where(main, main["split"] == "test")
    rows, notes = [], []
    for t in [task for task in ("general", "early") if task in set(_unique(test, "task"))]:
        d = rows_where(test, test["task"] == t)
        ref = _reference(d)
        pairs, info = eg.compare_models(d.pivot_table(index="seed", columns="model", values="macro_f1"), ref)
        by_model = {str(r["model"]): r for r in pairs.to_dict("records")} if len(pairs) else {}
        ref_boot = None
        if "friedman_p" in info:
            notes.append(f"{t} task: Friedman chi2 = {info['friedman_chi2']:.1f}, p = {info['friedman_p']:.2g}, "
                         f"Nemenyi critical difference = {info.get('nemenyi_cd', float('nan')):.2f} ranks")
        if t == "early" and "nemenyi_cd" in info:
            _cd_diagram(info["mean_rank"], info["nemenyi_cd"], t)
        for m in _order(_unique(d, "model")):
            row: dict[str, Any] = {"Task": t, "Model": m, "Macro-F1": _mean(rows_where(d, d["model"] == m), "macro_f1"),
                                   "95% CI": ""}
            seeds = _unique(rows_where(d, d["model"] == m), "seed")
            preds = _preds(profile, "main", t, m, seeds, "test") if "test" in splits else None
            if preds is not None:
                b = eg.bootstrap_ci(preds, splits["test"], reps, return_draws=True)
                ref_seeds = _unique(rows_where(d, d["model"] == ref), "seed")
                ref_preds = _preds(profile, "main", t, ref, ref_seeds, "test")
                if ref_preds is not None and seeds == ref_seeds:
                    if ref_boot is None:
                        ref_boot = eg.bootstrap_ci(ref_preds, splits["test"], reps, return_draws=True)
                    delta = ref_boot["draws"] - b["draws"]
                    lo, hi = np.percentile(delta, [2.5, 97.5])
                    row["Ref. minus model 95% CI"] = f"[{lo:.4f}, {hi:.4f}]"
                row["95% CI"] = f"[{b['macro_f1_lo']:.3f}, {b['macro_f1_hi']:.3f}]"
            r = by_model.get(m)
            if m == ref:
                row.update({"Ref. minus model": "ref.", "Seeds ref. wins": "", "p (Holm)": "", "Cliff's delta": ""})
            elif r is not None:
                row.update({"Ref. minus model": float(r["mean_diff"]), "Seeds ref. wins": f"{int(r['wins'])}/{int(r['n'])}",
                            "p (Holm)": f"{float(r['p_holm']):.4f}", "Cliff's delta": float(r["cliffs_delta"])})
            rows.append(row)
    if rows:
        _table(pd.DataFrame(rows), "tab07_statistical_tests",
               "Macro-F1 on test endpoints (mean over seeds) with a 95% simulation-bootstrap interval, and the "
               "comparison of the reference (STRATA+R when trained) with every model: mean of reference minus "
               "model, seeds in which the reference is better, paired Wilcoxon signed-rank p-value over seeds "
               "with Holm correction, and Cliff's delta (positive when the reference is better)."
               + "".join(f" {note}." for note in notes), 4)


def _second(pair: tuple[str, float]) -> float:
    return pair[1]


def _cd_diagram(ranks: dict, cd: float, task: str) -> None:
    """Critical-difference diagram (Demsar, 2006)."""
    items = [(str(model), float(rank)) for model, rank in ranks.items()]
    items.sort(key=_second)
    k = len(items)
    fig, ax = plt.subplots(figsize=(7.0, 0.26 * k + 1.3))
    ax.set_xlim(0.5, k + 0.5)
    ax.set_ylim(-(k + 1) / 2 - 0.6, 1.6)
    ax.axis("off")
    ax.hlines(0, 1, k, color=INK, lw=1)
    for r in range(1, k + 1):
        ax.vlines(r, 0, 0.12, color=INK, lw=1)
        ax.text(r, 0.2, str(r), ha="center", va="bottom", fontsize=7, color=MUTED)
    ax.hlines(1.15, 1, 1 + cd, color=PALETTE["critical"], lw=2)
    ax.text(1 + cd / 2, 1.25, f"critical difference = {cd:.2f}", ha="center", va="bottom", fontsize=7.5)
    half = (k + 1) // 2
    for i, (m, r) in enumerate(items):
        left = i < half
        y = -(i + 1) * 0.55 if left else -(k - i) * 0.55
        x_text = 0.6 if left else k + 0.4
        ax.plot([r, r, x_text], [0, y, y], color=_color(m), lw=1.1)
        ax.text(x_text, y, f"{m} ({r:.2f})" if left else f"({r:.2f}) {m}", ha="right" if left else "left",
                va="center", fontsize=7.5)
    ax.set_title(f"Mean rank of Macro-F1 across seeds, {task} task (lower is better)", loc="left")
    _save(fig, "fig06_critical_difference")


def fig_operations(main: pd.DataFrame) -> None:
    """Detection, false alarms and delay at the calibrated alarm threshold (early task)."""
    d = rows_where(main, (main["split"] == "test") & (main["task"] == "early"))
    if len(d) == 0 or "cal_det_rate" not in d.columns:
        return
    quiet = rows_where(main, (main["split"] == "test_normal") & (main["task"] == "early"))
    if len(quiet) == 0:
        quiet = d
    models = _order(_unique(d, "model"))
    alarmed = np.array([100 * _mean(rows_where(quiet, quiet["model"] == m), "cal_far_scenario") for m in models])
    detected = np.array([100 * _mean(rows_where(d, d["model"] == m), "cal_det_rate") for m in models])
    delay = np.array([_mean(rows_where(d, d["model"] == m), "cal_delay_median") for m in models])
    colors = [_color(m) for m in models]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))
    ax = axes[0]
    ax.scatter(alarmed, detected, s=46, c=colors, edgecolors="white", linewidths=0.8, zorder=3)
    for m, false_rate, hit_rate in zip(models, alarmed.tolist(), detected.tolist()):
        ax.annotate(m, (false_rate, hit_rate), fontsize=7, xytext=(5, 3), textcoords="offset points")
    ax.set(xlabel="normal simulations with an alarm (%)", ylabel="attack simulations detected (%)",
           title="Detection against false alarms (calibrated threshold)",
           xlim=(0.0, max(2.0, 1.15 * float(np.nanmax(alarmed)) if np.isfinite(alarmed).any() else 2.0)))
    ax = axes[1]
    y_pos = np.arange(len(models))[::-1]
    ax.barh(y_pos, delay, color=colors, height=0.6)
    ax.set_yticks(y_pos, models)
    ax.set(xlabel="median delay to first alarm (target intervals)", title="Detection delay")
    fig.tight_layout()
    _save(fig, "fig07_detection_and_delay")


def _monitors(split: str) -> int:
    """Number of monitors in a reduced-coverage split name such as ``cov8``."""
    return int(split[3:])


def fig_robustness(main: pd.DataFrame) -> None:
    d = rows_where(main, main["task"] == "early")
    if len(d) == 0:
        return
    piv = d.pivot_table(index="model", columns="split", values="macro_f1", aggfunc="mean")
    found = [str(name) for name in piv.columns]
    order = [name for name in ("test", "ood_attack", "ood_network", "ood_combined", "ood_stealth", "ood_profile", "ood_tail")
             if name in found]
    cov = [name for name in found if name.startswith("cov")]
    cov.sort(key=_monitors, reverse=True)
    piv = piv.reindex(_order(piv.index))
    fig, ax = plt.subplots(figsize=(8.8, 0.33 * len(piv) + 1.4))
    cols = order + cov
    mat = np.asarray(piv.loc[:, cols], dtype=np.float64)
    im = ax.imshow(mat, cmap=SEQ, vmin=0, vmax=1, aspect="auto")
    labels = {"test": "in-distribution", "ood_attack": "unseen strength\n/ policy", "ood_network": "stressed\nnetwork",
              "ood_combined": "both", "ood_stealth": "stealthy\nadversary", "ood_profile": "unseen chain\nprofile", "ood_tail": "heavy-tail"}
    ax.set_xticks(range(len(cols)), [labels.get(c, f"{c[3:]} monitors") for c in cols], fontsize=7)
    ax.set_yticks(range(len(piv)), [str(m) for m in piv.index])
    for i in range(len(piv)):
        for j in range(len(cols)):
            if not np.isnan(mat[i, j]):
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if mat[i, j] > 0.6 else INK)
    ax.grid(False)
    ax.set_title("Macro-F1 under distribution shift and reduced coverage (early task)")
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    _save(fig, "fig08_robustness")
    short = {"model": "Model", "test": "Test", "ood_attack": "Attack", "ood_network": "Network",
             "ood_combined": "Combined", "ood_stealth": "Stealth", "ood_profile": "Profile", "ood_tail": "Heavy-tail"}
    out = piv.loc[:, cols].reset_index().rename(columns={**short, **{c: f"{c[3:]} monitors" for c in cov}})
    _table(out, "tab11_robustness", "Macro-F1 under distribution shift and with fewer monitors (early task, mean "
           "over seeds). Attack = unseen attack strength or policy; Network = stressed network; Combined = both "
           "shifts together; Stealth = stealthier adversary; Profile = unseen chain profile (Dogecoin); "
           "Heavy-tail = propagation stress, not fitted to empirical tails; the last columns reduce coverage.")


def fig_ablation(main: pd.DataFrame, profile: str) -> None:
    abl = _read("results_ablation", profile)
    views = _read("view_ablation", profile)
    if abl is None and views is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.8), gridspec_kw={"width_ratios": [1, 1.5]})
    ax = axes[0]
    rows = []
    base = rows_where(main, (main["split"] == "test") & (main["task"] == "early"))
    variants = [(base, "full model", PROPOSED_RA), (base, "w/o retrieval", PROPOSED)]
    if abl is not None and len(abl):
        ablated = rows_where(abl, abl["split"] == "test")
        variants += [(ablated, label, label) for label in ABLATIONS]
    for source, label, model in variants:
        scores = numbers(col(rows_where(source, source["model"] == model), "macro_f1"))
        if len(scores):
            rows.append((label, float(scores.mean()), _ci95(scores)))
    if rows:
        y_pos = np.arange(len(rows))[::-1]
        ax.errorbar([r[1] for r in rows], y_pos, xerr=[r[2] for r in rows], fmt="o", ms=6,
                    color=PALETTE["proposed"], ecolor=MUTED, capsize=2)
        ax.set_yticks(y_pos, [r[0] for r in rows])
        ax.axvline(rows[0][1], color=MUTED, lw=0.8, ls=":")
        ax.set(xlabel="Macro-F1 (early task, 95% CI over seeds)", title="Component ablation of STRATA")
        _table(pd.DataFrame(rows, columns=["Variant", "Macro-F1", "CI half-width"]), "tab12_ablation",
               "Component ablation of STRATA on the early task.")
    else:
        ax.axis("off")
        ax.text(0.0, 0.5, "Component ablation needs PyTorch results.", color=MUTED)
    ax = axes[1]
    if views is not None and len(views) > 1:
        cols = [f"f1_{c}" for c in CLASSES]
        full = np.asarray(rows_where(views, views["dropped_view"] == "none").loc[:, cols], dtype=np.float64)[0]
        rest = rows_where(views, views["dropped_view"] != "none")
        mat = np.asarray(rest.loc[:, cols], dtype=np.float64) - full
        lim = max(0.05, float(np.abs(mat).max()))
        im = ax.imshow(mat, cmap=DIV.reversed(), vmin=-lim, vmax=lim, aspect="auto")
        ax.set_xticks(range(N_CLASSES), CLASSES, rotation=45, ha="right")
        ax.set_yticks(range(len(rest)), [f"w/o {view}" for view in col(rest, "dropped_view").tolist()])
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                if abs(mat[i, j]) >= 0.01:
                    ax.text(j, i, f"{mat[i, j]:+.2f}", ha="center", va="center", fontsize=6.5,
                            color="white" if abs(mat[i, j]) > 0.6 * lim else INK)
        ax.grid(False)
        ax.set_title("Change in per-class F1 when a telemetry view is removed (HGB-win)")
        fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
        shown = views.rename(columns={"dropped_view": "Dropped view", "macro_f1": "Macro-F1",
                                      "bal_acc": "Balanced accuracy", "mcc": "MCC"})
        shown["Dropped view"] = ["none (all views)" if str(v) == "none" else str(v) for v in shown["Dropped view"]]
        _table(shown.loc[:, ["Dropped view", "Macro-F1", "Balanced accuracy", "MCC"]],
               "tab13_view_ablation", "HGB-win retrained on the early task with one telemetry view removed.")
    else:
        ax.axis("off")
    fig.tight_layout()
    _save(fig, "fig09_ablation")


def fig_retrieval(profile: str) -> None:
    zd = _read("zeroday", profile)
    att = _read("attribution", profile)
    if zd is None and att is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.6))
    ax = axes[0]
    shots = pd.DataFrame()
    if zd is not None and "unseen_f1" in zd.columns:
        shots = rows_where(zd, zd["seed"] >= 0)
    if len(shots):
        ends: list[tuple[float, str, float]] = []
        sizes = [float(n) for n in _unique(shots, "shots")]
        tag = next((x for x in ("_dual", "_hybrid") if f"unseen_f1{x}" in shots.columns), "")
        curve = f"unseen_f1{tag}"
        for i, held in enumerate(str(name) for name in _unique(shots, "held_out")):
            d = rows_where(shots, shots["held_out"] == held)
            runs = [numbers(col(rows_where(d, d["shots"] == n), curve)) for n in sizes]
            used = [n for n, run in zip(sizes, runs) if len(run)]
            center = [float(run.mean()) for run in runs if len(run)]
            half = [_ci95(run) for run in runs if len(run)]
            ax.errorbar(used, center, yerr=half, marker="o", ms=4, lw=1.4, capsize=2, label=held,
                        color=list(PALETTE.values())[i % 5])
            ends.append((center[-1], held, used[-1]))
        ax.set(xlabel="incidents of the unseen attack added to the memory (simulations)",
               ylabel="F1 on the unseen attack",
               title="Unseen attack: memory update without retraining" + MEMORY_TITLE.get(tag, ""))
        ax.set_xticks(sizes)
        gap, prev = 0.045 * (ax.get_ylim()[1] - ax.get_ylim()[0]), -np.inf
        ends.sort()
        for level, held, last in ends:                    # end labels, pushed apart when curves coincide
            prev = max(level, prev + gap)
            ax.annotate(held, (last, prev), fontsize=7, xytext=(5, 0), textcoords="offset points", va="center")
        ax.legend(title="held-out attack", ncol=2)
        _tables_zero_day(shots)
    else:
        if zd is not None and len(zd):
            kb = zd.loc[:, [c for c in zd.columns if str(c).startswith("kb_") or c == "held_out"]]
            _table(kb.rename(columns={"held_out": "Held-out attack", **KB_LABELS}), "tab14_zero_day",
                   "Knowledge-base attribution of held-out attacks from text alone (no neural model available).")
        ax.axis("off")
        ax.text(0.0, 0.5, "Zero-day experiment needs PyTorch results.", color=MUTED)
    ax = axes[1]
    if att is not None and len(att):
        d = rows_where(att, (att["cls"] == "ALL") & (att["task"] == "early"))
        methods = [str(m) for m in _unique(d, "method")]
        x = np.arange(len(methods))
        for k, (metric, lab) in enumerate((("hit1", "Hit@1"), ("hit3", "Hit@3"), ("mrr", "MRR"))):
            heights = [_mean(rows_where(d, d["method"] == m), metric) for m in methods]
            bars = ax.bar(x + (k - 1) * 0.26, heights, width=0.24, color=SEQUENTIAL[2 + k], label=lab)
            for rect, height in zip(bars, heights):
                ax.text(rect.get_x() + rect.get_width() / 2, height, f"{height:.2f}", ha="center", va="bottom",
                        fontsize=7)
        ax.set_xticks(x, [m.replace(" (", "\n(") for m in methods])
        ax.set(ylim=(0, 1.08), ylabel="score", title="Attribution of test incidents to attack cards")
        ax.legend(ncol=3, loc="upper left")
        _table_attribution(rows_where(att, att["task"] == "early"))
    else:
        ax.axis("off")
    fig.tight_layout()
    _save(fig, "fig10_retrieval")


MEMORY_TITLE = {"_hybrid": " (hybrid memory)", "_dual": " (dual memory)"}
MEMORY_NAMES = {"": "embedding", "_hybrid": "hybrid", "_dual": "dual", "_stats_only": "statistics only"}
KB_LABELS = {"kb_hit1": "KB Hit@1", "kb_hit3": "KB Hit@3", "kb_mrr": "KB MRR"}


def _tables_zero_day(shots: pd.DataFrame) -> None:
    """Leave-one-attack-out results: what happens with no incident in memory, then with a few added."""
    tags = [x for x in ("", "_hybrid", "_dual", "_stats_only") if f"unseen_f1{x}" in shots.columns]
    labels = {"unseen_flagged": "Flagged as an attack", "known_macro_f1": "Macro-F1, known classes",
              "novelty_auroc_vs_all": "Novelty AUROC vs all windows",
              **{f"novelty_auroc_vs_normal{x}": f"Novelty AUROC vs normal, {MEMORY_NAMES[x]}" for x in tags},
              **KB_LABELS}
    kept = [name for name in labels if name in shots.columns]
    summ = _group_mean(rows_where(shots, shots["shots"] == 0), ["held_out"], kept).reset_index()
    _table(summ.rename(columns={"held_out": "Held-out attack", **labels}), "tab14_zero_day",
           "Leave-one-attack-out with no incident of the held-out attack in memory (mean over seeds). Flagged = "
           "classified as any attack; novelty AUROC separates the unseen attack from normal windows with each "
           "retrieval memory; KB = attribution from the knowledge base alone.")
    sizes = [float(n) for n in _unique(shots, "shots")]
    rows = []
    for held in [str(h) for h in _unique(shots, "held_out")]:
        d = rows_where(shots, shots["held_out"] == held)
        for x in tags:
            row: dict[str, Any] = {"Held-out attack": held, "Memory": MEMORY_NAMES[x]}
            for n in sizes:
                row[f"{n:g} incident" + ("" if n == 1 else "s")] = _mean(rows_where(d, d["shots"] == n), f"unseen_f1{x}")
            rows.append(row)
    _table(pd.DataFrame(rows), "tab15_few_shot_memory",
           "F1 on the unseen attack after adding labeled incidents to the retrieval memory, without retraining "
           "(mean over seeds). Embedding = learned representation; hybrid = embedding joined with raw window "
           "statistics; dual = both memories, votes averaged; statistics only = raw-window statistics.")


def _table_attribution(att: pd.DataFrame) -> None:
    """Attribution of test incidents to knowledge-base cards: overall scores and Hit@1 per attack."""
    rows = []
    classes = [c for c in CLASSES[1:] if c in {str(v) for v in col(att, "cls").tolist()}]
    for method in [str(m) for m in _unique(att, "method")]:
        d = rows_where(att, att["method"] == method)
        overall = rows_where(d, d["cls"] == "ALL")
        row: dict[str, Any] = {"Method": method, "Hit@1": _mean(overall, "hit1"), "Hit@3": _mean(overall, "hit3"),
                               "MRR": _mean(overall, "mrr")}
        for c in classes:
            row[c] = _mean(rows_where(d, d["cls"] == c), "hit1")
        rows.append(row)
    _table(pd.DataFrame(rows), "tab16_attribution",
           "Attribution of test incidents to attack cards (early task, mean over seeds): rank of the true card "
           "overall, and Hit@1 for each attack class.")


def _coverage_rank(split: str) -> tuple[bool, int]:
    """Full coverage first, then reduced-coverage splits from most to fewest monitors."""
    return split != "test", -_monitors(split) if split.startswith("cov") else 0


def fig_interpretability(main: pd.DataFrame, profile: str) -> None:
    gate = _read("view_gate", profile)
    heuristic = _read("localization_heuristic", profile)
    independent = _read("localization_independent", profile)
    loc = pd.DataFrame()
    if "loc_hit1" in main.columns:
        loc = rows_where(main, (main["task"] == "early") & np.isfinite(numbers(main["loc_hit1"]))
                         & (main["model"] == PROPOSED))
    if gate is None and len(loc) == 0 and heuristic is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.8), gridspec_kw={"width_ratios": [1.4, 1]})
    ax = axes[0]
    if gate is not None and len(gate):
        early = rows_where(gate, gate["task"] == "early").drop(columns=["task", "seed"])
        g = _group_mean(early, ["cls"], [str(c) for c in early.columns if c != "cls"])
        g = g.reindex([c for c in CLASSES if c in g.index])
        weights = np.asarray(g, dtype=np.float64)
        mat = weights / weights.mean(axis=0, keepdims=True)
        lim = max(0.2, float(np.abs(mat - 1).max()))
        im = ax.imshow(mat, cmap=DIV.reversed(), vmin=1 - lim, vmax=1 + lim, aspect="auto")
        ax.set_xticks(range(g.shape[1]), [str(c) for c in g.columns], rotation=30, ha="right")
        ax.set_yticks(range(len(g)), [str(c) for c in g.index])
        ax.grid(False)
        ax.set_title("View-gate weight relative to its average (by true class)")
        fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    else:
        ax.axis("off")
        ax.text(0.0, 0.5, "View gates need PyTorch results.", color=MUTED)
    ax = axes[1]
    rows = []
    if heuristic is not None:
        for split, hit, precision in zip(col(heuristic, "split").tolist(), numbers(heuristic["loc_hit1"]).tolist(),
                                         numbers(heuristic["loc_ap"]).tolist()):
            if np.isfinite(hit):                        # splits without localizable attacks have no score
                rows.append({"split": str(split), "method": "height-lag heuristic", "hit1": hit, "ap": precision})
    if independent is not None:
        for entry in independent.to_dict("records"):
            if np.isfinite(float(entry["loc_hit1"])):
                rows.append({"split": str(entry["split"]), "method": "Independent HGB",
                             "hit1": float(entry["loc_hit1"]), "ap": float(entry["loc_ap"])})
    if len(loc):
        for split in _unique(loc, "split"):
            part = rows_where(loc, loc["split"] == split)
            rows.append({"split": str(split), "method": "STRATA node head", "hit1": _mean(part, "loc_hit1"),
                         "ap": _mean(part, "loc_ap")})
    if rows:
        table = []
        for split in dict.fromkeys(r["split"] for r in rows):
            line: dict[str, Any] = {"Test set": _split_name(split)}
            for method, short in (("height-lag heuristic", "Heuristic"), ("STRATA node head", "STRATA"),
                                  ("Independent HGB", "HGB")):
                found = [r for r in rows if r["split"] == split and r["method"] == method]
                line[f"{short} Hit@1"] = found[0]["hit1"] if found else float("nan")
                line[f"{short} AP"] = found[0]["ap"] if found else float("nan")
            table.append(line)
        _table(pd.DataFrame(table), "tab17_localization", "Localization of the affected monitors in eclipse, "
               "partition and delay windows: share of windows whose top-ranked monitor is affected (Hit@1) and "
               "average precision over monitors (AP). Heuristic = monitors ranked by height lag; STRATA = "
               "per-monitor head, mean over seeds; HGB = independent supervised localizer. Conditional on coverage.")
        shown = [name for name in dict.fromkeys(r["split"] for r in rows) if name == "test" or name.startswith("cov")]
        shown.sort(key=_coverage_rank)
        methods = list(dict.fromkeys(r["method"] for r in rows))
        x = np.arange(len(shown))
        for k, method in enumerate(methods):
            hits = [float(np.mean([r["hit1"] for r in rows if r["split"] == name and r["method"] == method] or [np.nan]))
                    for name in shown]
            ax.bar(x + (k - (len(methods) - 1) / 2) * 0.25, hits, width=0.24, label=method,
                   color=PALETTE["proposed"] if "STRATA" in method else
                   (PALETTE["classical"] if method == "Independent HGB" else PALETTE["graph"]))
        ax.set_xticks(x, ["16 monitors" if name == "test" else f"{name[3:]} monitors" for name in shown])
        ax.set(ylim=(0, 1.05), ylabel="top-1 hit rate", title="Which monitor is affected?")
        ax.legend()
    else:
        ax.axis("off")
    fig.tight_layout()
    _save(fig, "fig11_interpretability_localization")


def fig_efficiency(main: pd.DataFrame) -> None:
    d = rows_where(main, (main["split"] == "test") & (main["task"] == "early"))
    if len(d) == 0 or "train_s" not in d.columns:
        return
    g = d.groupby("model").agg(f1=("macro_f1", "mean"), train_s=("train_s", "mean"), params=("params", "mean"),
                               infer=("infer_ms_per_1k", "mean"))
    g = g.reindex(_order(g.index))
    models = [str(m) for m in g.index]
    seconds = np.maximum(numbers(g["train_s"]), 0.05)
    quality = numbers(g["f1"])
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    ax.scatter(seconds, quality, s=50, c=[_color(m) for m in models], edgecolors="white", linewidths=0.8, zorder=3)
    for m, cost, score in zip(models, seconds.tolist(), quality.tolist()):
        ax.annotate(m, (cost, score), fontsize=7, xytext=(5, 3), textcoords="offset points")
    ax.set_xscale("log")
    ax.set(xlabel="training time per seed (s, log scale)", ylabel="Macro-F1 (early task)",
           title="Cost against quality")
    _save(fig, "fig12_efficiency")
    out = g.reset_index().rename(columns={"model": "Model", "f1": "Macro-F1", "train_s": "Train (s/seed)",
                                          "params": "Parameters", "infer": "Inference (ms / 1k windows)"})
    out["Macro-F1"] = [f"{v:.3f}" for v in numbers(out["Macro-F1"]).tolist()]
    out["Parameters"] = _thousands(out["Parameters"])
    _table(out, "tab18_efficiency", "Model size, training time per seed and inference cost (early task, mean over "
           "seeds) on the machine of the run. Classical models train on the CPU; parameters are listed for the "
           "neural models only. STRATA+R shares the STRATA network and adds the retrieval memory.", 2)


def fig_calibration(main: pd.DataFrame, profile: str) -> None:
    d = rows_where(main, (main["split"] == "test") & (main["task"] == "early"))
    if len(d) == 0:
        return
    quality = {str(m): _mean(rows_where(d, d["model"] == m), "macro_f1") for m in _unique(d, "model")}
    ranked = sorted(quality, key=quality.__getitem__, reverse=True)
    pick = [m for m in (PROPOSED_RA, PROPOSED, "GRU", "HGB-win", "RF") if m in quality][:4] or ranked[:3]
    fig, ax = plt.subplots(figsize=(4.4, 4.0))
    ax.plot([0, 1], [0, 1], color=MUTED, lw=0.8, ls=":")
    drawn = False
    for m in pick:
        tabs = []
        runs = rows_where(d, d["model"] == m)
        for seed in _unique(runs, "seed"):
            f = CACHE_DIR / f"preds_{profile}" / f"main__early__{_safe_name(m)}__{seed}__reliability.npy"
            if f.exists():
                tabs.append(np.load(f))
        if not tabs:
            continue
        t = np.mean(tabs, axis=0)
        ok = t[:, 2] > 0.002
        ax.plot(t[ok, 0], t[ok, 1], marker="o", ms=3.5, lw=1.3, color=_color(m),
                ls="-" if m != PROPOSED else "--", label=f"{m} (ECE {_mean(runs, 'ece'):.3f})")
        drawn = True
    if not drawn:
        plt.close(fig)
        return
    ax.set(xlabel="confidence", ylabel="accuracy", title="Reliability diagram (early task)", xlim=(0, 1), ylim=(0, 1))
    ax.legend(loc="upper left")
    _save(fig, "fig13_calibration")


def fig_real(profile: str) -> None:
    bench = _read("real_simulated_benchmark", profile)
    summ = _read("real_summary", profile)
    if bench is not None:
        overall = {"detector": "Features", "set": "Chains", "blocks": "Blocks", "attack_blocks": "Attack blocks",
                   "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "recall": "Recall", "fpr": "FPR",
                   "normal_chains_with_alarm": "Normal chains with an alarm"}
        shown = rows_where(bench, bench["scope"] == "ALL").loc[:, list(overall)].rename(columns=overall)
        shown["Blocks"], shown["Attack blocks"] = _thousands(shown["Blocks"]), _thousands(shown["Attack blocks"])
        shown["Chains"] = ["held-out test" if str(v) == "test" else "out of distribution" for v in shown["Chains"]]
        _table(shown, "tab19_chain_view_benchmark",
               "Header-only detector on held-out simulated chains, by the features a real data file provides. "
               "Recall and FPR are block-level at the detector's alarm threshold.")
    real_only = summ is not None and bool(np.asarray(summ["real"], dtype=bool).any())
    if summ is not None and len(summ):
        if real_only:
            summ = rows_where(summ, np.asarray(summ["real"], dtype=bool))
        incident = np.array([str(v) != "outside incidents" and "pool" not in str(v) for v in col(summ, "scope").tolist()])
        shown = pd.DataFrame({
            "Chain file": col(summ, "file").tolist(), "Blocks in scope": _thousands(summ["blocks"]),
            "Scope": col(summ, "scope").tolist(),
            "Protocol": summ["protocol"].tolist() if "protocol" in summ.columns else ["legacy"] * len(summ),
            "Detected": [("yes" if _truth(v) else "no") if keep else "" for v, keep in
                         zip(col(summ, "detected").tolist(), incident.tolist())],
            "First alarm (blocks)": [int(v) if keep and v >= 0 else "" for v, keep in
                                     zip(numbers(summ["delay_blocks"]).tolist(), incident.tolist())],
            "Flagged count": summ["flagged_blocks"].tolist() if "flagged_blocks" in summ.columns else
            np.rint(numbers(summ["share_flagged"]) * numbers(summ["blocks"])),
            "Flagged (%)": 100 * numbers(summ["share_flagged"])})
        _table(shown, "tab20_real_chains",
               "Header-only detector on real chains. For a documented incident: whether an alarm was raised inside "
               "it and how many blocks after its start; flagged count and percentage. Both Monero protocols "
               "use the retrospectively accepted chain; neither establishes live detection."
               if real_only else "Header-only detector on a simulated example chain (no real chain file found).", digits=5)
    calib = _read("real_calibration", profile)
    if calib is not None and len(calib):
        names = {"quantity": "Quantity", "real": "Real", "simulated": "Simulated", "unit": "Unit",
                 "source": "Source", "n_real": "Real observations", "note": "Note"}
        _table(calib.rename(columns=names), "tab21_real_calibration",
               "Real network measurements next to the simulator (public datasets).", digits=6)
    files = [Path(item) for item in CSV_DIR.glob("real_scores_*.csv")]
    if any(not _real_first(f)[0] for f in files):
        files = [f for f in files if not _real_first(f)[0]]      # real chains present: drop the simulated example
    files.sort(key=_real_first)
    files = files[:6]
    if not files:
        return
    fig, axes = plt.subplots(len(files), 1, figsize=(8.6, 2.1 * len(files) + 0.4), squeeze=False)
    for ax, f in zip(axes[:, 0], files):
        _chain_panel(ax, f)
    legend: dict[str, Any] = {}
    for ax in axes[:, 0]:
        handles, names = ax.get_legend_handles_labels()
        legend.update({label: handle for handle, label in zip(handles, names) if label not in legend})
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    fig.legend(list(legend.values()), list(legend.keys()), loc="upper right", ncol=4, frameon=False)
    _save(fig, "fig14_real_chains")


def _thousands(values) -> list[str]:
    """Whole numbers with a thousands separator."""
    return [f"{int(v):,}" if np.isfinite(v) else "" for v in numbers(values).tolist()]


def _truth(value) -> bool:
    return str(value).strip().lower() in ("true", "1", "1.0")


def _real_first(path: Path) -> tuple[bool, str]:
    """Real chains first, simulated examples last."""
    return "simulated" in path.stem or "simexample" in path.stem, path.stem


CHAIN_TITLES = {"btc_arrivals": "Bitcoin, reference observations (bitcoin-data/block-arrival-times)",
                "xmr_qubic2025_timestamp_only": "Monero, timestamp-only retrospective sensitivity analysis",
                "xmr_qubic2025": "Monero, retrospective Qubic campaign (shaded: intervals named by the "
                                 "dataset authors)"}


def _chain_panel(ax, path: Path) -> None:
    """Attack score along one chain, with documented incidents, stale blocks and alarms."""
    sc = read_frame(path)
    if len(sc) > 6000:                                   # thin very long chains for plotting
        sc = sc.iloc[:: len(sc) // 6000 + 1]
    chain = path.stem.replace("real_scores_", "")
    height, score = numbers(sc["height"]), numbers(sc["score"])
    ax.plot(height, score, color=PALETTE["temporal"], lw=0.9, label="attack score")
    marked = np.array([isinstance(v, str) and v != "" for v in col(sc, "incident").tolist()], dtype=bool)
    edges = np.flatnonzero(np.diff(np.concatenate(([0], marked.astype(np.int8), [0]))))
    for start, stop in zip(edges[::2].tolist(), edges[1::2].tolist()):     # one band per documented interval
        ax.axvspan(float(height[start]), float(height[stop - 1]), color=PALETTE["proposed"], alpha=0.14, lw=0,
                   label="documented incident" if start == edges[0] else None)
    if "stale" in sc.columns:
        lost = height[numbers(sc["stale"]) > 0]
        if len(lost):
            ax.scatter(lost, np.full(len(lost), -0.06), s=6, color=PALETTE["classical"], marker="|",
                       label="stale / orphan block")
    alarms = height[np.asarray(sc["alarm"], dtype=bool)]
    ax.scatter(alarms, np.full(len(alarms), 1.04), s=5, color=PALETTE["critical"], marker="|", label="alarm")
    simulated = "simulated" in chain or "simexample" in chain
    ax.set(xlabel="block height", ylabel="P(attack)", ylim=(-0.1, 1.1))
    title = CHAIN_TITLES.get(chain, ("SIMULATED example" if simulated else "Real chain") + f": {chain}")
    ax.set_title(title, fontsize=9)
    ax.ticklabel_format(axis="x", style="plain", useOffset=False)


def write_reports(reports: list[dict]) -> None:
    if not reports:
        return
    lines = ["# Example incident reports", "",
             "Built from retrieved evidence only (symptoms of the incident and knowledge-base cards).", ""]
    for r in reports:
        lines += [f"## Simulation {r['simulation']}: true class {r['true_class']}, top card {r['top_card']}", "",
                  f"Cited cards that were actually retrieved: {100 * r.get('grounded', float('nan')):.0f}%", "",
                  r["report"], ""]
    (TAB_DIR / "incident_reports.md").write_text("\n".join(lines), encoding="utf-8")


# ==========================================================================
# Entry point
# ==========================================================================
# What a figure can raise when its input is incomplete or has an unexpected shape.
FAILURES = (ValueError, KeyError, IndexError, TypeError, AttributeError, ArithmeticError, OSError, RuntimeError)


def clear_outputs() -> None:
    """Remove the figures and tables of an earlier run, so the folders hold only what this run produced."""
    for folder, patterns in ((FIG_DIR, ("*.png", "*.pdf")), (TAB_DIR, ("*.md", "*.tex"))):
        for pattern in patterns:
            for old in folder.glob(pattern):
                old.unlink()


def revision_tables(profile: str) -> None:
    main = _read("results_main", profile)
    if main is None:
        return
    for stage in ("main", "ablation"):
        frame = _read(f"results_{stage}", profile)
        if frame is None:
            continue
        cols = [c for c in frame.columns if isinstance(c, str) and (c.startswith("cal_detect_by_") or c in (
            "cal_pre_onset_far", "cal_before_reorg_proxy", "cal_reorg_proxy_n", "cal_ds_before_success", "cal_ds_success_n", "cal_det_rate", "cal_delay_median",
            "macro_f1", "cal_far_scenario", "loc_hit1", "loc_ap", "loc_coverage", "loc_hit1_all",
            "infer_ms_per_1k", "retrieval_ms_per_1k", "memory_entries", "memory_bytes"))]
        frame.groupby(["task", "model", "split"])[cols].mean().reset_index().to_csv(
            CSV_DIR / f"revision_{stage}_summary_{profile}.csv", index=False)
    early = main[(main["task"] == "early") & (main["split"] == "test")]
    horizons = [
        int(c.rsplit("_", 1)[-1])
        for c in early.columns
        if isinstance(c, str) and c.startswith("cal_detect_by_")
    ]
    if horizons:
        horizons.sort()
        fig, ax = plt.subplots(figsize=(7, 4))
        for name in ("STRATA+R", "STRATA", "GCN-GRU", "HGB-win", "Transformer"):
            part = early[early["model"] == name]
            if len(part):
                ax.plot(horizons, [part[f"cal_detect_by_{h}"].mean() for h in horizons], marker="o", label=name)
        ax.set(xlabel="Target intervals after onset", ylabel="Fraction of all attack scenarios detected", ylim=(0, 1.01))
        ax.legend(); fig.tight_layout(); _save(fig, "fig_revision_detection_curve")
    operational = early.groupby("model")[[c for c in ("cal_pre_onset_far", "cal_before_reorg_proxy",
        "cal_reorg_proxy_n", "cal_ds_before_success", "cal_ds_success_n") if c in early.columns]].mean().reset_index()
    _table(operational, "revision_operational_impact", "Mean over seeds; reorganization proxy is not actual harm. "
           "Double-spend success denominators are scenario counts, not independent seeds.")
    shots = _read("zeroday", profile)
    if shots is not None and "unseen_f1_stats_only" in shots.columns:
        cols = [
            c for c in shots.columns
            if isinstance(c, str)
            and c.startswith(("unseen_f1", "macro_f1"))
        ]
        shots.groupby(["held_out", "shots"])[cols].mean().reset_index().to_csv(
            CSV_DIR / f"revision_retrieval_comparison_{profile}.csv", index=False)
    for tag in ("heuristic", "independent"):
        f = _read(f"localization_{tag}", profile)
        if f is not None:
            _table(f, f"revision_localization_{tag}", "Localization coverage and accuracy, including uncovered endpoints.")


def build_all(profile, splits: dict, kb, reports: list[dict] | None = None, log=print) -> None:
    name = profile.name
    clear_outputs()
    main = _read("results_main", name)
    steps = [("static tables", partial(tables_static, kb)),
             ("simulator validation", partial(fig_validation, name)),
             ("dataset", partial(fig_dataset, splits, name)),
             ("retrieval", partial(fig_retrieval, name)),
             ("real data", partial(fig_real, name)),
             ("incident reports", partial(write_reports, reports or []))]
    if main is not None and len(main):
        trainable = ALL_MODELS if HAS_TORCH else CLASSICAL_MODELS    # neural models need PyTorch
        absent = [m for m in trainable if m not in {str(v) for v in col(main, "model").tolist()}]
        if absent:
            log(f"[report] note: no results for {', '.join(absent)}; the tables compare only the models trained "
                "(run main.py without --models to reproduce the article)")
        steps += [("main results", partial(fig_main, main)),
                  ("confusion matrix", partial(fig_confusion, main, splits, name)),
                  ("statistics", partial(table_statistics, main, splits, name, profile.bootstrap)),
                  ("operating point", partial(table_operating_point, main, splits, name, profile.bootstrap)),
                  ("detection and delay", partial(fig_operations, main)),
                  ("observable windows", partial(table_observable, main)),
                  ("merged selfish mining", partial(table_merged_selfish, main)),
                  ("robustness", partial(fig_robustness, main)),
                  ("ablation", partial(fig_ablation, main, name)),
                  ("interpretability", partial(fig_interpretability, main, name)),
                  ("efficiency", partial(fig_efficiency, main)),
                  ("calibration", partial(fig_calibration, main, name))]
    failures = []
    for label, step in steps:
        try:
            step()
        except FAILURES as exc:                       # one broken figure must not hide the others
            failures.append(label)
            log(f"[report] {label}: skipped ({type(exc).__name__}: {exc})")
    revision_tables(name)
    if name == "review" and failures:
        raise RuntimeError(f"Report generation failed: {failures}")
    n_fig = len(list(FIG_DIR.glob("*.png")))
    n_tab = len(list(TAB_DIR.glob("*.md")))
    log(f"[report] {n_fig} figures in {FIG_DIR.name}/, {n_tab} tables in {TAB_DIR.name}/")
