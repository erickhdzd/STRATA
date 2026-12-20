"""Central configuration for the STRATA project.

Everything that other modules need to agree on lives here: project paths
(always relative to this file, so the project runs unchanged on Debian,
Windows or macOS), the attack catalogue, the telemetry feature registry,
the experiment profiles and the fixed list of training seeds.

No heavy imports on purpose: this module must load in milliseconds because
worker processes import it when the dataset is generated in parallel.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

# --------------------------------------------------------------------------
# Paths (relative to the project root; never to the current working directory)
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"          # generated images (PNG + PDF)
TAB_DIR = ROOT / "tables"           # generated tables (LaTeX + Markdown)
CSV_DIR = ROOT / "csv"              # generated raw results (CSV / JSON)
CACHE_DIR = ROOT / "cache"          # simulated datasets (compressed .npz)
KB_PATH = ROOT / "knowledge_base.json"


def ensure_dirs() -> None:
    """Create every output folder (idempotent)."""
    for d in (FIG_DIR, TAB_DIR, CSV_DIR, CACHE_DIR):
        d.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------
# Attack catalogue
# --------------------------------------------------------------------------
CLASSES = ["NORMAL", "DS", "SM", "STUB", "MAJ", "TW", "FAW", "ECL", "PART", "DELAY", "FLOOD"]
CLASS_ID = {c: i for i, c in enumerate(CLASSES)}
N_CLASSES = len(CLASSES)

CLASS_LONG = {
    "NORMAL": "Normal operation",
    "DS": "Double spending",
    "SM": "Selfish mining",
    "STUB": "Stubborn mining",
    "MAJ": "Majority (51%) attack",
    "TW": "Time-warp / timestamp manipulation",
    "FAW": "Fork-after-withholding",
    "ECL": "Eclipse",
    "PART": "Routing partition (BGP hijack)",
    "DELAY": "Block-delay attack",
    "FLOOD": "Transaction flooding",
}

# Layer (family) of every class, used for the coarse-grained evaluation.
FAMILY = {
    "NORMAL": "normal",
    "DS": "consensus", "SM": "consensus", "STUB": "consensus", "MAJ": "consensus",
    "FAW": "pool",
    "ECL": "network", "PART": "network", "DELAY": "network",
    "TW": "protocol", "FLOOD": "protocol",
}
FAMILIES = ["normal", "consensus", "pool", "network", "protocol"]
FAMILY_ID = {f: i for i, f in enumerate(FAMILIES)}
CLASS_TO_FAMILY_ID = [FAMILY_ID[FAMILY[c]] for c in CLASSES]

# Attacks whose victims can be localized on the monitor graph.
LOCALIZABLE = ["ECL", "PART", "DELAY"]

# Attacks held out one at a time in the zero-day protocol (one per layer + 1).
ZERO_DAY_CLASSES = ["STUB", "FAW", "ECL", "TW", "FLOOD"]

# --------------------------------------------------------------------------
# Chain profiles (target block interval in seconds, per-hop processing delay)
# --------------------------------------------------------------------------
CHAIN_PROFILES = {
    "btc": {"T": 600.0, "hop_proc": (0.15, 0.60)},
    "ltc": {"T": 150.0, "hop_proc": (0.10, 0.40)},
    "etc": {"T": 13.0, "hop_proc": (0.05, 0.25)},
    "doge": {"T": 60.0, "hop_proc": (0.08, 0.30)},   # held out: OOD-profile only
}
ID_PROFILES = ["btc", "ltc", "etc"]
OOD_PROFILE = "doge"

EPOCH_LEN = 32          # blocks per difficulty-adjustment period
MTP_WINDOW = 11         # median-time-past window (blocks)
FTL_BLOCKS = 12.0       # future time limit, in target intervals (Bitcoin: 2 h = 12 x 10 min)
DIFF_CLAMP = 4.0        # per-period retarget clamp
DIFF_MIN, DIFF_MAX = 1.0 / 8.0, 16.0

# --------------------------------------------------------------------------
# Telemetry registry
# --------------------------------------------------------------------------
M_MAX = 16              # monitor slots per simulation (padded with a mask)

# (name, view, used_in_early)
_GLOBAL = [
    # chain-state view: agreement among monitor views
    ("hdef_mean", "chain", True), ("hdef_max", "chain", True), ("hdef_std", "chain", True),
    ("unique_tips", "chain", True), ("consensus_ratio", "chain", True), ("second_share", "chain", True),
    # timing view: block production as seen by the monitors
    ("tip_age", "timing", True), ("blocks_new", "timing", True), ("interval_last", "timing", True),
    ("interval_mean", "timing", True), ("interval_std", "timing", True), ("interval_min", "timing", True),
    ("rate_ratio", "timing", True), ("burst_frac", "timing", True),
    # mining view: who produces the blocks
    ("miner_unique", "mining", True), ("miner_top", "mining", True), ("miner_hhi", "mining", True),
    ("miner_run", "mining", True), ("luck_min", "mining", True), ("luck_max", "mining", True),
    ("new_miner_share", "mining", True),
    # transition view: forks (kept in Early) and explicit reorganizations (General only)
    ("tip_changed", "transition", True), ("stale_new", "transition", True), ("stale_rate", "transition", True),
    ("reorg_frac", "transition", False), ("reorg_depth_max", "transition", False),
    ("reorg_depth_mean", "transition", False), ("blocks_removed", "transition", False),
    ("reorg_recent", "transition", False),
    # timestamp view: header time versus first-seen time
    ("ts_lag_mean", "timestamp", True), ("ts_lag_max", "timestamp", True), ("ts_lag_min", "timestamp", True),
    ("ts_disorder", "timestamp", True), ("mtp_gap", "timestamp", True),
    # difficulty view
    ("diff_change", "difficulty", True), ("hashrate_est", "difficulty", True),
    # mempool view
    ("mp_backlog", "mempool", True), ("mp_lowfee", "mempool", True), ("mp_fee", "mempool", True),
    ("mp_fullness", "mempool", True), ("mp_txrate", "mempool", True), ("mp_delay", "mempool", True),
]
GLOBAL_FEATURES = [n for n, _, _ in _GLOBAL]
GLOBAL_VIEW = {n: v for n, v, _ in _GLOBAL}
GLOBAL_EARLY = {n: e for n, _, e in _GLOBAL}
VIEWS = ["chain", "timing", "mining", "transition", "timestamp", "difficulty", "mempool"]
N_GLOBAL = len(GLOBAL_FEATURES)

_NODE = [
    ("n_hdef", True), ("n_tip_age", True), ("n_on_modal", True), ("n_tip_changed", True),
    ("n_recv_lag", True), ("n_stale_seen", True), ("n_reorg_depth", False),
    ("n_is_miner", True), ("n_degree", True),
]
NODE_FEATURES = [n for n, _ in _NODE]
NODE_EARLY = {n: e for n, e in _NODE}
N_NODE = len(NODE_FEATURES)

TASKS = ["general", "early"]


def feature_indices(task: str, drop_views: tuple[str, ...] = ()) -> tuple[list[int], list[int]]:
    """Column indices (global, node) used by a task.

    ``early`` removes the variables that explicitly reveal a completed chain
    reorganization.  ``drop_views`` removes whole telemetry views and is used
    by the feature-group ablation.
    """
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}")
    g = [i for i, n in enumerate(GLOBAL_FEATURES)
         if (task == "general" or GLOBAL_EARLY[n]) and GLOBAL_VIEW[n] not in drop_views]
    v = [i for i, n in enumerate(NODE_FEATURES) if task == "general" or NODE_EARLY[n]]
    return g, v


def view_slices(g_idx: list[int]) -> list[list[int]]:
    """Positions (inside the selected global columns) that belong to each view."""
    out = []
    for view in VIEWS:
        out.append([p for p, i in enumerate(g_idx) if GLOBAL_VIEW[GLOBAL_FEATURES[i]] == view])
    return out


# --------------------------------------------------------------------------
# Seeds: 15 fixed training seeds
# --------------------------------------------------------------------------
TRAIN_SEEDS = [11, 23, 42, 77, 101, 123, 256, 314, 512, 777, 1234, 2024, 2025, 2026, 2027]
DATA_SEED = 20261111          # seed of the simulated corpus (fixed)
BOOTSTRAP_SEED = 2027

# --------------------------------------------------------------------------
# Experiment profiles
# --------------------------------------------------------------------------
REGIMES_OOD = ["ood_attack", "ood_network", "ood_combined", "ood_stealth", "ood_profile", "ood_tail"]


@dataclass(frozen=True)
class Profile:
    """Size of the experiment.  ``review`` is the configuration of the article's results."""
    name: str
    n_train: int            # simulations per class
    n_val: int
    n_test: int
    n_ood: int              # simulations per class in every OOD set
    n_seeds: int            # training seeds used for every model
    epochs: int
    length: int = 288       # observations per simulation (one per target interval)
    window: int = 32        # observations per input window
    stride: int = 4         # stride between aligned endpoints
    batch_size: int = 1024
    lr: float = 2e-3
    weight_decay: float = 1e-4
    patience: int = 4
    label_smoothing: float = 0.05
    d_model: int = 64
    d_node: int = 32
    n_layers: int = 2
    n_heads: int = 4
    dropout: float = 0.10
    supcon_weight: float = 0.30
    node_weight: float = 0.50
    grace: int = 4          # observations ignored right after an attack ends
    coverage: tuple[int, ...] = (8, 4)        # reduced monitor counts (default is M_MAX)
    bootstrap: int = 2000
    rf_trees: int = 200
    hgb_iter: int = 150      # boosting iterations of the HGB baselines
    memory_cap: int = 30000  # entries kept in the retrieval memory
    shots: tuple[int, ...] = (1, 2, 5, 10)    # simulations added to the memory (zero-day)
    n_normal: int = 0        # extra normal-only test simulations, to measure false alarms (0 = none)

    def seeds(self) -> list[int]:
        return TRAIN_SEEDS[: self.n_seeds]


PROFILES = {
    # ~1-2 minutes on a laptop CPU: checks that everything runs end to end.
    "smoke": Profile("smoke", n_train=6, n_val=3, n_test=4, n_ood=2, n_seeds=2, epochs=2,
                     length=192, bootstrap=200, rf_trees=40, hgb_iter=25, coverage=(8,), shots=(1, 2),
                     batch_size=256, memory_cap=4000, n_normal=20),
    # Reduced study for CPU-only machines.
    "fast": Profile("fast", n_train=32, n_val=10, n_test=16, n_ood=8, n_seeds=5, epochs=10,
                    bootstrap=1000, rf_trees=120, hgb_iter=100, n_normal=100),
    # Full study reported in the article (15 training seeds): the profile for reviewers.
    "review": Profile("review", n_train=64, n_val=16, n_test=32, n_ood=12, n_seeds=15, epochs=12, n_normal=300),
}


def get_profile(name: str, **overrides) -> Profile:
    if name not in PROFILES:
        raise ValueError(f"unknown profile {name!r}; choose one of {sorted(PROFILES)}")
    clean = {k: v for k, v in overrides.items() if v is not None}
    return replace(PROFILES[name], **clean) if clean else PROFILES[name]


# --------------------------------------------------------------------------
# Model registry (names used in tables, figures and CSV files)
# --------------------------------------------------------------------------
CLASSICAL_MODELS = ["LR", "RF", "HGB", "HGB-win"]
NEURAL_BASELINES = ["MLP", "CNN1D", "LSTM", "GRU", "CNN-LSTM", "Transformer", "GCN-GRU"]
PROPOSED = "STRATA"
PROPOSED_RA = "STRATA+R"      # STRATA with retrieval augmentation
ALL_MODELS = CLASSICAL_MODELS + NEURAL_BASELINES + [PROPOSED, PROPOSED_RA]

# Ablations of the proposed model: name -> constructor overrides
ABLATIONS = {
    "w/o graph": {"use_graph": False},
    "w/o adjacency": {"use_adj": False},
    "w/o view gate": {"use_gate": False},
    "w/o SupCon": {"supcon": 0.0},
    "w/o node head": {"node_head": False},
}

# One color per model family.  The five hues are taken in a fixed order that
# passes color-vision-deficiency separation checks for adjacent marks; model
# names are always written on the axis, so color is never the only cue.
PALETTE = {
    "temporal": "#2a78d6", "proposed": "#eb6834", "graph": "#1baf7a", "classical": "#eda100",
    "static": "#e87ba4", "ink": "#0b0b0b", "muted": "#52514e", "grid": "#e4e3df", "surface": "#fcfcfb",
    "critical": "#d03b3b",
}
SEQUENTIAL = ["#f4f8fe", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]     # one hue, light to dark
DIVERGING = ["#1c5cab", "#86b6ef", "#f0efec", "#ef9a99", "#c0392b"]                  # blue - neutral - red
MODEL_FAMILY = {
    "LR": "classical", "RF": "classical", "HGB": "classical", "HGB-win": "classical",
    "MLP": "static", "CNN1D": "temporal", "LSTM": "temporal", "GRU": "temporal",
    "CNN-LSTM": "temporal", "Transformer": "temporal", "GCN-GRU": "graph",
    "STRATA": "proposed", "STRATA+R": "proposed",
}


@dataclass
class RunConfig:
    """Options chosen on the command line."""
    profile: Profile
    device: str = "auto"
    workers: int = 0                 # 0 = one process per CPU core (max 8)
    stages: tuple[str, ...] = ("validate", "data", "main", "ablation", "zeroday", "real", "report")
    models: tuple[str, ...] = tuple(ALL_MODELS)
    amp: bool = True
    compile: bool = False
    force: bool = False              # regenerate cached data and results
    llm_endpoint: str = ""           # optional OpenAI-compatible endpoint for report generation
    llm_model: str = ""
    extra: dict = field(default_factory=dict)
