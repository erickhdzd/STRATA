"""Model registry: classical baselines (scikit-learn) and access to the neural models.

The networks live in ``neural.py``, which imports PyTorch directly.  This
module never imports PyTorch at load time, so the simulator, the classical
baselines, the real-data study and the reports also run on a machine without
it; ``HAS_TORCH`` tells the engine whether the neural stages can run.
"""
from __future__ import annotations

from importlib.util import find_spec
from typing import TYPE_CHECKING, TypeAlias

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from config import N_CLASSES, Profile

if TYPE_CHECKING:                       # annotations only: nothing is imported at run time
    from torch import Tensor, nn

HAS_TORCH = find_spec("torch") is not None

Classical: TypeAlias = LogisticRegression | RandomForestClassifier | HistGradientBoostingClassifier


# ==========================================================================
# Neural models
# ==========================================================================
def build_neural(name: str, n_g: int, n_v: int, cfg: Profile, g_idx: list[int] | None = None,
                 use_graph: bool = True, use_adj: bool = True, use_gate: bool = True,
                 node_head: bool = True) -> nn.Module:
    """Instantiate a neural model by its registry name (the flags only affect STRATA)."""
    if not HAS_TORCH:
        raise RuntimeError("PyTorch is not installed")
    import neural

    return neural.build(name, n_g, n_v, cfg, g_idx, use_graph, use_adj, use_gate, node_head)


def forward(model: nn.Module, g: Tensor, x: Tensor | None = None, adj: Tensor | None = None,
            mask: Tensor | None = None) -> dict[str, Tensor]:
    """Call any neural model: global models receive ``g``; monitor models also ``x``, ``adj``, ``mask``."""
    import neural

    return neural.run(model, g, x, adj, mask)


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def uses_window(name: str) -> bool:
    """False for models that only see the endpoint observation."""
    return name not in ("LR", "RF", "HGB", "MLP")


# ==========================================================================
# Classical baselines
# ==========================================================================
def build_classical(name: str, seed: int, cfg: Profile) -> tuple[Classical, bool]:
    """scikit-learn baselines. Returns (estimator, deterministic)."""
    if name == "LR":
        return LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced"), True
    if name == "RF":
        return RandomForestClassifier(
            n_estimators=cfg.rf_trees,
            max_depth=18,
            min_samples_leaf=2,
            max_samples=0.6,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=seed,
        ), False
    if name in ("HGB", "HGB-win"):
        hgb = HistGradientBoostingClassifier(
            max_iter=cfg.hgb_iter,
            learning_rate=0.1,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            class_weight="balanced",
            random_state=0,
            early_stopping=False,  # always the full number of iterations
        )
        return hgb, True
    raise ValueError(f"unknown classical model {name!r}")


def predict_proba_full(est: Classical, x: np.ndarray, n_classes: int = N_CLASSES) -> np.ndarray:
    """``predict_proba`` with one column per class even if a class was absent in training."""
    p = np.asarray(est.predict_proba(x))
    if p.shape[1] == n_classes:
        return p.astype(np.float32)
    full = np.zeros((len(x), n_classes), dtype=np.float32)
    full[:, np.asarray(est.classes_, dtype=np.int64)] = p
    return full
