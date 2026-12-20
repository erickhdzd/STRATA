"""Retrieval layer of STRATA.

Three uses of retrieval, all of them without gradient steps:

1. Retrieval-augmented prediction.  A memory of labeled window embeddings
   (non-parametric) is queried with the embedding of the current window and
   the class votes of the nearest incidents are interpolated with the
   classifier's probabilities (as in kNN-LM / retrieval-augmented models).
2. Novelty.  The distance to the nearest stored incidents flags telemetry
   unlike anything in memory (candidate unseen attack).
3. Attribution and explanation.  Telemetry deviations are verbalized as
   symptom tags and matched (BM25) against a knowledge base of attack cards;
   the cards, the nearest incidents and the evidence are assembled into an
   incident report.  Because cards are plain text, a new attack becomes
   attributable by adding a card, and recognizable by adding a few labeled
   windows to the memory.

The generator is a deterministic template by default.  Any OpenAI-compatible
endpoint (Ollama, llama.cpp, vLLM, LM Studio ...) can be plugged in to
rewrite the report in free text from the same retrieved context.
"""
from __future__ import annotations

import json
import math
import urllib.request
from dataclasses import dataclass

import numpy as np

from config import CLASSES, GLOBAL_FEATURES, KB_PATH, N_CLASSES

try:
    import torch
    HAS_TORCH = True
except ImportError:                       # pragma: no cover
    torch = None
    HAS_TORCH = False


# ==========================================================================
# 1-2. Memory of incidents
# ==========================================================================
@dataclass
class Memory:
    emb: np.ndarray            # [n, d] L2-normalized embeddings
    y: np.ndarray              # [n] class of every stored window
    w: np.ndarray              # [n] weight that restores the class prior of the full training set
    src: np.ndarray            # [n] index of the training endpoint (for reports)

    @classmethod
    def build(cls, emb: np.ndarray, y: np.ndarray, cap: int, seed: int = 0) -> Memory:
        """Keep every attack window and subsample normal ones down to ``cap`` entries."""
        rng = np.random.default_rng(seed)
        idx = np.arange(len(y))
        if len(y) > cap:
            att = idx[y != 0]
            nor = idx[y == 0]
            room = max(cap - len(att), min(len(nor), cap // 4))
            nor = rng.choice(nor, size=min(len(nor), room), replace=False)
            if len(att) > cap - len(nor):
                att = rng.choice(att, size=cap - len(nor), replace=False)
            idx = np.sort(np.concatenate([att, nor]))
        full = np.bincount(y, minlength=N_CLASSES).astype(np.float64)
        kept = np.bincount(y[idx], minlength=N_CLASSES).astype(np.float64)
        w = (full / np.maximum(kept, 1.0))[y[idx]]
        return cls(_unit(emb[idx]), y[idx].astype(np.int64), w.astype(np.float32), idx)

    def extended(self, emb: np.ndarray, y: np.ndarray) -> Memory:
        """New memory with extra labeled windows appended (few-shot update)."""
        return Memory(np.concatenate([self.emb, _unit(emb)]), np.concatenate([self.y, y.astype(np.int64)]),
                      np.concatenate([self.w, np.ones(len(y), np.float32)]),
                      np.concatenate([self.src, -np.ones(len(y), np.int64)]))

    def topk(self, query: np.ndarray, k: int = 32, device=None, chunk: int = 4096):
        """Cosine similarity and index of the ``k`` nearest stored windows."""
        k = min(k, len(self.y))
        q = _unit(query)
        if torch is not None and device is not None:
            mem = torch.from_numpy(self.emb).to(device)
            sims, idxs = [], []
            for a in range(0, len(q), chunk):
                s = torch.from_numpy(q[a:a + chunk]).to(device) @ mem.T
                v, i = torch.topk(s, k, dim=1)
                sims.append(v.cpu().numpy())
                idxs.append(i.cpu().numpy())
            return np.concatenate(sims), np.concatenate(idxs)

        sims = np.empty((len(q), k), np.float32)
        idxs = np.empty((len(q), k), np.int64)
        for a in range(0, len(q), chunk):
            s = q[a:a + chunk] @ self.emb.T
            part = np.argpartition(-s, k - 1, axis=1)[:, :k]
            ps = np.take_along_axis(s, part, axis=1)
            order = np.argsort(-ps, axis=1)
            idxs[a:a + chunk] = np.take_along_axis(part, order, axis=1)
            sims[a:a + chunk] = np.take_along_axis(ps, order, axis=1)
        return sims, idxs


def _unit(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-8)


def hybrid_key(emb: np.ndarray, stats: np.ndarray, weight: float = 1.0) -> np.ndarray:
    """Memory key that joins the learned embedding with raw window statistics.

    Both parts are scaled to unit length, so ``weight`` is their relative say in
    the cosine similarity.  The embedding only keeps what the training classes
    needed; the statistics keep every telemetry view, which is what lets the
    memory recognize an attack the encoder was never trained on."""
    return np.concatenate([_unit(emb), weight * _unit(stats)], axis=1)


def knn_probs(mem: Memory, sims: np.ndarray, idxs: np.ndarray, k: int, tau: float) -> np.ndarray:
    """Class distribution voted by the ``k`` nearest incidents."""
    s, i = sims[:, :k], idxs[:, :k]
    wgt = np.exp((s - s[:, :1]) / tau) * mem.w[i]
    out = np.zeros((len(s), N_CLASSES), dtype=np.float64)
    lab = mem.y[i]
    for c in range(N_CLASSES):
        out[:, c] = (wgt * (lab == c)).sum(axis=1)
    return (out / np.maximum(out.sum(axis=1, keepdims=True), 1e-12)).astype(np.float32)


def novelty_score(sims: np.ndarray, k: int = 8) -> np.ndarray:
    """One minus the mean similarity to the ``k`` nearest incidents."""
    return 1.0 - sims[:, :k].mean(axis=1)


def macro_f1(y: np.ndarray, pred: np.ndarray) -> float:
    f = []
    for c in np.unique(y):
        tp = float(((pred == c) & (y == c)).sum())
        den = float((pred == c).sum() + (y == c).sum())
        f.append(2.0 * tp / den if den > 0 else 0.0)
    return float(np.mean(f)) if f else 0.0


def tune_interpolation(prob: np.ndarray, mem: Memory, sims: np.ndarray, idxs: np.ndarray,
                       y: np.ndarray) -> dict:
    """Choose k, temperature and interpolation weight on the validation split."""
    best = {"k": 16, "tau": 0.1, "lam": 0.3, "f1": -1.0}
    for k in (8, 16, 32):
        if k > sims.shape[1]:
            continue
        for tau in (0.05, 0.1, 0.2):
            pk = knn_probs(mem, sims, idxs, k, tau)
            for lam in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
                f1 = macro_f1(y, ((1.0 - lam) * prob + lam * pk).argmax(axis=1))
                if f1 > best["f1"] + 1e-6:
                    best = {"k": k, "tau": tau, "lam": lam, "f1": f1}
    return best


def tune_mixture(prob: np.ndarray, votes: np.ndarray, y: np.ndarray,
                 grid: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)) -> float:
    """Interpolation weight between the classifier and a fixed vote distribution, chosen on validation."""
    best_lam, best_f1 = 0.3, -1.0
    for lam in grid:
        f1 = macro_f1(y, ((1.0 - lam) * prob + lam * votes).argmax(axis=1))
        if f1 > best_f1 + 1e-6:
            best_lam, best_f1 = lam, f1
    return best_lam


def novelty_percentile(scores: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Share of the reference novelty scores (validation, known classes) at or below every score.

    Puts novelty scores of memories with different keys on one scale, without using test labels."""
    ref = np.sort(np.asarray(reference, dtype=np.float64))
    return np.searchsorted(ref, np.asarray(scores, dtype=np.float64), side="right") / max(1, len(ref))


def augment(prob: np.ndarray, mem: Memory, sims: np.ndarray, idxs: np.ndarray, cfg: dict) -> np.ndarray:
    k = min(int(cfg["k"]), sims.shape[1])
    return (1.0 - cfg["lam"]) * prob + cfg["lam"] * knn_probs(mem, sims, idxs, k, float(cfg["tau"]))


# ==========================================================================
# 3. Knowledge base, symptoms and attribution
# ==========================================================================
# feature -> (symptom when unusually high, symptom when unusually low)
LEXICON: dict[str, tuple[str | None, str | None]] = {
    "hdef_mean": ("views_diverge", None), "hdef_max": ("views_diverge", None), "hdef_std": ("views_diverge", None),
    "unique_tips": ("views_diverge", None), "consensus_ratio": (None, "views_diverge"),
    "second_share": ("split_views", None),
    "tip_age": ("stalled_tip", None), "interval_mean": ("slow_blocks", "fast_blocks"),
    "interval_std": ("irregular_intervals", None), "rate_ratio": ("fast_blocks", "slow_blocks"),
    "burst_frac": ("bursty_blocks", None),
    "miner_unique": (None, "miner_concentration"), "miner_top": ("miner_concentration", None),
    "miner_hhi": ("miner_concentration", None), "miner_run": ("long_miner_run", None),
    "luck_min": (None, "pool_underperforms"), "luck_max": ("pool_overperforms", None),
    "new_miner_share": ("unknown_miner", None),
    "stale_new": ("stale_blocks", None), "stale_rate": ("stale_blocks", None),
    "reorg_frac": ("reorg", None), "reorg_recent": ("reorg", None),
    "reorg_depth_max": ("deep_reorg", None), "blocks_removed": ("deep_reorg", None),
    "ts_lag_mean": ("late_announcement", None), "ts_lag_max": ("late_announcement", None),
    "ts_lag_min": (None, "future_timestamps"), "ts_disorder": ("timestamp_disorder", None),
    "mtp_gap": ("frozen_clock", None),
    "diff_change": ("difficulty_rise", "difficulty_drop"), "hashrate_est": ("hashrate_surge", "hashrate_drop"),
    "mp_backlog": ("backlog", None), "mp_lowfee": ("lowfee_spam", None), "mp_fee": ("fee_pressure", None),
    "mp_fullness": ("full_blocks", None), "mp_txrate": ("tx_surge", None), "mp_delay": ("slow_confirmation", None),
}


def symptoms(z: np.ndarray, feature_ok: np.ndarray | None = None, thr: float = 2.0) -> dict[str, float]:
    """Verbalize robust z-scores of the global telemetry as weighted symptom tags.

    ``z`` holds one robust z-score per global feature (deviation from normal
    operation in the training set).  ``feature_ok`` masks features that the
    task is not allowed to use (Early removes reorganization evidence)."""
    tags: dict[str, float] = {}
    for i, name in enumerate(GLOBAL_FEATURES):
        if name not in LEXICON or (feature_ok is not None and not feature_ok[i]):
            continue
        hi, lo = LEXICON[name]
        tag = hi if z[i] >= thr else lo if z[i] <= -thr else None
        if tag:
            tags[tag] = max(tags.get(tag, 0.0), float(min(abs(z[i]), 8.0)))
    # a large height deficit without a second group of monitors is a localized lag
    name_to_i = {n: i for i, n in enumerate(GLOBAL_FEATURES)}
    if "views_diverge" in tags and "split_views" not in tags and z[name_to_i["hdef_max"]] >= 2.0 * thr \
            and z[name_to_i["hdef_mean"]] < z[name_to_i["hdef_max"]] / 2.0:
        tags["localized_lag"] = tags["views_diverge"]
    return tags


class KnowledgeBase:
    """Attack cards with a BM25 index over their symptom tags and text."""

    def __init__(self, path=KB_PATH):
        with open(path, encoding="utf-8") as fh:
            raw = json.load(fh)
        self.symptom_text: dict[str, str] = raw["symptoms"]
        self.cards: list[dict] = raw["cards"]
        self.by_id = {c["id"]: c for c in self.cards}
        self.attack_ids = [c["id"] for c in self.cards if c["kind"] == "attack"]
        # document = symptom tags repeated by weight (term frequency)
        self.docs = [dict(c["symptoms"]) for c in self.cards]
        self.len = np.array([sum(d.values()) for d in self.docs], dtype=np.float64)
        n = len(self.docs)
        vocab = sorted({t for d in self.docs for t in d})
        df = {t: sum(t in d for d in self.docs) for t in vocab}
        self.idf = {t: math.log(1.0 + (n - df[t] + 0.5) / (df[t] + 0.5)) for t in vocab}

    def score(self, tags: dict[str, float], k1: float = 1.2, b: float = 0.5) -> dict[str, float]:
        """BM25 score of every card for a weighted symptom query."""
        avg = float(self.len.mean())
        out: dict[str, float] = {}
        doc: dict[str, float]
        for card, doc, dl in zip(self.cards, self.docs, self.len):
            s = 0.0
            for t, w in tags.items():
                tf = doc.get(t, 0.0)
                if tf:
                    s += w * self.idf[t] * tf * (k1 + 1.0) / (tf + k1 * (1.0 - b + b * dl / avg))
            out[card["id"]] = s
        return out

    def rank(self, tags: dict[str, float], attacks_only: bool = True) -> list[tuple[str, float]]:
        sc = self.score(tags)
        ids = self.attack_ids if attacks_only else [c["id"] for c in self.cards]
        return sorted(((i, sc[i]) for i in ids), key=lambda kv: (-kv[1], kv[0]))


def fuse_ranks(*rankings: list[str], k: int = 60) -> list[str]:
    """Reciprocal-rank fusion of several ranked lists of card ids."""
    score: dict[str, float] = {}
    for r in rankings:
        for pos, cid in enumerate(r):
            score[cid] = score.get(cid, 0.0) + 1.0 / (k + pos + 1)
    return sorted(score, key=lambda c: (-score[c], c))


def rank_metrics(ranked: list[list[str]], truth: list[str]) -> dict[str, float]:
    """Hit@1, Hit@3 and mean reciprocal rank of the true card."""
    h1 = h3 = mrr = 0.0
    for r, t in zip(ranked, truth):
        pos = r.index(t) if t in r else len(r)
        h1 += pos == 0
        h3 += pos < 3
        mrr += 1.0 / (pos + 1) if pos < len(r) else 0.0
    n = max(1, len(truth))
    return {"hit1": h1 / n, "hit3": h3 / n, "mrr": mrr / n, "n": len(truth)}


# ==========================================================================
# Incident report (retrieval-augmented generation)
# ==========================================================================
def build_context(kb: KnowledgeBase, tags: dict[str, float], ranked: list[tuple[str, float]],
                  pred: str, prob: float, novelty: float, neighbors: list[tuple[str, float]],
                  nodes: list[tuple[int, float]] | None = None, top: int = 3) -> dict:
    """Everything the generator is allowed to use (retrieved evidence only)."""
    cards = []
    for cid, sc in ranked[:top]:
        c = kb.by_id[cid]
        cards.append({"id": cid, "name": c["name"], "layer": c["layer"], "score": round(float(sc), 3),
                      "matched": sorted(set(c["symptoms"]) & set(tags)), "summary": c["summary"],
                      "response": c["response"], "references": c["references"]})
    return {"prediction": pred, "probability": round(float(prob), 3), "novelty": round(float(novelty), 3),
            "symptoms": [{"tag": t, "strength": round(w, 2), "meaning": kb.symptom_text.get(t, "")}
                         for t, w in sorted(tags.items(), key=lambda kv: -kv[1])],
            "cards": cards,
            "similar_incidents": [{"class": c, "similarity": round(float(s), 3)} for c, s in neighbors],
            "affected_monitors": [{"monitor": int(i), "score": round(float(s), 3)} for i, s in (nodes or [])]}


def render_report(ctx: dict) -> str:
    """Deterministic, fully grounded report: every sentence comes from the context."""
    head = f"### Incident report: {ctx['prediction']}"
    if ctx["probability"] == ctx["probability"]:                # skip when not available (NaN)
        head += f" (p = {ctx['probability']:.2f}, novelty = {ctx['novelty']:.2f})"
    lines = [head, ""]
    if ctx["symptoms"]:
        lines.append("**Observed symptoms**")
        lines += [f"- {s['tag']} ({s['strength']:.1f} sd): {s['meaning']}" for s in ctx["symptoms"][:6]]
    else:
        lines.append("No telemetry view deviates from normal operation.")
    lines += ["", "**Most compatible attacks in the knowledge base**"]
    for i, c in enumerate(ctx["cards"], 1):
        lines.append(f"{i}. {c['name']} [{c['id']}], {c['layer']} layer - score {c['score']:.2f}; "
                     f"matched: {', '.join(c['matched']) or 'none'}")
    if ctx["similar_incidents"]:
        votes = ", ".join(f"{n['class']} ({n['similarity']:.2f})" for n in ctx["similar_incidents"])
        lines += ["", f"**Nearest stored incidents:** {votes}"]
    if ctx["affected_monitors"]:
        mons = ", ".join(f"#{m['monitor']} ({m['score']:.2f})" for m in ctx["affected_monitors"])
        lines += ["", f"**Monitors most likely affected:** {mons}"]
    if ctx["novelty"] == ctx["novelty"] and ctx["novelty"] > 0.5:
        lines += ["", ("The telemetry is far from every stored incident: treat the attribution as tentative "
                       "(possible unseen attack).")]
    if ctx["cards"]:
        top = ctx["cards"][0]
        lines += ["", f"**Suggested response ({top['name']})**"] + [f"- {r}" for r in top["response"]]
        if top["references"]:
            lines += ["", "**Sources:** " + "; ".join(top["references"])]
    return "\n".join(lines)


def llm_prompt(ctx: dict) -> list[dict]:
    system = ("You are a blockchain security analyst. Write a concise incident report using ONLY the JSON "
              "context provided. Do not add facts, numbers or attacks that are not in the context. Cite the "
              "knowledge-base card ids you rely on in square brackets.")
    return [{"role": "system", "content": system},
            {"role": "user", "content": "Context:\n" + json.dumps(ctx, indent=1)}]


def llm_generate(ctx: dict, endpoint: str, model: str, timeout: float = 60.0) -> str | None:
    """Optional free-text generation through an OpenAI-compatible endpoint.

    ``endpoint`` is the base URL (for example ``http://localhost:11434/v1``).
    Returns ``None`` on any failure so that callers fall back to the template."""
    if not endpoint or not model:
        return None
    body = json.dumps({"model": model, "messages": llm_prompt(ctx), "temperature": 0.0}).encode("utf-8")
    req = urllib.request.Request(endpoint.rstrip("/") + "/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return str(data["choices"][0]["message"]["content"]).strip() or None
    except (OSError, ValueError, KeyError, IndexError, TypeError):    # no server, bad JSON or unexpected reply
        return None


def groundedness(text: str, ctx: dict) -> float:
    """Share of card ids cited in a generated text that were actually retrieved."""
    cited = {c for c in CLASSES + ["BENIGN_HASH_DROP", "BENIGN_NEWCOMER", "BENIGN_NET_SLOW", "BENIGN_TX_BURST"]
             if f"[{c}]" in text}
    if not cited:
        return 0.0
    allowed = {c["id"] for c in ctx["cards"]}
    return len(cited & allowed) / len(cited)
