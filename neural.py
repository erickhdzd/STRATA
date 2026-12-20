"""Neural models (PyTorch).  Imported only when PyTorch is installed.

Two families share the training engine:

    global models    forward(g)                  g     [B, W, Fg]     global telemetry window
    monitor models   forward(g, x, adj, mask)    x     [B, W, M, Fn]  per-monitor telemetry window
                                                 adj   [B, M, M]      monitor graph (0/1, float)
                                                 mask  [B, M]         valid monitor slots (bool)

Both return a dict with at least "logits" and "emb".  ``run`` calls a model
with the arguments its family needs.  Only long-stable PyTorch building blocks
are used (Linear, LayerNorm, Conv1d, GRU, LSTM and plain tensor algebra).
"""
from __future__ import annotations

import contextlib
import math

import torch
import torch.nn.functional as fc
from torch import Tensor, nn

from config import N_CLASSES, VIEWS, Profile, view_slices

NEG = -1e4                              # finite "minus infinity": safe in float16


# ==========================================================================
# Building blocks
# ==========================================================================
def sinusoid(length: int, dim: int) -> Tensor:
    """Fixed sinusoidal positional encoding [length, dim]."""
    pos = torch.arange(length, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim))
    pe = torch.zeros(length, dim)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)[:, : dim // 2]
    return pe


def full_precision(t: Tensor):
    """Context that switches mixed precision off (recurrent layers run in float32)."""
    if t.is_cuda:
        return torch.autocast(device_type="cuda", enabled=False)
    return contextlib.nullcontext()


def norm_adj(adj: Tensor, mask: Tensor) -> Tensor:
    """Symmetric normalization D^-1/2 (A + I) D^-1/2 restricted to valid monitors."""
    m = mask.to(adj.dtype)
    a = adj * m.unsqueeze(1) * m.unsqueeze(2)
    a = a + torch.diag_embed(m)
    inv = a.sum(dim=-1).clamp(min=1.0).pow(-0.5)
    return a * inv.unsqueeze(1) * inv.unsqueeze(2)


class Block(nn.Module):
    """Pre-norm Transformer block with an optional additive attention bias."""

    def __init__(self, dim: int, heads: int, ff: int, dropout: float):
        super().__init__()
        self.heads = heads
        self.n1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.n2 = nn.LayerNorm(dim)
        self.f1 = nn.Linear(dim, ff)
        self.f2 = nn.Linear(ff, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, h: Tensor, bias: Tensor | None = None) -> Tensor:
        n, length, dim = h.shape                        # h: [N, L, D]
        hd = dim // self.heads
        qkv = self.qkv(self.n1(h)).reshape(n, length, 3, self.heads, hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]                # each [N, heads, L, hd]
        att = torch.matmul(q, k.transpose(-1, -2)) * (hd ** -0.5)
        if bias is not None:
            att = att + bias                            # bias: [N, heads, L, L]
        att = self.drop(torch.softmax(att.float(), dim=-1)).to(v.dtype)
        out = torch.matmul(att, v).transpose(1, 2).reshape(n, length, dim)
        h = h + self.drop(self.proj(out))
        return h + self.drop(self.f2(fc.gelu(self.f1(self.n2(h)))))


class GlobalModel(nn.Module):
    """Base of the models that read only the global telemetry window."""

    needs_monitors = False


class MonitorModel(nn.Module):
    """Base of the models that also read the per-monitor telemetry and the monitor graph."""

    needs_monitors = True


# ==========================================================================
# Baselines
# ==========================================================================
class MLP(GlobalModel):
    """Feed-forward network on the endpoint observation only."""

    def __init__(self, n_g: int, cfg: Profile):
        super().__init__()
        d = 2 * cfg.d_model
        self.net = nn.Sequential(nn.Linear(n_g, d), nn.GELU(), nn.Dropout(cfg.dropout),
                                 nn.Linear(d, cfg.d_model), nn.GELU())
        self.head = nn.Linear(cfg.d_model, N_CLASSES)

    def forward(self, g: Tensor) -> dict[str, Tensor]:
        e = self.net(g[:, -1])
        return {"logits": self.head(e), "emb": e}


class CNN1D(GlobalModel):
    """Two convolutions over time, mean and max pooling."""

    def __init__(self, n_g: int, cfg: Profile):
        super().__init__()
        d = cfg.d_model
        self.c1 = nn.Conv1d(n_g, d, kernel_size=3, padding=1)
        self.c2 = nn.Conv1d(d, d, kernel_size=3, padding=1)
        self.drop = nn.Dropout(cfg.dropout)
        self.out = nn.Linear(2 * d, d)
        self.head = nn.Linear(d, N_CLASSES)

    def forward(self, g: Tensor) -> dict[str, Tensor]:
        h = fc.gelu(self.c1(g.transpose(1, 2)))
        h = fc.gelu(self.c2(h))
        e = fc.gelu(self.out(self.drop(torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=1))))
        return {"logits": self.head(e), "emb": e}


class Recurrent(GlobalModel):
    """LSTM, GRU or CNN-LSTM over the global telemetry window."""

    def __init__(self, n_g: int, cfg: Profile, kind: str = "gru"):
        super().__init__()
        d = cfg.d_model
        hidden = 2 * d
        drop = cfg.dropout if cfg.n_layers > 1 else 0.0
        self.conv = nn.Conv1d(n_g, d, kernel_size=3, padding=1) if kind == "cnn-lstm" else nn.Identity()
        n_in = d if kind == "cnn-lstm" else n_g
        self.convolve = kind == "cnn-lstm"
        if kind == "gru":
            self.rnn = nn.GRU(n_in, hidden, num_layers=cfg.n_layers, batch_first=True, dropout=drop)
        else:
            self.rnn = nn.LSTM(n_in, hidden, num_layers=cfg.n_layers, batch_first=True, dropout=drop)
        self.out = nn.Linear(hidden, d)
        self.head = nn.Linear(d, N_CLASSES)

    def forward(self, g: Tensor) -> dict[str, Tensor]:
        h = g
        if self.convolve:
            h = fc.gelu(self.conv(g.transpose(1, 2))).transpose(1, 2)
        with full_precision(h):
            seq = self.rnn(h.float())[0]
        e = fc.gelu(self.out(seq[:, -1]))
        return {"logits": self.head(e), "emb": e}


class TemporalTransformer(GlobalModel):
    """Self-attention over time on the global telemetry (no graph, no views)."""

    def __init__(self, n_g: int, cfg: Profile):
        super().__init__()
        d = cfg.d_model
        self.inp = nn.Linear(n_g, d)
        self.register_buffer("pos", sinusoid(cfg.window, d), persistent=False)
        self.blocks = nn.ModuleList([Block(d, cfg.n_heads, 2 * d, cfg.dropout) for _ in range(cfg.n_layers)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, N_CLASSES)

    def forward(self, g: Tensor) -> dict[str, Tensor]:
        h = self.inp(g) + self.get_buffer("pos")[: g.shape[1]]
        for blk in self.blocks:
            h = blk(h)
        e = self.norm(h).mean(dim=1)
        return {"logits": self.head(e), "emb": e}


class GCNGRU(MonitorModel):
    """Spatio-temporal baseline: GCN over the monitor graph at every step,
    mean readout, then a GRU over time (T-GCN style)."""

    def __init__(self, n_g: int, n_v: int, cfg: Profile):
        super().__init__()
        d, dn = cfg.d_model, cfg.d_node
        self.w1 = nn.Linear(n_v, dn)
        self.w2 = nn.Linear(dn, dn)
        self.rnn = nn.GRU(n_g + dn, 2 * d, num_layers=1, batch_first=True)
        self.out = nn.Linear(2 * d, d)
        self.head = nn.Linear(d, N_CLASSES)

    def forward(self, g: Tensor, x: Tensor, adj: Tensor, mask: Tensor) -> dict[str, Tensor]:
        a = norm_adj(adj, mask).unsqueeze(1)                      # [B, 1, M, M]
        h = fc.gelu(torch.matmul(a, self.w1(x)))                   # [B, W, M, dn]
        h = fc.gelu(torch.matmul(a, self.w2(h)))
        mk = mask.to(h.dtype).unsqueeze(1).unsqueeze(-1)          # [B, 1, M, 1]
        pooled = (h * mk).sum(dim=2) / mk.sum(dim=2).clamp(min=1.0)
        with full_precision(g):
            seq = self.rnn(torch.cat([g.float(), pooled.float()], dim=-1))[0]
        e = fc.gelu(self.out(seq[:, -1]))
        return {"logits": self.head(e), "emb": e}


# ==========================================================================
# Proposed model
# ==========================================================================
class ViewMixer(nn.Module):
    """View-gated tokenization: one embedding per telemetry view, mixed by an input-dependent gate."""

    def __init__(self, n_g: int, dim: int, g_idx: list[int]):
        super().__init__()
        pairs = [(name, cols) for name, cols in zip(VIEWS, view_slices(g_idx)) if cols]
        self.view_names = [name for name, _ in pairs]
        self.columns = [cols for _, cols in pairs]
        self.view_proj = nn.ModuleList([nn.Linear(len(cols), dim) for cols in self.columns])
        self.gate = nn.Sequential(nn.Linear(n_g, dim), nn.GELU(), nn.Linear(dim, len(pairs)))

    def forward(self, g: Tensor) -> tuple[Tensor, Tensor]:
        toks = torch.stack([proj(g[:, :, cols]) for proj, cols in zip(self.view_proj, self.columns)],
                           dim=2)                                                   # [B, W, V, D]
        gate = torch.softmax(self.gate(g).float(), dim=-1)                          # [B, W, V]
        return (toks * gate.to(toks.dtype).unsqueeze(-1)).sum(dim=2), gate


class MonitorEncoder(nn.Module):
    """Attention among monitors, biased by the P2P adjacency, at every time step."""

    def __init__(self, n_v: int, cfg: Profile, use_adj: bool, node_head: bool, heads: int = 2):
        super().__init__()
        d, dn = cfg.d_model, cfg.d_node
        self.heads, self.use_adj = heads, use_adj
        self.x_proj = nn.Linear(n_v, dn)
        self.blocks = nn.ModuleList([Block(dn, heads, 2 * dn, cfg.dropout) for _ in range(2)])
        self.b_adj = nn.Parameter(torch.zeros(heads))
        self.norm = nn.LayerNorm(dn)
        self.pool = nn.Linear(dn, 1)
        self.fuse = nn.Linear(dn, d)
        self.locator = (nn.Sequential(nn.Linear(2 * dn + d, d), nn.GELU(), nn.Linear(d, 1))
                        if node_head else None)

    def forward(self, x: Tensor, adj: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
        """Returns the monitor states [B, W, M, dn] and their attention summary [B, W, D]."""
        b, w, m = x.shape[0], x.shape[1], x.shape[2]
        h = self.x_proj(x).reshape(b * w, m, -1)
        key = (~mask).to(h.dtype) * NEG                                              # [B, M]
        bias = key.reshape(b, 1, 1, m).expand(b, self.heads, m, m)
        if self.use_adj:
            bias = bias + adj.to(h.dtype).unsqueeze(1) * self.b_adj.to(h.dtype).reshape(1, self.heads, 1, 1)
        bias = bias.unsqueeze(1).expand(b, w, self.heads, m, m).reshape(b * w, self.heads, m, m)
        for blk in self.blocks:
            h = blk(h, bias)
        h = self.norm(h).reshape(b, w, m, -1)
        a = torch.softmax((self.pool(h).squeeze(-1) + key.unsqueeze(1)).float(), dim=-1)
        return h, self.fuse((h * a.to(h.dtype).unsqueeze(-1)).sum(dim=2))


class STRATA(MonitorModel):
    """Spatio-Temporal Retrieval-Augmented Transformer for Attack detection.

    1. View-gated tokenization: every telemetry view (chain, timing, mining,
       transition, timestamp, difficulty, mempool) is embedded separately and
       mixed with an input-dependent gate, which doubles as an explanation of
       which layer of the system triggered the decision.
    2. Graph encoder: attention among monitors biased by the P2P adjacency.
    3. Temporal encoder: convolutional stem + Transformer blocks over time.
    4. Heads: class logits, a projection for supervised-contrastive training
       (it shapes the space used by the retrieval memory) and a per-monitor
       head that localizes the affected nodes.

    The retrieval step itself is non-parametric and lives in ``rag.py``.
    """

    def __init__(self, n_g: int, n_v: int, cfg: Profile, g_idx: list[int] | None = None,
                 use_graph: bool = True, use_adj: bool = True, use_gate: bool = True,
                 node_head: bool = True):
        super().__init__()
        d = cfg.d_model
        if use_gate and g_idx is not None:
            self.embed = ViewMixer(n_g, d, g_idx)
            self.view_names = list(self.embed.view_names)
        else:
            self.embed = nn.Linear(n_g, d)
            self.view_names = []
        self.monitors = MonitorEncoder(n_v, cfg, use_adj, node_head) if use_graph else None
        self.register_buffer("pos", sinusoid(cfg.window, d), persistent=False)
        self.stem = nn.Conv1d(d, d, kernel_size=3, padding=1)
        self.t_blocks = nn.ModuleList([Block(d, cfg.n_heads, 2 * d, cfg.dropout) for _ in range(cfg.n_layers)])
        self.norm = nn.LayerNorm(d)
        self.t_pool = nn.Linear(d, 1)
        self.out = nn.Linear(2 * d, d)
        self.head = nn.Linear(d, N_CLASSES)
        self.proj = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 48))

    def encode_time(self, s: Tensor) -> Tensor:
        """Temporal encoder: [B, W, D] -> window embedding [B, D]."""
        s = s + self.get_buffer("pos")[: s.shape[1]].to(s.dtype)
        s = s + fc.gelu(self.stem(s.transpose(1, 2))).transpose(1, 2)
        for blk in self.t_blocks:
            s = blk(s)
        s = self.norm(s)
        tw = torch.softmax(self.t_pool(s).squeeze(-1).float(), dim=-1).to(s.dtype)      # [B, W]
        return fc.gelu(self.out(torch.cat([(s * tw.unsqueeze(-1)).sum(dim=1), s[:, -1]], dim=-1)))

    def forward(self, g: Tensor, x: Tensor, adj: Tensor, mask: Tensor) -> dict[str, Tensor]:
        out: dict[str, Tensor] = {}
        embed = self.embed
        if isinstance(embed, ViewMixer):
            s, gate = embed(g)
            out["gate"] = gate.mean(dim=1)
        else:
            s = embed(g)
        encoder = self.monitors
        if encoder is None:                                   # ablation: global telemetry only
            e = self.encode_time(s)
        else:
            h, summary = encoder(x, adj, mask)
            e = self.encode_time(s + summary)
            locator = encoder.locator
            if locator is not None:
                ctx = e.unsqueeze(1).expand(-1, h.shape[2], -1)
                out["node_logits"] = locator(torch.cat([h[:, -1], h.mean(dim=1), ctx], dim=-1)).squeeze(-1)
        out["logits"] = self.head(e)
        out["emb"] = e
        out["z"] = fc.normalize(self.proj(e).float(), dim=-1)
        return out


# ==========================================================================
# Factory and uniform call
# ==========================================================================
def build(name: str, n_g: int, n_v: int, cfg: Profile, g_idx: list[int] | None = None,
          use_graph: bool = True, use_adj: bool = True, use_gate: bool = True,
          node_head: bool = True) -> nn.Module:
    """Instantiate a neural model by its registry name (the flags only affect STRATA)."""
    if name == "MLP":
        return MLP(n_g, cfg)
    if name == "CNN1D":
        return CNN1D(n_g, cfg)
    if name in ("LSTM", "GRU", "CNN-LSTM"):
        return Recurrent(n_g, cfg, kind=name.lower())
    if name == "Transformer":
        return TemporalTransformer(n_g, cfg)
    if name == "GCN-GRU":
        return GCNGRU(n_g, n_v, cfg)
    if name == "STRATA":
        return STRATA(n_g, n_v, cfg, g_idx, use_graph, use_adj, use_gate, node_head)
    raise ValueError(f"unknown neural model {name!r}")


def run(model: nn.Module, g: Tensor, x: Tensor | None = None, adj: Tensor | None = None,
        mask: Tensor | None = None) -> dict[str, Tensor]:
    """Call a model with the inputs its family needs."""
    if not getattr(model, "needs_monitors", False):
        return model(g)
    if x is None or adj is None or mask is None:
        raise ValueError("this model needs the per-monitor telemetry, the adjacency and the mask")
    return model(g, x, adj, mask)
