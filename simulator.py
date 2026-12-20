"""Event-driven simulator of a Proof-of-Work blockchain under attack.

The simulator keeps one row per block and one column per node in an
*arrival matrix* ``A[b, n]`` (time at which node ``n`` learns block ``b``,
``inf`` if it has not).  Every node follows the heaviest chain it knows and
keeps the first-seen block on ties, so natural forks, the share of honest
miners that work on an attacker's block (gamma) and reorganizations all
emerge from propagation delays instead of being parameters.

Blockchain structure
    * hash power split among pools attached to nodes of a P2P graph;
    * six regions with regional latencies, per-hop processing, jitter, loss;
    * header timestamps with the median-time-past and future-time-limit rules;
    * Bitcoin-style periodic difficulty retargeting (with its off-by-one);
    * cumulative-work fork choice;
    * an aggregate two-band mempool.

Attacks (see ``AGENTS``): double spending, selfish mining, stubborn mining,
majority attack, time-warp, fork-after-withholding, eclipse, routing
partition, block delay and transaction flooding.

The module only depends on NumPy.
"""
from __future__ import annotations

import heapq
import itertools
import math
from typing import Any

import numpy as np

from config import (
    CHAIN_PROFILES,
    CLASS_ID,
    DIFF_CLAMP,
    DIFF_MAX,
    DIFF_MIN,
    EPOCH_LEN,
    FTL_BLOCKS,
    ID_PROFILES,
    M_MAX,
    MTP_WINDOW,
    N_GLOBAL,
    N_NODE,
    OOD_PROFILE,
)

# Six-region latency table (ms) and node distribution, following the 2019
# Bitcoin settings distributed with the SimBlock simulator (Aoki et al., 2019).
# Order: North America, Europe, South America, Asia-Pacific, Japan, Australia.
# Re-check against the upstream repository before publication.
REGION_LAT_MS = np.array([
    [32, 124, 184, 198, 151, 189],
    [124, 11, 227, 237, 252, 294],
    [184, 227, 88, 325, 301, 322],
    [198, 237, 325, 85, 58, 198],
    [151, 252, 301, 58, 12, 126],
    [189, 294, 322, 198, 126, 16],
], dtype=np.float64)
REGION_P = np.array([0.3316, 0.4998, 0.0090, 0.1177, 0.0224, 0.0195])

BURN_IN = 64            # target intervals simulated before telemetry is recorded
K_SHORT = 24            # main-chain blocks used by short-horizon statistics
K_LUCK = 48             # main-chain blocks used by the pool-luck statistics
W_RATE = 16.0           # target intervals used by rate / stale statistics
P_ANON = 0.03           # probability that an honest block cannot be attributed

# agenda event kinds
OBS, ATT_START, ATT_END, SEEN, BENIGN_ON, BENIGN_OFF, RETRY = range(7)


# ==========================================================================
# Closed-form references used to validate the simulator
# ==========================================================================
def eyal_sirer_revenue(alpha: float, gamma: float) -> float:
    """Relative revenue of SM1 (Eyal and Sirer, 2014, Eq. 8)."""
    a, g = alpha, gamma
    num = a * (1 - a) ** 2 * (4 * a + g * (1 - 2 * a)) - a ** 3
    den = 1 - a * (1 + (2 - a) * a)
    return num / den


def double_spend_success(q: float, z: int, give_up: int | None = None) -> float:
    """Probability that a private branch started at the payment overtakes the
    public chain after ``z`` confirmations (no pre-mining, strictly longer
    branch required).  With ``give_up`` the adversary abandons the race once
    it is that many blocks behind; ``None`` is the infinite race."""
    p = 1.0 - q
    if q >= p and give_up is None:
        return 1.0
    r = p / q
    total = 0.0
    for m in range(z + 1):
        nb = math.comb(m + z - 1, m) * p ** z * q ** m       # attacker has m blocks at z confirmations
        if give_up is None:
            win = (q / p) ** (z - m + 1)
        elif abs(r - 1.0) < 1e-12:
            win = (m - z + give_up) / (give_up + 1.0)
        else:
            win = (r ** (m - z + give_up) - 1.0) / (r ** (give_up + 1) - 1.0)
        total += nb * (1.0 - win)
    return 1.0 - total


# ==========================================================================
# Network helpers
# ==========================================================================
def _apsp(w: np.ndarray) -> np.ndarray:
    """All-pairs shortest paths (Floyd-Warshall, vectorized over rows)."""
    d = w.copy()
    for k in range(d.shape[0]):
        np.minimum(d, d[:, k:k + 1] + d[k:k + 1, :], out=d)
    return d


def _build_graph(rng: np.random.Generator, n: int, deg_out: int, hub: int = -1,
                 hub_factor: float = 1.0) -> np.ndarray:
    """Random peer graph: every node opens ``deg_out`` outbound connections."""
    adj = np.zeros((n, n), dtype=bool)
    for i in range(n):
        k = deg_out if i != hub else round(deg_out * hub_factor)
        k = max(1, min(k, n - 1))
        peers = rng.choice(n - 1, size=k, replace=False)
        peers[peers >= i] += 1
        adj[i, peers] = True
    adj |= adj.T
    # join disconnected components (rare for deg_out >= 3)
    label = -np.ones(n, dtype=np.int64)
    comp = 0
    for s in range(n):
        if label[s] >= 0:
            continue
        stack = [s]
        label[s] = comp
        while stack:
            u = stack.pop()
            for v in np.flatnonzero(adj[u]):
                if label[v] < 0:
                    label[v] = comp
                    stack.append(int(v))
        comp += 1
    reps = [int(np.flatnonzero(label == c)[0]) for c in range(comp)]
    for a, b in itertools.pairwise(reps):
        adj[a, b] = adj[b, a] = True
    return adj


# ==========================================================================
# Adversaries
# ==========================================================================
class Agent:
    """Base class: an adversary that is switched on during the attack window."""

    def __init__(self, sim: Simulation, p: dict):
        self.p = p
        self.node = sim.a_node
        self.miners = [sim.a_mi] if sim.a_mi >= 0 else []
        self.active = False
        self.stats: dict[str, float] = {}

    # -- life cycle ------------------------------------------------------
    def start(self, sim: Simulation, t: float) -> None:
        self.active = True

    def end(self, sim: Simulation, t: float) -> None:
        self.active = False

    # -- hooks -----------------------------------------------------------
    def tip(self, sim: Simulation, mi: int, t: float) -> int | None:
        """Block on which miner ``mi`` works (None = follow the public chain)."""
        return None

    def mine(self, sim: Simulation, mi: int, t: float) -> None:
        sim.mine_honest(mi, t)

    def seen(self, sim: Simulation, b: int, t: float) -> None:
        """A block of somebody else reached the adversary's node."""

    def retry(self, sim: Simulation, t: float) -> None:
        pass

    # -- utilities -------------------------------------------------------
    def pub_tip(self, sim: Simulation, t: float) -> int:
        return sim.tip_of(self.node, t)

    def stamp(self, sim: Simulation, parent: int, t: float) -> float | None:
        """Header timestamp chosen by the adversary (None = honest clock).

        A stealthy adversary (``ts_forge``) post-dates withheld blocks by its
        expected withholding time so that they look fresh when released."""
        if self.p.get("ts_forge"):
            hold = sim.T / max(1e-3, 1.0 - self.p.get("alpha", 0.3))
            return float(t + sim.rng.exponential(0.7 * hold))
        return None


class SelfishAgent(Agent):
    """SM1 (Eyal and Sirer) and the stubborn variants of Nayak et al.

    ``lead_stub``  : with a lead of two, reveal only one block instead of all.
    ``fork_stub``  : keep withholding after winning the next block of a tie.
    ``trail``      : keep mining on the private branch while at most ``trail``
                     blocks behind the public chain.
    """

    def __init__(self, sim, p):
        super().__init__(sim, p)
        self.priv = -1                           # tip of the private branch
        self.unpub: list[int] = []               # withheld blocks, oldest first
        self.racing = False
        self.trailing = False
        self.last_hp = 0                         # public height at the last reaction

    def start(self, sim, t):
        self.active = True
        self.priv = self.pub_tip(sim, t)
        self.unpub = []
        self.racing = False
        self.trailing = False
        self.last_hp = int(sim.hgt[self.priv])

    def tip(self, sim, mi, t):
        return self.priv

    def _reveal(self, sim, t, height=None):
        while self.unpub and (height is None or sim.hgt[self.unpub[0]] <= height):
            sim.publish(self.unpub.pop(0), t)

    def mine(self, sim, mi, t):
        pub = self.pub_tip(sim, t)
        b = sim.new_block(self.priv, mi, t, ts=self.stamp(sim, self.priv, t))
        self.unpub.append(b)
        self.priv = b
        lead = int(sim.hgt[b] - sim.hgt[pub])
        if lead == 1 and self.racing and not self.p.get("fork_stub"):
            self._reveal(sim, t)                 # wins the tie
            self.racing = False
        elif lead >= 1 and self.trailing:
            self._reveal(sim, t)                 # caught up from behind and overtook
            self.trailing = False
            self.racing = False
        self.last_hp = int(sim.hgt[self.pub_tip(sim, t)])

    def seen(self, sim, b, t):
        pub = self.pub_tip(sim, t)
        hp, ha = int(sim.hgt[pub]), int(sim.hgt[self.priv])
        if hp <= self.last_hp:
            return                               # the public chain did not grow
        lead = ha - hp
        if lead < 0:
            own = not sim.is_ancestor(self.priv, pub)
            if own and -lead <= int(self.p.get("trail", 0)):
                self.trailing = True             # trail-stubborn: do not give up yet
            else:
                self.priv = pub
                self.unpub = []
                self.racing = False
                self.trailing = False
        elif lead == 0:
            if self.unpub:
                self._reveal(sim, t, hp)         # match the honest block: tie
                self.racing = True
        elif lead == 1 and not self.p.get("lead_stub"):
            self._reveal(sim, t)                 # reveal everything and win
            self.racing = False
        else:
            self._reveal(sim, t, hp)             # reveal just enough to match
        self.last_hp = int(sim.hgt[self.pub_tip(sim, t)])

    def end(self, sim, t):
        self._reveal(sim, t)                     # cash out whatever is left
        self.active = False


class DoubleSpendAgent(Agent):
    """Private-branch double spending with a confirmation target ``z``.

    With ``alpha > 0.5`` and a large ``z`` this is the history-rewriting
    majority attack (deep reorganization)."""

    def __init__(self, sim, p):
        super().__init__(sim, p)
        self.base = -1                           # public tip when the payment was made
        self.priv = -1
        self.unpub: list[int] = []
        self.attempt = False

    def start(self, sim, t):
        self.active = True
        self.stats = {"attempts": 0.0, "successes": 0.0}
        self._begin(sim, t)

    def _begin(self, sim, t):
        self.base = self.pub_tip(sim, t)
        self.priv = self.base
        self.unpub = []
        self.attempt = True
        self.stats["attempts"] += 1

    def tip(self, sim, mi, t):
        return self.priv if self.attempt else None

    def mine(self, sim, mi, t):
        if not self.attempt:
            sim.mine_honest(mi, t)
            return
        b = sim.new_block(self.priv, mi, t, ts=self.stamp(sim, self.priv, t))
        self.unpub.append(b)
        self.priv = b
        self._check(sim, t)

    def seen(self, sim, b, t):
        if self.attempt:
            self._check(sim, t)

    def _check(self, sim, t):
        pub = self.pub_tip(sim, t)
        conf = int(sim.hgt[pub] - sim.hgt[self.base])
        if conf >= self.p["z"] and sim.wrk[self.priv] > sim.wrk[pub]:
            for b in self.unpub:
                sim.publish(b, t)
            self.stats["successes"] += 1
            if "first_success_interval" not in self.stats:
                self.stats["first_success_interval"] = (t - sim.t_off) / sim.T
            self._finish(sim, t)
        elif sim.hgt[pub] - sim.hgt[self.priv] >= self.p["give_up"]:
            self._finish(sim, t)

    def _finish(self, sim, t):
        self.attempt = False
        self.unpub = []
        lo, hi = self.p.get("pause", (2.0, 8.0))
        sim.push(t + sim.rng.uniform(lo, hi) * sim.T, RETRY, None)

    def retry(self, sim, t):
        if self.active and not self.attempt:
            self._begin(sim, t)

    def end(self, sim, t):
        self.active = False
        self.attempt = False


class MonopolistAgent(Agent):
    """Majority miner that only builds on its own blocks (censorship).

    With ``timewarp`` it also holds header timestamps back and sets only the
    last block of each difficulty period to the real time, which inflates the
    measured period length and drives the difficulty down."""

    def __init__(self, sim, p):
        super().__init__(sim, p)
        self.priv = -1

    def start(self, sim, t):
        self.active = True
        self.priv = self.pub_tip(sim, t)

    def tip(self, sim, mi, t):
        return self.priv

    def stamp(self, sim, parent, t):
        if not self.p.get("timewarp"):
            return None
        h = int(sim.hgt[parent]) + 1
        if (h + 1) % EPOCH_LEN == 0:
            return t
        return float(sim.mtp[parent]) + 1e-3 * sim.T

    def mine(self, sim, mi, t):
        b = sim.new_block(self.priv, mi, t, ts=self.stamp(sim, self.priv, t))
        self.priv = b
        sim.publish(b, t)


class FAWAgent(Agent):
    """Fork-after-withholding (Kwon et al., 2017).

    Part of the adversary's power infiltrates a victim pool.  Full solutions
    found there are withheld and submitted only when an outsider publishes a
    competing block, which forks the chain; otherwise they are discarded
    (plain block withholding)."""

    def __init__(self, sim, p):
        super().__init__(sim, p)
        self.infil = sim.infil_mi
        self.miners = [sim.infil_mi]
        self.victim_label = int(sim.m_label[sim.infil_mi])
        self.own_label = int(sim.m_label[sim.a_mi])
        self.held = -1
        self.stats = {"forks": 0.0, "withheld": 0.0}

    def mine(self, sim, mi, t):
        if mi != self.infil:
            sim.mine_honest(mi, t)
            return
        parent = sim.tip_of(int(sim.m_node[mi]), t)
        self.held = sim.new_block(parent, mi, t, ts=self.stamp(sim, parent, t))
        self.stats["withheld"] += 1

    def seen(self, sim, b, t):
        h = self.held
        if h < 0:
            return
        outsider = int(sim.m_label[sim.mnr[b]]) not in (self.victim_label, self.own_label)
        if sim.par[b] == sim.par[h] and outsider:
            sim.publish(h, t)
            self.stats["forks"] += 1
            self.held = -1
        elif sim.hgt[b] > sim.hgt[sim.par[h]]:
            self.held = -1                       # the chain moved on: solution wasted

    def end(self, sim, t):
        self.active = False
        self.held = -1


class NetAgent(Agent):
    """Network-layer adversary: eclipse, routing partition or block delay."""

    def __init__(self, sim, p):
        super().__init__(sim, p)
        self.miners = []
        self.kind = p["kind"]
        self.vict = np.zeros(sim.N, dtype=bool)
        self.vict[np.asarray(p["victims"], dtype=np.int64)] = True
        self.pending: list[int] = []
        same = self.vict[:, None] == self.vict[None, :]      # used by the partition: no path across the cut
        self.d_part = np.where(same, sim.dsp * 1.15, np.inf)

    def start(self, sim, t):
        self.active = True
        sim.net = self

    def filter(self, sim, b, t, src, arr, jit):
        v = self.vict
        if self.kind == "ecl":
            lag = float(self.p.get("lag", 0.0)) * sim.T     # 0 = blackout, >0 = stale feed
            if v[src]:
                keep = arr[src]
                arr = arr + lag if lag > 0 else np.full(sim.N, np.inf)
                arr[src] = keep
            elif lag > 0:
                arr[v] += lag
            else:
                arr[v] = np.inf
            self.pending.append(b)
        elif self.kind == "part":
            arr = t + self.d_part[src] * jit
            arr[src] = t
            self.pending.append(b)
        else:                                   # delay
            p = self.p
            if v[src]:
                if sim.rng.random() < p["q"]:
                    arr = arr + p["delta"] * sim.T
                    arr[src] = t
            else:
                hit = v & (sim.rng.random(sim.N) < p["q"])
                arr[hit] += p["delta"] * sim.T
        return arr

    def end(self, sim, t):
        self.active = False
        sim.net = None
        for b in self.pending:                   # the cut heals: both sides synchronize
            jit = sim.rng.lognormal(0.0, sim.sig_jit, sim.N)
            sim.deliver(b, t + sim.rng.uniform(0.5, 3.0) + sim.dsp[sim.org[b]] * jit)
        self.pending = []


class FloodAgent(Agent):
    """Transaction flooding of the mempool (dust or priority spam)."""

    def __init__(self, sim, p):
        super().__init__(sim, p)
        self.miners = []

    def start(self, sim, t):
        self.active = True
        sim.tx_lo_mult = self.p.get("lo_mult", 1.0)
        sim.tx_hi_mult = self.p.get("hi_mult", 1.0)

    def end(self, sim, t):
        self.active = False
        sim.tx_lo_mult = 1.0
        sim.tx_hi_mult = 1.0


AGENTS: dict[str, type[Agent]] = {
    "DS": DoubleSpendAgent, "SM": SelfishAgent, "STUB": SelfishAgent, "TW": MonopolistAgent,
    "FAW": FAWAgent, "ECL": NetAgent, "PART": NetAgent, "DELAY": NetAgent, "FLOOD": FloodAgent,
}


def agent_class(cls: str, attack: dict[str, Any]) -> type[Agent]:
    """Adversary of a scenario class; a majority attack either censors or rewrites history."""
    if cls == "MAJ":
        return MonopolistAgent if attack.get("mode") == "censor" else DoubleSpendAgent
    return AGENTS[cls]


# ==========================================================================
# The simulation
# ==========================================================================
class Simulation:
    def __init__(self, scn: dict[str, Any]):
        self.scn = scn
        self.T = float(scn["T"])
        self.L = int(scn["L"])
        self.telemetry = bool(scn.get("telemetry", True))
        seed = int(scn["seed"])
        self.rng = np.random.default_rng([seed, 1])          # dynamics
        rng_top = np.random.default_rng([seed, 2])           # topology / placement
        rng_mon = np.random.default_rng([seed, 3])           # monitor selection
        self.rng_tel = np.random.default_rng([seed, 4])      # block attribution noise
        self.rng_mp = np.random.default_rng([seed, 5])
        self.rng_tail = np.random.default_rng([seed, 701])       # mempool noise
        tau = self.T
        self.N = n = int(scn["N"])
        att = scn.get("attack") or {}
        self.cls = scn["cls"]

        # ---------------- miners -------------------------------------------
        # Entries 0..P-1 are the public pools (entry 0 is the largest one).  Two
        # more entries exist in every scenario so that nothing observable before
        # the attack depends on the scenario class:
        #   EXT  hash power that is not there at the start (rented by an adversary
        #        or brought by a benign newcomer), attached to a relay node;
        #   INF  miners inside pool 0 controlled by a fork-after-withholding adversary.
        shares = np.asarray(scn["pools"], dtype=np.float64)
        shares = shares / shares.sum()
        n_pool = len(shares)
        pool_nodes = rng_top.choice(n, size=n_pool, replace=False)
        ext_node = int(rng_top.choice(np.setdiff1d(np.arange(n), pool_nodes)))
        ext, inf = n_pool, n_pool + 1
        m_node = [int(x) for x in pool_nodes] + [ext_node, int(pool_nodes[0])]
        m_label = list(range(n_pool)) + [n_pool, 0]
        m_role = [0] * (n_pool + 2)              # 0 honest, 1 adversary, 2 infiltration
        h_base = list(shares) + [0.0, 0.0]
        self.a_mi, self.infil_mi, self.a_node = -1, -1, -1
        self.ext_mi = ext
        mode = att.get("attacker", "")
        alpha = float(att.get("alpha", 0.0))
        rented = mode == "external"
        if mode == "big":                        # the largest pool misbehaves
            self.a_mi, self.a_node = 0, int(pool_nodes[0])
            m_role[0] = 1
        elif mode == "external":                 # hash power rented for the attack
            self.a_mi, self.a_node = ext, ext_node
            m_role[ext] = 1
            h_base[ext] = alpha / (1.0 - alpha)
        elif mode == "faw":                      # pool 1 infiltrates pool 0
            f = float(att["infil_frac"])
            self.a_mi, self.a_node, self.infil_mi = 1, int(pool_nodes[1]), inf
            m_role[1], m_role[inf] = 1, 2
            h_base[inf] = f * shares[0]
            h_base[0] = (1.0 - f) * shares[0]
        self.m_node = np.asarray(m_node, dtype=np.int64)
        self.m_label = np.asarray(m_label, dtype=np.int64)
        self.m_role = np.asarray(m_role, dtype=np.int64)
        self.h_base = np.asarray(h_base, dtype=np.float64)
        self.h_mult = np.ones(len(h_base))
        self.h_on = np.ones(len(h_base))
        self.h_on[ext] = 0.0                     # switched on by the attack or by a newcomer event
        self.n_m = len(h_base)
        self.rented = rented
        clock = float(scn.get("clock_sigma", 0.01)) * tau
        self.m_clock = np.clip(rng_top.normal(0.0, clock, self.n_m), -30.0, 30.0)
        self.ts_sigma = 0.004 * tau
        # hash shares declared to the public (pool dashboards); EXT is unknown
        declared = np.zeros(n_pool + 1)
        declared[:n_pool] = shares
        self.declared = declared
        self.decl_lab = np.flatnonzero(declared >= 0.05)

        # ---------------- network ------------------------------------------
        self.adj = _build_graph(rng_top, n, int(scn["deg_out"]), int(pool_nodes[0]),
                                float(scn.get("hub", 1.0)))
        self.region = rng_top.choice(6, size=n, p=REGION_P)
        if scn.get("ideal_net"):
            w = np.where(self.adj, float(scn.get("ideal_delay", 1e-4)), np.inf)
            if scn.get("ideal_fast_node", -1) >= 0:       # one node with near-zero links to all
                fn = int(scn["ideal_fast_node"])
                w[fn, :] = 1e-4
                w[:, fn] = 1e-4
        else:
            lat = REGION_LAT_MS[self.region[:, None], self.region[None, :]] / 1000.0
            noise = rng_top.uniform(0.8, 1.3, size=(n, n))
            noise = (noise + noise.T) / 2.0
            w = np.where(self.adj, lat * noise * float(scn["stress"]) + float(scn["hop_proc"]), np.inf)
        np.fill_diagonal(w, 0.0)
        self.dsp = _apsp(w)
        self.sig_jit = float(scn.get("jitter", 0.25))
        self.p_loss = float(scn.get("p_loss", 0.0))
        self.retx = float(scn.get("retx", 1.5))
        self.net_stress = 1.0
        self.net: NetAgent | None = None
        self.react = float(scn.get("react", 0.02))
        self.ftl = FTL_BLOCKS * tau

        # ---------------- monitors -----------------------------------------
        # The gateway of the largest pool and the relay used by external hash
        # power are never vantage points, whatever the scenario.
        cand = np.setdiff1d(np.arange(n), [int(pool_nodes[0]), ext_node])
        want = []  # monitoring deployment is independent of victim identities
        m = min(int(scn.get("n_mon", M_MAX)), len(cand), M_MAX)
        want = want[:m]
        others = np.setdiff1d(cand, want)
        pick = rng_mon.permutation(others)[:m - len(want)]
        self.mon = np.sort(np.concatenate([np.asarray(want, dtype=np.int64), pick.astype(np.int64)]))
        self.all_nodes = np.arange(n)

        # ---------------- blocks -------------------------------------------
        cap = 1024
        self.par = np.zeros(cap, dtype=np.int64)
        self.hgt = np.zeros(cap, dtype=np.int64)
        self.dif = np.ones(cap)
        self.ndif = np.ones(cap)
        self.wrk = np.zeros(cap)
        self.tm = np.zeros(cap)
        self.ts = np.zeros(cap)
        self.mtp = np.zeros(cap)
        self.lab = np.full(cap, -1, dtype=np.int64)
        self.mnr = np.zeros(cap, dtype=np.int64)
        self.org = np.zeros(cap, dtype=np.int64)
        self.adv = np.zeros(cap, dtype=bool)
        self.A = np.full((cap, n), np.inf)
        self.A[0] = 0.0
        self.nb = 1
        self.lo = 0

        # ---------------- mempool ------------------------------------------
        mp = scn.get("mempool", {})
        self.lam_hi = float(mp.get("lam_hi", 0.7))
        self.lam_lo = float(mp.get("lam_lo", 0.1))
        self.back_hi = float(mp.get("back0", 0.3))
        self.back_lo = 0.2
        self.tx_hi_mult = 1.0
        self.tx_lo_mult = 1.0
        self.bursts: list[tuple[float, float, float]] = []
        self.full_ema = 0.7

        # ---------------- agenda -------------------------------------------
        self.agenda: list[tuple[float, int, int, Any]] = []
        self._seq = 0
        self.t_off = BURN_IN * tau
        for k in range(1, self.L + 1):
            self.push(self.t_off + k * tau, OBS, k)
        self.agent: Agent | None = None
        self.released: list[float] = []          # times at which the adversary released a block
        if self.cls != "NORMAL":
            self.agent = agent_class(self.cls, att)(self, att)
            self.push(self.t_off + att["t0"] * tau, ATT_START, None)
            self.push(self.t_off + att["t1"] * tau, ATT_END, None)
        for ev in scn.get("benign", []):
            self.push(self.t_off + ev["t0"] * tau, BENIGN_ON, ev)
            self.push(self.t_off + ev["t1"] * tau, BENIGN_OFF, ev)

        # ---------------- outputs ------------------------------------------
        self.G = np.zeros((self.L, N_GLOBAL), dtype=np.float32)
        self.X = np.zeros((self.L, M_MAX, N_NODE), dtype=np.float32)
        self.prev_tips = np.zeros(len(self.mon), dtype=np.int64)
        self.prev_ref = 0
        self.reorg_hist: list[float] = []
        self.deg = self.adj.sum(axis=1) / max(1.0, float(self.adj.sum(axis=1).max()))
        self.is_miner = np.zeros(n)
        self.is_miner[pool_nodes] = 1.0

    # ------------------------------------------------------------------ utils
    def push(self, t: float, kind: int, payload: Any) -> None:
        self._seq += 1
        heapq.heappush(self.agenda, (float(t), self._seq, kind, payload))

    def _grow(self) -> None:
        cap = len(self.par)
        for name in ("par", "hgt", "dif", "ndif", "wrk", "tm", "ts", "mtp", "lab", "mnr", "org", "adv"):
            old = getattr(self, name)
            new = np.zeros(cap * 2, dtype=old.dtype)
            new[:cap] = old
            setattr(self, name, new)
        a = np.full((cap * 2, self.N), np.inf)
        a[:cap] = self.A
        self.A = a

    def tips(self, nodes: np.ndarray, t: float) -> np.ndarray:
        """Heaviest known block of each node at time ``t`` (first seen wins ties)."""
        lo, nb = self.lo, self.nb
        aw = self.A[lo:nb][:, nodes]
        known = aw <= t
        w = np.where(known, self.wrk[lo:nb, None], -1.0)
        best = w.max(axis=0)
        arr = np.where(known & (w >= best[None, :]), aw, np.inf)
        return arr.argmin(axis=0) + lo

    def tip_of(self, node: int, t: float) -> int:
        return int(self.tips(np.array([node]), t)[0])

    def is_ancestor(self, a: int, b: int) -> bool:
        """True if ``a`` is ``b`` or one of its ancestors."""
        par, hgt = self.par, self.hgt
        x = b
        while hgt[x] > hgt[a]:
            x = par[x]
        return bool(x == a)

    def _mtp(self, b: int) -> float:
        v = []
        x = b
        for _ in range(MTP_WINDOW):
            v.append(float(self.ts[x]))
            if x == 0:
                break
            x = int(self.par[x])
        v.sort()
        return v[len(v) // 2]

    def _retarget(self, b: int) -> float:
        """Difficulty of the next period (Bitcoin rule: time between the first
        and the last block of the period, clamped to a factor of four)."""
        x = b
        for _ in range(EPOCH_LEN - 1):
            x = int(self.par[x])
        target = EPOCH_LEN * self.T
        span = min(max(float(self.ts[b] - self.ts[x]), target / DIFF_CLAMP), target * DIFF_CLAMP)
        return float(min(max(self.dif[b] * target / span, DIFF_MIN), DIFF_MAX))

    # ------------------------------------------------------------- block life
    def new_block(self, parent: int, mi: int, t: float, ts=None) -> int:
        """Create a block that nobody has received yet."""
        b = self.nb
        if b == len(self.par):
            self._grow()
        self.nb += 1
        parent = int(parent)
        h = int(self.hgt[parent]) + 1
        d = float(self.ndif[parent])
        self.par[b] = parent
        self.hgt[b] = h
        self.dif[b] = d
        self.wrk[b] = self.wrk[parent] + d
        self.tm[b] = t
        self.mnr[b] = mi
        self.org[b] = self.m_node[mi]
        self.adv[b] = self.m_role[mi] != 0
        lab = int(self.m_label[mi])
        if self.m_role[mi] == 0 and self.rng_tel.random() < P_ANON:
            lab = -1
        self.lab[b] = lab
        if ts is None:
            ts = t + self.m_clock[mi] + self.rng.normal(0.0, self.ts_sigma)
        self.ts[b] = max(float(ts), float(self.mtp[parent]) + 1e-3 * self.T)
        self.mtp[b] = self._mtp(b)
        self.ndif[b] = self._retarget(b) if (h + 1) % EPOCH_LEN == 0 else d
        self.A[b] = np.inf
        return b

    def deliver(self, b: int, arr: np.ndarray, notify: bool = False) -> None:
        """Register candidate arrival times of block ``b`` (earliest one wins)."""
        arr = np.maximum(arr, self.A[self.par[b]])          # never before the parent
        arr = np.maximum(arr, self.ts[b] - self.ftl)         # future-time-limit rule
        old = self.A[b]
        new = np.minimum(old, arr)
        self.A[b] = new
        ag = self.agent
        if notify and ag is not None and ag.node >= 0 and np.isfinite(new[ag.node]):
            self.push(new[ag.node] + self.react, SEEN, b)

    def propagate(self, b: int, t: float, src: int, notify: bool = False) -> None:
        jit = self.rng.lognormal(0.0, self.sig_jit, self.N)
        arr = t + self.dsp[src] * jit * self.net_stress
        if self.p_loss > 0.0:
            lost = self.rng.random(self.N) < self.p_loss
            arr = arr + lost * self.rng.exponential(self.retx, self.N)
        if self.scn.get("heavy_tail", False):
            # Frozen stress model, not fitted to the real arrival dataset.
            hit = self.rng_tail.random(self.N) < 0.12
            arr += hit * np.minimum(120.0, 3.0 * (1 + self.rng_tail.pareto(1.5, self.N)))
        arr[src] = t
        if self.net is not None:
            arr = self.net.filter(self, b, t, src, arr, jit)
        self.deliver(b, arr, notify)

    def publish(self, b: int, t: float) -> None:
        """An adversary releases one of its blocks."""
        self.released.append(t)
        self.propagate(b, t, int(self.org[b]), notify=False)

    def mine_honest(self, mi: int, t: float) -> None:
        node = int(self.m_node[mi])
        b = self.new_block(self.tip_of(node, t), mi, t)
        self.propagate(b, t, node, notify=True)

    # ------------------------------------------------------------------ loop
    def run(self) -> Simulation:
        tau = self.T
        ag = self.agenda
        t = 0.0
        while True:
            parents = self.tips(self.m_node, t)
            agent = self.agent
            if agent is not None and agent.active:
                for mi in agent.miners:
                    own_tip = agent.tip(self, mi, t)
                    if own_tip is not None:
                        parents[mi] = own_tip
            rates = self.h_base * self.h_mult * self.h_on / (self.ndif[parents] * tau)
            cum = np.cumsum(rates)
            total = float(cum[-1])
            t_next = t + self.rng.exponential(1.0 / total) if total > 0 else np.inf
            if ag and ag[0][0] <= t_next:
                t, _, kind, payload = heapq.heappop(ag)
                if self._handle(kind, payload, t):
                    break
                continue
            t = t_next
            mi = int(np.searchsorted(cum, self.rng.random() * total, side="right"))
            mi = min(mi, self.n_m - 1)
            if self.m_role[mi] != 0 and agent is not None and agent.active:
                agent.mine(self, mi, t)
            else:
                self.mine_honest(mi, t)
        return self

    def _handle(self, kind: int, payload: Any, t: float) -> bool:
        agent = self.agent
        if kind == OBS:
            self._observe(int(payload), t)
            return int(payload) >= self.L
        if kind == SEEN:
            if agent is not None and agent.active:
                agent.seen(self, int(payload), t)
        elif kind == ATT_START:
            if self.rented:
                self.h_on[self.ext_mi] = 1.0
            if agent is not None:
                agent.start(self, t)
        elif kind == ATT_END:
            if agent is not None:
                agent.end(self, t)
            if self.rented:
                self.h_on[self.ext_mi] = 0.0
        elif kind == RETRY:
            if agent is not None:
                agent.retry(self, t)
        elif kind in (BENIGN_ON, BENIGN_OFF):
            self._benign(payload, kind == BENIGN_ON)
        return False

    def _benign(self, ev: dict, on: bool) -> None:
        """Benign confounders: hash-rate shocks, slow network, traffic bursts."""
        kind = ev["type"]
        if kind in ("hash_drop", "hash_surge"):
            idx = np.asarray(ev["miners"], dtype=np.int64)
            f = float(ev["factor"])
            self.h_mult[idx] = self.h_mult[idx] * f if on else self.h_mult[idx] / f
        elif kind == "newcomer":                 # an unknown honest miner joins for a while
            if not self.rented:
                self.h_base[self.ext_mi] = float(ev["factor"])
                self.h_on[self.ext_mi] = 1.0 if on else 0.0
        elif kind == "net_slow":
            f = float(ev["factor"])
            self.net_stress = self.net_stress * f if on else self.net_stress / f
        elif kind == "tx_burst" and on:
            self.bursts.append((self.t_off + ev["t0"] * self.T, self.t_off + ev["t1"] * self.T,
                                float(ev["factor"])))

    # ------------------------------------------------------------- telemetry
    def _walk(self, b: int, k: int) -> np.ndarray:
        out = np.empty(k, dtype=np.int64)
        par = self.par
        n, x = 0, int(b)
        while n < k:
            out[n] = x
            n += 1
            if x == 0:
                break
            x = int(par[x])
        return out[:n]

    def _reorg_depth(self, a: int, b: int) -> int:
        """Blocks of the chain ending in ``a`` that are not in the chain of ``b``."""
        if a == b:
            return 0
        par, hgt = self.par, self.hgt
        x, y = int(b), int(a)
        while hgt[x] > hgt[y]:
            x = int(par[x])
        if x == y:
            return 0
        while hgt[y] > hgt[x]:
            y = int(par[y])
        while x != y:
            x = int(par[x])
            y = int(par[y])
        return int(hgt[a] - hgt[x])

    def _observe(self, k: int, t: float) -> None:
        tau = self.T
        all_tips = self.tips(self.all_nodes, t)
        # sliding window of blocks that can still become somebody's tip
        thr = self.wrk[all_tips].min()
        lo_w = int(np.argmax(self.wrk[: self.nb] >= thr))
        lo_t = int(np.searchsorted(self.tm[: self.nb], t - 80.0 * tau))
        self.lo = min(lo_w, lo_t)
        if not self.telemetry:
            return
        mon = self.mon
        m = len(mon)
        tips = all_tips[mon]
        hg = self.hgt[tips].astype(np.float64)
        hdef = hg.max() - hg
        uniq, cnt = np.unique(tips, return_counts=True)
        order = np.lexsort((uniq, -self.wrk[uniq], -cnt))
        ref = int(uniq[order[0]])
        cons = cnt[order[0]] / m
        second = cnt[order[1]] / m if len(uniq) > 1 else 0.0

        lo, nb = self.lo, self.nb
        recent_blocks = nb - int(np.searchsorted(self.tm[:nb], t - (W_RATE + 4.0) * tau))
        chain = self._walk(ref, int(min(max(recent_blocks + 32, 72), 400)))
        fs_chain = self.A[np.ix_(chain, mon)].min(axis=1)
        aw = self.A[lo:nb][:, mon]
        fs = aw.min(axis=1)
        seen = fs <= t
        main = np.zeros(nb - lo, dtype=bool)
        main[chain[chain >= lo] - lo] = True
        new = seen & (fs > t - tau)
        recent = seen & (fs > t - W_RATE * tau)
        n_new_main = int((new & main).sum())
        rate_ratio = float((recent & main).sum()) / W_RATE

        g = np.zeros(N_GLOBAL)
        # ---- chain-state view
        g[0], g[1], g[2] = hdef.mean(), hdef.max(), hdef.std()
        g[3], g[4], g[5] = len(uniq), cons, second
        # ---- timing view
        iv = np.maximum(np.diff(fs_chain[::-1]), 0.0)
        g[6] = (t - fs_chain[0]) / tau
        g[7] = new.sum()
        if len(iv):
            ivk = iv[-K_SHORT:] / tau
            g[8], g[9], g[10], g[11] = ivk[-1], ivk.mean(), ivk.std(), ivk.min()
            g[13] = (ivk < 0.05).mean()
        else:
            g[8] = g[9] = g[11] = 1.0
        g[12] = rate_ratio
        # ---- mining view
        labs = self.lab[chain[:K_SHORT]]
        n = len(labs)
        known = labs[labs >= 0]
        n_unk = n - len(known)
        if len(known):
            _, c = np.unique(known, return_counts=True)
            g[14] = (len(c) + n_unk) / n
            g[15] = c.max() / n
            g[16] = float(((c / n) ** 2).sum()) + n_unk / n ** 2
        else:
            g[14], g[15], g[16] = 1.0, 1.0 / n, 1.0 / n
        run = best = 1
        for i in range(1, n):
            run = run + 1 if (labs[i] >= 0 and labs[i] == labs[i - 1]) else 1
            best = max(best, run)
        g[17] = best / n
        labs_l = self.lab[chain[:K_LUCK]]
        nl = len(labs_l)
        if nl >= 12 and len(self.decl_lab):
            s = self.declared[self.decl_lab]
            obs = (labs_l[None, :] == self.decl_lab[:, None]).sum(axis=1)
            z = np.clip((obs - nl * s) / np.sqrt(nl * s * (1.0 - s)), -8.0, 8.0)
            g[18], g[19] = z.min(), z.max()
        g[20] = float(((labs < 0) | (self.declared[np.maximum(labs, 0)] <= 0.0)).mean())
        # ---- transition view
        changed = tips != self.prev_tips
        depth = np.zeros(m)
        cache: dict[tuple[int, int], int] = {}
        for j in np.flatnonzero(changed):
            key = (int(self.prev_tips[j]), int(tips[j]))
            if key not in cache:
                cache[key] = self._reorg_depth(*key)
            depth[j] = cache[key]
        g[21] = changed.mean()
        g[22] = (new & ~main).sum()
        g[23] = float((recent & ~main).sum()) / max(1.0, float(recent.sum()))
        g[24] = (depth > 0).mean()
        g[25] = depth.max()
        g[26] = depth.mean()
        g[27] = self._reorg_depth(self.prev_ref, ref)
        self.reorg_hist.append(float(g[24] > 0))
        g[28] = float(np.mean(self.reorg_hist[-8:]))
        # ---- timestamp view
        ck = chain[:K_SHORT]
        lag = np.clip((fs_chain[: len(ck)] - self.ts[ck]) / tau, -20.0, 400.0)
        g[29], g[30], g[31] = lag.mean(), lag.max(), lag.min()
        g[32] = (self.ts[ck] < self.ts[self.par[ck]]).mean()
        g[33] = min((t - self.mtp[ref]) / tau, 500.0)
        # ---- difficulty view
        old = chain[min(len(chain) - 1, K_LUCK - 1)]
        g[34] = math.log(self.dif[ref] / self.dif[old])
        g[35] = math.log(self.dif[ref] * rate_ratio + 0.05)
        # ---- mempool view
        g[36:42] = self._mempool(t, n_new_main)
        self.G[k - 1] = g

        # ---- per-monitor view
        x = np.zeros((m, N_NODE))
        x[:, 0] = hdef
        x[:, 1] = np.minimum((t - self.A[tips, mon]) / tau, 100.0)
        x[:, 2] = tips == ref
        x[:, 3] = changed
        a_ref = self.A[ref, mon]
        x[:, 4] = np.clip(np.where(a_ref <= t, a_ref - fs_chain[0], t - fs_chain[0]) / tau, 0.0, 50.0)
        inw = (aw > t - W_RATE * tau) & (aw <= t)
        x[:, 5] = (inw & ~main[:, None]).sum(axis=0)
        x[:, 6] = depth
        x[:, 7] = self.is_miner[mon]
        x[:, 8] = self.deg[mon]
        self.X[k - 1, :m] = x
        self.prev_tips = tips
        self.prev_ref = ref

    def _mempool(self, t: float, n_new_main: int) -> np.ndarray:
        """Two-band backlog (in block capacities): priority and low-fee."""
        burst = 1.0
        for t0, t1, peak in self.bursts:
            if t0 <= t <= t1:                    # triangular ramp of an organic burst
                u = (t - t0) / max(1e-9, t1 - t0)
                burst += (peak - 1.0) * (1.0 - abs(2.0 * u - 1.0))
        rng = self.rng_mp
        arr_hi = max(0.0, self.lam_hi * burst * self.tx_hi_mult * (1.0 + 0.15 * rng.normal()))
        arr_lo = max(0.0, self.lam_lo * self.tx_lo_mult * (1.0 + 0.25 * rng.normal()))
        self.back_hi += arr_hi
        self.back_lo += arr_lo
        cap = float(n_new_main)
        take_hi = min(self.back_hi, cap)
        self.back_hi -= take_hi
        take_lo = min(self.back_lo, cap - take_hi)
        self.back_lo -= take_lo
        self.back_lo *= 0.985                    # low-fee transactions expire slowly
        if n_new_main > 0:
            self.full_ema = 0.7 * self.full_ema + 0.3 * (take_hi + take_lo) / n_new_main
        total = self.back_hi + self.back_lo
        fee = math.log1p(3.0 * max(self.back_hi - 0.5, 0.0) + 0.3 * min(self.back_lo, 5.0))
        return np.array([
            math.log1p(total),
            self.back_lo / (total + 1e-6),
            fee * (1.0 + 0.05 * rng.normal()),
            self.full_ema,
            math.log((arr_hi + arr_lo) / (self.lam_hi + self.lam_lo) + 1e-3),
            math.log1p(self.back_hi + 0.2 * self.back_lo),
        ])

    # --------------------------------------------------------------- results
    def _exposure(self, active: np.ndarray) -> np.ndarray:
        """Adversarial actions that reach the network, per observation (ground truth, never a model input).

        A withholding adversary (selfish and stubborn mining, double spending, fork-after-withholding)
        acts on the network only when it releases a block: the count of releases in each observation
        interval.  Every other attack acts continuously: one per observation while it is active."""
        if not isinstance(self.agent, (SelfishAgent, DoubleSpendAgent, FAWAgent)):
            return active.astype(np.int16)
        slot = np.ceil((np.asarray(self.released, dtype=np.float64) - self.t_off) / self.T).astype(np.int64) - 1
        slot = slot[(slot >= 0) & (slot < self.L)]
        return np.bincount(slot, minlength=self.L).astype(np.int16)

    def result(self) -> dict[str, Any]:
        scn, tau = self.scn, self.T
        att = scn.get("attack") or {}
        length = self.L
        y = np.zeros(length, dtype=np.int8)
        node_y = np.zeros((length, M_MAX), dtype=np.uint8)
        exposure = np.zeros(length, dtype=np.int16)
        m = len(self.mon)
        if self.cls != "NORMAL":
            k = np.arange(1, length + 1, dtype=np.float64)
            active = (k >= att["t0"]) & (k <= att["t1"])
            y[active] = CLASS_ID[self.cls]
            exposure = self._exposure(active)
            y[(k > att["t1"]) & (k <= att["t1"] + scn.get("grace", 4))] = -1
            if "victims" in att:
                vm = np.isin(self.mon, np.asarray(att["victims"]))
                node_y[np.ix_(np.flatnonzero(active), np.flatnonzero(vm))] = 1
        adj = np.zeros((M_MAX, M_MAX), dtype=np.uint8)
        adj[:m, :m] = self.adj[np.ix_(self.mon, self.mon)]
        mask = np.zeros(M_MAX, dtype=bool)
        mask[:m] = True

        # ground truth used for validation and reporting (never fed to a model)
        t_end = self.t_off + length * tau
        final = self.tips(self.all_nodes, t_end)
        uniq, cnt = np.unique(final, return_counts=True)
        ref = int(uniq[np.argmax(cnt)])
        on_main = np.zeros(self.nb, dtype=bool)
        x = ref
        while True:
            on_main[x] = True
            if x == 0:
                break
            x = int(self.par[x])
        tm = self.tm[: self.nb]
        rec = tm > self.t_off
        public = np.isfinite(self.A[: self.nb]).any(axis=1)
        if self.cls != "NORMAL":
            win = (tm >= self.t_off + att["t0"] * tau) & (tm <= self.t_off + att["t1"] * tau)
        else:
            win = rec
        main_win = on_main & win
        meta = {
            "seed": int(scn["seed"]), "cls": self.cls, "regime": scn.get("regime", "id"),
            "profile": scn.get("profile", ""), "T": tau, "N": self.N, "n_mon": m,
            "t0": float(att.get("t0", -1)), "t1": float(att.get("t1", -1)),
            "alpha": float(att.get("alpha", 0.0)), "variant": str(att.get("variant", "")),
            "n_blocks": int(rec.sum()),
            "stale_rate": float((rec & public & ~on_main).sum() / max(1, (rec & public).sum())),
            "adv_share": float((main_win & self.adv[: self.nb]).sum() / max(1, main_win.sum())),
            "mean_interval": float(length * tau / max(1, (rec & on_main).sum()) / tau),
            "final_difficulty": float(self.dif[ref]),
            "n_benign": len(scn.get("benign", [])),
            "n_victim_mon": int(node_y.max(axis=0).sum()),
        }
        if self.agent is not None:
            meta.update({f"agent_{k}": float(v) for k, v in self.agent.stats.items()})
        out = {"G": self.G, "X": self.X, "adj": adj, "mask": mask, "y": y, "node_y": node_y, "meta": meta,
               "exposure": exposure}
        if scn.get("headers"):
            # Canonical chain as any honest node stores it: public header data only.
            ids = np.flatnonzero(on_main)[1:]                 # creation order = height order
            lab = np.zeros(len(ids), dtype=np.int8)
            if self.cls != "NORMAL":
                lab[win[ids]] = CLASS_ID[self.cls]
            # Stale blocks that were published (what a stale-block tracker records), per height.
            hmax = int(self.hgt[: self.nb].max()) + 1
            stale_at = np.bincount(self.hgt[: self.nb][public & ~on_main].astype(np.int64), minlength=hmax)
            arr = np.where(np.isfinite(self.A[ids]), self.A[ids], np.nan)
            first = np.nanmin(arr, axis=1)
            out["headers"] = {"height": self.hgt[ids].copy(), "timestamp": self.ts[ids].copy(),
                              "first_seen": first, "miner": self.lab[ids].copy(),
                              "difficulty": self.dif[ids].copy(), "label": lab,
                              "recorded": tm[ids] > self.t_off, "adversarial": self.adv[ids].copy(),
                              "stale": stale_at[self.hgt[ids].astype(np.int64)].astype(np.int16),
                              "observer_spread": np.nanmax(arr[:, self.mon], axis=1) - np.nanmin(arr[:, self.mon], axis=1),
                              "observer_count": np.isfinite(arr[:, self.mon]).sum(axis=1),
                              "observer_arrivals": arr[:, self.mon],
                              "spread_p50": np.nanmedian(arr, axis=1) - first,
                              "spread_p90": np.nanpercentile(arr, 90, axis=1) - first}
        return out


def simulate(scn: dict[str, Any]) -> dict[str, Any]:
    """Run one scenario and return its telemetry, labels and metadata."""
    return Simulation(scn).run().result()


# ==========================================================================
# Scenario sampling
# ==========================================================================
def _u(rng, lo, hi):
    return float(rng.uniform(lo, hi))


def _either(rng, a, b):
    """Uniform draw from one of two disjoint ranges (used by OOD regimes)."""
    lo, hi = a if rng.random() < 0.5 else b
    return float(rng.uniform(lo, hi))


def sample_scenario(cls: str, seed: int, regime: str = "id", length: int = 288,
                    n_mon: int = M_MAX, grace: int = 4) -> dict[str, Any]:
    """Draw every parameter of one simulation.

    ``regime`` is ``id`` or one of: ``ood_attack`` (unseen attacker strength
    and unseen stubborn policies), ``ood_network`` (stressed propagation),
    ``ood_combined``, ``ood_stealth`` (forged timestamps, low-and-slow network
    attacks) and ``ood_profile`` (chain profile never seen in training).

    Everything that is observable before the attack starts (pool shares,
    topology, monitors) is drawn from the same distribution for every class,
    so a detector cannot guess the scenario from the pre-attack telemetry."""
    if length < 180:
        raise ValueError("length must be at least 180 observations (attack onset is drawn after step 64)")
    rng = np.random.default_rng([seed, 17])
    ood_att = regime in ("ood_attack", "ood_combined")
    ood_net = regime in ("ood_network", "ood_combined")
    stealth = regime == "ood_stealth"
    profile = OOD_PROFILE if regime == "ood_profile" else str(rng.choice(ID_PROFILES))
    prof = CHAIN_PROFILES[profile]
    n = int(rng.integers(24, 49))
    n_pool = int(rng.integers(8, 15))
    beta = _u(rng, 0.20, 0.45)                    # share of the largest pool
    if ood_att and cls in ("DS", "SM", "STUB"):
        beta = _either(rng, (0.10, 0.19), (0.46, 0.49))
    rest = 1.0 / np.arange(1, n_pool) ** _u(rng, 0.5, 1.4)
    pools = [beta] + (rest / rest.sum() * (1.0 - beta)).tolist()
    scn: dict[str, Any] = {
        "seed": int(seed), "cls": cls, "regime": regime, "profile": profile, "T": prof["T"],
        "L": int(length), "N": n, "deg_out": int(rng.integers(3, 6)), "pools": pools,
        "hub": _u(rng, 1.0, 3.0), "n_mon": int(n_mon), "grace": int(grace),
        "hop_proc": _u(rng, *prof["hop_proc"]),
        "stress": _u(rng, 3.0, 8.0) if ood_net else float(np.clip(rng.lognormal(0.0, 0.25), 0.6, 2.0)),
        "p_loss": _u(rng, 0.05, 0.15) if ood_net else _u(rng, 0.0, 0.03),
        "jitter": 0.5 if ood_net else 0.25,
        "mempool": {"lam_hi": _u(rng, 0.55, 0.85), "lam_lo": _u(rng, 0.05, 0.15), "back0": _u(rng, 0.0, 0.6)},
    }
    t0 = _u(rng, 64.0, min(150.0, length - 110.0))
    t1 = min(t0 + _u(rng, 60.0, 130.0), length - 8.0)

    # ---- benign confounders ------------------------------------------------
    # Identical count distribution for every class; keep nuisance RNG independent.
    attack_rng = rng
    rng = np.random.default_rng([seed, 1701])
    n_ev = int(rng.choice([0, 1, 2], p=[0.35, 0.40, 0.25]))
    benign = []
    kinds = ["hash_drop", "hash_surge", "newcomer", "net_slow", "tx_burst"]
    for _ in range(n_ev):
        kind = str(rng.choice(kinds, p=[0.25, 0.10, 0.15, 0.30, 0.20]))
        b0 = _u(rng, 20.0, length - 60.0)
        ev: dict[str, Any] = {"type": kind, "t0": b0}
        k = int(rng.integers(1, max(2, n_pool // 3)))
        if kind == "hash_drop":
            ev.update(miners=[int(i) for i in rng.choice(n_pool, size=k, replace=False)],
                      factor=_u(rng, 0.05, 0.4), t1=b0 + _u(rng, 20.0, 80.0))
        elif kind == "hash_surge":
            ev.update(miners=[int(i) for i in rng.choice(n_pool, size=k, replace=False)],
                      factor=_u(rng, 1.5, 3.0), t1=b0 + _u(rng, 20.0, 80.0))
        elif kind == "newcomer":
            ev.update(factor=_u(rng, 0.10, 0.50), t1=b0 + _u(rng, 20.0, 80.0))
        elif kind == "net_slow":
            ev.update(factor=_u(rng, 2.0, 5.0) * (2.0 if ood_net else 1.0), t1=b0 + _u(rng, 15.0, 60.0))
        else:
            ev.update(factor=_u(rng, 1.6, 3.0), t1=b0 + _u(rng, 10.0, 40.0))
        benign.append(ev)
    scn["heavy_tail"] = regime == "ood_tail"
    scn["benign"] = benign
    rng = attack_rng
    if cls == "NORMAL":
        return scn

    # ---- adversary -----------------------------------------------------------
    att: dict[str, Any] = {"t0": t0, "t1": t1}
    if cls == "DS":
        ext = bool(rng.random() < 0.3)
        a = (_either(rng, (0.10, 0.19), (0.46, 0.49)) if ood_att else _u(rng, 0.20, 0.45)) if ext else beta
        att.update(attacker="external" if ext else "big", alpha=a,
                   z=int(rng.choice([1, 8]) if ood_att else rng.choice([2, 3, 4, 6])),
                   give_up=int(rng.integers(6, 12)), ts_forge=stealth)
    elif cls in ("SM", "STUB"):
        att.update(attacker="big", alpha=beta, ts_forge=stealth)
        if cls == "STUB":
            seen_pol = [("L",), ("F",), ("T1",), ("L", "F")]
            new_pol = [("L", "T1"), ("F", "T1"), ("L", "F", "T1"), ("T2",)]
            pol = (new_pol if ood_att else seen_pol)[int(rng.integers(0, 4))]
            att.update(lead_stub="L" in pol, fork_stub="F" in pol,
                       trail=2 if "T2" in pol else int("T1" in pol), variant="+".join(pol))
    elif cls == "MAJ":
        mode = str(rng.choice(["rewrite", "censor"]))
        att.update(attacker="external", mode=mode, variant=mode,
                   alpha=_either(rng, (0.505, 0.519), (0.71, 0.90)) if ood_att else _u(rng, 0.52, 0.70),
                   z=int(rng.integers(8, 31)), give_up=10 ** 9, pause=(2.0, 6.0),
                   ts_forge=stealth and mode == "rewrite")
    elif cls == "TW":
        att.update(attacker="external", timewarp=True,
                   alpha=_either(rng, (0.51, 0.545), (0.73, 0.90)) if ood_att else _u(rng, 0.55, 0.72))
        att["t1"] = min(t1, t0 + 110.0)
    elif cls == "FAW":
        f = _either(rng, (0.05, 0.14), (0.51, 0.70)) if ood_att else _u(rng, 0.15, 0.50)
        att.update(attacker="faw", infil_frac=f, alpha=pools[1] + f * beta, ts_forge=stealth)
    elif cls == "ECL":
        k = int(rng.integers(4, 7)) if ood_att else int(rng.integers(1, 4))
        vict = [int(i) for i in rng.choice(n, size=k, replace=False)]
        lag = 0.0 if rng.random() < 0.5 else _u(rng, 3.0, 15.0)   # blackout or stale feed
        if stealth:
            lag = _u(rng, 1.5, 3.0)
        att.update(kind="ecl", victims=vict, lag=lag, variant="blackout" if lag == 0 else "stale-feed",
                   )
    elif cls == "PART":
        frac = _either(rng, (0.08, 0.19), (0.50, 0.60)) if ood_att else _u(rng, 0.20, 0.50)
        k = max(2, round(frac * n))
        att.update(kind="part", victims=[int(i) for i in rng.choice(n, size=k, replace=False)])
        att["t1"] = min(t1, t0 + (_u(rng, 8.0, 20.0) if stealth else _u(rng, 20.0, 80.0)))
    elif cls == "DELAY":
        k = max(2, round(_u(rng, 0.20, 0.50) * n))
        weak = ood_att or stealth
        att.update(kind="delay", victims=[int(i) for i in rng.choice(n, size=k, replace=False)],
                   q=_u(rng, 0.25, 0.49) if weak else _u(rng, 0.50, 1.00),
                   delta=_u(rng, 0.20, 0.49) if weak else _u(rng, 0.50, 2.00))
    elif cls == "FLOOD":
        if stealth or rng.random() < 0.3:
            att.update(hi_mult=_u(rng, 1.8, 3.0), variant="priority")
        else:
            att.update(lo_mult=_either(rng, (6.0, 14.0), (81.0, 150.0)) if ood_att else _u(rng, 15.0, 80.0),
                       variant="dust")
    else:
        raise ValueError(f"unknown class {cls!r}")
    scn["attack"] = att
    return scn


# ==========================================================================
# Validation against closed-form results
# ==========================================================================
def _ideal(seed: int, cls: str, attack: dict, horizon: int, n_pool: int = 12, **kw) -> dict:
    """Idealized network (negligible delays) with one adversarial pool."""
    a = float(attack["alpha"])
    scn = {"seed": seed, "cls": cls, "regime": "validation", "profile": "ideal", "T": 600.0,
           "L": horizon, "N": 16, "deg_out": 4, "pools": [a] + [(1.0 - a) / (n_pool - 1)] * (n_pool - 1),
           "telemetry": False, "ideal_net": True, "stress": 1.0, "hop_proc": 0.0, "jitter": 1e-6,
           "p_loss": 0.0, "clock_sigma": 0.0,
           "attack": dict(attack, attacker="big", t0=2.0, t1=horizon - 1.0)}
    scn.update(kw)
    return scn


def validate(horizon_sm: int = 3000, horizon_ds: int = 6000, n_rep: int = 4, seed: int = 7) -> list[dict]:
    """Compare simulated attacks with their closed-form expectations.

    Returns one row per check: selfish-mining relative revenue against Eyal
    and Sirer with gamma = 0 (honest blocks always reach everybody first),
    double-spending success against the race formula with the same give-up
    rule as the simulated adversary, and the natural stale rate of every
    chain profile.  ``sd`` is the standard deviation across repetitions."""
    rows: list[dict] = []
    for i, a in enumerate((0.20, 0.25, 0.30, 0.35, 0.40, 0.45)):
        v = [simulate(_ideal(seed + 10 * i + j, "SM", {"alpha": a}, horizon_sm))["meta"]["adv_share"]
             for j in range(n_rep)]
        rows.append({"check": "selfish_mining_gamma0", "alpha": a, "z": 0, "simulated": float(np.mean(v)),
                     "sd": float(np.std(v, ddof=1)) if n_rep > 1 else 0.0,
                     "theory": eyal_sirer_revenue(a, 0.0), "n": n_rep})
    for i, (q, z) in enumerate([(0.10, 1), (0.20, 1), (0.30, 1), (0.20, 2), (0.30, 2), (0.40, 2),
                                (0.30, 4), (0.40, 4), (0.40, 6)]):
        give_up = z + 8
        att = {"alpha": q, "z": z, "give_up": give_up, "pause": (0.5, 1.5)}
        ok = tries = 0.0
        for j in range(n_rep):
            r = simulate(_ideal(seed + 500 + 10 * i + j, "DS", att, horizon_ds))["meta"]
            ok += r.get("agent_successes", 0.0)
            tries += max(0.0, r.get("agent_attempts", 1.0) - 1.0)       # last attempt is truncated
        p_hat = ok / max(1.0, tries)
        rows.append({"check": "double_spend_success", "alpha": q, "z": z, "simulated": p_hat,
                     "sd": float(math.sqrt(max(p_hat * (1 - p_hat), 1e-9) / max(1.0, tries))),
                     "theory": double_spend_success(q, z, give_up), "n": int(tries)})
    for i, prof in enumerate(CHAIN_PROFILES):
        stale, inter = [], []
        for j in range(2 * n_rep):
            scn = sample_scenario("NORMAL", seed + 1000 + 20 * i + j)
            scn.update(profile=prof, T=CHAIN_PROFILES[prof]["T"], benign=[], telemetry=False,
                       hop_proc=float(np.mean(CHAIN_PROFILES[prof]["hop_proc"])), stress=1.0, p_loss=0.01)
            r = simulate(scn)["meta"]
            stale.append(r["stale_rate"])
            inter.append(r["mean_interval"])
        rows.append({"check": f"natural_stale_rate_{prof}", "alpha": 0.0, "z": 0,
                     "simulated": float(np.mean(stale)), "sd": float(np.std(stale, ddof=1)),
                     "theory": float("nan"), "n": 2 * n_rep, "mean_interval": float(np.mean(inter))})
    return rows
