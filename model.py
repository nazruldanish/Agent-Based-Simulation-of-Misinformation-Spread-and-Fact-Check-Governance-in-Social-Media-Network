"""
Agent-Based Simulation of Misinformation Spread and Fact-Check Governance
ISP623 Autonomous Agents - Group Project (Python Mesa 3.x)

model.py    : MisinfoModel - schedule, governance policies, live interventions, metrics
agents.py   : User, Bot, FactChecker agents (sense-think-act rules)
network.py  : community-structured scale-free network (environment)

Policies : G0 none, G1 fact-check + label, G2 bot removal,
           G3 forwarding limit, G4 prebunking, G12 = G1 + G2, G14 = G1 + G4
One tick = one hour. A run lasts at most 168 ticks (one week).
"""
import math

import networkx as nx
import mesa
from mesa.agent import AgentSet
from mesa.discrete_space import Network

from agents import User, Bot, FactChecker
from network import build_network

POLICIES = ("G0", "G1", "G2", "G3", "G4", "G12", "G14")
COMBINED = {"G12": ("G1", "G2"), "G14": ("G1", "G4")}   # combined policies


# --------------------------------------------------------------------------- model
class MisinfoModel(mesa.Model):
    def __init__(self, n_users=1000, n_communities=5, bot_share=0.05, gullibility=0.5,
                 kappa=2.0, delta=0.08, tau=24.0, policy="G0", fc_delay=12,
                 label_effect=0.5, cross_links=0.1, forward_limit=5, bot_detect=0.1,
                 prebunk_share=0.3, prebunk_boost=0.3, bot_activity=0.5, max_ticks=168,
                 layout=False, rng=None):
        if policy not in POLICIES:
            raise ValueError(f"policy must be one of {POLICIES}, got {policy!r}")
        if not 0 <= bot_share <= 1 or not 0 <= gullibility <= 1:
            raise ValueError("bot_share and gullibility must be between 0 and 1")
        if forward_limit is not None and forward_limit < 1:
            raise ValueError("forward_limit must be >= 1 or None")
        super().__init__(rng=rng)
        # parameters
        self.n_users, self.policy = n_users, policy
        self.kappa, self.delta, self.tau = kappa, delta, tau
        self.fc_delay, self.label_effect = fc_delay, label_effect
        self.forward_limit, self.bot_detect = forward_limit, bot_detect
        self.bot_activity, self.max_ticks = bot_activity, max_ticks
        self.c0, self.rho = 0.5, 1.0
        self.true_base = 0.25
        self.visibility_threshold = 0.05
        self.prebunk_share, self.prebunk_boost = prebunk_share, prebunk_boost
        # run state
        self.events = []                 # (hour, text) log shown in the live demo
        self._prebunked = False
        self.labelled = False
        self.detect_tick = self.correction_tick = None
        self.max_hop = 0
        self.peak_misinformed, self.peak_tick = 0, 0

        # ---- environment: community-structured scale-free network (network.py) ---
        G, community_of, bot_nodes, fc_nodes, origin = build_network(
            self.random, n_users, n_communities, cross_links, bot_share)
        self.G = G
        self.grid = Network(G, capacity=1, random=self.random,
                            layout=None if not layout else
                            (lambda g: nx.spring_layout(g, seed=1, k=0.08)))

        # ---- agents -----------------------------------------------------------
        self.users = [User(self, self.grid[n], community_of[n], gullibility)
                      for n in range(n_users)]
        self.bots = [Bot(self, self.grid[b]) for b in bot_nodes]
        self.fact_checkers = [FactChecker(self, self.grid[f]) for f in fc_nodes]
        self.user_set = AgentSet(self.users, random=self.random)
        self.bot_set = AgentSet(self.bots, random=self.random)
        self.fc_set = AgentSet(self.fact_checkers, random=self.random)
        for agent in self.agents:
            agent.neighbors = [a for cell in agent.cell.neighborhood for a in cell.agents]
        by_degree = sorted(self.users, key=lambda u: G.degree(u.cell.coordinate),
                           reverse=True)
        self.influencers = by_degree[:20]
        for u in self.influencers:
            u.influencer = True
        if self.uses("G4"):                         # prebunking campaign before the outbreak
            self._apply_prebunking()

        # ---- seed both posts ----------------------------------------------------
        first = self.random.choice(origin)
        self.users[first].state = "B"
        self.users[first].ever_believed = self.users[first].ever_exposed = True
        self.origin_user = self.users[first]
        for t0 in self.random.sample(self.users, 3):     # true news starts from 3 users
            t0.true_state, t0.true_seen = "A", True

        self.datacollector = mesa.DataCollector(model_reporters={
            "unaware": lambda m: m.count("U"), "exposed": lambda m: m.count("E"),
            "believers": lambda m: m.count("B"), "inactive": lambda m: m.count("R"),
            "sceptics": lambda m: m.count("S"),
            "misinformed": lambda m: m.misinformed(),
            "fake_reach": lambda m: m.exposed_share(),
            "true_reach": lambda m: m.true_share(),
        })
        self.datacollector.collect(self)

    # ---- helpers used by agents ------------------------------------------------
    def _apply_prebunking(self):
        """G4: raise media literacy for a share of users (done once per run)."""
        for u in self.random.sample(self.users, round(self.prebunk_share * self.n_users)):
            u.m = min(0.95, u.m + self.prebunk_boost)
        self._prebunked = True

    def log(self, text):
        self.events.append((self.steps, text))

    # ---- runtime interventions (used by the live demo while the model runs) -------
    def intervene_publish_correction(self):
        """All fact-checkers publish a correction now and the warning label is switched on."""
        for f in self.fact_checkers:
            self.broadcast(f, "corr", 0)
            f.shared_corr = f.published = True
        self.labelled = True
        if self.correction_tick is None:
            self.correction_tick = self.steps
        self.log("LIVE: correction published, warning label ON")
        self._resume()

    def intervene_remove_bots(self):
        """The platform removes every active bot now."""
        n = sum(b.active for b in self.bots)
        for b in self.bots:
            b.active = False
        self.log(f"LIVE: {n} bots removed")

    def set_policy(self, policy):
        """Switch the governance policy in the middle of a run."""
        if policy not in POLICIES:
            raise ValueError(f"policy must be one of {POLICIES}, got {policy!r}")
        if policy == self.policy:
            return
        old, self.policy = self.policy, policy
        if self.uses("G4") and not self._prebunked:
            self._apply_prebunking()
        self.log(f"LIVE: policy changed {old} -> {policy}")
        self._resume()

    def set_runtime(self, label_effect=None, forward_limit=None, bot_detect=None):
        """Change policy settings in the middle of a run (values are checked first)."""
        changes = []
        if label_effect is not None and label_effect != self.label_effect:
            if not 0 <= label_effect <= 1:
                raise ValueError("label_effect must be between 0 and 1")
            self.label_effect = label_effect
            changes.append(f"label effect {label_effect:.2f}")
        if forward_limit is not None and forward_limit != self.forward_limit:
            if forward_limit < 1:
                raise ValueError("forward_limit must be >= 1")
            self.forward_limit = int(forward_limit)
            changes.append(f"forwarding limit {int(forward_limit)}")
        if bot_detect is not None and bot_detect != self.bot_detect:
            if not 0 <= bot_detect <= 1:
                raise ValueError("bot_detect must be between 0 and 1")
            self.bot_detect = bot_detect
            changes.append(f"bot detection {bot_detect:.0%}/h")
        if changes:
            self.log("LIVE: " + ", ".join(changes))

    def _resume(self):
        if self.steps < self.max_ticks:
            self.running = True

    def uses(self, code):
        return self.policy == code or code in COMBINED.get(self.policy, ())

    def novelty(self):
        return math.exp(-self.steps / self.tau)

    def broadcast(self, sender, kind, hop):
        """Deliver a post from sender to its neighbouring users (sense input for them)."""
        targets = [n for n in sender.neighbors if isinstance(n, User)]
        if self.uses("G3") and kind in ("fake", "true") and isinstance(sender, User):
            k = 1 if hop >= 5 else self.forward_limit
            if k is not None and len(targets) > k:
                targets = self.random.sample(targets, k)
        for t in targets:
            if kind == "fake":
                t.in_fake += 1
                t.in_fake_hop = min(t.in_fake_hop, hop + 1)
                self.max_hop = max(self.max_hop, hop + 1)
            elif kind == "true":
                t.in_true += 1
            else:
                t.in_corr += 1

    def count(self, state):
        return sum(1 for u in self.users if u.state == state)

    def misinformed(self):
        return sum(1 for u in self.users if u.state in ("B", "R"))

    def exposed_share(self):
        return sum(1 for u in self.users if u.ever_exposed) / self.n_users

    def true_share(self):
        return sum(1 for u in self.users if u.true_seen) / self.n_users

    # ---- schedule -------------------------------------------------------------
    def step(self):
        # 1. act: bots, fact-checkers and users send posts (random order within each breed)
        self.bot_set.shuffle_do("act")
        self.fc_set.shuffle_do("act")
        self.user_set.shuffle_do("act")
        # 2. sense + think: users process everything that reached them this hour
        self.user_set.shuffle_do("decide")
        # 3. governance: platform removes bots it detects (G2)
        if self.uses("G2"):
            removed = 0
            for b in self.bots:
                if b.active and self.random.random() < self.bot_detect:
                    b.active = False
                    removed += 1
            if removed:
                self.log(f"Platform removed {removed} bot(s)")
        # 4. metrics
        mis = self.misinformed()
        if mis > self.peak_misinformed:
            self.peak_misinformed, self.peak_tick = mis, self.steps
        self.datacollector.collect(self)
        if self.steps >= self.max_ticks or self.finished():
            self.running = False

    def finished(self):
        bots_active = any(b.active for b in self.bots)
        pending = any(u.state == "B" or u.true_state == "A" or u.corr_pending
                      for u in self.users)
        inbox = any(u.in_fake or u.in_true or u.in_corr for u in self.users)
        return not (bots_active or pending or inbox)

    # ---- final reporters --------------------------------------------------------
    def results(self):
        n = self.n_users
        origin = [u for u in self.users if u.community == self.origin_user.community]
        others = [u for u in self.users if u.community != self.origin_user.community]
        return {
            "fake_reach": self.exposed_share(),
            "ever_believed": sum(u.ever_believed for u in self.users) / n,
            "peak_misinformed": self.peak_misinformed / n,
            "peak_tick": self.peak_tick,
            "final_misinformed": self.misinformed() / n,
            "true_reach": self.true_share(),
            "correction_reach": sum(u.corr_seen for u in self.users) / n,
            "viral": int(self.exposed_share() > 0.5),
            "depth": self.max_hop,
            "origin_misinformed": sum(u.state in ("B", "R") for u in origin) / len(origin),
            "other_misinformed": sum(u.state in ("B", "R") for u in others)
                                  / max(1, len(others)),
            "bots_removed": sum(not b.active for b in self.bots),
            "correction_tick": -1 if self.correction_tick is None else self.correction_tick,
            "ticks": self.steps,
        }


def run_once(**params):
    """Run one simulation to the end and return the final results."""
    m = MisinfoModel(**params)
    while m.running:
        m.step()
    return m
