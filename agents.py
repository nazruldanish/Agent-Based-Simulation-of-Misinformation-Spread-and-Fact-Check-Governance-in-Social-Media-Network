"""
Agent definitions for the misinformation model (ISP623 Group Project).

User        : ordinary social-media user (influencers = users with the most links)
              states U (unaware), E (exposed), B (believer, will share),
              R (inactive believer), S (sceptic / corrected)
Bot         : automated account that re-posts the false post and mentions influencers
FactChecker : verifies a viral post for D hours, then publishes a correction

Each agent follows a sense -> think -> act loop using only local information
(posts that reached it this hour and what its own neighbours have shared).
"""
import math

from mesa.discrete_space import CellAgent


# --------------------------------------------------------------------------- helpers
def beta_draw(rng, mean, concentration=4.0):
    """Beta-distributed value in (0, 1) with the given mean."""
    if mean <= 0:
        return 0.0
    if mean >= 1:
        return 1.0
    return rng.betavariate(mean * concentration, (1 - mean) * concentration)


def p_at_least_once(p, n):
    """Probability that at least one of n independent trials with probability p succeeds."""
    p = min(max(p, 0.0), 1.0)
    return 1.0 - (1.0 - p) ** n


# --------------------------------------------------------------------------- agents
class User(CellAgent):
    """An ordinary social-media user (influencers are users with the highest degree)."""

    def __init__(self, model, cell, community, gullibility_mean):
        super().__init__(model)
        self.cell = cell
        rng = model.random
        self.community = community
        self.g = beta_draw(rng, gullibility_mean)        # gullibility
        self.m = beta_draw(rng, 0.4)                     # media literacy
        self.t = beta_draw(rng, 0.6)                     # trust in fact-checkers
        self.a = beta_draw(rng, 0.25)                    # activity (chance to act per hour)
        self.influencer = False
        # false-post state
        self.state = "U"
        self.ever_exposed = self.ever_believed = self.ever_corrected = False
        self.shared_fake = False
        self.hop = 0
        self.commit = 0
        # correction state
        self.corr_seen = False
        self.corr_pending = False
        self.shared_corr = False
        # true-post state: U, E, A (accepted, will share), D (done)
        self.true_state = "U"
        self.true_seen = False
        self.shared_true = False
        # inbox for this tick
        self.in_fake = 0
        self.in_fake_hop = 10**6
        self.in_true = 0
        self.in_corr = 0
        self.neighbors = []            # filled after the network is built

    # ---- sense ------------------------------------------------------------
    def share_fraction(self, attr):
        if not self.neighbors:
            return 0.0
        return sum(1 for n in self.neighbors if getattr(n, attr)) / len(self.neighbors)

    # ---- think + act: process what arrived this tick ------------------------
    def decide(self):
        mdl = self.model
        # 1. corrections (checked first: a correction seen this hour protects the user)
        if self.in_corr and self.state != "S":
            self.corr_seen = True
            s = self.share_fraction("shared_corr")
            p = self.t * (mdl.c0 + mdl.rho * s)
            if self.state in ("B", "R"):
                p *= math.exp(-self.commit / 24.0)        # long-time believers resist
            if mdl.random.random() < p_at_least_once(p, self.in_corr):
                self.state = "S"
                self.ever_corrected = True
                self.corr_pending = True
        # 2. the false post
        if self.in_fake and self.state in ("U", "E"):
            self.state = "E"
            self.ever_exposed = True
            f = self.share_fraction("shared_fake")
            label = 1.0 if mdl.labelled else 0.0
            p = (self.g * (1 - self.m) * mdl.novelty() * (1 + mdl.kappa * f)
                 * (1 - mdl.label_effect * label))
            if mdl.random.random() < p_at_least_once(p, self.in_fake):
                self.state = "B"
                self.ever_believed = True
                self.commit = 0
                self.hop = self.in_fake_hop
        elif self.in_fake and self.state == "S":
            self.ever_exposed = True
        # 3. the true post
        if self.in_true and self.true_state in ("U", "E"):
            self.true_state = "E"
            self.true_seen = True
            f = self.share_fraction("shared_true")
            p = (mdl.true_base + 0.4 * self.m) * mdl.novelty() * (1 + mdl.kappa * f)
            if mdl.random.random() < p_at_least_once(p, self.in_true):
                self.true_state = "A"
        self.in_fake, self.in_fake_hop, self.in_true, self.in_corr = 0, 10**6, 0, 0

    def act(self):
        """Share whatever the user is ready to share (each item at most once)."""
        mdl = self.model
        if self.state == "B":
            if mdl.random.random() < self.a:
                mdl.broadcast(self, "fake", self.hop)
                self.shared_fake = True
                self.state = "R"
            elif mdl.random.random() < mdl.delta:   # loses interest without sharing
                self.state = "R"
        if self.true_state == "A":
            if mdl.random.random() < self.a:
                mdl.broadcast(self, "true", 0)
                self.shared_true = True
                self.true_state = "D"
            elif mdl.random.random() < mdl.delta:
                self.true_state = "D"
        if self.corr_pending:
            if mdl.random.random() < 0.6 * self.a:  # corrections are shared less eagerly
                mdl.broadcast(self, "corr", 0)
                self.shared_corr = True
                self.corr_pending = False
            elif mdl.random.random() < mdl.delta:
                self.corr_pending = False
        if self.state in ("B", "R"):
            self.commit += 1


class Bot(CellAgent):
    """Automated account that repeatedly posts the false item and mentions influencers."""

    def __init__(self, model, cell):
        super().__init__(model)
        self.cell = cell
        self.active = True
        self.shared_fake = True
        self.shared_corr = False
        self.shared_true = False
        self.neighbors = []

    def act(self):
        mdl = self.model
        if not self.active:
            return
        if mdl.random.random() < mdl.bot_activity:
            mdl.broadcast(self, "fake", 0)
            if mdl.random.random() < 0.3 and mdl.influencers:
                target = mdl.random.choice(mdl.influencers)
                target.in_fake += 1
                target.in_fake_hop = min(target.in_fake_hop, 1)


class FactChecker(CellAgent):
    """Fact-checking organisation: verifies a viral post, then publishes a correction."""

    def __init__(self, model, cell):
        super().__init__(model)
        self.cell = cell
        self.timer = None
        self.published = False
        self.shared_fake = False
        self.shared_corr = False
        self.shared_true = False
        self.neighbors = []

    def act(self):
        mdl = self.model
        if not mdl.uses("G1") or self.published:
            return
        if self.timer is None and mdl.exposed_share() >= mdl.visibility_threshold:
            self.timer = mdl.fc_delay
            if mdl.detect_tick is None:
                mdl.detect_tick = mdl.steps
                mdl.log(f"Fact-checkers noticed the post; verifying for {mdl.fc_delay} h")
        if self.timer is not None:
            if self.timer <= 0:
                mdl.broadcast(self, "corr", 0)
                self.shared_corr = True
                self.published = True
                if not mdl.labelled:
                    mdl.log("Fact-checkers published a correction; warning label ON")
                mdl.labelled = True
                mdl.correction_tick = mdl.steps if mdl.correction_tick is None \
                    else mdl.correction_tick
            else:
                self.timer -= 1
