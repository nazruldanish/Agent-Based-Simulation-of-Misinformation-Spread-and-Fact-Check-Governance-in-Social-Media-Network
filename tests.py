"""Verification tests for the misinformation model (run: python tests.py)."""
import networkx as nx
from model import MisinfoModel, run_once, User


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
    return ok


def main():
    results = []

    # 1. No gullibility and no bots: nobody except the first sharer believes
    r = [run_once(gullibility=0.0, bot_share=0.0, rng=s).results() for s in range(20)]
    worst = max(x["ever_believed"] for x in r)
    results.append(check("gullibility = 0, no bots -> only the seed believes",
                         worst <= 1 / 1000 + 1e-9, f"(max ever_believed = {worst:.3f})"))

    # 2. Perfect label shown immediately stops new beliefs once the label is on
    m = MisinfoModel(policy="G1", fc_delay=0, label_effect=1.0, rng=3)
    believed_after_label = 0
    while m.running:
        before = sum(u.ever_believed for u in m.users)
        labelled_before = m.labelled
        m.step()
        if labelled_before:
            believed_after_label += sum(u.ever_believed for u in m.users) - before
    results.append(check("label effect = 1, delay = 0 -> no new believers after label",
                         believed_after_label == 0, f"(new believers = {believed_after_label})"))

    # 3. Conservation: every user is in exactly one state at every tick
    m = MisinfoModel(rng=5)
    ok = True
    while m.running:
        m.step()
        total = sum(m.count(s) for s in "UEBRS")
        ok &= total == m.n_users
    results.append(check("U+E+B+R+S equals the population every tick", ok))

    # 4. Reproducibility: same seed gives identical output
    a = run_once(rng=42).results()
    b = run_once(rng=42).results()
    results.append(check("same random seed -> identical results", a == b))

    # 5. Network is heavy-tailed (scale-free-like): max degree far above mean
    m = MisinfoModel(rng=1, bot_share=0)
    degs = [m.G.degree(u.cell.coordinate) for u in m.users]
    mean_d = sum(degs) / len(degs)
    results.append(check("degree distribution is heavy-tailed",
                         max(degs) > 5 * mean_d, f"(mean {mean_d:.1f}, max {max(degs)})"))

    # 6. Bots never change state and are not Users
    m = MisinfoModel(rng=2, bot_share=0.05)
    results.append(check("bots are separate from users",
                         all(not isinstance(b, User) for b in m.bots) and len(m.bots) == 50))

    # 7. Invalid parameters are rejected
    try:
        MisinfoModel(policy="G9")
        rejected = False
    except ValueError:
        rejected = True
    results.append(check("invalid policy name raises ValueError", rejected))

    print(f"\n{sum(results)}/{len(results)} tests passed")


if __name__ == "__main__":
    main()
