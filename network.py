"""
Environment for the misinformation model (ISP623 Group Project).

Builds a community-structured, scale-free social network:
  1. n_communities groups, each a Barabasi-Albert graph (3 links per new node)
  2. a share of links (cross_links) is rewired to other communities (echo-chamber control)
  3. bots are linked to 8 random users in the origin community (targeted campaign)
  4. three fact-checkers are linked to 50 random users across all communities
"""
import networkx as nx


def build_network(rng, n_users, n_communities, cross_links, bot_share):
    """Return (G, community_of, bot_nodes, fc_nodes, origin).

    rng is the model's random generator, so every run is reproducible from its seed.
    """
    G = nx.Graph()
    size = n_users // n_communities
    community_of = {}
    for c in range(n_communities):
        sub = nx.barabasi_albert_graph(size, 3, seed=rng.randrange(10**9))
        mapping = {i: c * size + i for i in sub.nodes}
        G.add_edges_from((mapping[u], mapping[v]) for u, v in sub.edges)
        for node in mapping.values():
            community_of[node] = c
    # rewire a share of links across communities (echo-chamber control)
    for u, v in list(G.edges):
        if rng.random() < cross_links:
            w = rng.randrange(n_users)
            if community_of[w] != community_of[u] and not G.has_edge(u, w):
                G.remove_edge(u, v)
                G.add_edge(u, w)
    n_bots = round(bot_share * n_users)
    bot_nodes = list(range(n_users, n_users + n_bots))
    origin = [n for n in range(n_users) if community_of[n] == 0]
    for b in bot_nodes:                         # bots target the origin community
        G.add_node(b)
        for u in rng.sample(origin, 8):
            G.add_edge(b, u)
    fc_nodes = list(range(n_users + n_bots, n_users + n_bots + 3))
    for f in fc_nodes:                          # fact-checkers have followers everywhere
        G.add_node(f)
        for u in rng.sample(range(n_users), 50):
            G.add_edge(f, u)
    return G, community_of, bot_nodes, fc_nodes, origin
