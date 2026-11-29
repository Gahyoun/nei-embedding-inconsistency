"""fastswitch.py -- exact drop-in for graph_null_ensemble._attempt_connected_switch (2026-11-02).

Identical RNG calls and identical graph mutations; only the connectivity test differs. Before the move the
graph is connected, and only the two old edges are removed, so every vertex still reaches one of the four
endpoints {a,b,c,d}. Hence the new graph is connected iff the four endpoints are mutually connected, which is
tested by one search: either new pair {(a,c),(b,d)} or {(a,d),(b,c)} already joins each old endpoint to one on
the other old edge, so the four are mutually connected iff a still reaches b (early-exit bidirectional BFS).
The accept/reject decision is the same, so the chain, and every null graph for a given seed, is unchanged.
Also turns off the periodic trace (diagnostics only; no RNG use), which dominated the run time.
Use: import fastswitch; fastswitch.install()."""
import networkx as nx
import graph_null_ensemble as GN


def _attempt_connected_switch(graph, *, edges, rng, node_rank, hold_probability):
    if rng.random() < hold_probability:
        return False, "lazy_hold"
    if len(edges) < 2:
        return False, "insufficient_edges"
    left_index, right_index = sorted(rng.sample(range(len(edges)), 2))
    (a, b), (c, d) = edges[left_index], edges[right_index]
    if rng.randrange(2) == 0:
        raw_candidates = ((a, c), (b, d))
    else:
        raw_candidates = ((a, d), (b, c))
    if any(u == v for u, v in raw_candidates):
        return False, "self_loop"
    candidates = tuple(GN._ranked_edge(u, v, node_rank) for u, v in raw_candidates)
    if candidates[0] == candidates[1]:
        return False, "duplicate_candidate"
    old_edges = (edges[left_index], edges[right_index])
    if frozenset(candidates) == frozenset(old_edges):
        return False, "no_change"
    graph.remove_edges_from(old_edges)
    if any(graph.has_edge(u, v) for u, v in candidates):
        graph.add_edges_from(old_edges)
        return False, "multiedge"
    graph.add_edges_from(candidates)
    if not _reach(graph._adj, a, b):
        graph.remove_edges_from(candidates)
        graph.add_edges_from(old_edges)
        return False, "disconnected"
    edges[left_index], edges[right_index] = candidates
    return True, None


def _reach(adj, s, t):
    """Bidirectional BFS on the adjacency dict; True iff t is reachable from s."""
    if s == t:
        return True
    fs, ft = {s}, {t}; qs, qt = [s], [t]
    while qs and qt:
        if len(qs) <= len(qt):
            nq = []
            for u in qs:
                for v in adj[u]:
                    if v in ft:
                        return True
                    if v not in fs:
                        fs.add(v); nq.append(v)
            qs = nq
        else:
            nq = []
            for u in qt:
                for v in adj[u]:
                    if v in fs:
                        return True
                    if v not in ft:
                        ft.add(v); nq.append(v)
            qt = nq
    return False


_orig_dp = GN.degree_preserving_connected_null


def _dp_no_trace(graph, **kw):
    """Same chain with the periodic trace diagnostics (clustering/assortativity every 100 attempts, which use no
    random numbers) switched off; only the initial / post-burn-in / sample records remain."""
    kw['trace_every'] = 10 ** 15
    return _orig_dp(graph, **kw)


def install():
    GN._attempt_connected_switch = _attempt_connected_switch
    GN.degree_preserving_connected_null = _dp_no_trace
