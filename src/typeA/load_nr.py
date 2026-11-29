"""Minimal loader for Network Repository files: unit edge lengths, undirected simple GCC."""
import glob, os, re
import networkx as nx


def find_file(d):
    fs = [f for f in glob.glob(os.path.join(d, '**', '*'), recursive=True)
          if os.path.isfile(f) and not f.endswith(('.html', '.zip', '.txt')) or f.endswith('.txt') and 'readme' not in f.lower()]
    fs = [f for f in fs if not f.endswith('.html')]
    ed = [f for f in fs if f.endswith(('.edges', '.mtx'))]
    return sorted(ed or fs, key=os.path.getsize)[-1]


def load(path):
    rows = []
    with open(path) as fh:
        for line in fh:
            s = line.strip()
            if not s or s[0] in '%#':
                continue
            rows.append(re.split(r'[,\s]+', s))
    if path.endswith('.mtx') and len(rows[0]) == 3 and rows[0][0] == rows[0][1]:
        try:
            if int(rows[0][2]) == len(rows) - 1:
                rows = rows[1:]  # size line
        except ValueError:
            pass
    G = nx.Graph()
    for r in rows:
        u, v = r[0], r[1]
        if u != v:
            G.add_edge(u, v)
    H = G.subgraph(max(nx.connected_components(G), key=len)).copy()
    return nx.convert_node_labels_to_integers(H)
