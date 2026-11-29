#!/usr/bin/env python3
import os
import sys
import math
import time
import argparse
import logging
from pathlib import Path
from typing import List, Optional, Dict, Tuple

import numpy as np
import pandas as pd
import networkx as nx
from scipy.io import mmread
from scipy import sparse
from openpyxl import Workbook, load_workbook

try:
    import torch
except Exception:
    torch = None

# Root of the downloaded raw networks (see data/README.md); set NEI_DATA_ROOT to override.
NEI_DATA_ROOT = os.environ.get("NEI_DATA_ROOT", "data/raw")

SUPPORTED_EXTS = {
    ".csv", ".tsv", ".txt", ".edgelist", ".edges",
    ".gml", ".graphml", ".gexf", ".net", ".mtx"
}

DEFAULT_ROOTS = [
    f"{NEI_DATA_ROOT}/SHL network/road_data_2km/Asia_2km",
    f"{NEI_DATA_ROOT}/icon Networks/Tehnological Power grid",
    f"{NEI_DATA_ROOT}/icon Networks/Transportation Airport",
    f"{NEI_DATA_ROOT}/network repository/Power Networks",
    f"{NEI_DATA_ROOT}/network repository/Social Networks",
    f"{NEI_DATA_ROOT}/network repository/Infrastructure Networks",
    f"{NEI_DATA_ROOT}/network repository/Collaboration Networks",
]

SPECIAL_DIR_RULES = {
    "shl_road_2km": f"{NEI_DATA_ROOT}/SHL network/road_data_2km",
    "tehnological_power_grid": f"{NEI_DATA_ROOT}/icon Networks/Tehnological Power grid",
    "transportation_airport": f"{NEI_DATA_ROOT}/icon Networks/Transportation Airport",
    "power_networks_repo": f"{NEI_DATA_ROOT}/network repository/Power Networks",
    "social_networks_repo": f"{NEI_DATA_ROOT}/network repository/Social Networks",
    "collaboration_networks": f"{NEI_DATA_ROOT}/network repository/Collaboration Networks",
    "infrastructure_networks": f"{NEI_DATA_ROOT}/network repository/Infrastructure Networks",
}

RESULT_COLUMNS = [
    "path", "dataset_type", "extension", "Nodes", "Edges",
    "Weight", "Weight definition",
    "real network I", "real network S",
    "ER model network I", "ER model network S",
    "degree preserving network I", "degree preserving network S",
    "status", "elapsed_sec", "note",
]


def setup_logger(log_path: str):
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("nei_unified")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter(fmt="%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    return logger


def init_xlsx(xlsx_path: str):
    path = Path(xlsx_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return
    wb = Workbook()
    ws = wb.active
    ws.title = "results"
    ws.append(RESULT_COLUMNS)
    wb.save(path)


def append_row_xlsx(xlsx_path: str, row: Dict):
    wb = load_workbook(xlsx_path)
    ws = wb["results"]
    ws.append([row.get(c, None) for c in RESULT_COLUMNS])
    wb.save(xlsx_path)


def should_skip_file(path: Path) -> bool:
    name = path.name.lower()
    s = str(path).lower()
    if name.startswith('.') or name == '.ds_store':
        return True
    if name.endswith('.pdf') or name.endswith('.ipynb'):
        return True
    if 'checkpoint' in s or '__pycache__' in s or '/.venv' in s:
        return True
    if 'node_list' in name or 'nodelist' in name:
        return True
    if '_networkx_unit_node.txt' in name or '_networkx_unit.pdf' in name:
        return True
    return False


def filter_paths(paths: List[str]) -> List[str]:
    out = []
    for p in paths:
        pp = Path(p)
        if not pp.exists() or not pp.is_file():
            continue
        if pp.suffix.lower() not in SUPPORTED_EXTS:
            continue
        if should_skip_file(pp):
            continue
        out.append(str(pp))
    return sorted(set(out))


def scan_network_files(roots: List[str]) -> List[str]:
    paths = []
    for root in roots:
        rp = Path(root)
        if not rp.exists():
            continue
        for p in rp.rglob('*'):
            if not p.is_file():
                continue
            paths.append(str(p))
    return filter_paths(paths)


def shard_list(items: List[str], shard_index: int, num_shards: int) -> List[str]:
    if num_shards <= 1:
        return list(items)
    return [x for i, x in enumerate(items) if i % num_shards == shard_index]


def detect_dataset_type(path: str) -> str:
    s = str(path)
    for k, prefix in SPECIAL_DIR_RULES.items():
        if prefix in s:
            return k
    return "generic"


def read_table_flex(path: Path) -> pd.DataFrame:
    ext = path.suffix.lower()
    encoding_candidates = ["utf-8", "utf-8-sig", "cp1252", "latin1"]

    # Let pandas infer CSV separators first for comma-like files.
    if ext in {".csv", ".txt", ".edges", ".edgelist", ".tsv"}:
        for enc in encoding_candidates:
            try:
                df = pd.read_csv(path, sep=None, engine="python", header=0, comment="#", encoding=enc)
                if df.shape[1] >= 2:
                    return df
            except Exception:
                pass
            try:
                df = pd.read_csv(path, sep=None, engine="python", header=None, comment="#", encoding=enc)
                if df.shape[1] >= 2:
                    return df
            except Exception:
                pass

    # Explicit fallback separators.
    sep_candidates = [",", "\t", r"\s+"] if ext == ".csv" else [r"\s+", "\t", ","]
    for enc in encoding_candidates:
        for sep in sep_candidates:
            for header in (0, None):
                try:
                    df = pd.read_csv(path, sep=sep, engine="python", header=header, comment="#", encoding=enc)
                    if df.shape[1] >= 2:
                        return df
                except Exception:
                    pass

    raise ValueError(f"Could not parse table file with known encodings: {path}")


def infer_source_target_and_third(df: pd.DataFrame):
    colmap = {str(c).lower(): c for c in df.columns}
    source_col = next((colmap[c] for c in ["source", "src", "from", "node1", "u"] if c in colmap), None)
    target_col = next((colmap[c] for c in ["target", "dst", "to", "node2", "v"] if c in colmap), None)
    if source_col is None or target_col is None:
        source_col = df.columns[0]
        target_col = df.columns[1]
    remaining = [c for c in df.columns if c not in [source_col, target_col]]
    third_col = remaining[0] if remaining else None
    return source_col, target_col, third_col


def normalize_graph(G, force_undirected: bool = True):
    if isinstance(G, (nx.MultiGraph, nx.MultiDiGraph)):
        H = nx.Graph() if force_undirected else nx.DiGraph()
        H.add_nodes_from(G.nodes(data=True))
        for u, v, data in G.edges(data=True):
            if not H.has_edge(u, v):
                H.add_edge(u, v, **data)
        G = H
    if force_undirected and G.is_directed():
        G = nx.Graph(G)
    G.remove_edges_from(nx.selfloop_edges(G))
    G = nx.convert_node_labels_to_integers(G)
    return G


def is_weighted_graph(G) -> bool:
    return any("weight" in data for _, _, data in G.edges(data=True))


def get_gcc(G):
    if G.number_of_nodes() == 0:
        return None
    if G.is_directed():
        G = nx.Graph(G)
    comps = list(nx.connected_components(G))
    if not comps:
        return None
    H = G.subgraph(max(comps, key=len)).copy()
    return nx.convert_node_labels_to_integers(H)


def haversine_km(lon1, lat1, lon2, lat2):
    R = 6371.0088
    lon1 = math.radians(float(lon1)); lat1 = math.radians(float(lat1))
    lon2 = math.radians(float(lon2)); lat2 = math.radians(float(lat2))
    dlon = lon2 - lon1; dlat = lat2 - lat1
    a = math.sin(dlat/2)**2 + math.cos(lat1)*math.cos(lat2)*math.sin(dlon/2)**2
    return R * (2.0 * math.asin(math.sqrt(a)))


# Loaders

def load_shl_road_2km_network(edge_path: Path):
    edge_path = Path(edge_path)
    node_path = edge_path.with_name(edge_path.name.replace("_networkx_unit_edge.txt", "_networkx_unit_node.txt"))
    if not node_path.exists():
        raise ValueError(f"SHL node file not found: {node_path}")
    df_e = pd.read_csv(edge_path, sep=r"\s+", engine="python", header=None, comment="#")
    df_e = df_e.iloc[:, :2].copy(); df_e.columns = ["source", "target"]
    df_e["source"] = df_e["source"].astype(str); df_e["target"] = df_e["target"].astype(str)
    G = nx.from_pandas_edgelist(df_e, "source", "target", create_using=nx.Graph())
    df_n = pd.read_csv(node_path, sep=r"\s+", engine="python", header=None, comment="#")
    df_n = df_n.iloc[:, :3].copy(); df_n.columns = ["node_id", "lon", "lat"]
    df_n["node_id"] = df_n["node_id"].astype(str)
    nx.set_node_attributes(G, {r.node_id: {"lon": float(r.lon), "lat": float(r.lat)} for r in df_n.itertuples(index=False)})
    miss = 0
    for u, v in G.edges():
        a = G.nodes[u]; b = G.nodes[v]
        if not all(k in a for k in ["lon", "lat"]) or not all(k in b for k in ["lon", "lat"]):
            miss += 1; continue
        d = max(haversine_km(a["lon"], a["lat"], b["lon"], b["lat"]), 1e-12)
        G[u][v]["distance_km"] = float(d)
        G[u][v]["weight"] = float(1.0 / d)
    return G, {"weight_for_nei": "distance_km", "weight_definition": "1/distance_km", "special_rule": "shl_road_2km_geographic_distance", "weighted": True, "missing_coord_edges": miss}


def load_tehnological_power_grid(path: Path):
    encs = ["utf-8", "utf-8-sig", "cp1252", "latin1"]
    df = None
    for enc in encs:
        try:
            df = pd.read_csv(path, encoding=enc)
            break
        except Exception:
            pass
    if df is None:
        raise ValueError(f"Could not read power grid CSV: {path}")
    df.columns = [str(c).strip() for c in df.columns]
    if all(c in df.columns for c in ["Source", "Target", "Distance"]):
        temp = df[["Source", "Target", "Distance"]].copy()
    else:
        # fallback for simple 3-column files
        if df.shape[1] < 3:
            df = read_table_flex(path)
        temp = df.iloc[:, :3].copy()
    temp.columns = ["source", "target", "distance"]
    temp["source"] = temp["source"].astype(str); temp["target"] = temp["target"].astype(str)
    temp["distance"] = pd.to_numeric(temp["distance"], errors="coerce")
    temp = temp.dropna(subset=["source", "target", "distance"])
    temp = temp[temp["distance"] > 0].copy()
    if len(temp) == 0:
        raise ValueError(f"No valid edges after parsing power grid file: {path}")
    temp["weight"] = 1.0 / temp["distance"]
    G = nx.from_pandas_edgelist(temp, "source", "target", edge_attr=["distance", "weight"], create_using=nx.Graph())
    return G, {"weight_for_nei": "distance", "weight_definition": "1/distance", "special_rule": "inverse_distance_weight_csv", "weighted": True}


def load_transportation_airport(path: Path):
    # Explicit parsing first because some files have spaces in names but comma-separated content.
    encs = ["utf-8", "utf-8-sig", "cp1252", "latin1"]
    for enc in encs:
        try:
            df = pd.read_csv(path, encoding=enc)
            if df.shape[1] >= 2:
                break
        except Exception:
            df = None
    # 공백 구분 파일에서는 기본 sep=',' 가 예외 없이 1열 DataFrame 을 돌려준다.
    # 'df is None' 만 검사하면 그 1열짜리가 그대로 통과해
    # infer_source_target_and_third 의 df.columns[1] 에서 터진다. 열 수도 함께 본다.
    if df is None or df.shape[1] < 2:
        df = read_table_flex(path)
    source_col, target_col, third_col = infer_source_target_and_third(df)
    if third_col is not None:
        temp = df[[source_col, target_col, third_col]].copy()
        temp.columns = ["source", "target", "weight"]
        temp["weight"] = pd.to_numeric(temp["weight"], errors="coerce")
        temp = temp.dropna(subset=["weight"])
        temp = temp[temp["weight"] > 0].copy()
        temp["cost"] = 1.0 / temp["weight"]
        G = nx.from_pandas_edgelist(temp, "source", "target", edge_attr=["weight", "cost"], create_using=nx.Graph())
        return G, {"weight_for_nei": "cost", "weight_definition": "traffic strength", "special_rule": "airport_weighted_strength_to_cost", "weighted": True}
    temp = df[[source_col, target_col]].copy(); temp.columns = ["source", "target"]
    G = nx.from_pandas_edgelist(temp, "source", "target", create_using=nx.Graph())
    return G, {"weight_for_nei": None, "weight_definition": "unweighted", "special_rule": "airport_unweighted", "weighted": False}


def load_collaboration_network(path: Path):
    df = read_table_flex(path)
    if df.shape[1] < 2:
        raise ValueError(f"Invalid collaboration file: {path}")
    if df.shape[1] == 2:
        df = df.iloc[:, :2].copy(); df.columns = ["source", "target"]
        G = nx.from_pandas_edgelist(df, "source", "target", create_using=nx.Graph())
        return G, {"weight_for_nei": None, "weight_definition": "unweighted", "special_rule": "collaboration_unweighted", "weighted": False}
    df = df.iloc[:, :3].copy(); df.columns = ["source", "target", "value"]
    df["value_num"] = pd.to_numeric(df["value"], errors="coerce")
    if df["value_num"].notna().all():
        df = df[df["value_num"] > 0].copy(); df["weight"] = df["value_num"]; df["cost"] = 1.0/df["weight"]
        G = nx.from_pandas_edgelist(df, "source", "target", edge_attr=["weight", "cost"], create_using=nx.Graph())
        return G, {"weight_for_nei": "cost", "weight_definition": "strength", "special_rule": "collaboration_weighted_strength_to_cost", "weighted": True}
    df = df.iloc[:, :2].copy(); df.columns = ["source", "target"]
    G = nx.from_pandas_edgelist(df, "source", "target", create_using=nx.Graph())
    return G, {"weight_for_nei": None, "weight_definition": "unweighted", "special_rule": "collaboration_fallback_unweighted", "weighted": False}


def load_ecology_network(path: Path):
    df = pd.read_csv(path, sep=r"\s+", engine="python", header=None, comment="%")
    df = df.iloc[:, :3].copy(); df.columns = ["source", "target", "strength"]
    df["strength"] = pd.to_numeric(df["strength"], errors="coerce")
    df = df[df["strength"] > 0].copy(); df["weight"] = df["strength"]; df["cost"] = 1.0/df["strength"]
    G = nx.from_pandas_edgelist(df, "source", "target", edge_attr=["weight", "cost"], create_using=nx.Graph())
    return G, {"weight_for_nei": "cost", "weight_definition": "strength", "special_rule": "ecology_strength_to_cost", "weighted": True}


def load_matrix_market_network(path: Path):
    A = mmread(path)
    if sparse.issparse(A): A = A.tocsr()
    else: A = sparse.csr_matrix(A)
    if A.shape[0] != A.shape[1]:
        raise ValueError(f"MTX is not square: {path}")
    A = A.tolil(); A.setdiag(0); A = A.tocsr(); A.eliminate_zeros()
    G = nx.from_scipy_sparse_array(A, create_using=nx.Graph())
    weights = [float(data.get("weight", 1.0)) for _, _, data in G.edges(data=True)]
    weighted = len(weights) > 0 and not np.allclose(weights, 1.0)
    if weighted:
        for _, _, data in G.edges(data=True):
            w = float(data.get("weight", 1.0))
            data["cost"] = np.inf if w <= 0 else 1.0 / w
        return G, {"weight_for_nei": "cost", "weight_definition": "matrix weight", "special_rule": "matrix_market_weighted_to_cost", "weighted": True}
    for _, _, data in G.edges(data=True):
        data.pop("weight", None)
    return G, {"weight_for_nei": None, "weight_definition": "unweighted", "special_rule": "matrix_market_unweighted", "weighted": False}


def load_power_network_repo(path: Path):
    A = mmread(path)
    if sparse.issparse(A): A = A.tocsr()
    else: A = sparse.csr_matrix(A)
    if A.shape[0] != A.shape[1]:
        raise ValueError(f"Power MTX is not square: {path}")
    A = A.tolil(); A.setdiag(0); A = A.tocsr(); A.eliminate_zeros(); A.data = np.ones_like(A.data)
    G = nx.from_scipy_sparse_array(A, create_using=nx.Graph())
    for _, _, data in G.edges(data=True):
        data.pop("weight", None)
    return G, {"weight_for_nei": None, "weight_definition": "unweighted", "special_rule": "power_matrix_market_topology_only", "weighted": False}


def load_social_network_repo(path: Path):
    if path.suffix.lower() == '.mtx':
        return load_matrix_market_network(path)
    df = read_table_flex(path)
    if df.shape[1] < 2:
        raise ValueError(f"Invalid social file: {path}")
    df = df.iloc[:, :2].copy(); df.columns = ["source", "target"]
    G = nx.from_pandas_edgelist(df, "source", "target", create_using=nx.Graph())
    return G, {"weight_for_nei": None, "weight_definition": "unweighted", "special_rule": f"social_topology_only:{path.name.lower()}", "weighted": False}


def load_infrastructure_network(path: Path):
    name = path.name.lower(); ext = path.suffix.lower()
    if ext == '.mtx':
        return load_matrix_market_network(path)
    if 'openflights' in name:
        return load_transportation_airport(path)
    if 'euroroad' in name:
        df = read_table_flex(path)
        df = df.iloc[:, :2].copy(); df.columns = ["source", "target"]
        G = nx.from_pandas_edgelist(df, "source", "target", create_using=nx.Graph())
        return G, {"weight_for_nei": None, "weight_definition": "unweighted", "special_rule": "infrastructure_euroroad_unweighted", "weighted": False}
    return load_generic_table_network(path)


def load_graph_format(path: Path):
    ext = path.suffix.lower()
    if ext == '.gml': G = nx.read_gml(path)
    elif ext == '.graphml': G = nx.read_graphml(path)
    elif ext == '.gexf': G = nx.read_gexf(path)
    elif ext == '.net': G = nx.read_pajek(path)
    else: raise ValueError(f"Unsupported graph format: {path}")
    return G, {"weight_for_nei": "weight" if is_weighted_graph(G) else None, "weight_definition": "weight" if is_weighted_graph(G) else "unweighted", "special_rule": "graph_format_loader", "weighted": is_weighted_graph(G)}


def load_generic_table_network(path: Path):
    df = read_table_flex(path)
    if df.shape[1] < 2:
        raise ValueError(f"Too few columns: {path}")
    source_col, target_col, third_col = infer_source_target_and_third(df)
    if third_col is not None:
        temp = df[[source_col, target_col, third_col]].copy(); temp.columns = ["source", "target", "value"]
        temp["value_num"] = pd.to_numeric(temp["value"], errors="coerce")
        if temp["value_num"].notna().all():
            temp = temp[temp["value_num"] > 0].copy(); temp["weight"] = temp["value_num"]
            G = nx.from_pandas_edgelist(temp, "source", "target", edge_attr="weight", create_using=nx.Graph())
            return G, {"weight_for_nei": "weight", "weight_definition": "weight", "special_rule": "generic_numeric_third_column_as_weight", "weighted": True}
    temp = df[[source_col, target_col]].copy(); temp.columns = ["source", "target"]
    G = nx.from_pandas_edgelist(temp, "source", "target", create_using=nx.Graph())
    return G, {"weight_for_nei": None, "weight_definition": "unweighted", "special_rule": "generic_unweighted", "weighted": False}


def load_network(path: str):
    path = Path(path)
    ext = path.suffix.lower(); dataset_type = detect_dataset_type(str(path))
    if dataset_type == 'shl_road_2km': G, meta = load_shl_road_2km_network(path)
    elif dataset_type == 'tehnological_power_grid': G, meta = load_tehnological_power_grid(path)
    elif dataset_type == 'transportation_airport': G, meta = load_transportation_airport(path)
    elif dataset_type == 'collaboration_networks': G, meta = load_collaboration_network(path)
    elif dataset_type == 'ecology_networks': G, meta = load_ecology_network(path)
    elif dataset_type == 'infrastructure_networks': G, meta = load_infrastructure_network(path)
    elif dataset_type == 'power_networks_repo': G, meta = load_power_network_repo(path)
    elif dataset_type == 'social_networks_repo': G, meta = load_social_network_repo(path)
    elif ext in ['.gml', '.graphml', '.gexf', '.net']: G, meta = load_graph_format(path)
    elif ext in ['.csv', '.tsv', '.txt', '.edgelist', '.edges']: G, meta = load_generic_table_network(path)
    elif ext == '.mtx': G, meta = load_matrix_market_network(path)
    else: raise ValueError(f"Unsupported extension: {ext}")
    G = normalize_graph(G, force_undirected=True)
    meta.update({"path": str(path), "dataset_type": dataset_type, "extension": ext, "weighted": bool(meta.get('weighted', is_weighted_graph(G))), "nodes_loaded": G.number_of_nodes(), "edges_loaded": G.number_of_edges()})
    return G, meta


# Null models

def generate_er_like_gcc_graph(n0: int, m0: int, seeds=range(100), frac_tol: float = 0.05) -> Tuple[nx.Graph, Dict]:
    n_min = max(2, int(math.floor(n0 * (1.0 - frac_tol))))
    n_max = max(n_min, int(math.ceil(n0 * (1.0 + frac_tol))))
    m_min = max(1, int(math.floor(m0 * (1.0 - frac_tol))))
    m_max = max(m_min, int(math.ceil(m0 * (1.0 + frac_tol))))

    best = None
    best_meta = None
    for seed in seeds:
        n_candidates = sorted({n0, max(n_min, n0 - 1), min(n_max, n0 + 1), n_min, n_max})
        m_candidates = sorted({m0, max(m_min, m0 - 1), min(m_max, m0 + 1), m_min, m_max})
        for n in n_candidates:
            max_m = n * (n - 1) // 2
            for m in m_candidates:
                if m > max_m:
                    continue
                G = nx.gnm_random_graph(n=n, m=m, seed=seed)
                if G.number_of_nodes() < 2 or G.number_of_edges() < 1:
                    continue
                H = get_gcc(G)
                if H is None or H.number_of_nodes() < 2 or H.number_of_edges() < 1:
                    continue
                score = abs(H.number_of_nodes() - n0) / max(1, n0) + abs(H.number_of_edges() - m0) / max(1, m0)
                if (best is None) or (score < best_meta['score']):
                    best = H
                    best_meta = {"seed": seed, "gen_n": n, "gen_m": m, "gcc_n": H.number_of_nodes(), "gcc_m": H.number_of_edges(), "score": float(score)}
                if score == 0:
                    return best, best_meta
    if best is None:
        raise ValueError(f"Could not generate ER-like GCC graph near n={n0}, m={m0}")
    return best, best_meta


def generate_degree_preserving_graph(G: nx.Graph, seed: int, nswap_per_edge: int = 10, max_tries: int = 20):
    if G.number_of_edges() < 2:
        return G.copy()
    rng = np.random.default_rng(seed)
    m = G.number_of_edges(); nswap = max(10, nswap_per_edge * m)
    for _ in range(max_tries):
        H = G.copy(); s = int(rng.integers(0, 2**31 - 1))
        try:
            nx.connected_double_edge_swap(H, nswap=nswap, seed=s)
            H.remove_edges_from(nx.selfloop_edges(H))
            if nx.is_connected(H):
                return H
        except Exception:
            pass
    return G.copy()


# NEI computation

def shortest_path_matrix(G: nx.Graph, weight_key: Optional[str]):
    D = nx.floyd_warshall_numpy(G, weight=weight_key)
    D = np.asarray(D, dtype=np.float32)
    if not np.isfinite(D).all():
        raise ValueError("Shortest-path matrix contains inf; graph may be disconnected.")
    return D


def choose_batch_size(n: int, requested: int) -> int:
    if n >= 4000: return 1
    if n >= 2500: return min(requested, 2)
    if n >= 1500: return min(requested, 4)
    if n >= 800: return min(requested, 8)
    return requested


def optimize_embedding_batch_torch(D_np: np.ndarray, M=100, dim=2, batch_size=8, steps=400, lr=0.05, device='cuda', seed=42):
    if torch is None:
        raise RuntimeError("torch is not installed")
    if device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    torch.manual_seed(seed); np.random.seed(seed)
    D = torch.tensor(D_np, dtype=torch.float32, device=device)
    N = D.shape[0]; batch_size = choose_batch_size(N, batch_size)
    mask = torch.triu(torch.ones((N, N), dtype=torch.bool, device=device), diagonal=1)
    target = D[mask]
    out = []; done = 0
    while done < M:
        b = min(batch_size, M - done)
        X = torch.nn.Parameter(torch.randn((b, N, dim), dtype=torch.float32, device=device))
        opt = torch.optim.Adam([X], lr=lr)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            dist = torch.cdist(X, X, p=2)
            loss = ((dist[:, mask] - target.unsqueeze(0)) ** 2).mean()
            loss.backward(); opt.step()
            with torch.no_grad():
                X -= X.mean(dim=1, keepdim=True)
        with torch.no_grad():
            out.append(torch.cdist(X, X, p=2).detach().cpu().numpy().astype(np.float32))
        done += b
        if device.startswith('cuda'):
            torch.cuda.empty_cache()
    return np.concatenate(out, axis=0)


def compute_nei_variances(distance_matrices: np.ndarray, eps: float = 1e-12):
    d_mean = np.mean(distance_matrices, axis=0)
    sigma2 = np.var(distance_matrices, axis=0, ddof=0)
    r = sigma2 / np.maximum(d_mean, eps) ** 2
    return d_mean, sigma2, r


def compute_nei_summary(distance_matrices: np.ndarray, eps: float = 1e-12):
    _, _, r = compute_nei_variances(distance_matrices, eps=eps)
    iu = np.triu_indices(r.shape[0], k=1)
    r_pairs = r[iu]
    I = float(np.mean(r_pairs))
    S = float(np.mean((r_pairs - I) ** 2))
    return I, S


def compute_graph_IS(G: nx.Graph, weight_for_nei: Optional[str], ensemble_size: int, dim: int, batch_size: int, steps: int, lr: float, device: str, seed: int):
    D = shortest_path_matrix(G, weight_key=weight_for_nei)
    mats = optimize_embedding_batch_torch(D, M=ensemble_size, dim=dim, batch_size=batch_size, steps=steps, lr=lr, device=device, seed=seed)
    return compute_nei_summary(mats)


def analyze_one_network(path: str, ensemble_size: int, dim: int, batch_size: int, steps: int, lr: float, device: str, seed: int, logger):
    t0 = time.time()
    G_raw, meta = load_network(path)
    G = get_gcc(G_raw)
    if G is None or G.number_of_nodes() < 2 or G.number_of_edges() < 1:
        raise ValueError("GCC is empty or too small.")
    n = G.number_of_nodes(); m = G.number_of_edges(); weight_for_nei = meta.get('weight_for_nei', None)
    logger.info(f"[START] {path} | dataset={meta['dataset_type']} N={n} E={m} weighted={meta['weighted']} weight_def={meta.get('weight_definition', 'unweighted')}")
    real_I, real_S = compute_graph_IS(G, weight_for_nei, ensemble_size, dim, batch_size, steps, lr, device, seed)
    G_er, er_meta = generate_er_like_gcc_graph(n, m, seeds=range(100), frac_tol=0.05)
    er_I, er_S = compute_graph_IS(G_er, None, ensemble_size, dim, batch_size, steps, lr, device, seed + 1000)
    G_deg = generate_degree_preserving_graph(G, seed + 2000)
    deg_I, deg_S = compute_graph_IS(G_deg, None, ensemble_size, dim, batch_size, steps, lr, device, seed + 3000)
    elapsed = time.time() - t0
    note = meta.get('special_rule', '')
    note += f" | er_seed={er_meta['seed']} er_gen=({er_meta['gen_n']},{er_meta['gen_m']}) er_gcc=({er_meta['gcc_n']},{er_meta['gcc_m']}) er_score={er_meta['score']:.6f}"
    row = {
        'path': str(path), 'dataset_type': meta['dataset_type'], 'extension': meta['extension'],
        'Nodes': n, 'Edges': m, 'Weight': bool(meta['weighted']), 'Weight definition': meta.get('weight_definition', 'unweighted'),
        'real network I': real_I, 'real network S': real_S,
        'ER model network I': er_I, 'ER model network S': er_S,
        'degree preserving network I': deg_I, 'degree preserving network S': deg_S,
        'status': 'ok', 'elapsed_sec': round(elapsed, 3), 'note': note,
    }
    logger.info(f"[DONE] {path} | I={real_I:.8g} S={real_S:.8g} | ER_I={er_I:.8g} ER_S={er_S:.8g} | DEG_I={deg_I:.8g} DEG_S={deg_S:.8g} | {elapsed:.1f}s")
    return row


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--roots', nargs='*', default=DEFAULT_ROOTS)
    p.add_argument('--paths-file', type=str, default=None)
    p.add_argument('--xlsx', required=True)
    p.add_argument('--log', required=True)
    p.add_argument('--device', type=str, default='auto')
    p.add_argument('--ensemble-size', type=int, default=100)
    p.add_argument('--dim', type=int, default=2)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--steps', type=int, default=400)
    p.add_argument('--lr', type=float, default=0.05)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--num-shards', type=int, default=1)
    p.add_argument('--shard-index', type=int, default=0)
    p.add_argument('--limit', type=int, default=None)
    return p.parse_args()


def resolve_device(device_arg: str) -> str:
    if device_arg != 'auto': return device_arg
    return 'cuda' if (torch is not None and torch.cuda.is_available()) else 'cpu'


def main():
    args = parse_args(); device = resolve_device(args.device); logger = setup_logger(args.log); init_xlsx(args.xlsx)
    logger.info(f"device={device}")
    logger.info(f"torch_cuda_available={False if torch is None else torch.cuda.is_available()}")
    if args.paths_file:
        with open(args.paths_file, 'r', encoding='utf-8') as f:
            all_paths = [line.strip() for line in f if line.strip()]
        all_paths = filter_paths(all_paths)
    else:
        all_paths = scan_network_files(args.roots)
    if args.limit is not None:
        all_paths = all_paths[:args.limit]
    paths = shard_list(all_paths, args.shard_index, args.num_shards)
    logger.info(f"total_paths_scanned={len(all_paths)}")
    logger.info(f"paths_in_this_shard={len(paths)}")
    logger.info(f"shard={args.shard_index}/{args.num_shards}")
    for path in paths:
        try:
            row = analyze_one_network(path, args.ensemble_size, args.dim, args.batch_size, args.steps, args.lr, device, args.seed, logger)
            append_row_xlsx(args.xlsx, row)
        except Exception as e:
            logger.exception(f"[FAIL] {path} | {e}")
            append_row_xlsx(args.xlsx, {"path": str(path), "dataset_type": detect_dataset_type(path), "extension": Path(path).suffix.lower(), "status": "fail", "elapsed_sec": np.nan, "note": str(e)})


if __name__ == '__main__':
    main()
