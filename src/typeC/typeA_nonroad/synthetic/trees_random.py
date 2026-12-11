import os, sys, json
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ.setdefault(v, '1')
import networkx as nx
from multiprocessing import Pool
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H]
import trees_exhaustive as TE
if __name__ == '__main__':
    Ns = [16, 18, 20, 24, 28, 32, 40, 48]; K = 150
    tasks = [nx.to_graph6_bytes(nx.random_labeled_tree(N, seed=100000 * N + k), header=False).decode().strip() for N in Ns for k in range(K)]
    with Pool(9) as P: out = P.map(TE.job, tasks, chunksize=10)
    json.dump(out, open(os.path.join(H, 'trees_random.json'), 'w')); print(len(out))
