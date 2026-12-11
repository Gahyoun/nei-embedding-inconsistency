"""ring2chord.py -- C_32 + (0,8) + second chord (6,18) or (1,13). Numerical (not interval) check of the review claims:
optimal rank 3 vs 4, and planar cost / Q > 0.5224% vs < 0.4973%. Same pipeline as survey_full rank_one (p=5,7, L_w cert)."""
import os, sys, json, numpy as np
os.environ['OMP_NUM_THREADS'] = '1'
R0 = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'NEI-typeC-p1p5-review-2026-11-27')
def Dmat(n, chords):
    from scipy.sparse.csgraph import shortest_path
    A = np.zeros((n, n))
    for i in range(n): A[i, (i+1) % n] = A[(i+1) % n, i] = 1
    for a, b in chords: A[a, b] = A[b, a] = 1
    return shortest_path(A, unweighted=True, directed=False)
if __name__ == '__main__':
    sys.path.insert(0, R0); os.chdir(R0)
    import restarts_p2p5 as R
    from multiprocessing import Pool
    out = {}
    with Pool(3) as pool:
        for second in ((6, 18), (1, 13)):
            D = Dmat(32, [(0, 8), second]); iu = np.triu_indices(32, 1); Q = float((D[iu]**2).sum()); row = dict(Q=Q)
            for p in (2, 3, 4, 5, 7):
                r = R.run(D, p, 120 if p == 2 else 48, pool); row[p] = dict(F=r['F_min'], rank=r['rank'], cert=r['cert_lmin'], share=r['share_gs'])
                print(second, p, row[p], flush=True)
            Finf = min(row[p]['F'] for p in (5, 7)); row['planar_cost_over_Q_pct'] = 100*(row[2]['F'] - Finf)/Q
            row['planar_cost'] = row[2]['F'] - Finf; out[str(second)] = row
            print(second, 'Q', Q, 'Delta2', row['planar_cost'], 'Delta2/Q %', row['planar_cost_over_Q_pct'], flush=True)
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ring2chord.json'), 'w'), indent=1)
