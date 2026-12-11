Type C 2f: N=64..1024 scaling of the dimension gap
core.py     graph families (grid, ER, SBM, RGG, real), weighted SMACOF + L-BFGS, stress matrix
run.py      2D restart ensemble, NEI, 2d bound, p=12 lift          -> res.jsonl   (tasks.txt)
run2.py     same + lift to p=min(N-1,64), certified optimum, capture -> res2.jsonl (tasks2.txt)
dscan.py    2d bound applied to d=1..5 restart ensembles             -> dres.jsonl (needs res2.jsonl)
gcbig*.py   critical exponent gamma_c(n,k) of P_n+(0,k)              -> gcbig*.jsonl
real networks (ca-netscience, rt-twitter-copen, soc-wiki-Vote, inf-euroroad) from networkrepository.com, largest component
usage: python3 run.py tasks.txt WORKER_ID N_WORKERS out.jsonl
