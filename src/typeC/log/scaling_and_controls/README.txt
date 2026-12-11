Type C raw-stress scaling and controls
Python 3.12 with NumPy, SciPy, Matplotlib and mpmath.
Run scripts in this directory. For better performance set OPENBLAS_NUM_THREADS before running.

python pre_compute.py upper 20 24 30 40 50 64 80 100 128 160 200 > pre_upper.jsonl
python pre_compute.py lower 10 11 12 13 14 16 20 30 50 80 100 128 160 > pre_lower.jsonl
python pre_large.py 250 320 500 > pre_large_early.jsonl
python pre_large.py 750 > pre_large_750.jsonl
python pre_large.py 1000 --interior > pre_large_1000.jsonl
python pre_compute.py controls > pre_controls.jsonl
python pre_networks.py null > pre_null.json
python pre_networks.py annealed > pre_annealed.json
python pre_certify_controls.py > pre_certified.json
python pre_hypercube.py 3 500 3 4 5 > pre_cube_3.jsonl
python pre_hypercube.py 4 500 4 3 5 > pre_cube_4.jsonl
python pre_hypercube.py 5 500 5 3 4 > pre_cube_5.jsonl
The stored figure can be regenerated with pre_figure.py. The script writes a PDF to ../outputs/.
Near-degenerate optimizer results can depend on the platform and BLAS.