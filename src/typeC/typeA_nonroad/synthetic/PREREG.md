# Saturation dimension p_sat = rank of the full-dimensional raw-stress optimum (written before the scan, 2026-12-02)

Families (unit hop costs, largest component): RGG in [0,1]^2 with r = sqrt(8/(pi N)); RGG in [0,1]^3 with <k> matched (~7.2);
ER G(N, m = 3.6 N); L x L square grid; uniform random labelled tree. N = 32, 64, 128, 256, 512 (grid: L = 6, 8, 11, 16, 23); 8 graphs per (family, N).
Solver: full-dimension L-BFGS from classical MDS, truncate at sv^2 > 1e-10 sv1^2, re-polish. Certificate: lambda_min(L_omega)/max|lambda| > -1e-6.
rank = #(sv^2 > 1e-8 sv1^2); report dual nullity of L_omega (eigs < 1e-7) beside it; a graph counts only if rank == nullity (strict complementarity).
Questions, decided before looking:
 Q1 Does p_sat grow with N in each family? Call it growing if the Spearman rho(N, p_sat) > 0.5 with p < 0.01 over the pooled graphs.
 Q2 If growing, report the log-log slope of median p_sat vs N with a bootstrap 95% interval over graphs; no claim of a universal exponent.
 Q3 Does the gap (F_2 - F_inf)/Q stay finite as N grows? Report medians; F_2 is the best of 10 restarts (upper bound on the p=2 minimum).
