"""R1.2: Analyse correlation between cluster stability (J_mean) and triggered fraction accounting for cluster size, spatial density, and merging."""
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np, pandas as pd, json
from common import ROOT as _ROOT
REV_TAB = f'{_ROOT}/out/revision_tables'
os.makedirs(REV_TAB, exist_ok=True)
from scipy.stats import spearmanr
from shapely.geometry import MultiPoint
from common import ROOT, SEED
from clustering import run
from wa3 import load_A, hull

A = load_A()
XY = A[['x', 'y']].values
LL = A[['lon', 'lat']].values
Z = pd.read_csv(f'{ROOT}/out/tables/T_zones_all_methods.csv')

# Compute area, spatial density, nearest-zone hull distance, and empirical bootstrap merge rate for each method's default zones
rng = np.random.default_rng(SEED + 102)
B = 200
n = len(A)
reps = [(np.sort(rng.choice(n, int(0.9 * n), replace=False)), rng.normal(0, 5.0, (int(0.9 * n), 2))) for _ in range(B)]

extra = []
for m in ['SCIT', 'DBKM', 'HDB', 'OPT']:
    lab = A[f'z_{m}'].values
    zones = sorted(np.unique(lab[lab >= 0]))
    hulls = {z: MultiPoint(XY[lab == z]).convex_hull for z in zones}
    areas = {z: max(hulls[z].area, 1.0) for z in zones}
    # Nearest other zone hull distance (km)
    nn_dist = {}
    for z in zones:
        ds = [hulls[z].distance(hulls[w]) for w in zones if w != z]
        nn_dist[z] = float(min(ds)) if ds else np.nan
    # Empirical merge rate in B=200 bootstrap replicates: fraction of replicates where zone z shares its dominant replicate cluster with >=1 other raw zone
    merge_cnt = {z: 0 for z in zones}
    split_cnt = {z: 0 for z in zones}
    for idx, jit in reps:
        P2 = XY[idx] + jit
        LL2 = LL[idx] + np.c_[jit[:, 0] / 88.0, jit[:, 1] / 111.0]
        l2 = run(m, P2, LL2)
        r = lab[idx]
        dom = {}
        for z in zones:
            w = l2[r == z]
            w_pos = w[w >= 0]
            if len(w_pos) == 0:
                dom[z] = -1
            else:
                vals, cnts = np.unique(w_pos, return_counts=True)
                dom[z] = int(vals[np.argmax(cnts)])
                # split if dominant cluster holds < 70% of retained zone events
                if cnts.max() / max(1, len(w)) < 0.7:
                    split_cnt[z] += 1
        # merge if another zone shares the same dominant cluster >= 0
        for z in zones:
            if dom[z] >= 0 and sum(1 for w in zones if w != z and dom[w] == dom[z]) > 0:
                merge_cnt[z] += 1
    for z in zones:
        nz = int((lab == z).sum())
        extra.append(dict(
            method=m, zone=int(z), area_km2=round(areas[z], 1),
            density_per_km2=round(nz / areas[z], 4),
            nn_zone_dist_km=round(nn_dist[z], 2),
            merge_rate=round(merge_cnt[z] / B, 3),
            split_rate=round(split_cnt[z] / B, 3)
        ))

E = pd.DataFrame(extra)
M = Z.merge(E, on=['method', 'zone'])
M.to_csv(f'{REV_TAB}/R1_2_stability_covariates.csv', index=False)

def partial_spearman(df, xcol, ycol, covs):
    """Partial Spearman correlation via OLS residualisation on rank-transformed variables."""
    R = df[[xcol, ycol] + covs].rank()
    X = np.column_stack([np.ones(len(R)), R[covs].values])
    rx = R[xcol].values - X @ np.linalg.lstsq(X, R[xcol].values, rcond=None)[0]
    ry = R[ycol].values - X @ np.linalg.lstsq(X, R[ycol].values, rcond=None)[0]
    r, p = spearmanr(rx, ry)
    # Adjust df for k covariates (t-test)
    from scipy.stats import t as tdist
    df_eff = len(R) - 2 - len(covs)
    if df_eff > 0 and abs(r) < 1:
        tval = r * np.sqrt(df_eff / (1 - r**2))
        p_adj = float(2 * tdist.sf(abs(tval), df_eff))
    else:
        p_adj = float(p)
    return round(float(r), 3), round(p_adj, 4)

out = {}
for m in ['DBKM', 'SCIT', 'HDB', 'OPT', 'ALL']:
    sub = M if m == 'ALL' else M[M.method == m]
    r_etas, p_etas = spearmanr(sub.J_mean, sub.Ptr_ETAS_hom)
    r_zbz, p_zbz = spearmanr(sub.J_mean, sub.Ptr_ZBZ)
    r_gk, p_gk = spearmanr(sub.J_mean, sub.Ptr_GK)
    r_n, p_n = spearmanr(sub.J_mean, sub.n)
    r_den, p_den = spearmanr(sub.J_mean, sub.density_per_km2)
    r_nn, p_nn = spearmanr(sub.J_mean, sub.nn_zone_dist_km)
    r_mrg, p_mrg = spearmanr(sub.J_mean, sub.merge_rate)
    pr_etas, pp_etas = partial_spearman(sub, 'J_mean', 'Ptr_ETAS_hom', ['n', 'density_per_km2', 'merge_rate'])
    pr_zbz, pp_zbz = partial_spearman(sub, 'J_mean', 'Ptr_ZBZ', ['n', 'density_per_km2', 'merge_rate'])
    pr_gk, pp_gk = partial_spearman(sub, 'J_mean', 'Ptr_GK', ['n', 'density_per_km2', 'merge_rate'])
    out[m] = dict(
        n=len(sub),
        spearman_J_Ptr_ETAS=[round(float(r_etas), 3), round(float(p_etas), 4)],
        spearman_J_Ptr_ZBZ=[round(float(r_zbz), 3), round(float(p_zbz), 4)],
        spearman_J_Ptr_GK=[round(float(r_gk), 3), round(float(p_gk), 4)],
        spearman_J_n=[round(float(r_n), 3), round(float(p_n), 4)],
        spearman_J_density=[round(float(r_den), 3), round(float(p_den), 4)],
        spearman_J_nn_dist=[round(float(r_nn), 3), round(float(p_nn), 4)],
        spearman_J_merge_rate=[round(float(r_mrg), 3), round(float(p_mrg), 4)],
        partial_J_Ptr_ETAS_ctrl_n_den_mrg=[pr_etas, pp_etas],
        partial_J_Ptr_ZBZ_ctrl_n_den_mrg=[pr_zbz, pp_zbz],
        partial_J_Ptr_GK_ctrl_n_den_mrg=[pr_gk, pp_gk],
    )

json.dump(out, open(f'{REV_TAB}/R1_2_stability_corr.json', 'w'), indent=1)
print("=== DBKM COVARIATES ===")
print(M[M.method == 'DBKM'][['zone', 'n', 'J_mean', 'stable', 'Ptr_ETAS_hom', 'density_per_km2', 'nn_zone_dist_km', 'merge_rate', 'split_rate']].to_string(index=False))
print("\n=== CORRELATIONS ===")
print(json.dumps(out, indent=1))
