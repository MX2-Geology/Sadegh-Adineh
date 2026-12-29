"""R1.1: Random-thinning controls matched to ETAS retention counts + sensitivity to minimum cluster size (mcs) and MinPts."""
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np, pandas as pd, json
from common import ROOT, SEED
REV_TAB = f'{ROOT}/out/revision_tables'
os.makedirs(REV_TAB, exist_ok=True)
from clustering import run, jaccard_stability
from wa3 import load_A, real

rng = np.random.default_rng(SEED + 101)
A = load_A()
XY = A[['x', 'y']].values
LL = A[['lon', 'lat']].values
n = len(A)
tgt = A['P_bg_hom30'].notna().values
tgt_idx = np.where(tgt)[0]

R_hom = real('hom30')   # K=20 x n boolean
R_ker = real('ker30')
K = R_hom.shape[0]

# 1. Catalogue-matched uniform random thinning (same retained count N_k as each ETAS hom30 realisation, drawn from target events)
R_rand_cat = np.zeros_like(R_hom, dtype=bool)
for k in range(K):
    nk = int(R_hom[k].sum())
    pick = rng.choice(tgt_idx, size=nk, replace=False)
    R_rand_cat[k, pick] = True

# 2. Zone-matched random thinning for DBKM (same retained count within each raw DBKM zone and outside as ETAS hom30)
lab_dbkm = A['z_DBKM'].values
R_rand_zone = np.zeros_like(R_hom, dtype=bool)
for k in range(K):
    for z in np.unique(lab_dbkm):
        pool = np.where((lab_dbkm == z) & tgt)[0]
        nk = int((R_hom[k] & (lab_dbkm == z)).sum())
        if nk > 0:
            pick = rng.choice(pool, size=min(nk, len(pool)), replace=False)
            R_rand_zone[k, pick] = True

# Load original zone stability labels
Z0 = pd.read_csv(f'{ROOT}/out/tables/T_zones_all_methods.csv')
stable_map = {(r.method, int(r.zone)): bool(r.stable) for r in Z0.itertuples()}

rows = []
# Grid for DBKM: mcs in [50, 25, 15, 10], minpts in [5, 4, 3]
# Also SCIT, HDB, OPT for mcs in [50, 25, 15, 10] at minpts=5
configs = []
for mcs in [50, 25, 15, 10]:
    for mp in [5, 4, 3]:
        configs.append(('DBKM', mcs, mp))
for m in ['SCIT', 'HDB', 'OPT']:
    for mcs in [50, 25, 15, 10]:
        configs.append((m, mcs, 5))

regimes = [
    ('ETAS_hom30', R_hom),
    ('ETAS_ker30', R_ker),
    ('Random_cat_matched', R_rand_cat),
]
# Add zone-matched thinning for DBKM
for method, mcs, mp in configs:
    lab = A[f'z_{method}'].values
    zones = np.unique(lab[lab >= 0])
    reg_list = regimes + ([('Random_zone_matched', R_rand_zone)] if method == 'DBKM' else [])
    for reg_name, R in reg_list:
        vals_retained = {z: [] for z in zones}
        n_ret_zone = {z: [] for z in zones}
        for k in range(K):
            s = np.where(R[k])[0]
            if len(s) < mcs:
                for z in zones:
                    vals_retained[z].append(0.0)
                    n_ret_zone[z].append(int((R[k] & (lab == z)).sum()))
                continue
            lb = run(method, XY[s], LL[s], minpts=mp, mcs=mcs)
            full = np.full(n, -1)
            full[s] = lb
            # Persistence on retained events (same definition as 16_validate3.py)
            j = jaccard_stability(np.where(R[k], lab, -1), full, np.arange(n))
            for z in zones:
                vals_retained[z].append(j.get(z, 0.0))
                n_ret_zone[z].append(int((R[k] & (lab == z)).sum()))
        for z in zones:
            jm = float(np.mean(vals_retained[z]))
            rows.append(dict(
                method=method, mcs=mcs, minpts=mp, regime=reg_name, zone=int(z),
                raw_n=int((lab == z).sum()), stable=stable_map[(method, int(z))],
                mean_retained_n=round(float(np.mean(n_ret_zone[z])), 1),
                persist_J=round(jm, 3), persistent=jm >= 0.5
            ))

df = pd.DataFrame(rows)
df.to_csv(f'{REV_TAB}/R1_1_thinning_zones.csv', index=False)

# Summary table
sum_rows = []
for (method, mcs, mp, reg_name), g in df.groupby(['method', 'mcs', 'minpts', 'regime']):
    gs = g[g.stable]
    sum_rows.append(dict(
        method=method, mcs=mcs, minpts=mp, regime=reg_name,
        n_zones=len(g), n_stable=len(gs),
        n_persist_all=int(g.persistent.sum()),
        n_persist_stable=int(gs.persistent.sum()),
        mean_J_all=round(float(g.persist_J.mean()), 3),
        mean_J_stable=round(float(gs.persist_J.mean()), 3) if len(gs) else np.nan,
        max_J_stable=round(float(gs.persist_J.max()), 3) if len(gs) else np.nan,
        mean_ret_n_stable=round(float(gs.mean_retained_n.mean()), 1) if len(gs) else np.nan,
    ))
sdf = pd.DataFrame(sum_rows).sort_values(['method', 'mcs', 'minpts', 'regime'])
sdf.to_csv(f'{REV_TAB}/R1_1_thinning_summary.csv', index=False)
print("=== DBKM SUMMARY ===")
print(sdf[sdf.method == 'DBKM'].to_string(index=False))
print("\n=== OTHER METHODS (minpts=5) ===")
print(sdf[(sdf.method != 'DBKM') & (sdf.minpts == 5)].to_string(index=False))
