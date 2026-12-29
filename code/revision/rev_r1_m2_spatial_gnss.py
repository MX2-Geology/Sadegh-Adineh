"""R1 Minor 2 (spatial autocorrelation-aware GNSS strain test) + R2 Geology (GCMT & fault geometry per constructive zone)."""
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np, pandas as pd, json
from common import ROOT as _ROOT
REV_TAB = f'{_ROOT}/out/revision_tables'
os.makedirs(REV_TAB, exist_ok=True)
from scipy.stats import mannwhitneyu
from sklearn.neighbors import KDTree
from shapely.geometry import MultiPoint
from common import ROOT, SEED, project
from wa3 import load_A, inside, REGPOLY, fault_lines

rng = np.random.default_rng(SEED + 106)
A = load_A()
XY = A[['x', 'y']].values
grid = pd.read_csv(f'{ROOT}/out/data/gnss_strain_grid.csv')
GP = project(grid.lon, grid.lat)
gtree = KDTree(GP)
I2ev = grid.I2.values[gtree.query(XY, k=1)[1].ravel()]

lab = A['z_DBKM'].values
in_z = lab >= 0
obs_diff_med = float(np.median(I2ev[in_z]) - np.median(I2ev[~in_z]))
obs_diff_mean = float(np.mean(I2ev[in_z]) - np.mean(I2ev[~in_z]))
mwu_p = float(mannwhitneyu(I2ev[in_z], I2ev[~in_z], alternative='greater').pvalue)

# 1. Spatial rotation-translation permutation of the 13 DBKM zones (1,000 draws, same null as fault test)
zs = sorted(np.unique(lab[lab >= 0]))
N_PERM = 1000
null_rot_med = []
null_rot_mean = []
for _ in range(N_PERM):
    P = []
    for z in zs:
        Q = XY[lab == z]; c = Q.mean(0)
        for _try in range(50):
            th = rng.uniform(0, 2 * np.pi)
            rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
            Qn = (Q - c) @ rot.T + c + rng.uniform(-50.0, 50.0, 2)
            if inside(REGPOLY, Qn[::10]).mean() >= 0.8:
                break
        P.append(Qn)
    Pall = np.vstack(P)
    i2_in = grid.I2.values[gtree.query(Pall, k=1)[1].ravel()]
    null_rot_med.append(float(np.median(i2_in) - np.median(I2ev[~in_z])))
    null_rot_mean.append(float(np.mean(i2_in) - np.mean(I2ev[~in_z])))

null_rot_med = np.array(null_rot_med)
null_rot_mean = np.array(null_rot_mean)
p_rot_med = float((1 + (null_rot_med >= obs_diff_med).sum()) / (1 + N_PERM))
p_rot_mean = float((1 + (null_rot_mean >= obs_diff_mean).sum()) / (1 + N_PERM))

# 2. Spatial block permutation (50 km x 50 km blocks, 1,000 permutations of block-level I2 values)
bx = np.floor(XY[:, 0] / 50.0).astype(int)
by = np.floor(XY[:, 1] / 50.0).astype(int)
bkey = [f"{a}_{b}" for a, b in zip(bx, by)]
ub = sorted(set(bkey))
bidx = {k: np.where(np.array(bkey) == k)[0] for k in ub}
b_i2 = np.array([np.median(I2ev[bidx[k]]) for k in ub])
b_in = np.array([in_z[bidx[k]].mean() >= 0.5 for k in ub])
obs_blk_diff = float(np.median(b_i2[b_in]) - np.median(b_i2[~b_in]))
null_blk = []
for _ in range(N_PERM):
    perm = rng.permutation(b_in)
    null_blk.append(float(np.median(b_i2[perm]) - np.median(b_i2[~perm])))
null_blk = np.array(null_blk)
p_blk = float((1 + (null_blk >= obs_blk_diff).sum()) / (1 + N_PERM))

# Also check GCMT + GEM fault geometry for constructive zones (Denizli, Simav-Sindirgi, SE Aegean)
gc = pd.read_csv(f'{ROOT}/out/data/gcmt_box.csv')
GC = project(gc.lon, gc.lat)
Ac = pd.read_csv(f'{ROOT}/out/data/cat_A_labels_constructive.csv')
L, _ = fault_lines()

def axial_mean(az):
    a = np.radians(np.asarray(az) * 2)
    return float((np.degrees(np.arctan2(np.sin(a).sum(), np.cos(a).sum())) / 2) % 180)

def axdiff(a, b):
    d = abs((a - b) % 180)
    return min(d, 180 - d)

# Inspect constructive zone columns
cz_cols = [c for c in Ac.columns if c.startswith('cz_') or c.startswith('wdb') or 'hom30' in c or 'ker30' in c]
cz_summary = []
for col in ['wdb_hom30_15', 'wdb_ker30_15', 'wdb_hom30_20']:
    if col not in Ac.columns: continue
    for z in sorted(Ac[col].unique()):
        if z < 0: continue
        E = Ac[Ac[col] == z]
        Q = E[['x', 'y']].values
        hb = MultiPoint(Q).convex_hull.buffer(15)
        # GCMT inside hull + 15 km
        m_gc = [hb.contains(MultiPoint([p]).geoms[0]) for p in GC]
        gsub = gc[m_gc]
        # GNSS inside hull + 15 km
        m_gn = [hb.contains(MultiPoint([p]).geoms[0]) for p in GP]
        nsub = grid[m_gn]
        # Fault strikes inside hull + 15 km
        segs = []
        for Lq in L:
            if Lq.intersects(hb):
                I = Lq.intersection(hb)
                for pp in (I.geoms if hasattr(I, 'geoms') else [I]):
                    c = np.array(pp.coords)
                    if len(c) >= 2:
                        dxy = np.diff(c, axis=0); Lseg = np.hypot(dxy[:, 0], dxy[:, 1])
                        az = np.degrees(np.arctan2(dxy[:, 0], dxy[:, 1])) % 180
                        for a_, l_ in zip(az, Lseg): segs.append((a_, l_))
        f_strike = None
        if segs:
            azs, ls = zip(*segs)
            a2 = np.radians(np.array(azs) * 2)
            f_strike = round(float((np.degrees(np.arctan2((np.array(ls)*np.sin(a2)).sum(), (np.array(ls)*np.cos(a2)).sum())) / 2) % 180), 1)
        cz_summary.append(dict(
            variant=col, zone=int(z), lon=round(float(E.lon.mean()), 2), lat=round(float(E.lat.mean()), 2),
            n_ev=len(E), n_gcmt=len(gsub),
            gcmt_regime=gsub['regime'].value_counts().to_dict() if 'regime' in gsub.columns else {},
            T_az=round(axial_mean(gsub.T_az), 1) if len(gsub) else None,
            gnss_ext_az=round(axial_mean(nsub.ext_az), 1) if len(nsub) else None,
            I2_med=round(float(nsub.I2.median()), 1) if len(nsub) else None,
            fault_strike=f_strike
        ))

out = dict(
    gnss_naive_MWU_p=mwu_p,
    obs_median_in=round(float(np.median(I2ev[in_z])), 2),
    obs_median_out=round(float(np.median(I2ev[~in_z])), 2),
    obs_diff_med=round(obs_diff_med, 2),
    obs_diff_mean=round(obs_diff_mean, 2),
    spatial_rot_trans_p_med=round(p_rot_med, 4),
    spatial_rot_trans_p_mean=round(p_rot_mean, 4),
    spatial_block50km_n_blocks=len(ub),
    spatial_block50km_n_in=int(b_in.sum()),
    spatial_block50km_obs_diff=round(obs_blk_diff, 2),
    spatial_block50km_p=round(p_blk, 4),
    cz_cols=cz_cols,
    constructive_geology=cz_summary
)
json.dump(out, open(f'{REV_TAB}/R1_m2_spatial_gnss_geol.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
