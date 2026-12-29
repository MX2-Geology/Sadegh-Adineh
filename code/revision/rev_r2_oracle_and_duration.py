"""R2 Synthetic (consistent oracle criterion across all 36 synthetic catalogues) + R2 Catalogue Duration (T=10, 20, 40 yr)."""
import sys, os, json, time, datetime as dt
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np, pandas as pd
from sklearn.cluster import DBSCAN
from shapely.geometry import MultiPoint
from matplotlib.path import Path
from pyproj import Proj
import types; _m = types.ModuleType("seismostats"); _m.ForecastCatalog = object; sys.modules.setdefault("seismostats", _m)
from etas.inversion import expected_aftershocks, parameter_dict2array
from etas.simulation import generate_aftershocks
from etas.mc_b_est import simulate_magnitudes
from common import ROOT, project
from clustering import prune
from decluster import nn_zbz

REV_TAB = f'{ROOT}/out/revision_tables'
os.makedirs(REV_TAB, exist_ok=True)
t0 = time.time()
T = json.load(open(f'{ROOT}/out/tables/T_etas_hom30.json'))
par = {k: (np.nan if v is None else v) for k, v in T['params'].items()}; par['log10_iota'] = None
beta = T['beta']; MC = 3.0; DM = 0.1; M_MAX = 7.5
LON0, LON1, LAT0, LAT1 = 26.0, 31.0, 36.0, 41.0
mu_per_km2_day = 10 ** par['log10_mu']
REG = MultiPoint(project([26, 31, 31, 26], [36, 36, 41, 41])).convex_hull
REGP = Path(np.asarray(REG.exterior.coords))
PJ = Proj(proj='aeqd', lat_0=38.5, lon_0=28.0, datum='WGS84', units='km')
N_SRC = 3; R_SRC = 15.0; CELL = 10.0

def lonlat(P): lo, la = PJ(P[:, 0], P[:, 1], inverse=True); return np.asarray(lo), np.asarray(la)
def cells(P): return [tuple(c) for c in np.floor(P / CELL).astype(int)]
def best_j(S, others): return max([len(S & T) / len(S | T) for T in others] + [0.0])

def make_sources(rng, scen):
    src = []
    if scen == 'SRC':
        while len(src) < N_SRC:
            p = rng.uniform([-200, -250], [200, 250])
            if REG.buffer(-60).contains(MultiPoint([p]).geoms[0]) and all(np.hypot(*(p - q)) > 120 for q in src):
                src.append(p)
    return np.array(src)

def background(rng, src, E, t0_dt, t1_dt):
    days = (t1_dt - t0_dt).days
    area = REG.area; nb = rng.poisson(mu_per_km2_day * area * days)
    P = []
    while len(P) < nb:
        q = rng.uniform([-260, -300], [260, 300], (max(nb * 2, 100), 2)); q = q[REGP.contains_points(q)]; P.extend(q.tolist())
    P = np.array(P[:nb]); lab = np.full(len(P), -1)
    for i, c in enumerate(src):
        ne = rng.poisson((E - 1) * mu_per_km2_day * np.pi * R_SRC ** 2 * days)
        r = R_SRC * np.sqrt(rng.random(ne)); th = rng.uniform(0, 2 * np.pi, ne)
        P = np.vstack([P, c + np.c_[r * np.cos(th), r * np.sin(th)]]); lab = np.r_[lab, np.full(ne, i)]
    lo, la = lonlat(P)
    cat = pd.DataFrame(dict(latitude=la, longitude=lo, time=[t0_dt + dt.timedelta(days=float(d)) for d in rng.uniform(0, days, len(P))],
                            magnitude=simulate_magnitudes(len(P), beta=beta, mc=MC - DM / 2, m_max=M_MAX + DM / 2), parent=0, generation=0, is_background=True))
    cat['src'] = lab
    cat = cat.sort_values('time').reset_index(drop=True); cat.index += 1; cat['gen_0_parent'] = cat.index
    th = parameter_dict2array(par)[2:]
    cat['expected_n_aftershocks'] = expected_aftershocks(cat['magnitude'], params=[th, MC - DM / 2], no_start=True, no_end=True)
    cat['n_aftershocks'] = np.random.poisson(cat['expected_n_aftershocks'])
    return cat

def simulate(rng, src, E, t0_dt, t1_dt, max_ev=80000):
    cat = background(rng, src, E, t0_dt, t1_dt); g = 0; L = (t1_dt - t0_dt).days
    while True:
        s = cat.query('generation == @g and n_aftershocks > 0').copy()
        if len(s) == 0: break
        a = generate_aftershocks(s, g, par, beta, MC, delta_m=DM, m_max=M_MAX, timewindow_end=t1_dt, timewindow_length=L)
        a.index += cat.index.max() + 1; a['src'] = -1; cat = pd.concat([cat, a], sort=True); g += 1
        if len(cat) > max_ev: break
    cat = cat[(cat.longitude.between(LON0, LON1)) & (cat.latitude.between(LAT0, LAT1))].copy()
    cat['magnitude'] = np.round(cat.magnitude / DM) * DM
    return cat.sort_values('time').reset_index(drop=True)

def eval_oracle_support(A, Bc, src, rng, B_BOOT=50, mcs_B=25):
    """Apply the EXACT SAME support rule (J_boot >= 0.75 AND J_B >= 0.5) to oracle-wDB10/15/20,
    using both (a) ZBZ-declustered period B (identical to real variants) and (b) true-background period B (pure oracle)."""
    XY = project(A.longitude.values, A.latitude.values); n = len(A)
    tg = pd.to_datetime(A.time) >= dt.datetime(2016, 7, 1) if A.time.min().year >= 2015 else (pd.to_datetime(A.time) >= (A.time.min() + dt.timedelta(days=182)))
    tg = tg.values
    w = (A.is_background.values & tg).astype(float)
    XYB = project(Bc.longitude.values, Bc.latitude.values)
    tB = (pd.to_datetime(Bc.time) - pd.to_datetime(Bc.time).iloc[0]).dt.total_seconds().values / 3.15576e7
    bgB_zbz = nn_zbz(tB, XYB, Bc.magnitude.values, seed=0)['background']
    XB_zbz = XYB[bgB_zbz]
    XB_true = XYB[Bc.is_background.values]
    REPS = [(np.sort(rng.choice(n, int(0.9 * n), replace=False)), None) for _ in range(B_BOOT)]
    REPS = [(i, rng.normal(0, 5.0, (len(i), 2))) for i, _ in REPS]
    def match(ev):
        if len(src) == 0: return -1
        c = XY[ev].mean(0); d = np.hypot(*(src - c).T)
        return int(np.argmin(d)) if d.min() <= R_SRC + 10 else -1
    out = []
    for eps in (10.0, 15.0, 20.0):
        lab = np.full(n, -1); lab[tg] = prune(DBSCAN(eps=eps, min_samples=5).fit_predict(XY[tg], sample_weight=w[tg]))
        Z0 = np.unique(lab[lab >= 0])
        jb = {z: [] for z in Z0}
        for idx, jit in REPS:
            t2 = tg[idx]; l2 = np.full(len(idx), -1)
            l2[t2] = prune(DBSCAN(eps=eps, min_samples=5).fit_predict((XY[idx] + jit)[t2], sample_weight=w[idx][t2]))
            r = lab[idx]
            for z in Z0:
                a = set(np.where(r == z)[0])
                jb[z].append(max([len(a & set(np.where(l2 == ww)[0])) / len(a | set(np.where(l2 == ww)[0])) for ww in np.unique(l2[l2 >= 0])] + [0.0]))
        msB_zbz = max(3, int(round(5 * len(XB_zbz) / max(1.0, w[tg].sum()))))
        lB_zbz = prune(DBSCAN(eps=eps, min_samples=msB_zbz).fit_predict(XB_zbz), mcs_B)
        SB_zbz = [set(cells(XB_zbz[lB_zbz == ww])) for ww in np.unique(lB_zbz[lB_zbz >= 0])]
        msB_true = max(3, int(round(5 * len(XB_true) / max(1.0, w[tg].sum()))))
        lB_true = prune(DBSCAN(eps=eps, min_samples=msB_true).fit_predict(XB_true), mcs_B)
        SB_true = [set(cells(XB_true[lB_true == ww])) for ww in np.unique(lB_true[lB_true >= 0])]
        for z in Z0:
            ev = lab == z; S = set(cells(XY[ev]))
            jbm = float(np.mean(jb[z]))
            jb_z = best_j(S, SB_zbz); jb_t = best_j(S, SB_true)
            out.append(dict(eps=eps, zone=int(z), n=int(ev.sum()), exp_bg=float(w[ev].sum()),
                            J_boot=round(jbm, 3), J_B_zbz=round(jb_z, 3), J_B_true=round(jb_t, 3),
                            sup_zbz=bool(jbm >= 0.75 and jb_z >= 0.5),
                            sup_true=bool(jbm >= 0.75 and jb_t >= 0.5),
                            src=match(ev)))
    return out

# Part A: Exact same 36 catalogues as bench.py (consistent oracle criterion)
oracle_rows = []
jobs = [('H0', 1.0, r) for r in range(1, 13)] + [('SRC', E, r) for E in (5.0, 10.0, 20.0) for r in range(1, 9)]
for scen, E, rep in jobs:
    seed = 1000 * (0 if scen == 'H0' else int(E)) + rep + 7
    np.random.seed(seed); rng = np.random.default_rng(seed)
    src = make_sources(rng, scen)
    A = simulate(rng, src, E, dt.datetime(2016, 1, 1), dt.datetime(2026, 10, 14))
    Bc = simulate(rng, src, E, dt.datetime(2000, 1, 1), dt.datetime(2016, 1, 1))
    zs = eval_oracle_support(A, Bc, src, rng, B_BOOT=50)
    for z in zs:
        oracle_rows.append(dict(scen=scen, E=E, rep=rep, **z))

odf = pd.DataFrame(oracle_rows)
odf.to_csv(f'{REV_TAB}/R2_oracle_consistent_zones.csv', index=False)

# Summarize consistent oracle vs any-zone oracle
osym = []
for (scen, E) in [('H0', 1.0), ('SRC', 5.0), ('SRC', 10.0), ('SRC', 20.0)]:
    n_cat = 12 if scen == 'H0' else 8
    for eps in (10.0, 15.0, 20.0):
        sub = odf[(odf.scen == scen) & (odf.E == E) & (odf.eps == eps)]
        if scen == 'H0':
            osym.append(dict(scen=scen, E=E, eps=eps, n_cat=n_cat,
                             cat_any=int(sub['rep'].nunique()),
                             cat_sup_zbz=int(sub[sub.sup_zbz]['rep'].nunique()),
                             cat_sup_true=int(sub[sub.sup_true]['rep'].nunique())))
        else:
            hits_any = sub[sub.src >= 0][['rep', 'src']].drop_duplicates().shape[0]
            hits_zbz = sub[(sub.src >= 0) & sub.sup_zbz][['rep', 'src']].drop_duplicates().shape[0]
            hits_true = sub[(sub.src >= 0) & sub.sup_true][['rep', 'src']].drop_duplicates().shape[0]
            fp_zbz = int(sub[(sub.src < 0) & sub.sup_zbz]['rep'].nunique())
            osym.append(dict(scen=scen, E=E, eps=eps, n_cat=n_cat, n_src=3*n_cat,
                             power_any=round(hits_any / (3*n_cat), 3),
                             power_sup_zbz=round(hits_zbz / (3*n_cat), 3),
                             power_sup_true=round(hits_true / (3*n_cat), 3),
                             fp_cat_sup_zbz=fp_zbz))
osdf = pd.DataFrame(osym)
osdf.to_csv(f'{REV_TAB}/R2_oracle_consistent_summary.csv', index=False)
print("=== R2 CONSISTENT ORACLE SUMMARY ===")
print(osdf.to_string(index=False))

# Part B: Catalogue duration sensitivity T = 10, 20, 40 yr (6 reps per (T, E) for SRC E=5,10,20 and H0)
# Using true background (oracle) AND ZBZ declustering on both A (duration T) and B (duration T) with the exact support rule!
dur_rows = []
for T_yr in (10, 20, 40):
    for scen, E in [('H0', 1.0), ('SRC', 5.0), ('SRC', 10.0), ('SRC', 20.0)]:
        n_rep = 6
        for rep in range(1, n_rep + 1):
            seed = 50000 + T_yr * 1000 + (0 if scen == 'H0' else int(E) * 20) + rep
            np.random.seed(seed); rng = np.random.default_rng(seed)
            src = make_sources(rng, scen)
            t_start = dt.datetime(2000, 1, 1)
            t_end = t_start + dt.timedelta(days=int(round(T_yr * 365.25)))
            A_dur = background(rng, src, E, t_start, t_end)
            # Note: for T=20, 40 yr, full ETAS cascade can exceed 80k events; simulate aftershocks with cap 100k for ZBZ,
            # and also evaluate pure background (oracle) directly from A_dur!
            A_full = simulate(rng, src, E, t_start, t_end, max_ev=100000)
            B_full = simulate(rng, src, E, t_start, t_end, max_ev=100000)
            # Evaluate oracle on A_full & B_full
            oz = eval_oracle_support(A_full, B_full, src, rng, B_BOOT=30)
            # Also evaluate ZBZ-declustered DBSCAN (eps=10, 15 km, min_samples=5, mcs=50) on A_full & B_full
            XY = project(A_full.longitude.values, A_full.latitude.values)
            tA = (pd.to_datetime(A_full.time) - pd.to_datetime(A_full.time).iloc[0]).dt.total_seconds().values / 3.15576e7
            bgA_z = nn_zbz(tA, XY, A_full.magnitude.values, seed=0)['background']
            XYB = project(B_full.longitude.values, B_full.latitude.values)
            tB = (pd.to_datetime(B_full.time) - pd.to_datetime(B_full.time).iloc[0]).dt.total_seconds().values / 3.15576e7
            bgB_z = nn_zbz(tB, XYB, B_full.magnitude.values, seed=0)['background']
            for eps in (10.0, 15.0):
                # oracle hits
                sub = [z for z in oz if z['eps'] == eps]
                h_any = len(set(z['src'] for z in sub if z['src'] >= 0))
                h_sup = len(set(z['src'] for z in sub if z['src'] >= 0 and z['sup_true']))
                fp_sup = sum(1 for z in sub if z['src'] < 0 and z['sup_true'])
                dur_rows.append(dict(T_yr=T_yr, scen=scen, E=E, rep=rep, method=f'oracle_wDB{eps:g}',
                                     n_A=len(A_full), n_bg_true=int(A_full.is_background.sum()),
                                     hits_any=h_any, hits_sup=h_sup, fp_sup=fp_sup))
                # ZBZ DBSCAN hits (any zone + cross-period B persistence J_B >= 0.5)
                XA = XY[bgA_z]; XB = XYB[bgB_z]
                lA = prune(DBSCAN(eps=eps, min_samples=5).fit_predict(XA), 50)
                lB = prune(DBSCAN(eps=eps, min_samples=5).fit_predict(XB), 50)
                SB = [set(cells(XB[lB == ww])) for ww in np.unique(lB[lB >= 0])]
                zh_any = set(); zh_sup = set(); zfp = 0
                for zz in np.unique(lA[lA >= 0]):
                    ev = lA == zz; S = set(cells(XA[ev])); jb = best_j(S, SB)
                    if len(src) > 0:
                        c = XA[ev].mean(0); d = np.hypot(*(src - c).T)
                        msrc = int(np.argmin(d)) if d.min() <= R_SRC + 10 else -1
                    else: msrc = -1
                    if msrc >= 0:
                        zh_any.add(msrc)
                        if jb >= 0.5: zh_sup.add(msrc)
                    elif jb >= 0.5:
                        zfp += 1
                dur_rows.append(dict(T_yr=T_yr, scen=scen, E=E, rep=rep, method=f'ZBZ_DB{eps:g}',
                                     n_A=len(A_full), n_bg_true=int(A_full.is_background.sum()),
                                     hits_any=len(zh_any), hits_sup=len(zh_sup), fp_sup=zfp))

ddf = pd.DataFrame(dur_rows)
ddf.to_csv(f'{REV_TAB}/R2_duration_sensitivity_runs.csv', index=False)
ds = ddf.groupby(['T_yr', 'scen', 'E', 'method']).agg(
    n_rep=('rep', 'count'),
    mean_bg=('n_bg_true', 'mean'),
    power_any=('hits_any', lambda x: round(x.sum() / (3 * len(x)), 3)),
    power_sup=('hits_sup', lambda x: round(x.sum() / (3 * len(x)), 3)),
    fp_rate_cat=('fp_sup', lambda x: round((x > 0).mean(), 3))
).reset_index()
ds.to_csv(f'{REV_TAB}/R2_duration_sensitivity_summary.csv', index=False)
print("\n=== R2 DURATION SENSITIVITY SUMMARY ===")
print(ds.to_string(index=False))
print("Total runtime_s:", round(time.time() - t0))
