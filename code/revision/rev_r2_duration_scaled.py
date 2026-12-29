"""Companion duration sensitivity with duration-scaled min_samples = 5*(T/10) vs fixed min_samples = 5 (T = 10, 20, 40 yr)."""
import sys, os, json, time, datetime as dt
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np, pandas as pd
from sklearn.cluster import DBSCAN
from shapely.geometry import MultiPoint
from matplotlib.path import Path
from pyproj import Proj
import types; _m = types.ModuleType("seismostats"); _m.ForecastCatalog = object; sys.modules.setdefault("seismostats", _m)
from etas.mc_b_est import simulate_magnitudes
from common import ROOT, project
from clustering import prune

REV_TAB = f'{ROOT}/out/revision_tables'
os.makedirs(REV_TAB, exist_ok=True)
T_cfg = json.load(open(f'{ROOT}/out/tables/T_etas_hom30.json'))
par = {k: (np.nan if v is None else v) for k, v in T_cfg['params'].items()}
beta = T_cfg['beta']; MC = 3.0; DM = 0.1; M_MAX = 7.5
mu_per_km2_day = 10 ** par['log10_mu']
REG = MultiPoint(project([26, 31, 31, 26], [36, 36, 41, 41])).convex_hull
REGP = Path(np.asarray(REG.exterior.coords))
N_SRC = 3; R_SRC = 15.0; CELL = 10.0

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

def bg_points(rng, src, E, T_yr):
    days = T_yr * 365.25
    area = REG.area; nb = rng.poisson(mu_per_km2_day * area * days)
    P = []
    while len(P) < nb:
        q = rng.uniform([-260, -300], [260, 300], (max(nb * 2, 100), 2)); q = q[REGP.contains_points(q)]; P.extend(q.tolist())
    P = np.array(P[:nb])
    for i, c in enumerate(src):
        ne = rng.poisson((E - 1) * mu_per_km2_day * np.pi * R_SRC ** 2 * days)
        r = R_SRC * np.sqrt(rng.random(ne)); th = rng.uniform(0, 2 * np.pi, ne)
        P = np.vstack([P, c + np.c_[r * np.cos(th), r * np.sin(th)]])
    return P

t0 = time.time()
rows = []
for T_yr in (10, 20, 40):
    ms_scaled = int(round(5 * T_yr / 10))
    mcs_scaled = int(round(25 * T_yr / 10))
    for scen, E in [('H0', 1.0), ('SRC', 5.0), ('SRC', 10.0), ('SRC', 20.0)]:
        for rep in range(1, 11):  # 10 replicates per (T, scen, E)
            seed = 60000 + T_yr * 1000 + (0 if scen == 'H0' else int(E) * 20) + rep
            rng = np.random.default_rng(seed)
            src = make_sources(rng, scen)
            XA = bg_points(rng, src, E, T_yr)
            XB = bg_points(rng, src, E, T_yr)
            nA = len(XA)
            REPS = [(np.sort(rng.choice(nA, int(0.9 * nA), replace=False)), rng.normal(0, 5.0, (int(0.9 * nA), 2))) for _ in range(30)]
            for eps in (10.0, 15.0):
                for mode, ms, mcs in [('fixed_ms5', 5, 25), ('rate_scaled_ms', ms_scaled, mcs_scaled)]:
                    lab = prune(DBSCAN(eps=eps, min_samples=ms).fit_predict(XA), mcs)
                    Z0 = np.unique(lab[lab >= 0])
                    jb = {z: [] for z in Z0}
                    for idx, jit in REPS:
                        l2 = prune(DBSCAN(eps=eps, min_samples=ms).fit_predict(XA[idx] + jit), mcs)
                        r = lab[idx]
                        for z in Z0:
                            m0 = r == z
                            if not m0.any(): jb[z].append(0.0); continue
                            best = 0.0
                            for z2 in np.unique(l2[l2 >= 0]):
                                m2 = l2 == z2; inter = (m0 & m2).sum()
                                if inter:
                                    j = inter / (m0 | m2).sum()
                                    if j > best: best = j
                            jb[z].append(best)
                    lB = prune(DBSCAN(eps=eps, min_samples=ms).fit_predict(XB), mcs)
                    SB = [set(cells(XB[lB == ww])) for ww in np.unique(lB[lB >= 0])]
                    h_any = set(); h_sup = set(); fp = 0
                    for z in Z0:
                        ev = lab == z; S = set(cells(XA[ev]))
                        jboot = float(np.mean(jb[z])); jB = best_j(S, SB)
                        if len(src) > 0:
                            c = XA[ev].mean(0); d = np.hypot(*(src - c).T)
                            msrc = int(np.argmin(d)) if d.min() <= R_SRC + 10 else -1
                        else: msrc = -1
                        if msrc >= 0:
                            h_any.add(msrc)
                            if jboot >= 0.75 and jB >= 0.5: h_sup.add(msrc)
                        elif jboot >= 0.75 and jB >= 0.5:
                            fp += 1
                    rows.append(dict(T_yr=T_yr, scen=scen, E=E, rep=rep, eps=eps, mode=mode, ms=ms, mcs=mcs,
                                     n_bg=nA, hits_any=len(h_any), hits_sup=len(h_sup), fp_sup=fp))

df = pd.DataFrame(rows)
df.to_csv(f'{REV_TAB}/R2_duration_oracle_scaled_runs.csv', index=False)
sm = df.groupby(['T_yr', 'scen', 'E', 'eps', 'mode', 'ms', 'mcs']).agg(
    n_rep=('rep', 'count'),
    mean_bg=('n_bg', lambda x: round(x.mean(), 0)),
    power_any=('hits_any', lambda x: round(x.sum() / (3 * len(x)), 3)),
    power_sup=('hits_sup', lambda x: round(x.sum() / (3 * len(x)), 3)),
    fp_rate_cat=('fp_sup', lambda x: round((x > 0).mean(), 3))
).reset_index()
sm.to_csv(f'{REV_TAB}/R2_duration_oracle_scaled_summary.csv', index=False)
print(sm[sm.mode == 'rate_scaled_ms'].to_string(index=False))
print(f"Runtime: {time.time() - t0:.1f}s")
