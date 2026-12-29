"""Fast exact catalogue-duration sensitivity (T = 10, 20, 40 yr) for Reviewer 2 Major 2."""
import sys, os, json, time, ctypes, datetime as dt
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np, pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.mixture import GaussianMixture
from shapely.geometry import MultiPoint
from matplotlib.path import Path
from pyproj import Proj
import types; _m = types.ModuleType("seismostats"); _m.ForecastCatalog = object; sys.modules.setdefault("seismostats", _m)
from etas.inversion import expected_aftershocks, parameter_dict2array
from etas.simulation import generate_aftershocks
from etas.mc_b_est import simulate_magnitudes
from common import ROOT, project
from clustering import prune

REV_TAB = f'{ROOT}/out/revision_tables'
os.makedirs(REV_TAB, exist_ok=True)

_LIB_CANDIDATES = [
    os.environ.get('NNZBZ_LIB', ''),
    os.path.join(os.path.dirname(os.path.abspath(__file__)), 'libnnzbz.so'),
    '/tmp/libnnzbz.so',
]
_LIB = next((p for p in _LIB_CANDIDATES if p and os.path.isfile(p)), None)
if _LIB is None:
    raise FileNotFoundError('libnnzbz.so not found; set NNZBZ_LIB, place it next to this script, or use rev_r2_oracle_and_duration.py')
lib = ctypes.CDLL(_LIB)
lib.nn_zbz_eta.argtypes = [
    ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)
]

def fast_nn_zbz_bg(t_yr, xy, m, b=1.0, df=1.6, seed=0):
    t_yr = np.ascontiguousarray(t_yr, dtype=np.float64)
    x = np.ascontiguousarray(xy[:, 0], dtype=np.float64)
    y = np.ascontiguousarray(xy[:, 1], dtype=np.float64)
    m = np.ascontiguousarray(m, dtype=np.float64)
    n = len(t_yr)
    eta = np.empty(n, dtype=np.float64)
    lib.nn_zbz_eta(
        t_yr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        x.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        y.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        m.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        n, float(b), float(df),
        eta.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    )
    le = np.log10(eta[np.isfinite(eta)])
    gm = GaussianMixture(2, random_state=seed).fit(le[:, None])
    grid = np.linspace(le.min(), le.max(), 4000)[:, None]
    p = gm.predict_proba(grid)
    lo = np.argmin(gm.means_.ravel())
    thr = float(grid[np.argmin(np.abs(p[:, lo] - 0.5)), 0])
    return ~(np.log10(eta) < thr)

T_cfg = json.load(open(f'{ROOT}/out/tables/T_etas_hom30.json'))
par = {k: (np.nan if v is None else v) for k, v in T_cfg['params'].items()}; par['log10_iota'] = None
beta = T_cfg['beta']; MC = 3.0; DM = 0.1; M_MAX = 7.5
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

def simulate(rng, src, E, t0_dt, t1_dt, max_ev=60000):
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

def eval_oracle_fast(A, Bc, src, rng, B_BOOT=30):
    XY = project(A.longitude.values, A.latitude.values); n = len(A)
    tg = (pd.to_datetime(A.time) >= (pd.to_datetime(A.time).min() + dt.timedelta(days=182))).values
    w = (A.is_background.values & tg).astype(float)
    XYB = project(Bc.longitude.values, Bc.latitude.values)
    XB_true = XYB[Bc.is_background.values]
    # Subsample only background points for bootstrap since w==0 points contribute 0 weight to DBSCAN!
    bg_idx = np.where(w > 0)[0]
    XY_bg = XY[bg_idx]; n_bg = len(bg_idx)
    REPS = [(np.sort(rng.choice(n_bg, int(0.9 * n_bg), replace=False)), None) for _ in range(B_BOOT)]
    REPS = [(i, rng.normal(0, 5.0, (len(i), 2))) for i, _ in REPS]
    def match(P_ev):
        if len(src) == 0: return -1
        c = P_ev.mean(0); d = np.hypot(*(src - c).T)
        return int(np.argmin(d)) if d.min() <= R_SRC + 10 else -1
    out = []
    for eps in (10.0, 15.0):
        lab = prune(DBSCAN(eps=eps, min_samples=5).fit_predict(XY_bg), 25)
        Z0 = np.unique(lab[lab >= 0])
        jb = {z: [] for z in Z0}
        for idx, jit in REPS:
            l2 = prune(DBSCAN(eps=eps, min_samples=5).fit_predict(XY_bg[idx] + jit), 25)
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
        lB = prune(DBSCAN(eps=eps, min_samples=5).fit_predict(XB_true), 25)
        SB = [set(cells(XB_true[lB == ww])) for ww in np.unique(lB[lB >= 0])]
        for z in Z0:
            ev = lab == z; S = set(cells(XY_bg[ev]))
            jboot = float(np.mean(jb[z]))
            jB = best_j(S, SB)
            out.append(dict(eps=eps, src=match(XY_bg[ev]), J_boot=jboot, J_B=jB, sup=(jboot >= 0.75 and jB >= 0.5)))
    return out

t0 = time.time()
dur_rows = []
for T_yr in (10, 20, 40):
    for scen, E in [('H0', 1.0), ('SRC', 5.0), ('SRC', 10.0), ('SRC', 20.0)]:
        for rep in range(1, 7):
            seed = 50000 + T_yr * 1000 + (0 if scen == 'H0' else int(E) * 20) + rep
            np.random.seed(seed); rng = np.random.default_rng(seed)
            src = make_sources(rng, scen)
            t_start = dt.datetime(2000, 1, 1)
            t_end = t_start + dt.timedelta(days=int(round(T_yr * 365.25)))
            A_full = simulate(rng, src, E, t_start, t_end, max_ev=60000)
            B_full = simulate(rng, src, E, t_start, t_end, max_ev=60000)
            oz = eval_oracle_fast(A_full, B_full, src, rng, B_BOOT=30)
            XY = project(A_full.longitude.values, A_full.latitude.values)
            tA = (pd.to_datetime(A_full.time) - pd.to_datetime(A_full.time).iloc[0]).dt.total_seconds().values / 3.15576e7
            bgA_z = fast_nn_zbz_bg(tA, XY, A_full.magnitude.values, seed=0)
            XYB = project(B_full.longitude.values, B_full.latitude.values)
            tB = (pd.to_datetime(B_full.time) - pd.to_datetime(B_full.time).iloc[0]).dt.total_seconds().values / 3.15576e7
            bgB_z = fast_nn_zbz_bg(tB, XYB, B_full.magnitude.values, seed=0)
            for eps in (10.0, 15.0):
                sub = [z for z in oz if z['eps'] == eps]
                h_any = len(set(z['src'] for z in sub if z['src'] >= 0))
                h_sup = len(set(z['src'] for z in sub if z['src'] >= 0 and z['sup']))
                fp_sup = sum(1 for z in sub if z['src'] < 0 and z['sup'])
                dur_rows.append(dict(T_yr=T_yr, scen=scen, E=E, rep=rep, method=f'oracle_wDB{eps:g}',
                                     n_A=len(A_full), n_bg_true=int(A_full.is_background.sum()),
                                     hits_any=h_any, hits_sup=h_sup, fp_sup=fp_sup))
                XA = XY[bgA_z]; XB = XYB[bgB_z]
                lA = prune(DBSCAN(eps=eps, min_samples=5).fit_predict(XA), 25)
                lB = prune(DBSCAN(eps=eps, min_samples=5).fit_predict(XB), 25)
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
    print(f"Finished T={T_yr} yr in {time.time()-t0:.1f}s", flush=True)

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
print("=== R2 DURATION SENSITIVITY SUMMARY ===")
print(ds.to_string(index=False))
print("Total runtime_s:", round(time.time() - t0, 1))
