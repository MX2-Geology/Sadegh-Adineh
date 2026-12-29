"""R1.3: Paired hom (free_background=False) vs ker (free_background=True, bw_sq=100 km^2) ETAS refit on the exact same synthetic catalogues.
Measures: (1) detection power and false-positive rate for ens-DBKM, wDB10, wDB15, wDB20 under hom vs ker;
(2) background-probability bias inside vs outside the known 15-km source discs."""
import sys, os, json, time, logging, warnings, datetime as dt
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.cluster import DBSCAN
from scipy.sparse.csgraph import connected_components
from scipy.sparse import csr_matrix
from shapely.geometry import MultiPoint
from matplotlib.path import Path
from pyproj import Proj
import types; _m = types.ModuleType("seismostats"); _m.ForecastCatalog = object; sys.modules.setdefault("seismostats", _m)
from etas.inversion import ETASParameterCalculation, expected_aftershocks, parameter_dict2array, branching_ratio
from etas.simulation import generate_aftershocks
from etas.mc_b_est import simulate_magnitudes
from common import ROOT, project, scitovski_eps
from clustering import prune
from decluster import nn_zbz

logging.basicConfig(level=logging.ERROR)
for n_ in ('etas', 'etas.inversion', 'etas.simulation'): logging.getLogger(n_).setLevel(logging.ERROR)

SCEN, E, REP = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
B_BOOT = 50; N_SRC = 3; R_SRC = 15.0; M_MAX = 7.5; CELL = 10.0
OUT = f'{ROOT}/out/revision_tables/r1_3_hom_ker'; os.makedirs(OUT, exist_ok=True)

seed = 1000 * (0 if SCEN == 'H0' else int(E)) + REP + 7
np.random.seed(seed); rng = np.random.default_rng(seed)

T = json.load(open(f'{ROOT}/out/tables/T_etas_hom30.json'))
par = {k: (np.nan if v is None else v) for k, v in T['params'].items()}; par['log10_iota'] = None
beta = T['beta']; MC = 3.0; DM = 0.1
LON0, LON1, LAT0, LAT1 = 26.0, 31.0, 36.0, 41.0
mu_per_km2_day = 10 ** par['log10_mu']
REG = MultiPoint(project([26, 31, 31, 26], [36, 36, 41, 41])).convex_hull
REGP = Path(np.asarray(REG.exterior.coords))
PJ = Proj(proj='aeqd', lat_0=38.5, lon_0=28.0, datum='WGS84', units='km')

src = []
if SCEN == 'SRC':
    while len(src) < N_SRC:
        p = rng.uniform([-200, -250], [200, 250])
        if REG.buffer(-60).contains(MultiPoint([p]).geoms[0]) and all(np.hypot(*(p - q)) > 120 for q in src):
            src.append(p)
src = np.array(src)

def lonlat(P): lo, la = PJ(P[:, 0], P[:, 1], inverse=True); return np.asarray(lo), np.asarray(la)
def background(t0_dt, t1_dt):
    days = (t1_dt - t0_dt).days
    area = REG.area; nb = rng.poisson(mu_per_km2_day * area * days)
    P = []
    while len(P) < nb:
        q = rng.uniform([-260, -300], [260, 300], (nb * 2, 2)); q = q[REGP.contains_points(q)]; P.extend(q.tolist())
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

def simulate(t0_dt, t1_dt):
    cat = background(t0_dt, t1_dt); g = 0; L = (t1_dt - t0_dt).days
    while True:
        s = cat.query('generation == @g and n_aftershocks > 0').copy()
        if len(s) == 0: break
        a = generate_aftershocks(s, g, par, beta, MC, delta_m=DM, m_max=M_MAX, timewindow_end=t1_dt, timewindow_length=L)
        a.index += cat.index.max() + 1; a['src'] = -1; cat = pd.concat([cat, a], sort=True); g += 1
        if len(cat) > 60000: break
    cat = cat[(cat.longitude.between(LON0, LON1)) & (cat.latitude.between(LAT0, LAT1))].copy()
    cat['magnitude'] = np.round(cat.magnitude / DM) * DM
    return cat.sort_values('time').reset_index(drop=True)

t0 = time.time()
A = simulate(dt.datetime(2016, 1, 1), dt.datetime(2026, 10, 14))
Bc = simulate(dt.datetime(2000, 1, 1), dt.datetime(2016, 1, 1))
XY = project(A.longitude.values, A.latitude.values); n = len(A)
XYB = project(Bc.longitude.values, Bc.latitude.values)
tB = (pd.to_datetime(Bc.time) - pd.to_datetime(Bc.time).iloc[0]).dt.total_seconds().values / 3.15576e7
bgB = nn_zbz(tB, XYB, Bc.magnitude.values, seed=0)['background']; XB0 = XYB[bgB]

# Spatial indicator: inside any 15-km source disc?
if len(src) > 0:
    d_to_src = np.min([np.hypot(XY[:, 0] - c[0], XY[:, 1] - c[1]) for c in src], axis=0)
    in_src = d_to_src <= R_SRC
else:
    in_src = np.zeros(n, dtype=bool)

def cells(P): return [tuple(c) for c in np.floor(P / CELL).astype(int)]
def best_j(S, others): return max([len(S & T) / len(S | T) for T in others] + [0.0])
def cl(P, mcs=25):
    if len(P) < mcs: return np.full(len(P), -1)
    e = scitovski_eps(P, 5)['eps']; return prune(DBSCAN(eps=e, min_samples=5).fit_predict(P), mcs)
def ensemble(R, P, Pb):
    K = R.shape[0]; cid = cells(P); U = sorted(set(cid)); ix = {c: i for i, c in enumerate(U)}; ci = np.array([ix[c] for c in cid])
    obs = np.zeros((K, len(U)), bool); lab_c = np.full((K, len(U)), -1)
    for k in range(K):
        s = np.where(R[k])[0]; lb = cl(P[s]); obs[k, ci[s]] = True
        for z in np.unique(lb[lb >= 0]):
            cc = np.unique(ci[s[lb == z]]); lab_c[k, cc] = z
    nobs = obs.sum(0); Pcell = np.where(nobs > 0, (lab_c >= 0).sum(0) / np.maximum(nobs, 1), 0)
    cand = np.where((Pcell >= 0.5) & (nobs >= K / 4))[0]
    if len(cand) == 0: return {}
    L = lab_c[:, cand]; both = (L[:, :, None] >= 0) & (L[:, None, :] >= 0)
    co = ((L[:, :, None] == L[:, None, :]) & both).sum(0) / np.maximum(both.sum(0), 1)
    cc = np.array([U[i] for i in cand]); nb = (np.abs(cc[:, None, :] - cc[None, :, :]).max(2) <= 1)
    ncomp, comp = connected_components(csr_matrix((co >= 0.5) & nb), directed=False); zc = {}; zid = 0
    for c in range(ncomp):
        mem = cand[comp == c]; ev = np.isin(ci, mem)
        if np.nansum(Pb[ev]) >= 25:
            for m in mem: zc[U[m]] = zid
            zid += 1
    return zc
def cellsets(zc):
    o = {}
    for c, z in zc.items(): o.setdefault(z, set()).add(c)
    return o
def match(ev):
    if len(src) == 0: return -1
    c = XY[ev].mean(0); d = np.hypot(*(src - c).T)
    return int(np.argmin(d)) if d.min() <= R_SRC + 10 else -1

REP_ = [(np.sort(rng.choice(n, int(0.9 * n), replace=False)), rng.normal(0, 5.0, (int(0.9 * n), 2))) for _ in range(B_BOOT)]
Bsets = [set(cells(XB0[l == w])) for l in [cl(XB0)] for w in np.unique(l[l >= 0])]

cat = pd.DataFrame({'time': pd.to_datetime(A.time), 'latitude': A.latitude, 'longitude': A.longitude, 'magnitude': A.magnitude})
cat.index = pd.Index(np.arange(len(A)), name='id')

res = dict(scen=SCEN, E=E, rep=REP, seed=seed, n_A=len(A), n_B=len(Bc), models={})

for mname, fb in [('hom', False), ('ker', True)]:
    tm0 = time.time()
    meta = dict(name=f'bench_{mname}', catalog=cat, auxiliary_start='2016-01-01', timewindow_start='2016-07-01',
                timewindow_end='2026-10-14', mc=MC, m_ref=MC, delta_m=DM, coppersmith_multiplier=100,
                shape_coords=[[36, 26], [36, 31], [41, 31], [41, 26]], earth_radius=6.3781e3, bw_sq=100.0,
                free_background=fb, free_productivity=False, n_iterations=None)
    mres = dict(free_background=fb)
    try:
        calc = ETASParameterCalculation(meta); calc.prepare(); th = calc.invert()
        pb = calc.target_events['P_background'].reindex(cat.index).values
        thd = dict(th)
        try: br = float(branching_ratio(parameter_dict2array(thd), calc.beta))
        except AssertionError: br = None
        mres['br_fit'] = br; mres['fit_ok'] = bool(br is not None and br > 0.1)
        mres['exp_bg_fit'] = float(np.nansum(pb))
    except Exception as e:
        mres['error'] = str(e)[:200]; mres['fit_ok'] = False
        res['models'][mname] = mres
        continue
    tg = ~np.isnan(pb); Pbg = np.nan_to_num(pb, nan=0.0)
    is_bg = A.is_background.values
    # Background probability bias inside vs outside source discs (target events only)
    for region_name, mask in [('all', tg), ('inside_src', tg & in_src), ('outside_src', tg & ~in_src)]:
        cnt = int(mask.sum())
        if cnt > 0:
            true_n = int((is_bg & mask).sum())
            est_n = float(Pbg[mask].sum())
            mres[f'bias_{region_name}'] = dict(
                n_ev=cnt, true_bg_n=true_n, est_bg_n=round(est_n, 2),
                true_bg_frac=round(true_n / cnt, 4), mean_Pbg=round(est_n / cnt, 4),
                ratio_est_to_true=round(est_n / max(1, true_n), 4),
                diff_mean_Pbg=round((est_n - true_n) / cnt, 4)
            )
    # Constructive zoning: ens-DBKM and wDB10/15/20
    rng_m = np.random.default_rng(seed + (1 if fb else 0))
    Rk = (rng_m.random((20, n)) < np.nan_to_num(pb, nan=1.0)) & tg
    zones = []
    zc = ensemble(Rk, XY, Pbg); sets = cellsets(zc); zev = np.array([zc.get(c, -1) for c in cells(XY)])
    jbe = {z: [] for z in sets}
    for idx, jit in REP_:
        P2 = XY[idx] + jit; z2c = ensemble(Rk[:, idx], P2, Pbg[idx]); z2 = np.array([z2c.get(c, -1) for c in cells(P2)]); zr = zev[idx]
        for z in sets:
            a = set(np.where(zr == z)[0])
            jbe[z].append(max([len(a & set(np.where(z2 == w)[0])) / len(a | set(np.where(z2 == w)[0])) for w in np.unique(z2[z2 >= 0])] + [0.0]))
    for z, S in sets.items():
        ev = zev == z; jbm = float(np.mean(jbe[z])); jb = best_j(S, Bsets)
        zones.append(dict(variant='ens-DBKM', zone=int(z), n=int(ev.sum()), exp_bg=round(float(Pbg[ev].sum()), 1),
                          J_boot=round(jbm, 3), J_B=round(jb, 3), supported=bool(jbm >= 0.75 and jb >= 0.5), src=match(ev)))
    for eps in (10.0, 15.0, 20.0):
        lab = np.full(n, -1); lab[tg] = prune(DBSCAN(eps=eps, min_samples=5).fit_predict(XY[tg], sample_weight=Pbg[tg]))
        Z0 = np.unique(lab[lab >= 0]); jb = {z: [] for z in Z0}
        for idx, jit in REP_:
            t2 = tg[idx]; l2 = np.full(len(idx), -1)
            l2[t2] = prune(DBSCAN(eps=eps, min_samples=5).fit_predict((XY[idx] + jit)[t2], sample_weight=Pbg[idx][t2]))
            r = lab[idx]
            for z in Z0:
                a = set(np.where(r == z)[0])
                jb[z].append(max([len(a & set(np.where(l2 == w)[0])) / len(a | set(np.where(l2 == w)[0])) for w in np.unique(l2[l2 >= 0])] + [0.0]))
        msB = max(3, int(round(5 * len(XB0) / max(1.0, Pbg[tg].sum()))))
        lB = prune(DBSCAN(eps=eps, min_samples=msB).fit_predict(XB0), 25)
        SB = [set(cells(XB0[lB == w])) for w in np.unique(lB[lB >= 0])]
        for z in Z0:
            ev = lab == z; jbm = float(np.mean(jb[z])); jbv = best_j(set(cells(XY[ev])), SB)
            zones.append(dict(variant=f'wDB{eps:g}', zone=int(z), n=int(ev.sum()), exp_bg=round(float(Pbg[ev].sum()), 1),
                              J_boot=round(jbm, 3), J_B=round(jbv, 3), supported=bool(jbm >= 0.75 and jbv >= 0.5), src=match(ev)))
    mres['zones'] = zones; mres['runtime_s'] = round(time.time() - tm0)
    res['models'][mname] = mres

res['total_runtime_s'] = round(time.time() - t0)
with open(f'{OUT}/{SCEN}_E{E:g}_r{REP}.json', 'w') as f: json.dump(res, f, indent=1, default=float)
print(f"DONE {SCEN} E={E:g} r={REP} in {res['total_runtime_s']}s")
