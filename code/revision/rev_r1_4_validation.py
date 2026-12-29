"""R1.4 & R2 Independent validation: harmonized cross-period tests.
1. Common ZBZ declustering on both A (AFAD) and B (ISC) at M>=3.0, M>=3.5, M>=4.0, and non-MD (ML/Mw/mb) M>=3.0.
2. Common ETAS (hom35, Mc=3.5) on both A (n=2,088) and B (n=2,305) — identical declustering and shared completeness.
3. Single-agency AFAD time split: A1 (2016-01-01..2021-06-30, target 2016-07-01..2021-06-30) vs A2 (2021-01-01..2026-10-14, target 2021-07-01..2026-10-14),
   with both common ZBZ and common ETAS (hom30) declustering, identical agency, magnitude scales, and Mc=3.0.
Evaluates cross-period cell Jaccard (10 km grid) for the constructive zones (wDB15, wDB20, ensemble-DBKM) and checks which zones pass J_cross >= 0.5."""
import numpy as np, pandas as pd, json, logging, time, os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from sklearn.cluster import DBSCAN
from common import ROOT, SEED, project, scitovski_eps
REV_TAB = f'{ROOT}/out/revision_tables'
os.makedirs(REV_TAB, exist_ok=True)
from clustering import prune
from decluster import nn_zbz
from wa3 import load_A
from etas.inversion import ETASParameterCalculation
logging.basicConfig(level=logging.ERROR)
for n_ in ('etas', 'etas.inversion'): logging.getLogger(n_).setLevel(logging.ERROR)

t0 = time.time()
A = load_A()
A['time'] = pd.to_datetime(A.time, utc=True, format='ISO8601')
B = pd.read_csv(f'{ROOT}/out/data/cat_B_ISC_2000_2015.csv')
B['time'] = pd.to_datetime(B.time, utc=True, format='ISO8601')

CELL = 10.0
def cells(P): return [tuple(c) for c in np.floor(P / CELL).astype(int)]
def best_j(S, others):
    if not S or not others: return 0.0
    return float(max(len(S & T) / len(S | T) for T in others))

def dbscan_cellsets(P, eps, min_samples=5, mcs=25):
    if len(P) < mcs: return []
    lb = prune(DBSCAN(eps=eps, min_samples=min_samples).fit_predict(P), mcs)
    return [set(cells(P[lb == z])) for z in np.unique(lb[lb >= 0])]

def wdb_zones(df, Pbg, eps, min_samples=5, mcs=50):
    tg = ~np.isnan(Pbg)
    XY = df[['x', 'y']].values
    w = np.nan_to_num(Pbg, nan=0.0)
    lab = np.full(len(df), -1)
    if tg.sum() >= mcs:
        lab[tg] = prune(DBSCAN(eps=eps, min_samples=min_samples).fit_predict(XY[tg], sample_weight=w[tg]), mcs)
    out = []
    for z in np.unique(lab[lab >= 0]):
        ev = lab == z
        out.append(dict(zone=int(z), n=int(ev.sum()), exp_bg=round(float(w[ev].sum()), 1),
                        lon=round(float(df.lon.values[ev].mean()), 2), lat=round(float(df.lat.values[ev].mean()), 2),
                        cells=set(cells(XY[ev]))))
    return out

def label_place(lon, lat):
    if 28.8 <= lon <= 29.8 and 37.5 <= lat <= 38.3: return "Denizli"
    if 27.6 <= lon <= 28.6 and 38.8 <= lat <= 39.5: return "Simav-Sindirgi"
    if 27.0 <= lon <= 28.5 and 36.2 <= lat <= 37.2: return "SE-Aegean"
    if 27.4 <= lon <= 28.5 and 40.3 <= lat <= 41.0: return "Marmara-W"
    if 28.5 <= lon <= 29.5 and 40.0 <= lat <= 40.8: return "Marmara-E"
    if 26.0 <= lon <= 27.0 and 38.3 <= lat <= 39.8: return "N-Aegean/Lesvos"
    return f"({lon:.1f}E,{lat:.1f}N)"

# Reference constructive zones from A (hom30 and ker30, wDB15 and wDB20)
ref_zones = {}
for tag in ('hom30', 'ker30'):
    for eps in (15.0, 20.0):
        zs = wdb_zones(A, A[f'P_bg_{tag}'].values, eps, min_samples=5, mcs=50)
        ref_zones[(tag, eps)] = zs

results = {}

# ---- TEST 1: Common ZBZ on A vs B at M>=3.0, M>=3.5, M>=4.0, and non-MD M>=3.0
def run_zbz(df):
    t_yr = (df.time - df.time.iloc[0]).dt.total_seconds().values / 3.15576e7
    XY = df[['x', 'y']].values
    bg = nn_zbz(t_yr, XY, df.M.values, seed=0)['background']
    return df[bg].copy()

zbz_tests = {}
for name, mcut, drop_md in [
    ('ZBZ_M3.0_all', 3.0, False),
    ('ZBZ_M3.0_noMD_in_B', 3.0, True),
    ('ZBZ_M3.5_shared', 3.5, False),
    ('ZBZ_M4.0_shared', 4.0, False),
]:
    subA = A[A.M >= mcut].reset_index(drop=True)
    subB = B[B.M >= mcut].copy()
    if drop_md:
        subB = subB[subB.magType != 'MD'].copy()
    subB = subB.reset_index(drop=True)
    bgA = run_zbz(subA); bgB = run_zbz(subB)
    # Use density-matched MinPts on B relative to A (same rule as 17_constructive) AND identical MinPts=5
    mcs_use = 25 if len(bgA) >= 300 else 10
    zA15 = dbscan_cellsets(bgA[['x', 'y']].values, 15.0, min_samples=5, mcs=mcs_use)
    msB_matched = max(3, int(round(5 * len(bgB) / max(1, len(bgA)))))
    zB15_same = dbscan_cellsets(bgB[['x', 'y']].values, 15.0, min_samples=5, mcs=mcs_use)
    zB15_match = dbscan_cellsets(bgB[['x', 'y']].values, 15.0, min_samples=msB_matched, mcs=mcs_use)
    # Evaluate original wDB15 (hom30 & ker30) supported zones against these B sets AND evaluate common ZBZ-A zones against ZBZ-B
    ref_eval = []
    for tag in ('hom30', 'ker30'):
        for z in ref_zones[(tag, 15.0)]:
            pl = label_place(z['lon'], z['lat'])
            if pl in ('Denizli', 'Simav-Sindirgi', 'SE-Aegean', 'Marmara-W'):
                ref_eval.append(dict(
                    ref=f"{tag}_wDB15_{pl}", lon=z['lon'], lat=z['lat'],
                    J_B_same_ms5=round(best_j(z['cells'], zB15_same), 3),
                    J_B_matched_ms=round(best_j(z['cells'], zB15_match), 3)
                ))
    # Also common ZBZ-A vs ZBZ-B zones
    za_eval = []
    lbA = prune(DBSCAN(eps=15.0, min_samples=5).fit_predict(bgA[['x', 'y']].values), mcs_use)
    for z in np.unique(lbA[lbA >= 0]):
        ev = lbA == z
        S = set(cells(bgA[['x', 'y']].values[ev]))
        lo, la = float(bgA.lon.values[ev].mean()), float(bgA.lat.values[ev].mean())
        za_eval.append(dict(place=label_place(lo, la), lon=round(lo, 2), lat=round(la, 2), n_bgA=int(ev.sum()),
                            J_B_same_ms5=round(best_j(S, zB15_same), 3), J_B_matched_ms=round(best_j(S, zB15_match), 3)))
    zbz_tests[name] = dict(
        n_A=len(subA), n_bg_A=len(bgA), n_B=len(subB), n_bg_B=len(bgB),
        mcs_used=mcs_use, msB_matched=msB_matched,
        n_zones_A=len(zA15), n_zones_B_same=len(zB15_same), n_zones_B_match=len(zB15_match),
        ref_wDB15_vs_B=ref_eval, common_ZBZ_A_vs_B=za_eval
    )
results['common_ZBZ'] = zbz_tests

# ---- TEST 2: Common ETAS (hom35, Mc=3.5) on both A and B
def fit_etas(df, aux_start, tw_start, tw_end, mc, name):
    cat = pd.DataFrame({'time': df.time.dt.tz_localize(None), 'latitude': df.lat, 'longitude': df.lon, 'magnitude': np.round(df.M, 1)})
    cat.index = pd.Index(np.arange(len(df)), name='id')
    meta = dict(name=name, catalog=cat, auxiliary_start=aux_start, timewindow_start=tw_start, timewindow_end=tw_end,
                mc=mc, m_ref=mc, delta_m=0.1, coppersmith_multiplier=100,
                shape_coords=[[36, 26], [36, 31], [41, 31], [41, 26]], earth_radius=6.3781e3, bw_sq=100.0,
                free_background=False, free_productivity=False, n_iterations=None)
    calc = ETASParameterCalculation(meta); calc.prepare(); th = calc.invert()
    pb = calc.target_events['P_background'].reindex(cat.index).values
    return pb, float(np.nansum(pb)), int(np.sum(~np.isnan(pb))), {k: (None if v is None else float(v)) for k, v in dict(th).items()}

pbA35, bgA35, ntA35, thA35 = fit_etas(A[A.M >= 3.5].reset_index(drop=True), '2016-01-01', '2016-07-01', '2026-10-14', 3.5, 'A_hom35')
pbB35, bgB35, ntB35, thB35 = fit_etas(B[B.M >= 3.5].reset_index(drop=True), '2000-01-01', '2000-07-01', '2015-12-31', 3.5, 'B_hom35')
A35 = A[A.M >= 3.5].reset_index(drop=True); B35 = B[B.M >= 3.5].reset_index(drop=True)
# Weighted DBSCAN at 15 km and 20 km on both A35 and B35 (with mcs=25 since M>=3.5 has ~40% of M>=3.0 events)
etas35_res = dict(n_target_A=ntA35, exp_bg_A=round(bgA35, 1), n_target_B=ntB35, exp_bg_B=round(bgB35, 1), comparisons={})
for eps in (15.0, 20.0):
    zA35 = wdb_zones(A35, pbA35, eps, min_samples=5, mcs=25)
    zB35 = wdb_zones(B35, pbB35, eps, min_samples=5, mcs=25)
    Bsets35 = [z['cells'] for z in zB35]
    comp = []
    for z in zA35:
        comp.append(dict(place=label_place(z['lon'], z['lat']), lon=z['lon'], lat=z['lat'],
                         n=z['n'], exp_bg=z['exp_bg'], J_B_ETAS35=round(best_j(z['cells'], Bsets35), 3)))
    # Also evaluate original hom30/ker30 wDB15 Denizli/Simav against B35 ETAS zones
    ref_vs_B35 = []
    for tag in ('hom30', 'ker30'):
        for z in ref_zones[(tag, eps)]:
            pl = label_place(z['lon'], z['lat'])
            if pl in ('Denizli', 'Simav-Sindirgi', 'SE-Aegean'):
                ref_vs_B35.append(dict(ref=f"{tag}_wDB{eps:g}_{pl}", J_B_ETAS35=round(best_j(z['cells'], Bsets35), 3)))
    etas35_res['comparisons'][f'eps_{eps:g}'] = dict(n_zA35=len(zA35), n_zB35=len(zB35), A35_vs_B35=comp, orig_vs_B35=ref_vs_B35)
results['common_ETAS_M3.5'] = etas35_res

# ---- TEST 3: Single-agency AFAD time split (2016-2021 vs 2021-2026) with common ETAS (hom30) and common ZBZ
A1 = A[A.time < '2021-07-01'].reset_index(drop=True)
A2 = A[A.time >= '2021-01-01'].reset_index(drop=True) # 6-month auxiliary window 2021-01..2021-07
pbA1, bgA1, ntA1, _ = fit_etas(A1, '2016-01-01', '2016-07-01', '2021-07-01', 3.0, 'AFAD_H1')
pbA2, bgA2, ntA2, _ = fit_etas(A2, '2021-01-01', '2021-07-01', '2026-10-14', 3.0, 'AFAD_H2')
afad_split = dict(
    H1=dict(n_target=ntA1, exp_bg=round(bgA1, 1)),
    H2=dict(n_target=ntA2, exp_bg=round(bgA2, 1)),
    ETAS_wDB={}, ZBZ_DB={}
)
for eps in (15.0, 20.0):
    z1 = wdb_zones(A1, pbA1, eps, min_samples=5, mcs=25)
    z2 = wdb_zones(A2, pbA2, eps, min_samples=5, mcs=25)
    S2 = [z['cells'] for z in z2]
    afad_split['ETAS_wDB'][f'eps_{eps:g}'] = dict(
        n_H1=len(z1), n_H2=len(z2),
        H1_vs_H2=[dict(place=label_place(z['lon'], z['lat']), lon=z['lon'], lat=z['lat'], n=z['n'], exp_bg=z['exp_bg'],
                       J_H2=round(best_j(z['cells'], S2), 3)) for z in z1],
        H2_zones=[dict(place=label_place(z['lon'], z['lat']), lon=z['lon'], lat=z['lat'], n=z['n'], exp_bg=z['exp_bg']) for z in z2]
    )
# ZBZ on AFAD split (target periods only: 2016-07..2021-07 vs 2021-07..2026-10)
A1t = A[(A.time >= '2016-07-01') & (A.time < '2021-07-01')].reset_index(drop=True)
A2t = A[A.time >= '2021-07-01'].reset_index(drop=True)
bg1z = run_zbz(A1t); bg2z = run_zbz(A2t)
S2z = dbscan_cellsets(bg2z[['x', 'y']].values, 15.0, min_samples=5, mcs=25)
lb1z = prune(DBSCAN(eps=15.0, min_samples=5).fit_predict(bg1z[['x', 'y']].values), 25)
afad_split['ZBZ_DB'] = dict(
    n_bg_H1=len(bg1z), n_bg_H2=len(bg2z), n_z_H2=len(S2z),
    H1_vs_H2=[dict(place=label_place(float(bg1z.lon.values[lb1z==z].mean()), float(bg1z.lat.values[lb1z==z].mean())),
                   n=int((lb1z==z).sum()), J_H2=round(best_j(set(cells(bg1z[['x','y']].values[lb1z==z])), S2z), 3))
              for z in np.unique(lb1z[lb1z >= 0])]
)
results['AFAD_single_agency_split'] = afad_split
results['runtime_s'] = round(time.time() - t0)
json.dump(results, open(f'{REV_TAB}/R1_4_harmonized_validation.json', 'w'), indent=1)
print(json.dumps(results, indent=1))
