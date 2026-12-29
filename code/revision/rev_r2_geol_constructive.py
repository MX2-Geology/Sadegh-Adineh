"""Compute per-zone GCMT focal mechanism, GEM fault strike, and GNSS strain summaries for constructive zones."""
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np, pandas as pd, json
from common import ROOT as _ROOT
REV_TAB = f'{_ROOT}/out/revision_tables'
os.makedirs(REV_TAB, exist_ok=True)
from shapely.geometry import MultiPoint, Point
from sklearn.cluster import DBSCAN
from common import ROOT, project
from wa3 import fault_lines
def prune_small(lab, mcs):
    out = lab.copy()
    for z in np.unique(lab[lab >= 0]):
        if (lab == z).sum() < mcs:
            out[lab == z] = -1
    return out

Ac = pd.read_csv(f'{ROOT}/out/data/cat_A_labels_constructive.csv')
gc = pd.read_csv(f'{ROOT}/out/data/gcmt_box.csv')
grid = pd.read_csv(f'{ROOT}/out/data/gnss_strain_grid.csv')
GC = project(gc.lon.values, gc.lat.values)
GP = project(grid.lon.values, grid.lat.values)
L, _ = fault_lines()

def axial_mean(az):
    a = np.radians(np.asarray(az, float) * 2.0)
    return float((np.degrees(np.arctan2(np.sin(a).sum(), np.cos(a).sum())) / 2.0) % 180.0)

def axdiff(a, b):
    d = abs((a - b) % 180.0)
    return float(min(d, 180.0 - d))

def classify_zone(lon, lat):
    if 28.8 <= lon <= 29.8 and 37.5 <= lat <= 38.3: return "Denizli"
    if 27.4 <= lon <= 28.6 and 38.8 <= lat <= 39.5: return "Simav-Sindirgi"
    if 26.8 <= lon <= 28.8 and 36.0 <= lat <= 37.3: return "SE-Aegean"
    if 27.0 <= lon <= 28.6 and 40.3 <= lat <= 41.0: return "Marmara-W"
    return f"({lon:.2f}E,{lat:.2f}N)"

# Reconstruct wDB15 hom30, wDB15 ker30, wDB20 hom30 exactly as in 16_constructive_zoning.py
XY = Ac[['x', 'y']].values
rows = []
for etas_col, etas_name in [('P_bg_hom30', 'hom30'), ('P_bg_ker30', 'ker30')]:
    w = Ac[etas_col].values
    tg = ~np.isnan(w)
    for eps in (15.0, 20.0):
        lab = np.full(len(Ac), -1)
        lab[tg] = prune_small(DBSCAN(eps=eps, min_samples=5).fit_predict(XY[tg], sample_weight=w[tg]), 25)
        for z in sorted(np.unique(lab[lab >= 0])):
            E = Ac[lab == z]
            lon_m, lat_m = float(E.lon.mean()), float(E.lat.mean())
            name = classify_zone(lon_m, lat_m)
            if name.startswith("("):
                continue
            Q = E[['x', 'y']].values
            exp_bg = float(np.nansum(E[etas_col].values))
            if exp_bg < 20:
                continue
            hb = MultiPoint(Q).convex_hull.buffer(15.0)
            m_gc = np.array([hb.contains(Point(p)) for p in GC])
            gsub = gc[m_gc]
            m_gn = np.array([hb.contains(Point(p)) for p in GP])
            nsub = grid[m_gn]
            # GEM fault segments inside hull + 15 km
            segs = []
            for Lq in L:
                if Lq.intersects(hb):
                    I = Lq.intersection(hb)
                    geoms = list(I.geoms) if hasattr(I, 'geoms') else [I]
                    for pp in geoms:
                        if hasattr(pp, 'coords'):
                            c = np.array(pp.coords)
                            if len(c) >= 2:
                                dxy = np.diff(c, axis=0)
                                Lseg = np.hypot(dxy[:, 0], dxy[:, 1])
                                az = np.degrees(np.arctan2(dxy[:, 0], dxy[:, 1])) % 180.0
                                for a_, l_ in zip(az, Lseg):
                                    segs.append((a_, l_))
            f_strike = None
            f_len = 0.0
            if segs:
                azs, ls = zip(*segs)
                azs, ls = np.array(azs), np.array(ls)
                f_len = round(float(ls.sum()), 1)
                a2 = np.radians(azs * 2.0)
                f_strike = round(float((np.degrees(np.arctan2((ls * np.sin(a2)).sum(), (ls * np.cos(a2)).sum())) / 2.0) % 180.0), 1)
            # GCMT regimes & T-axis
            reg_col = 'style' if 'style' in gsub.columns else ('regime' if 'regime' in gsub.columns else None)
            reg_counts = gsub[reg_col].value_counts().to_dict() if (reg_col and len(gsub)) else {}
            t_col = 'T_az' if 'T_az' in gsub.columns else ('t_az' if 't_az' in gsub.columns else None)
            T_az = round(axial_mean(gsub[t_col].dropna()), 1) if (t_col and len(gsub[t_col].dropna())) else None
            gnss_ext = round(axial_mean(nsub.ext_az.dropna()), 1) if (len(nsub) and 'ext_az' in nsub.columns) else None
            I2_med = round(float(nsub.I2.median()), 1) if len(nsub) else None
            dep_med = round(float(E.depth.median()), 1) if 'depth' in E.columns else None
            dep_iqr = [round(float(E.depth.quantile(0.25)), 1), round(float(E.depth.quantile(0.75)), 1)] if 'depth' in E.columns else None
            rows.append(dict(
                variant=f"wDB{eps:g}_{etas_name}", zone=int(z), name=name,
                lon=round(lon_m, 2), lat=round(lat_m, 2), n_ev=int(len(E)), exp_bg=round(exp_bg, 1),
                depth_med_km=dep_med, depth_iqr_km=dep_iqr,
                n_gcmt=int(len(gsub)), gcmt_cols=list(gc.columns), gcmt_regime=reg_counts,
                T_az_deg=T_az, gnss_ext_az_deg=gnss_ext, I2_med_nstr_yr=I2_med,
                fault_strike_deg=f_strike, fault_len_km=f_len,
                T_vs_gnss_deg=round(axdiff(T_az, gnss_ext), 1) if (T_az is not None and gnss_ext is not None) else None,
                T_vs_fault_perp_deg=round(axdiff(T_az, (f_strike + 90.0) % 180.0), 1) if (T_az is not None and f_strike is not None) else None,
            ))

out_path = f'{REV_TAB}/R2_constructive_geology.json'
json.dump(rows, open(out_path, 'w'), indent=1)
for r in rows:
    r2 = {k: v for k, v in r.items() if k != 'gcmt_cols'}
    print(json.dumps(r2))
if rows:
    print("GCMT cols:", rows[0]['gcmt_cols'])
