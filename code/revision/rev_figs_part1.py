"""Update Fig 2 legend position + create FigS3 (R1.1 thinning controls) and FigS4 (R1.2 stability covariates)."""
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
from figbase import *
from common import ROOT, scitovski_eps
from rough_dbscan import rough_dbscan

_t = plt.get_cmap('tab20'); COL = [_t(i) for i in range(20) if i not in (14, 15)]
T = f'{ROOT}/out/tables'; D = f'{ROOT}/out/data'
RT = f'{ROOT}/out/revision_tables'
FINAL = f'{ROOT}/out/revision_figs'
os.makedirs(FINAL, exist_ok=True)
A = pd.read_csv(f'{D}/cat_A_labels_constructive.csv')

def pts(ax, lon, lat, lab, s=0.8):
    n = lab < 0
    ax.scatter(lon[n], lat[n], s=0.3, c='lightgrey', transform=PC, zorder=2)
    ax.scatter(lon[~n], lat[~n], s=s, c=[COL[i % len(COL)] for i in lab[~n]], transform=PC, zorder=4)

# --- Fig 2 (adjusted legend slightly left of N arrow)
d = pd.read_csv(f'{ROOT}/data/raw/usgs_croatia_1950_2017-05-25.csv'); d = d[d.type == 'earthquake']
B = np.c_[(d.longitude - 12.5) / 8.5, (d.latitude - 41.5) / 6.0]
CR = pd.read_csv(f'{T}/T_croatia_rough.csv')
fig = plt.figure(figsize=(7.2, 6.8))
l1 = DBSCAN(eps=0.016, min_samples=5).fit_predict(B)
l2, nl = rough_dbscan(B, 0.016, 5, 0.25 * 0.016, None)
legend_handles = [
    Line2D([0], [0], marker='o', color='w', markerfacecolor='#1f77b4', markersize=4.5, label='Clustered (colours = clusters)'),
    Line2D([0], [0], marker='o', color='w', markerfacecolor='lightgrey', markeredgecolor='0.55', markeredgewidth=0.4, markersize=4.0, label='Noise (unclustered)')
]
for i, (lab, t) in enumerate([(l1, 'exact DBSCAN'), (l2, f'Rough-DBSCAN ($\\tau$=$\\varepsilon$/4, {nl} leaders)')]):
    ax = fig.add_subplot(2, 2, i + 1, projection=PC)
    basemap(ax, [12.5, 21, 41.5, 47.5], labels=(i == 0, True), sb='ll')
    pts(ax, d.longitude.values, d.latitude.values, lab, 0.6)
    ax.legend(handles=legend_handles, loc='upper right', bbox_to_anchor=(0.88, 0.99), fontsize=5.3, frameon=True, facecolor='white', framealpha=0.92, edgecolor='0.75', borderpad=0.3, handletextpad=0.25)
    ax.set_title(f'({"ab"[i]}) Croatia, {t}\n$\\varepsilon$=0.016: {lab.max()+1} clusters, {(lab<0).sum()} noise (paper 15, 1006)', fontsize=7)

ax = fig.add_subplot(223)
x = np.arange(len(CR))
ax.bar(x - 0.2, CR.n_clusters, 0.4, label='clusters (all)', color='grey')
ax.bar(x + 0.2, CR.n_clusters_ge12, 0.4, label=r'clusters $\geq$12 events', color='k')
ax.axhline(15, color='r', ls='--', lw=0.8, label='paper: 15')
ax.set_xticks(x); ax.set_xticklabels([str(i) for i in x], fontsize=5)
ax.set_xlabel('run (rows of Table S5)'); ax.set_ylabel('number of clusters'); ax.legend(fontsize=6)
ax.set_title('(c) all 20 Croatia runs vs published partition', fontsize=7)

ax = fig.add_subplot(224)
XY = A[['x', 'y']].values; e = scitovski_eps(XY, 5)
r = np.sort(NearestNeighbors(n_neighbors=5).fit(XY).kneighbors(XY)[0][:, -1])
ax.plot(r, 'k', lw=0.8)
for v, s in [(e['r1'], 'r$_1$'), (e['r2'], 'r$_2$'), (e['eps'], r'$\varepsilon$')]:
    ax.axhline(v, ls='--', lw=0.7); ax.text(len(r) * 0.02, v * 1.12, s)
ax.set_yscale('log'); ax.set_xlabel('event rank'); ax.set_ylabel('4th-neighbour distance (km)')
ax.set_title(f'(d) W Anatolia cat. A: $\\varepsilon$ = {e["eps"]:.2f} km', fontsize=7)
fig.tight_layout()
fig.savefig(f'{FINAL}/Fig02_scitovski_reproduction.jpg', dpi=400, pil_kwargs=dict(quality=92))
plt.close(fig)

# --- Fig S3: R1.1 Random-thinning controls & mcs/MinPts sensitivity
S1 = pd.read_csv(f'{RT}/R1_1_thinning_summary.csv')
plt.rcParams.update({'font.size': 8, 'font.family': 'DejaVu Sans'})
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.4))
mcs_vals = [50, 25, 15, 10]
regs = [
    ('Random_cat_matched', 'Catalogue-matched random thinning', '#1b9e77', 'o-'),
    ('Random_zone_matched', 'Zone-matched random thinning', '#7570b3', 's--'),
    ('ETAS_hom30', 'ETAS hom30 declustering', '#d95f02', '^-'),
    ('ETAS_ker30', 'ETAS ker30 declustering', '#e7298a', 'D:'),
]
# Panel (a): DBKM at MinPts=5, mean J_persist of 10 stable zones vs mcs
ax = axes[0]
for rk, lab, col, sty in regs:
    sub = S1[(S1.method == 'DBKM') & (S1.minpts == 5) & (S1.regime == rk)].set_index('mcs')
    ax.plot(mcs_vals, [sub.loc[m, 'mean_J_stable'] for m in mcs_vals], sty, color=col, ms=5, lw=1.3, label=lab)
ax.axhline(0.5, color='k', ls=':', lw=0.8)
ax.invert_xaxis(); ax.set_xticks(mcs_vals)
ax.set_xlabel('Minimum cluster size (events)'); ax.set_ylabel('Mean persistence Jaccard (10 stable DBKM zones)')
ax.set_ylim(-0.02, 1.02); ax.legend(frameon=False, fontsize=6.2, loc='upper left')
ax.set_title('(a) DBKM (MinPts = 5): ETAS vs thinning controls', loc='left', fontsize=8)

# Panel (b): DBKM count of persistent stable zones (out of 10) at mcs=10 across MinPts={5,4,3}
ax = axes[1]
mps = [5, 4, 3]; x = np.arange(len(mps)); w = 0.2
for k, (rk, lab, col, _) in enumerate(regs):
    sub = S1[(S1.method == 'DBKM') & (S1.mcs == 10) & (S1.regime == rk)].set_index('minpts')
    ax.bar(x + (k - 1.5) * w, [sub.loc[mp, 'n_persist_stable'] for mp in mps], w, color=col, label=lab)
ax.set_xticks(x); ax.set_xticklabels([f'MinPts = {m}' for m in mps])
ax.set_ylabel('Persistent stable DBKM zones (of 10)'); ax.set_ylim(0, 11.2)
ax.set_title('(b) DBKM at min. cluster size = 10 across MinPts', loc='left', fontsize=8)
fig.tight_layout()
fig.savefig(f'{FINAL}/FigS3_thinning_controls.jpg', dpi=300, pil_kwargs=dict(quality=92))
plt.close(fig)

# --- Fig S4: R1.2 Stability vs triggered fraction & bootstrap merge rate
C2 = pd.read_csv(f'{RT}/R1_2_stability_covariates.csv')
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.6))
mk = dict(SCIT=('o', '#1f77b4'), DBKM=('s', '#ff7f0e'), HDB=('^', '#2ca02c'), OPT=('D', '#d62728'))
ax = axes[0]
for m, (mrk, col) in mk.items():
    sub = C2[C2.method == m]
    ax.scatter(sub.Ptr_ETAS_hom, sub.J_mean, marker=mrk, color=col, s=22, alpha=0.75, label=m)
ax.axhline(0.75, color='k', ls='--', lw=0.7)
ax.set_xlabel('ETAS triggered fraction (hom30)'); ax.set_ylabel('Bootstrap stability (mean Jaccard)')
ax.set_xlim(0.45, 1.03); ax.set_ylim(-0.03, 1.05)
ax.set_title(r'(a) Stability vs triggered fraction (all 75 zones: $\rho=-0.04$)', loc='left', fontsize=7.8)

ax = axes[1]
for m, (mrk, col) in mk.items():
    sub = C2[C2.method == m]
    ax.scatter(sub.merge_rate, sub.J_mean, marker=mrk, color=col, s=22, alpha=0.75, label=m)
ax.axhline(0.75, color='k', ls='--', lw=0.7)
ax.set_xlabel('Bootstrap merge rate (fraction of 200 replicates)'); ax.set_ylabel('Bootstrap stability (mean Jaccard)')
ax.set_xlim(-0.05, 1.05); ax.set_ylim(-0.03, 1.05)
ax.set_title(r'(b) Stability vs merging (all 75 zones: $\rho=-0.59, p<10^{-4}$)', loc='left', fontsize=7.8)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='lower center', ncol=4, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(rect=[0, 0.08, 1, 1])
fig.savefig(f'{FINAL}/FigS4_stability_covariates.jpg', dpi=300, pil_kwargs=dict(quality=92))
plt.close(fig)
print("Saved Fig02, FigS3, FigS4")
