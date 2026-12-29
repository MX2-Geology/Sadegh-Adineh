"""Updated Fig 2 with legends on panels (a) and (b) distinguishing clustered earthquakes from noise points."""
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import json, numpy as np, pandas as pd, matplotlib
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
A = pd.read_csv(f'{D}/cat_A_labels_constructive.csv')

def pts(ax, lon, lat, lab, s=0.8):
    n = lab < 0
    ax.scatter(lon[n], lat[n], s=0.3, c='lightgrey', transform=PC, zorder=2)
    ax.scatter(lon[~n], lat[~n], s=s, c=[COL[i % len(COL)] for i in lab[~n]], transform=PC, zorder=4)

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
    ax.legend(handles=legend_handles, loc='upper right', fontsize=5.5, frameon=True, facecolor='white', framealpha=0.90, edgecolor='0.75', borderpad=0.35, handletextpad=0.3)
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
FIG_DIR = f'{ROOT}/out/revision_figs'
os.makedirs(FIG_DIR, exist_ok=True)
out_path = f'{FIG_DIR}/Fig02_scitovski_reproduction.jpg'
fig.savefig(out_path, dpi=400, pil_kwargs=dict(quality=92))
print("Saved", out_path)
