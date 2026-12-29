"""Build revised Fig08_synthetic_benchmark.jpg (consistent oracle + fixed DBKM max 3.19) and FigS5_hom_ker_duration.jpg."""
import os, json, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import ROOT

ORIG_B = f'{ROOT}/audit/bench/'
TAB = f'{ROOT}/out/revision_tables/'
FINAL = f'{ROOT}/out/revision_figs/'
os.makedirs(FINAL, exist_ok=True)

R = pd.read_csv(ORIG_B + 'bench_runs.csv')
Z = pd.read_csv(ORIG_B + 'bench_zones.csv')
R = R[R.error.isna()].copy()
R['fit_ok'] = R.br_fit > 0.1
Z = Z.merge(R[['scen', 'E', 'rep', 'fit_ok']], on=['scen', 'E', 'rep'])
Z['supported'] = Z.supported.astype(str).str.lower().eq('true')
ORA = pd.read_csv(TAB + 'R2_oracle_consistent_summary.csv')

VAR = ['ens-DBKM', 'wDB10', 'wDB15', 'wDB20']
COL = dict(zip(VAR, ['#1b9e77', '#d95f02', '#7570b3', '#e7298a']))
plt.rcParams.update({'font.size': 8, 'font.family': 'DejaVu Sans'})

# ===================== FIG 8 =====================
fig, ax = plt.subplots(2, 2, figsize=(8.8, 5.8))

# (a) H0 false positives
h = R[R.scen == 'H0']; zh = Z[(Z.scen == 'H0') & Z.supported]
x = np.arange(len(VAR))
ok = [zh[(zh.variant == v) & zh.fit_ok][['rep']].drop_duplicates().shape[0] for v in VAR]
bad = [zh[(zh.variant == v) & ~zh.fit_ok][['rep']].drop_duplicates().shape[0] for v in VAR]
a = ax[0, 0]
a.bar(x, ok, color='0.35', label=f'converged fits (n = {int(h.fit_ok.sum())})')
a.bar(x, bad, bottom=ok, color='0.8', edgecolor='0.35', hatch='///', label=f'degenerate fits (n = {int((~h.fit_ok).sum())})')
a.set_xticks(x, VAR)
a.set_ylabel('H0 catalogues with ≥ 1 supported zone')
a.set_ylim(0, max(len(h), 1))
a.legend(frameon=False, loc='upper right', fontsize=7)
a.set_title('(a) False positives under H0 (homogeneous background)', loc='left', fontsize=8)

# (b) Power: consistent support rule for real variants AND oracle
a = ax[0, 1]
Es = sorted(R[R.scen == 'SRC'].E.unique())
def power(v, E):
    rr = R[(R.scen == 'SRC') & (R.E == E) & R.fit_ok]; n = len(rr)
    if n == 0: return np.nan
    zz = Z[(Z.scen == 'SRC') & (Z.E == E) & (Z.variant == v) & (Z.src >= 0) & Z.fit_ok & Z.supported]
    return zz[['rep', 'src']].drop_duplicates().shape[0] / (3 * n)

for v in VAR:
    p = [power(v, E) for E in Es]
    a.plot(Es, p, 'o-', color=COL[v], lw=1.5, ms=4.5, label=v)

# Consistent-rule oracle (same J_boot >= 0.75 & J_B >= 0.5 with ZBZ period B)
for eps, ls, mk in [(10.0, '--', 's'), (15.0, ':', '^')]:
    sub = ORA[(ORA.scen == 'SRC') & (ORA.eps == eps)].sort_values('E')
    a.plot(sub.E, sub.power_sup_zbz, mk + ls, color='k', mfc='k', lw=1.4, ms=4.5,
           label=f'oracle wDB{eps:g} (supported)')
    if eps == 10.0:
        a.plot(sub.E, sub.power_any, 's--', color='0.55', mfc='w', lw=1.0, ms=4.0,
               label='oracle wDB10 (any zone)')

a.set_xscale('log'); a.set_xlim(4.2, 24); a.set_xticks([5, 10, 20], ['5', '10', '20']); a.minorticks_off()
a.set_ylim(-0.04, 1.06)
a.set_xlabel('Source enhancement E (× regional background rate)')
a.set_ylabel('Fraction of embedded sources recovered')
a.legend(frameon=False, fontsize=6.4, loc='center left', bbox_to_anchor=(1.02, 0.5))
a.set_title('(b) Power under consistent support rule', loc='left', fontsize=8)

# (c) KDE ratios of raw DBKM zones under H0 (FIXED: DBKM max = 3.19, matching Table 3)
a = ax[1, 0]
for okf, mfc, lab in [(True, '0.3', 'converged fit'), (False, 'none', 'degenerate fit')]:
    hk = h[h.fit_ok == okf]
    a.scatter(hk.kde_med, np.full(len(hk), 1.0), facecolors=mfc, edgecolors='0.3', s=18, label=lab)
    a.scatter(hk.kde_max, np.full(len(hk), 0.0), facecolors=mfc, edgecolors='0.3', marker='^', s=18)
a.legend(frameon=False, fontsize=6.8, loc='upper right')
a.axvline(1.90, color='C3', lw=1.1)
a.axvline(3.19, color='C3', lw=1.1, ls='--')
a.text(1.93, 1.35, 'observed DBKM median 1.90', color='C3', fontsize=6.5)
a.text(3.26, 0.35, 'observed DBKM max 3.19', color='C3', fontsize=6.5)
a.set_xscale('log'); a.set_xticks([1, 2, 4, 10, 20], ['1', '2', '4', '10', '20']); a.minorticks_off()
a.set_yticks([0, 1], ['max', 'median']); a.set_ylim(-0.6, 1.9)
a.set_xlabel('KDE background ratio of raw DBKM zones (H0 catalogues)')
a.set_title('(c) Selection bias of the KDE ratio under H0', loc='left', fontsize=8)

# (d) synthetic catalogue size vs observed
a = ax[1, 1]; s = R.copy()
for (sc, E), g in s.groupby(['scen', 'E']):
    lab = 'H0' if sc == 'H0' else f'SRC E = {E:g}'
    a.scatter(g.n_A, g.br_fit, s=15, label=lab, marker='o' if sc == 'H0' else 'D')
a.axvline(5406, color='C3', lw=1.1)
a.text(5500, 0.45, 'observed 5,406', color='C3', fontsize=6.5)
a.set_xlabel('Events in synthetic catalogue A (M ≥ 3.0)')
a.set_ylabel('Fitted branching ratio')
a.set_ylim(-0.05, 1.02)
a.legend(frameon=False, fontsize=6.8, loc='center left', bbox_to_anchor=(1.02, 0.5))
a.set_title('(d) Synthetic catalogues and refitted ETAS', loc='left', fontsize=8)

fig.tight_layout()
fig.savefig(FINAL + 'Fig08_synthetic_benchmark.jpg', dpi=300, pil_kwargs=dict(quality=92))
plt.close(fig)

# ===================== FIG S5: hom vs ker bias + duration sensitivity =====================
HK = pd.read_csv(TAB + 'R1_3_hom_ker_summary.csv')
DUR = pd.read_csv(TAB + 'R2_duration_oracle_scaled_summary.csv')

fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.3))

# (a) Paired hom vs ker background-count ratio (est/true) inside vs outside 15-km sources
a = ax[0]
src_hk = HK[HK.scen == 'SRC'].sort_values('E')
Es_hk = [5, 10, 20]
for mod, col, mk in [('hom', '#d95f02', 'o'), ('ker', '#1b9e77', 's')]:
    sub = src_hk[src_hk.model == mod].sort_values('E')
    a.plot(Es_hk, sub.mean_ratio_in, mk + '-', color=col, lw=1.5, ms=5, label=f'{mod} inside sources')
    a.plot(Es_hk, sub.mean_ratio_out, mk + '--', color=col, lw=1.2, ms=4.5, mfc='w', label=f'{mod} outside sources')
a.axhline(1.0, color='0.5', ls=':', lw=1.0)
a.set_xscale('log'); a.set_xticks([5, 10, 20], ['5', '10', '20']); a.minorticks_off(); a.set_xlim(4.2, 24)
a.set_ylim(0.2, 1.18)
a.set_xlabel('Source enhancement E (× regional background rate)')
a.set_ylabel('Estimated / true background count')
a.legend(frameon=False, fontsize=6.5, loc='lower left')
a.set_title('(a) ETAS background bias: hom vs ker refits', loc='left', fontsize=8)

# (b) Duration sensitivity (oracle, rate-scaled vs fixed MinPts)
a = ax[1]
Ts = [10, 20, 40]
for E_val, eps_val, mode_val, col, ls, mk, lab in [
    (10.0, 10.0, 'rate_scaled_ms', '#1b9e77', '-', 'o', 'E=10×, ε=10 km (rate-scaled)'),
    (10.0, 15.0, 'rate_scaled_ms', '#7570b3', '-', 's', 'E=10×, ε=15 km (rate-scaled)'),
    (20.0, 15.0, 'rate_scaled_ms', '#d95f02', '-', '^', 'E=20×, ε=15 km (rate-scaled)'),
    (10.0, 10.0, 'fixed_ms5', '#1b9e77', ':', 'o', 'E=10×, ε=10 km (fixed MinPts=5)'),
    (10.0, 15.0, 'fixed_ms5', '#7570b3', ':', 's', 'E=10×, ε=15 km (fixed MinPts=5)'),
]:
    sub = DUR[(DUR.scen == 'SRC') & (DUR.E == E_val) & (DUR.eps == eps_val) & (DUR['mode'] == mode_val)].sort_values('T_yr')
    a.plot(sub.T_yr, sub.power_sup, mk + ls, color=col, lw=1.4, ms=4.5,
           mfc=('w' if mode_val == 'fixed_ms5' else col), label=lab)
a.set_xticks(Ts, ['10', '20', '40'])
a.set_ylim(-0.05, 1.24)
a.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
a.set_xlabel('Catalogue duration T (yr)')
a.set_ylabel('Oracle support-rule power (E = 10×, 20×)')
a.legend(frameon=False, fontsize=5.9, loc='upper left', labelspacing=0.25, borderaxespad=0.3)
a.set_title('(b) Duration sensitivity (rate-scaled vs fixed MinPts)', loc='left', fontsize=8)

fig.tight_layout()
fig.savefig(FINAL + 'FigS5_hom_ker_duration.jpg', dpi=300, pil_kwargs=dict(quality=92))
plt.close(fig)
print("Saved Fig08_synthetic_benchmark.jpg and FigS5_hom_ker_duration.jpg")
