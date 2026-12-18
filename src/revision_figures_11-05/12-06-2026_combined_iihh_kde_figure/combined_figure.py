import os as _os


def _find_root():
    """Repository root: $HIV_LINKAGE_ROOT, else the nearest parent of the cwd containing bin/ and src/."""
    root = _os.environ.get('HIV_LINKAGE_ROOT')
    if root:
        return root.rstrip('/') + '/'
    curr = _os.path.abspath(_os.getcwd())
    while curr != _os.path.dirname(curr):
        if _os.path.isdir(_os.path.join(curr, 'bin')) and _os.path.isdir(_os.path.join(curr, 'src')):
            return curr + '/'
        curr = _os.path.dirname(curr)
    raise RuntimeError('Set HIV_LINKAGE_ROOT to the repository root')


import sys
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.patches import ConnectionPatch

# Two-panel publication figure:
#   A: simulated vs in vivo integrated iHH (12-05 revision, 500 reps, depth 100)
#   B: in vivo likelihood under depth-matched simulations (11-17 KDE)
# Shared participant legend at the far right. Max width 18 cm.
ROOT = _find_root()
sys.path.insert(0, ROOT + 'src/revision_figures_11-05/11-17-2026_sim_kde_likelihood')
from common import (PAR_LIST_1074, NON_RESPONDER, PAR_PALETTE, ORIGIN_NUM_LIST,
                    comp_time_file)

PAR_PALETTE = dict(PAR_PALETTE)
PAR_PALETTE[NON_RESPONDER] = 'black'

area_dir = ROOT + 'results/revision_figures_11-05/12-05-2026_iihh_dists_100_seqs/'
kde_dir = ROOT + 'results/revision_figures_11-05/11-17-2026_sim_kde_likelihood/'
out_dir = ROOT + 'results/revision_figures_11-05/12-06-2026_combined_iihh_kde_figure/'
comp_time_file = ROOT + 'results/paper_draft_04-13/figure_1/closest_post_nadir_timepoints.csv'

###############################################################################
# Publication formatting
###############################################################################
CM = 1 / 2.54
FIG_W, FIG_H = 17.9 * CM, 2.4  # stay under 18 cm
rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': 'Arial',
                 'axes.labelsize': 8, 'axes.titlesize': 8, 'legend.fontsize': 8,
                 'xtick.labelsize': 8, 'ytick.labelsize': 8,
                 'legend.title_fontsize': 8,
                 'pdf.fonttype': 42, 'ps.fonttype': 42})
PANEL_LABEL_SIZE = 12
linewidth = 1
Y_CLIP = 40

# Axes geometry in inches
BOTTOM, HEIGHT = 0.65, 1.5
A_LEFT, A_W = 0.65, 2.25
B_LEFT, B_W = 3.8, 1.85
LEGEND_LEFT = 5.75
XLABEL_PAD = 12  # points; pushes both x-axis labels down (A is aligned to B)


def fx(x):
    return x / FIG_W


def fy(y):
    return y / FIG_H


fig = plt.figure(figsize=(FIG_W, FIG_H))

###############################################################################
# Panel A: integrated iHH, simulated vs in vivo
###############################################################################
ax = fig.add_axes([fx(A_LEFT), fy(BOTTOM), fx(A_W), fy(HEIGHT)])

COMP_TIME = 'W4'
IN_VIVO_OFFSET = 0.5
IN_VIVO_JITTER = 10
NR_GAP = 1.5  # x distance from the 10-1074 column to the non-responder
STRIPPLOT_ORDER = ORIGIN_NUM_LIST + ['10-1074']

sim_area_df = pd.read_csv(area_dir + 'sim_area_df.csv')
inv_area_df = pd.read_csv(area_dir + 'inv_area_df.csv')

sim = sim_area_df[sim_area_df['time_label'] == COMP_TIME].copy()
sim['x_scale'] = sim['origins'].map(lambda x: STRIPPLOT_ORDER.index(x))
sns.stripplot(x=sim['x_scale'], y=sim['area'], ax=ax, native_scale=True,
              alpha=0.12, marker='.', color='black', size=2.5, linewidth=0)
sim['x_scale'] = sim['x_scale'] + 0.3
sns.boxplot(x=sim['x_scale'], y=sim['area'], ax=ax, fill=False, width=0.25,
            showfliers=False, native_scale=True, color='black',
            linewidth=0.5, zorder=4)

comp_time_df = pd.read_csv(comp_time_file)
nadir_dict = dict(zip(comp_time_df['participant'], comp_time_df['closest_post_nadir']))

inv = inv_area_df[inv_area_df['dataset'] == '10-1074'].copy()
responders = inv[inv['participant'].isin(PAR_LIST_1074) &
                 (inv['participant'] != NON_RESPONDER)].copy()
responders['nadir'] = ['W' + str(int(nadir_dict[p])) for p in responders['participant']]
responders = responders[responders['time_label'] == responders['nadir']]
responders['x_scale'] = len(STRIPPLOT_ORDER) - 1 + IN_VIVO_OFFSET
sns.stripplot(x='x_scale', y='area', data=responders, ax=ax, hue='participant',
              palette=PAR_PALETTE, native_scale=True, alpha=1, dodge=True,
              linewidth=0.5, size=3, jitter=IN_VIVO_JITTER, legend=False)

non_resp = inv[inv['participant'] == NON_RESPONDER].copy()
non_resp['x_scale'] = len(STRIPPLOT_ORDER) - 1 + IN_VIVO_OFFSET + NR_GAP
sns.stripplot(x='x_scale', y='area', data=non_resp, ax=ax, hue='participant',
              palette=PAR_PALETTE, native_scale=True, alpha=1, dodge=True,
              linewidth=0.5, size=3, jitter=IN_VIVO_JITTER, legend=False)

ax.set_ylabel('Integrated iHH')
ax.set_xlabel('Number of backgrounds')
ax.axhline(0, color='gray', linestyle='--', linewidth=linewidth)
ax.set_ylim(top=Y_CLIP)  # one extreme 2-background outlier (~130) is omitted
ax.set_xticks(list(range(len(STRIPPLOT_ORDER[:-1]))) +
              [len(STRIPPLOT_ORDER[:-1]) + IN_VIVO_OFFSET,
               len(STRIPPLOT_ORDER[:-1]) + IN_VIVO_OFFSET + NR_GAP])
ax.set_xticklabels(STRIPPLOT_ORDER + ['Non-\nresponder'], rotation=90, ha='center')
ax.tick_params(axis='x', which='major', pad=0.5)

###############################################################################
# Panel B: likelihood (KDE) vs number of backgrounds, with floor panel
###############################################################################
B_LINEWIDTH_NR, B_LINEWIDTH = 1.3, 0.7
BREAK_SIZE = 0.015
FLOOR_LINE_ALPHA = 0.35
BREAK_VALUE = 1e-6
HEIGHT_RATIOS = [8, 1]

likelihood_df = pd.read_csv(kde_dir + 'in_vivo_likelihoods_kde.csv')
origin_labels = [str(x) for x in ORIGIN_NUM_LIST]

gs = fig.add_gridspec(2, 1, height_ratios=HEIGHT_RATIOS, hspace=0.08,
                      left=fx(B_LEFT), right=fx(B_LEFT + B_W),
                      bottom=fy(BOTTOM), top=fy(BOTTOM + HEIGHT))
axb = fig.add_subplot(gs[0])
axb_floor = fig.add_subplot(gs[1], sharex=axb)

for curr_par in PAR_LIST_1074:
    curr_df = likelihood_df[likelihood_df['participant'] == curr_par].sort_values('origins')
    xs = np.arange(len(curr_df))
    dens = curr_df['kde_density'].values
    at_floor = dens <= BREAK_VALUE
    ls = ':' if curr_par == NON_RESPONDER else '-'
    color = PAR_PALETTE[curr_par]
    lw = B_LINEWIDTH_NR if curr_par == NON_RESPONDER else B_LINEWIDTH
    axb.plot(xs, np.where(at_floor, np.nan, dens), marker='o', markersize=3,
             linewidth=lw, linestyle=ls, color=color, label=curr_par,
             zorder=3 if curr_par == NON_RESPONDER else 2)
    offset = (PAR_LIST_1074.index(curr_par) - (len(PAR_LIST_1074) - 1) / 2) * 0.04
    axb_floor.plot(xs[at_floor] + offset, np.full(at_floor.sum(), BREAK_VALUE),
                   linestyle='none', marker='|', markersize=6,
                   markeredgewidth=1.2, color=color)
    light = dict(color=color, linewidth=lw, alpha=FLOOR_LINE_ALPHA, zorder=1, linestyle=ls)
    for i in range(len(xs) - 1):
        if not (at_floor[i] or at_floor[i + 1]):
            continue
        x0 = xs[i] + (offset if at_floor[i] else 0)
        x1 = xs[i + 1] + (offset if at_floor[i + 1] else 0)
        if at_floor[i] and at_floor[i + 1]:
            axb_floor.plot([x0, x1], [BREAK_VALUE] * 2, **light)
        else:
            (ax_a, y0), (ax_b, y1) = [(axb_floor, BREAK_VALUE) if at_floor[j] else (axb, dens[j])
                                      for j in (i, i + 1)]
            fig.add_artist(ConnectionPatch((x0, y0), (x1, y1), coordsA=ax_a.transData,
                                           coordsB=ax_b.transData, axesA=ax_a,
                                           axesB=ax_b, **light))

axb.set_yscale('log')
axb.set_ylim(bottom=BREAK_VALUE)
axb.set_yticks([1e0, 1e-2, 1e-4])
axb.set_ylabel('Likelihood')
axb_floor.set_yscale('log')
axb_floor.set_ylim(BREAK_VALUE / 3, BREAK_VALUE * 3)
axb_floor.set_yticks([BREAK_VALUE])
axb_floor.set_yticks([], minor=True)
axb_floor.set_yticklabels([r'$\leq$1e-6'])
axb_floor.set_xticks(range(len(origin_labels)))
axb_floor.set_xticklabels(origin_labels)
axb_floor.set_xlabel('Number of backgrounds', labelpad=XLABEL_PAD)

axb.spines['bottom'].set_visible(False)
axb_floor.spines['top'].set_visible(False)
axb.tick_params(axis='x', bottom=False)
dy_main = BREAK_SIZE * 2
dy_floor = dy_main * HEIGHT_RATIOS[0] / HEIGHT_RATIOS[1]
kw = dict(color='k', clip_on=False, linewidth=0.8, transform=axb.transAxes)
axb.plot((-BREAK_SIZE, BREAK_SIZE), (-dy_main, dy_main), **kw)
kw['transform'] = axb_floor.transAxes
axb_floor.plot((-BREAK_SIZE, BREAK_SIZE), (1 - dy_floor, 1 + dy_floor), **kw)

# Align panel A's x-label height with panel B's (A's rotated tick labels would
# otherwise push it lower)
fig.set_dpi(600)  # measure at the saving dpi so text extents match the output
fig.canvas.draw()
label_b_y_disp = axb_floor.xaxis.label.get_window_extent().y1  # top edge of B's label
y_axes_a = ax.transAxes.inverted().transform((0, label_b_y_disp))[1]
ax.xaxis.set_label_coords(0.5, y_axes_a)  # label's va='top' anchors at this y

###############################################################################
# Shared legend (from panel B handles) and panel labels
###############################################################################
handles, labels = axb.get_legend_handles_labels()
labels = [x + '\n(Non-responder)' if x == NON_RESPONDER else x for x in labels]
fig.legend(handles, labels, title='Participant', loc='upper left',
           bbox_to_anchor=(fx(LEGEND_LEFT), fy(BOTTOM + HEIGHT)),
           frameon=False, borderaxespad=0, labelspacing=0.3, handlelength=1.6)

for letter, x_in in (('A', 0.02), ('B', B_LEFT - 0.55)):
    fig.text(fx(x_in), 0.99, letter, fontsize=PANEL_LABEL_SIZE,
             fontweight='bold', ha='left', va='top')

fig.savefig(out_dir + 'combined_iihh_likelihood_figure.png', dpi=600)
fig.savefig(out_dir + 'combined_iihh_likelihood_figure.pdf')
plt.close()
