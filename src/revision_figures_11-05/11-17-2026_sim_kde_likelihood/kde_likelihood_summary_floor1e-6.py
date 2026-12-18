import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch
from common import *

# Likelihood (KDE density) of each participant's in vivo Integrated iHH under
# their own depth-matched simulations, versus number of backgrounds. Densities at
# the floor (underflow in the tail) are shown as tick marks in a small bottom
# panel separated from the main panel by an axis break.
FIG_SIZE = (3.5, 2)
linewidth = 1.3  # non-responder line
other_linewidth = 0.7  # all other participants
BREAK_SIZE = 0.015  # size of the diagonal break marks, in axes fractions
FLOOR_LINE_ALPHA = 0.35  # alpha of lines continuing through the break to the floor
BREAK_VALUE = 1e-6  # densities at or below this go in the bottom panel
HEIGHT_RATIOS = [8, 1]  # main panel : floor panel

likelihood_df = pd.read_csv(out_dir + 'in_vivo_likelihoods_kde_floor1e-6.csv')
origin_labels = [str(x) for x in ORIGIN_NUM_LIST]

fig, (ax, ax_floor) = plt.subplots(2, 1, sharex=True, figsize=FIG_SIZE,
                                   gridspec_kw={'height_ratios': HEIGHT_RATIOS, 'hspace': 0.08})

for curr_par in PAR_LIST_1074:
    curr_df = likelihood_df[likelihood_df['participant'] == curr_par].sort_values('origins')
    xs = np.arange(len(curr_df))
    dens = curr_df['kde_density'].values
    at_floor = dens <= BREAK_VALUE
    # Lines/markers for points above the floor (gaps where a point is at the floor)
    ls = ':' if curr_par == NON_RESPONDER else '-'
    color = 'black' if curr_par == NON_RESPONDER else PAR_PALETTE[curr_par]
    lw = linewidth if curr_par == NON_RESPONDER else other_linewidth
    ax.plot(xs, np.where(at_floor, np.nan, dens), marker='o', markersize=3,
            linewidth=lw, linestyle=ls, color=color, label=curr_par,
            zorder=3 if curr_par == NON_RESPONDER else 2)
    # Tick marks for points at the floor
    # Small horizontal offset per participant so overlapping ticks stay visible
    offset = (PAR_LIST_1074.index(curr_par) - (len(PAR_LIST_1074) - 1) / 2) * 0.04
    ax_floor.plot(xs[at_floor] + offset, np.full(at_floor.sum(), BREAK_VALUE), linestyle='none',
                  marker='|', markersize=6, markeredgewidth=1.2, color=color)
    # Lighter line continuing through the break for segments touching the floor
    light = dict(color=color, linewidth=lw,
                 alpha=FLOOR_LINE_ALPHA, zorder=1, linestyle=ls)
    for i in range(len(xs) - 1):
        if not (at_floor[i] or at_floor[i + 1]):
            continue
        x0 = xs[i] + (offset if at_floor[i] else 0)
        x1 = xs[i + 1] + (offset if at_floor[i + 1] else 0)
        if at_floor[i] and at_floor[i + 1]:
            ax_floor.plot([x0, x1], [BREAK_VALUE] * 2, **light)
        else:
            (ax_a, y0), (ax_b, y1) = [(ax_floor, BREAK_VALUE) if at_floor[j] else (ax, dens[j])
                                      for j in (i, i + 1)]
            fig.add_artist(ConnectionPatch((x0, y0), (x1, y1), coordsA=ax_a.transData,
                                           coordsB=ax_b.transData, axesA=ax_a, axesB=ax_b, **light))

ax.set_yscale('log')
ax.set_ylim(bottom=BREAK_VALUE)
ax.set_yticks([1e0, 1e-2, 1e-4])  # label every other decade
ax.set_ylabel('Likelihood')
ax_floor.set_yscale('log')
ax_floor.set_ylim(BREAK_VALUE / 3, BREAK_VALUE * 3)
ax_floor.set_yticks([BREAK_VALUE])
ax_floor.set_yticks([], minor=True)
ax_floor.set_yticklabels([r'$\leq$1e-6'])
ax_floor.set_xticks(range(len(origin_labels)))
ax_floor.set_xticklabels(origin_labels)
ax_floor.set_xlabel('Number of backgrounds')

# Axis break styling
ax.spines['bottom'].set_visible(False)
ax_floor.spines['top'].set_visible(False)
ax.tick_params(axis='x', bottom=False)
# Axes fractions differ in physical height by the height ratio, so scale dy to
# keep both marks at the same physical slope (parallel).
dy_main = BREAK_SIZE * 2
dy_floor = dy_main * HEIGHT_RATIOS[0] / HEIGHT_RATIOS[1]
kw = dict(color='k', clip_on=False, linewidth=0.8, transform=ax.transAxes)
ax.plot((-BREAK_SIZE, BREAK_SIZE), (-dy_main, dy_main), **kw)
kw['transform'] = ax_floor.transAxes
ax_floor.plot((-BREAK_SIZE, BREAK_SIZE), (1 - dy_floor, 1 + dy_floor), **kw)

handles, labels = ax.get_legend_handles_labels()
labels = [x + '\n(Non-responder)' if x == NON_RESPONDER else x for x in labels]
ax.legend(handles, labels, title='Participant', loc='upper left',
          bbox_to_anchor=(1.05, 1), frameon=False, borderaxespad=0)
plt.subplots_adjust(top=0.95, bottom=0.2, left=0.2, right=0.70)
plt.savefig(out_dir + 'iihh_likelihood_plot_kde_floor1e-6.png', dpi=300)
plt.close()
