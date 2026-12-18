import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams
from scipy.stats import gaussian_kde
from common import *

# KDE of the depth-matched simulated Integrated iHH for every number of
# backgrounds, overlaid on one panel per participant (viridis). One figure,
# 4 x 3 panels; the 12th cell holds the legend.
FONTSIZE = 8
rcParams.update({'axes.labelsize': FONTSIZE, 'axes.titlesize': FONTSIZE,
                 'legend.fontsize': FONTSIZE, 'legend.title_fontsize': FONTSIZE,
                 'xtick.labelsize': FONTSIZE, 'ytick.labelsize': FONTSIZE,
                 'font.family': 'sans-serif', 'font.sans-serif': 'Arial',
                 'pdf.fonttype': 42, 'ps.fonttype': 42})

CM = 1 / 2.54
FIG_W, FIG_H = 18 * CM, 12.5 * CM
N_COLS, N_ROWS = 4, 3
X_MIN, X_MAX = -3, 30
KDE_LINEWIDTH = 1
os.makedirs(out_dir, exist_ok=True)

comp_time_dict = get_comp_time_dict()
xs = np.linspace(X_MIN, X_MAX, 400)
colors = plt.cm.viridis(np.linspace(0, 1, len(ORIGIN_NUM_LIST)))

fig, axes = plt.subplots(N_ROWS, N_COLS, figsize=(FIG_W, FIG_H), sharex=True,
                         gridspec_kw={'left': 0.09, 'right': 0.99, 'top': 0.948,
                                      'bottom': 0.095, 'hspace': 0.55, 'wspace': 0.4})
axes = axes.flatten()

for ax, curr_par in zip(axes, PAR_LIST_1074):
    comp_time = comp_time_dict.get(curr_par, DEFAULT_COMP_TIME)
    sim_df = pd.read_csv(data_dir + f'sim_area_df_{curr_par}.csv')
    sim_df = sim_df[sim_df['time_label'] == comp_time]
    for color, curr_origin in zip(colors, ORIGIN_NUM_LIST):
        data = sim_df.loc[sim_df['origins'] == curr_origin, 'area'].dropna().values
        ax.plot(xs, gaussian_kde(data)(xs), color=color, linewidth=KDE_LINEWIDTH,
                label=curr_origin)
    ax.axvline(0, color='gray', linestyle='--', linewidth=0.5)
    ax.set_xlim(X_MIN, X_MAX)
    ax.set_title(f'{curr_par} ({comp_time})' +
                 ('\nnon-responder' if curr_par == NON_RESPONDER else ''))

# Legend goes in the leftover cell(s)
handles, labels = axes[0].get_legend_handles_labels()
for ax in axes[len(PAR_LIST_1074):]:
    ax.axis('off')
axes[len(PAR_LIST_1074)].legend(handles, labels, title='Number of backgrounds',
                                loc='center left', frameon=False, borderaxespad=0, ncol=2,
                                columnspacing=1.0)

fig.supxlabel('Integrated iHH', fontsize=FONTSIZE + 1, y=0.01)
fig.supylabel('Density', fontsize=FONTSIZE + 1)

base_name = out_dir + 'kde_overlay_all_participants'
fig.savefig(base_name + '.png', dpi=400)
fig.savefig(base_name + '.pdf')
plt.close(fig)
