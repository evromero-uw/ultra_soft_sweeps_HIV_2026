import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from common import *

# Example figure: histograms + KDE fits of the depth-matched simulated Integrated
# iHH for two participants (2 rows each, 4 columns), one panel per number of
# backgrounds. Same panel style as kde_hist_per_participant.py.
EXAMPLE_PARS = ['1HD4K', '1HC3']
HIST_COLOR = 'steelblue'
KDE_COLOR = 'crimson'
N_BINS = 30
N_COLS = 4
FIG_SIZE = (7, 6)
BLOCK_GAP = 0.05  # height of the spacer between participants (relative to a row)

comp_time_dict = get_comp_time_dict()
inv_area_df = pd.read_csv(data_dir + 'inv_area_df.csv')

rows_per_par = int(np.ceil(len(ORIGIN_NUM_LIST) / N_COLS))
# Spacer rows between participant blocks leave room for the participant labels
fig = plt.figure(figsize=FIG_SIZE)
height_ratios = []
for _ in EXAMPLE_PARS:
    height_ratios += [1] * rows_per_par + [BLOCK_GAP]
height_ratios = height_ratios[:-1]
gs = fig.add_gridspec(len(height_ratios), N_COLS, height_ratios=height_ratios)
axes = np.empty((rows_per_par * len(EXAMPLE_PARS), N_COLS), dtype=object)
for par_ind in range(len(EXAMPLE_PARS)):
    for r in range(rows_per_par):
        for c in range(N_COLS):
            axes[par_ind * rows_per_par + r, c] = fig.add_subplot(
                gs[par_ind * (rows_per_par + 1) + r, c])

for par_ind, curr_par in enumerate(EXAMPLE_PARS):
    comp_time = comp_time_dict.get(curr_par, DEFAULT_COMP_TIME)
    sim_df = pd.read_csv(data_dir + f'sim_area_df_{curr_par}.csv')
    sim_df = sim_df[sim_df['time_label'] == comp_time]
    inv_df = inv_area_df[(inv_area_df['participant'] == curr_par) &
                         (inv_area_df['time_label'] == comp_time)]
    inv_area = inv_df['area'].iloc[0]

    par_axes = axes[par_ind * rows_per_par:(par_ind + 1) * rows_per_par].flatten()
    for ax, curr_origin in zip(par_axes, ORIGIN_NUM_LIST):
        data = sim_df.loc[sim_df['origins'] == curr_origin, 'area'].dropna().values
        kde = gaussian_kde(data)
        edges = np.histogram_bin_edges(data, N_BINS)
        xs = np.linspace(edges[0], edges[-1], 200)
        ax.hist(data, bins=edges, density=True, color=HIST_COLOR,
                edgecolor='black', linewidth=0.5)
        ax.plot(xs, kde(xs), color=KDE_COLOR, linewidth=1)
        ax.axvline(0, color='gray', linestyle='--', linewidth=0.5)
        ax.set_title(f'{curr_origin} background' if curr_origin == 1 else f'{curr_origin} backgrounds')

fig.supxlabel('Integrated iHH')
fig.supylabel('Density')
fig.tight_layout(rect=(0, 0, 1, 0.97))

# Participant label above the first row of each participant's block
for par_ind, curr_par in enumerate(EXAMPLE_PARS):
    top_ax = axes[par_ind * rows_per_par, 0]
    comp_time = comp_time_dict.get(curr_par, DEFAULT_COMP_TIME)
    label = f'{curr_par} ({comp_time})' + (' non-responder' if curr_par == NON_RESPONDER else '')
    pos = top_ax.get_position()
    fig.text(pos.x0, pos.y1 + 0.035, label, fontsize=8, fontweight='bold', ha='left', va='bottom')

plt.savefig(out_dir + 'kde_hist_example_participants.png', dpi=300)
plt.close()
