import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams
from scipy.stats import gaussian_kde
from common import *

# Supplemental figures: histograms + KDE fits of the depth-matched simulated
# Integrated iHH, 3 participants per 18 x 22 cm figure (4 cols x 2 rows per
# participant, one panel per number of backgrounds). Same panel style as
# kde_hist_example_participants.py.
FONTSIZE = 8
rcParams.update({'axes.labelsize': FONTSIZE, 'axes.titlesize': FONTSIZE,
                 'legend.fontsize': FONTSIZE, 'xtick.labelsize': FONTSIZE,
                 'ytick.labelsize': FONTSIZE, 'font.family': 'sans-serif',
                 'font.sans-serif': 'Arial', 'pdf.fonttype': 42, 'ps.fonttype': 42})

CM = 1 / 2.54
FIG_W, FULL_H = 18 * CM, 22 * CM
PARS_PER_FIG = 3
HIST_COLOR = '#8fb8d8'  # lighter than steelblue
KDE_COLOR = 'darkorange'
N_BINS = 30
N_COLS = 4
BLOCK_GAP = 0.05  # spacer between participants (relative to a panel row), holds the label
os.makedirs(out_dir, exist_ok=True)

comp_time_dict = get_comp_time_dict()
inv_area_df = pd.read_csv(data_dir + 'inv_area_df.csv')
rows_per_par = int(np.ceil(len(ORIGIN_NUM_LIST) / N_COLS))

groups = [PAR_LIST_1074[i:i + PARS_PER_FIG] for i in range(0, len(PAR_LIST_1074), PARS_PER_FIG)]

for fig_ind, group in enumerate(groups, start=1):
    # Shorter figure when a group is not full so panels stay the same size
    fig_h = FULL_H * len(group) / PARS_PER_FIG
    fig = plt.figure(figsize=(FIG_W, fig_h))
    height_ratios = []
    for _ in group:
        height_ratios += [BLOCK_GAP] + [1] * rows_per_par
    gs = fig.add_gridspec(len(height_ratios), N_COLS, height_ratios=height_ratios,
                          left=0.09, right=0.99, bottom=0.52 / fig_h, top=0.99,  # fixed bottom margin (in)
                          hspace=0.75, wspace=0.45)

    label_axes = []
    for par_ind, curr_par in enumerate(group):
        comp_time = comp_time_dict.get(curr_par, DEFAULT_COMP_TIME)
        sim_df = pd.read_csv(data_dir + f'sim_area_df_{curr_par}.csv')
        sim_df = sim_df[sim_df['time_label'] == comp_time]
        inv_df = inv_area_df[(inv_area_df['participant'] == curr_par) &
                             (inv_area_df['time_label'] == comp_time)]
        inv_area = inv_df['area'].iloc[0]

        base = par_ind * (rows_per_par + 1)
        for ind, curr_origin in enumerate(ORIGIN_NUM_LIST):
            ax = fig.add_subplot(gs[base + 1 + ind // N_COLS, ind % N_COLS])
            if ind == 0:
                label_axes.append((ax, curr_par, comp_time))
            data = sim_df.loc[sim_df['origins'] == curr_origin, 'area'].dropna().values
            kde = gaussian_kde(data)
            edges = np.histogram_bin_edges(data, N_BINS)
            xs = np.linspace(edges[0], edges[-1], 200)
            ax.hist(data, bins=edges, density=True, color=HIST_COLOR,
                    edgecolor='black', linewidth=0.5)
            ax.plot(xs, kde(xs), color=KDE_COLOR, linewidth=1)
            ax.axvline(0, color='black', linestyle='--', linewidth=0.8)
            ax.set_title(f'{curr_origin} background' if curr_origin == 1
                         else f'{curr_origin} backgrounds')

    fig.supxlabel('Integrated iHH', fontsize=FONTSIZE + 1)
    fig.supylabel('Density', fontsize=FONTSIZE + 1)

    # Participant label above the first row of each participant's block
    for ax, curr_par, comp_time in label_axes:
        label = f'{curr_par} ({comp_time})' + (' non-responder' if curr_par == NON_RESPONDER else '')
        pos = ax.get_position()
        fig.text(pos.x0, pos.y1 + 0.03 * FULL_H / fig_h, label, fontsize=FONTSIZE + 1,
                 fontweight='bold', ha='left', va='bottom')

    base_name = out_dir + f'kde_hist_supplement_{fig_ind}'
    fig.savefig(base_name + '.png', dpi=400)
    fig.savefig(base_name + '.pdf')
    plt.close(fig)
