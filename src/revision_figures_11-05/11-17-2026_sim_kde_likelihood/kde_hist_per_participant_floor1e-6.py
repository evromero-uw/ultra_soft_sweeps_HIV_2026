import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from common import *

# Same as kde_hist_per_participant.py but with the density floor at 1e-6
# (all outputs get a _floor1e-6 suffix)
DENSITY_FLOOR = 1e-6
SUF = '_floor1e-6'

# For each participant, fit a KDE to the depth-matched simulated Integrated iHH
# (at the participant's comparison timepoint) for each number of backgrounds, plot
# histograms + KDE fits, and record the KDE density at the in vivo value.

HIST_COLOR = 'steelblue'
KDE_COLOR = 'crimson'
N_BINS = 30
N_COLS = 3
os.makedirs(out_dir, exist_ok=True)

comp_time_dict = get_comp_time_dict()
inv_area_df = pd.read_csv(data_dir + 'inv_area_df.csv')

likelihood_rows = []
param_rows = []

for curr_par in PAR_LIST_1074:
    comp_time = comp_time_dict.get(curr_par, DEFAULT_COMP_TIME)
    sim_df = pd.read_csv(data_dir + f'sim_area_df_{curr_par}.csv')
    sim_df = sim_df[sim_df['time_label'] == comp_time]
    inv_df = inv_area_df[(inv_area_df['participant'] == curr_par) &
                         (inv_area_df['time_label'] == comp_time)]
    inv_area = inv_df['area'].iloc[0] if len(inv_df) else np.nan

    n_panels = len(ORIGIN_NUM_LIST) + 1
    n_rows = int(np.ceil(n_panels / N_COLS))
    fig, axes = plt.subplots(n_rows, N_COLS, figsize=(6, 1.7 * n_rows))
    axes = axes.flatten()
    cmap = plt.cm.viridis(np.linspace(0, 1, len(ORIGIN_NUM_LIST)))
    summary_ax = axes[len(ORIGIN_NUM_LIST)]

    for ind, curr_origin in enumerate(ORIGIN_NUM_LIST):
        data = sim_df.loc[sim_df['origins'] == curr_origin, 'area'].dropna().values
        ax = axes[ind]
        kde = gaussian_kde(data)
        edges = np.histogram_bin_edges(data, N_BINS)
        xs = np.linspace(edges[0], edges[-1], 200)
        ax.hist(data, bins=edges, density=True, color=HIST_COLOR,
                edgecolor='black', linewidth=0.5)
        ax.plot(xs, kde(xs), color=KDE_COLOR, linewidth=1)
        ax.axvline(0, color='gray', linestyle='--', linewidth=0.5)
        ax.set_title(f'{curr_origin} background' if curr_origin == 1 else f'{curr_origin} backgrounds')
        summary_ax.plot(xs, kde(xs), color=cmap[ind], linewidth=1, label=curr_origin)

        density = kde(inv_area)[0] if not np.isnan(inv_area) else np.nan
        likelihood_rows.append({'participant': curr_par, 'timepoint': comp_time,
                                'in_vivo_area': inv_area, 'origins': curr_origin,
                                'kde_density': density,
                                'kde_log10_density': np.log10(max(density, DENSITY_FLOOR))})
        param_rows.append({'participant': curr_par, 'origins': curr_origin,
                           'n': len(data), 'kde_factor': kde.factor,
                           'bandwidth': np.sqrt(kde.covariance[0, 0])})

    summary_ax.axvline(0, color='gray', linestyle='--', linewidth=0.5)
    summary_ax.set_title('All KDE fits')
    summary_ax.legend(title='Backgrounds', frameon=False, ncol=2)
    for ax in axes[n_panels:]:
        ax.axis('off')

    fig.supxlabel('Integrated iHH')
    fig.supylabel('Density')
    title = f'{curr_par} ({comp_time})' + (' non-responder' if curr_par == NON_RESPONDER else '')
    fig.suptitle(title + ' - colored line: in vivo', fontsize=6)
    plt.tight_layout()
    plt.savefig(out_dir + f'kde_hist_{curr_par}{SUF}.png', dpi=300)
    plt.close()

pd.DataFrame(likelihood_rows).to_csv(out_dir + f'in_vivo_likelihoods_kde{SUF}.csv', index=False)
pd.DataFrame(param_rows).to_csv(out_dir + f'kde_params{SUF}.csv', index=False)
