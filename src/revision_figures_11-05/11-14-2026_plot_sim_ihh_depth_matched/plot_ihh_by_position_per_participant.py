import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib import rcParams
from scipy.stats import binned_statistic
from tqdm import tqdm

# Diagnostic plot: for each participant, a single row of panels (one per number
# of backgrounds) showing the mean standardized iHH at each timepoint along the
# genome, using the depth-matched simulations. Styled after the iHH row of
# paper_draft_04-13/figure_4/sim_grid_div_ihh.py.

###############################################################################
# Plot styling
###############################################################################
params = {'figure.figsize': (7, 1.8), 'axes.labelsize': 6, 'axes.titlesize': 6,
          'legend.fontsize': 6, 'xtick.labelsize': 6, 'ytick.labelsize': 6,
          'legend.title_fontsize': 6, 'font.family': 'sans-serif',
          'font.sans-serif': 'Arial'}
linewidth = 0.5
fontsize = 6
rcParams.update(params)

###############################################################################
# Paths and parameters
###############################################################################
sim_ihh_dir = '../../../results/revision_figures_11-05/11-11-2026_sim_ihh_depth_matched/'
out_dir = '../../../results/revision_figures_11-05/11-14-2026_plot_sim_ihh_depth_matched/'
plot_dir = out_dir + 'ihh_by_position/'
os.makedirs(plot_dir, exist_ok=True)

PAR_LIST = ['1HB3', '1HC2', '1HC3', '1HD1', '1HD4K', '1HD5K', '1HD6K',
            '1HD7K', '1HD9K', '1HD10K', '1HD11K']
ORIGIN_NUM_LIST = [0, 1, 2, 10, 20, 30, 50, 100]

N_EXAMPLE_REPS = 5

FREQ_BIN = 0.2
FREQ_EDGES = np.arange(0, 1.05, FREQ_BIN)
BIN_NUMBER_IHH = 100
SITE_EDGES = np.arange(0, 2500, BIN_NUMBER_IHH)
BIN_MIDS = SITE_EDGES[:-1] + (SITE_EDGES[1:] - SITE_EDGES[:-1]) / 2

# Timepoint used to standardize iHH (Pre is not in the current sim output)
REF_TIME = 'Pre'
TIME_ORDER = ['Pre', 'D0', 'W4', 'W8']
TIME_PALETTE = dict(zip(TIME_ORDER, sns.color_palette('viridis', n_colors=len(TIME_ORDER))))
TIME_NAMES = {'Pre': 'Pre', 'D0': 'Day 0', 'W4': 'Week 4', 'W8': 'Week 8'}

###############################################################################
# Standardize iHH against REF_TIME and bin along the genome
###############################################################################
binned_rows = []
rep_rows = []
rng = np.random.default_rng(1)

for curr_num_origins in ORIGIN_NUM_LIST:
    sim_df = pd.read_csv(sim_ihh_dir + f'origins_{curr_num_origins}_ihh_results.csv')
    adj_frames = []

    for (curr_par, curr_rep), rep_df in tqdm(sim_df.groupby(['participant', 'rep']),
                                             desc=f'{curr_num_origins} origins'):
        ref_df = rep_df[rep_df['time_label'] == REF_TIME]
        if ref_df.empty:
            continue
        binned_means, _, _ = binned_statistic(ref_df['snp_freq'], ref_df['iHH'],
                                              statistic='mean', bins=FREQ_EDGES)
        binned_sds, _, _ = binned_statistic(ref_df['snp_freq'], ref_df['iHH'],
                                            statistic='std', bins=FREQ_EDGES)

        # Same bin lookup as calc_summary_ihh.py
        bin_idx = np.clip(np.searchsorted(FREQ_EDGES, rep_df['snp_freq'].to_numpy(),
                                          side='left') - 1, 0, len(binned_means) - 1)
        curr_mean = binned_means[bin_idx]
        curr_sd = binned_sds[bin_idx]
        rep_df = rep_df.copy()
        with np.errstate(divide='ignore', invalid='ignore'):
            rep_df['adj_iHH'] = np.where(curr_sd > 0,
                                         (rep_df['iHH'] - curr_mean) / curr_sd,
                                         np.nan)
        rep_df = rep_df.dropna(subset=['adj_iHH'])
        adj_frames.append(rep_df[['participant', 'rep', 'time_label', 'site', 'adj_iHH']])

    adj_df = pd.concat(adj_frames, ignore_index=True)

    # Binned mean per example rep (same reps across timepoints)
    for curr_par, par_adj in adj_df.groupby('participant'):
        avail_reps = np.sort(par_adj['rep'].unique())
        chosen = np.sort(rng.choice(avail_reps, size=min(N_EXAMPLE_REPS, len(avail_reps)),
                                    replace=False))
        print(f'{curr_par} {curr_num_origins} origins example reps: {list(chosen)}')
        for curr_rep in chosen:
            for time_label, group in par_adj[par_adj['rep'] == curr_rep].groupby('time_label'):
                rep_means, _, _ = binned_statistic(group['site'], group['adj_iHH'],
                                                   statistic='mean', bins=SITE_EDGES)
                for bin_mid, mean in zip(BIN_MIDS, rep_means):
                    rep_rows.append({'participant': curr_par, 'origins': curr_num_origins,
                                     'rep': curr_rep, 'time_label': time_label,
                                     'bin_mid': bin_mid, 'mean': mean})

    # Mean and standard error across all sites pooled over reps, per bin
    for (curr_par, time_label), group in adj_df.groupby(['participant', 'time_label']):
        stats = {}
        for stat in ['mean', 'std', 'count']:
            stats[stat], _, _ = binned_statistic(group['site'], group['adj_iHH'],
                                                 statistic=stat, bins=SITE_EDGES)
        for bin_mid, mean, std, count in zip(BIN_MIDS, stats['mean'], stats['std'],
                                             stats['count']):
            binned_rows.append({'participant': curr_par, 'origins': curr_num_origins,
                                'time_label': time_label, 'bin_mid': bin_mid,
                                'mean': mean, 'se': std / np.sqrt(count) if count > 0 else np.nan,
                                'count': count})

binned_df = pd.DataFrame(binned_rows)
binned_df.to_csv(out_dir + 'ihh_by_position_binned.csv', index=False)
rep_df_all = pd.DataFrame(rep_rows)
rep_df_all.to_csv(out_dir + 'ihh_by_position_binned_example_reps.csv', index=False)

###############################################################################
# Per-participant figure: one row per number of backgrounds, one column per example rep
###############################################################################
for curr_par in PAR_LIST:
    par_rep_df = rep_df_all[rep_df_all['participant'] == curr_par]
    fig, axes = plt.subplots(len(ORIGIN_NUM_LIST), N_EXAMPLE_REPS, sharex=True,
                             sharey=True, figsize=(7, 10), squeeze=False)

    for row, curr_num_origins in enumerate(ORIGIN_NUM_LIST):
        origin_df = par_rep_df[par_rep_df['origins'] == curr_num_origins]
        reps = np.sort(origin_df['rep'].unique())

        for col in range(N_EXAMPLE_REPS):
            ax = axes[row, col]
            if col < len(reps):
                rep_df = origin_df[origin_df['rep'] == reps[col]]
                for time_label in TIME_ORDER:
                    time_df = rep_df[rep_df['time_label'] == time_label]
                    if time_df.empty:
                        continue
                    ax.plot(time_df['bin_mid'], time_df['mean'],
                            color=TIME_PALETTE[time_label], linewidth=0.7,
                            label=TIME_NAMES[time_label])
                if row == 0:
                    ax.set_title(f'Example {col + 1}')
                ax.text(0.97, 0.95, f'rep {reps[col]}', transform=ax.transAxes,
                        ha='right', va='top', fontsize=fontsize - 1)

            ax.axhline(0, color='black', linestyle='dashed', linewidth=linewidth, zorder=0)
            ax.set_xlim(0, 2500)
            if col == 0:
                ax.set_ylabel(f'{curr_num_origins} background' if curr_num_origins == 1
                              else f'{curr_num_origins} backgrounds')
            else:
                ax.tick_params(axis='y', left=False)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.54, 0.965),
               frameon=False, ncol=4)
    fig.suptitle(curr_par, fontsize=fontsize, y=0.995)
    fig.supxlabel('HXB2 nucleotide position', fontsize=fontsize)
    fig.supylabel('Standardized iHH (per-rep, 100-bp bin mean)', fontsize=fontsize)
    plt.subplots_adjust(top=0.91, bottom=0.06, left=0.1, right=0.98, wspace=0.08,
                        hspace=0.15)
    plt.savefig(plot_dir + f'ihh_by_position_{curr_par}.png', dpi=300)
    plt.close()

###############################################################################
# Pooled-mean version (one row, one column per number of backgrounds)
###############################################################################
for curr_par in PAR_LIST:
    par_df = binned_df[binned_df['participant'] == curr_par]
    fig, axes = plt.subplots(1, len(ORIGIN_NUM_LIST), sharex=True, sharey=True, figsize=(8, 1.8))

    for ind, curr_num_origins in enumerate(ORIGIN_NUM_LIST):
        ax = axes[ind]
        origin_df = par_df[par_df['origins'] == curr_num_origins]

        for time_label in TIME_ORDER:
            time_df = origin_df[origin_df['time_label'] == time_label]
            if time_df.empty:
                continue
            ax.plot(time_df['bin_mid'], time_df['mean'], color=TIME_PALETTE[time_label],
                    linewidth=1, label=TIME_NAMES[time_label])
            ax.fill_between(time_df['bin_mid'],
                            time_df['mean'] - 1.96 * time_df['se'],
                            time_df['mean'] + 1.96 * time_df['se'],
                            alpha=0.2, color=TIME_PALETTE[time_label], linewidth=0.5)

        ax.axhline(0, color='black', linestyle='dashed', linewidth=linewidth, zorder=0)
        ax.set_xlim(0, 2500)
        ax.set_title(f'{curr_num_origins} background' if curr_num_origins == 1
                     else f'{curr_num_origins} backgrounds')

        if ind == 0:
            ax.set_ylabel('Standardized iHH')
        else:
            ax.tick_params(axis='y', left=False)

        # Legend on the last panel only
        if ind == len(ORIGIN_NUM_LIST) - 1:
            ax.legend(title='Timepoint', loc='upper left', bbox_to_anchor=(1, 1),
                      frameon=False)

    fig.suptitle(curr_par, fontsize=fontsize)
    fig.supxlabel('HXB2 nucleotide position', fontsize=fontsize)
    plt.subplots_adjust(top=0.8, bottom=0.25, left=0.07, right=0.9, wspace=0.1)
    plt.savefig(plot_dir + f'ihh_by_position_mean_{curr_par}.png', dpi=300)
    plt.close()
