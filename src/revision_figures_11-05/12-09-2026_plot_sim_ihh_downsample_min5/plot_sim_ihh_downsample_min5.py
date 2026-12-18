import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib import rcParams
from scipy.stats import binned_statistic

# 11-22-2026_plot_sim_ihh_downsample re-run with MIN_REF_COUNT = 5 (the paper-wide
# >=5 reference SNPs per frequency bin rule; the original used 10). The original
# Snakemake pipeline (standardize_and_bin.py + plot_ihh_grid.py) is combined here
# into a plain script. Input iHH files are read from the existing 11-21 results.

IN_DIR = '../../../results/revision_figures_11-05/11-21-2026_sim_ihh_downsample/'
OUT_DIR = '../../../results/revision_figures_11-05/12-09-2026_plot_sim_ihh_downsample_min5/'
os.makedirs(OUT_DIR, exist_ok=True)
ihh_file = IN_DIR + 'origins_{num_origins}_depth_{depth}_ihh_results.csv'

origins_list = [0, 1, 2, 10, 20, 30, 50, 100]
depth_list = [15, 30, 60, 100, 200]

###############################################################################
# Standardize and bin (from standardize_and_bin.py)
###############################################################################
REF_TIME = 'Pre'
MIN_REF_COUNT = 5  # min Pre sites in a freq bin to standardize; fewer gives unstable sd
TIMES_TO_KEEP = ['D0', 'W4', 'W8']
N_REPS = 10  # use reps 0..N_REPS-1
FREQ_EDGES = np.arange(0, 1.05, 0.2)
SITE_EDGES = np.arange(0, 2500, 100)
BIN_MIDS = SITE_EDGES[:-1] + (SITE_EDGES[1:] - SITE_EDGES[:-1]) / 2

OUT_COLS = ['origins', 'depth', 'time_label', 'rep', 'bin_mid', 'mean', 'count']


def standardize_and_bin(in_file, min_ref_count=None):
    """Standardize one (origins, depth) file against Pre and bin along the genome.
    Returns (binned_df, stats_dict)."""
    if min_ref_count is None:
        min_ref_count = MIN_REF_COUNT
    sim_df = pd.read_csv(in_file)
    if sim_df.empty:
        raise ValueError(f'{in_file} is empty')
    sim_df = sim_df[sim_df['rep'] < N_REPS]
    origins = int(sim_df['num_origins'].iloc[0])
    depth = int(sim_df['depth'].iloc[0])

    adj_frames = []
    n_before = 0
    n_old_nan = 0  # rows NaN under the original rule (cutoff 10 or sd=0)
    for curr_rep, rep_df in sim_df.groupby('rep'):
        ref_df = rep_df[rep_df['time_label'] == REF_TIME]
        if ref_df.empty:
            continue
        binned_means, _, _ = binned_statistic(ref_df['snp_freq'], ref_df['iHH'],
                                              statistic='mean', bins=FREQ_EDGES)
        binned_sds, _, _ = binned_statistic(ref_df['snp_freq'], ref_df['iHH'],
                                            statistic='std', bins=FREQ_EDGES)

        binned_counts, _, _ = binned_statistic(ref_df['snp_freq'], ref_df['iHH'],
                                               statistic='count', bins=FREQ_EDGES)

        bin_idx = np.clip(np.searchsorted(FREQ_EDGES, rep_df['snp_freq'].to_numpy(),
                                          side='left') - 1, 0, len(binned_means) - 1)
        curr_mean = binned_means[bin_idx]
        curr_sd = binned_sds[bin_idx]
        curr_n = binned_counts[bin_idx]
        rep_df = rep_df.copy()
        n_old_nan += int(((~(curr_sd > 0)) | (curr_n < 10))[rep_df['time_label'].isin(TIMES_TO_KEEP).to_numpy()].sum())
        with np.errstate(divide='ignore', invalid='ignore'):
            rep_df['adj_iHH'] = np.where((curr_sd > 0) & (curr_n >= min_ref_count),
                                         (rep_df['iHH'] - curr_mean) / curr_sd,
                                         np.nan)
        rep_df = rep_df[rep_df['time_label'].isin(TIMES_TO_KEEP)]
        n_before += len(rep_df)
        rep_df = rep_df.dropna(subset=['adj_iHH'])
        adj_frames.append(rep_df[['time_label', 'rep', 'site', 'adj_iHH']])

    if len(adj_frames) == 0:
        return pd.DataFrame(columns=OUT_COLS), dict(origins=origins, depth=depth, rows_total=0, rows_nan_original_rule=0, rows_nan_new_rule=0)

    adj_df = pd.concat(adj_frames, ignore_index=True)
    print(f'origins {origins} depth {depth}: kept {len(adj_df)} of {n_before} '
          f'D0/W4/W8 rows after dropping standardization bins with sd=0 or <{MIN_REF_COUNT} Pre sites '
          f'({n_before - len(adj_df)} dropped)')

    rows = []
    for (time_label, rep), group in adj_df.groupby(['time_label', 'rep']):
        means, _, _ = binned_statistic(group['site'], group['adj_iHH'],
                                       statistic='mean', bins=SITE_EDGES)
        counts, _, _ = binned_statistic(group['site'], group['adj_iHH'],
                                        statistic='count', bins=SITE_EDGES)
        for bin_mid, mean, count in zip(BIN_MIDS, means, counts):
            rows.append({'origins': origins, 'depth': depth, 'time_label': time_label,
                         'rep': rep, 'bin_mid': bin_mid, 'mean': mean, 'count': count})

    return pd.DataFrame(rows, columns=OUT_COLS), dict(origins=origins, depth=depth, rows_total=n_before, rows_nan_original_rule=n_old_nan, rows_nan_new_rule=n_before - len(adj_df))



binned_frames = []
stat_rows = []
for curr_origins in origins_list:
    for curr_depth in depth_list:
        b, st = standardize_and_bin(ihh_file.format(num_origins=curr_origins, depth=curr_depth))
        binned_frames.append(b)
        stat_rows.append(st)
binned_df = pd.concat(binned_frames, ignore_index=True)
stat_df = pd.DataFrame(stat_rows)
stat_df['rows_regained_vs_original'] = stat_df['rows_nan_original_rule'] - stat_df['rows_nan_new_rule']
stat_df.to_csv(OUT_DIR + 'dropped_rows.csv', index=False)
print('TOTAL rows', stat_df['rows_total'].sum(), 'NaN original rule', stat_df['rows_nan_original_rule'].sum(),
      'NaN new rule', stat_df['rows_nan_new_rule'].sum())

###############################################################################
# Plot (from plot_ihh_grid.py)
###############################################################################
fontsize = 8
params = {'figure.figsize': (18 / 2.54, 22 / 2.54), 'axes.labelsize': fontsize,
          'axes.titlesize': fontsize, 'legend.fontsize': fontsize,
          'xtick.labelsize': fontsize, 'ytick.labelsize': fontsize,
          'legend.title_fontsize': fontsize, 'font.family': 'sans-serif',
          'font.sans-serif': 'Arial'}
linewidth = 0.5
MEAN_LINEWIDTH = 1.0
rcParams.update(params)

GENOME_MAX = 2500
YLIM = (-3, 30)
TIME_ORDER = ['D0', 'W4']  # Week 8 omitted from this figure
TIME_NAMES = {'D0': 'Day 0', 'W4': 'Week 4', 'W8': 'Week 8'}
# 3-color viridis as in the other simulated iHH figures (D0 purple, W4 teal)
PALETTE = dict(zip(['D0', 'W4', 'W8'], sns.color_palette('viridis', n_colors=3)))

fig, axes = plt.subplots(len(origins_list), len(depth_list), sharex=True,
                         sharey=True, squeeze=False)

for row, curr_origins in enumerate(origins_list):
    for col, curr_depth in enumerate(depth_list):
        ax = axes[row, col]
        panel_df = binned_df[(binned_df['origins'] == curr_origins) &
                             (binned_df['depth'] == curr_depth)]

        for time_label in TIME_ORDER:
            time_df = panel_df[panel_df['time_label'] == time_label]
            if time_df.empty:
                continue
            stats = time_df.groupby('bin_mid')['mean'].agg(['mean', 'std', 'min', 'max']).reset_index()
            color = PALETTE[time_label]
            ax.fill_between(stats['bin_mid'], stats['min'], stats['max'],
                            color=color, alpha=0.15, linewidth=0)
            ax.fill_between(stats['bin_mid'], stats['mean'] - stats['std'],
                            stats['mean'] + stats['std'],
                            color=color, alpha=0.35, linewidth=0)
            ax.plot(stats['bin_mid'], stats['mean'], color=color,
                    linewidth=MEAN_LINEWIDTH, label=TIME_NAMES[time_label])

        ax.axhline(0, color='black', linestyle='dashed', linewidth=linewidth, zorder=0)
        ax.set_xlim(0, GENOME_MAX)
        ax.set_ylim(*YLIM)
        ax.set_xticks([0, 1000, 2000])
        ax.set_yticks([0, 10, 20, 30])

        if row == 0:
            ax.set_title(f'{curr_depth} sequences')
        if col == 0:
            ax.set_ylabel(f'{curr_origins}\nbackground' if curr_origins == 1
                          else f'{curr_origins}\nbackgrounds')
        else:
            ax.tick_params(axis='y', left=False)

handles, labels = axes[0, 0].get_legend_handles_labels()
if not handles:
    for ax in axes.flat:
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            break
fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.995),
           frameon=False, ncol=len(TIME_ORDER))
fig.supxlabel('HXB2 nucleotide position', fontsize=fontsize)
fig.supylabel('Standardized iHH', fontsize=fontsize)
plt.subplots_adjust(top=0.94, bottom=0.07, left=0.13, right=0.98, wspace=0.08,
                    hspace=0.15)
plt.savefig(OUT_DIR + 'sim_ihh_downsample_supp.png', dpi=400)
plt.savefig(OUT_DIR + 'sim_ihh_downsample_supp.pdf')
plt.close()
