import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from matplotlib import rcParams
from scipy.stats import binned_statistic

# Faceted grid of individual-replicate iHH decay curves: one row per origin
# count, one column per example replicate. Each panel overlays standardized
# iHH decay (vs. HXB2 nucleotide position) for several sampled timepoints.

params = {'figure.figsize': (7, 8.5), 'axes.labelsize': 8, 'axes.titlesize': 8,
          'legend.fontsize': 8, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
          'legend.title_fontsize': 8, 'font.family': 'sans-serif',
          'font.sans-serif': 'Arial'}
rcParams.update(params)
font_size = 8

BIN_NUMBER = 100
FREQ_BIN = 0.2
FREQ_EDGES = np.arange(0, 1.05, FREQ_BIN)
MIN_PRE_SNPS = 5  # min Pre SNPs in a frequency bin to standardize with it
drop_records = []

SIMS_DIR = '../../../data/slim_simulations/04-23-2026_sims/'
OUT_DIR = '../../../results/revision_figures_11-05/12-09-2026_individual_sim_ihh_reps_min5/'
os.makedirs(OUT_DIR, exist_ok=True)

sim_dir_stub = 'origins_{origins}_min_{min_num}_rep_{rep}/origins_{origins}_min_{min_num}_rep_{rep}_ihh_results.csv'

ORIGIN_NUM_LIST = [1, 2, 10, 20, 30, 50, 100]
MIN_ORIGIN_DICT = {1: 1, 2: 2, 10: 5, 20: 10, 30: 20, 50: 40, 100: 80}
REP_EXAMPLES = range(0, 5)

TIME_CONVERT_DICT = {299: 'Pre', 300: 'D0', 303: 'W1', 311: 'W4', 322: 'W8'}
TIMES_TO_KEEP = set(['D0', 'W4', 'W8'])

# Same viridis colors as the other simulation iHH grids (figure_4 etc.)
palette = sns.color_palette('viridis', n_colors=3)
palette_dict = {x: palette[i] for i, x in enumerate(['D0', 'W4', 'W8'])}

fig, ax = plt.subplots(len(ORIGIN_NUM_LIST), len(REP_EXAMPLES),
                        sharex=True, sharey=True)
plt.subplots_adjust(hspace=0.3, wspace=0.1)

for row, curr_num_origins in enumerate(ORIGIN_NUM_LIST):
    for col, curr_rep in enumerate(REP_EXAMPLES):
        curr_ax = ax[row, col]
        ehh_sim_file = SIMS_DIR + sim_dir_stub.format(
            origins=curr_num_origins,
            min_num=MIN_ORIGIN_DICT[curr_num_origins],
            rep=curr_rep)

        ehh_df = pd.read_csv(ehh_sim_file)
        ehh_df['time_label'] = ehh_df['time_label'].map(TIME_CONVERT_DICT)

        # Standardize based on the Pre timepoint's frequency-binned iHH distribution,
        # only using bins with at least MIN_PRE_SNPS Pre SNPs (same rule as the KDE / sim scripts).
        ehh_df_pre = ehh_df[ehh_df['time_label'] == 'Pre']

        binned_means, _, _ = binned_statistic(
            ehh_df_pre['snp_freq'], ehh_df_pre['iHH'], statistic='mean', bins=FREQ_EDGES)
        binned_sds, _, _ = binned_statistic(
            ehh_df_pre['snp_freq'], ehh_df_pre['iHH'], statistic='std', bins=FREQ_EDGES)
        binned_counts, _, _ = binned_statistic(
            ehh_df_pre['snp_freq'], ehh_df_pre['iHH'], statistic='count', bins=FREQ_EDGES)

        raw_sds = binned_sds.copy()
        sparse = binned_counts < MIN_PRE_SNPS
        binned_means = np.where(sparse, np.nan, binned_means)
        binned_sds = np.where(sparse, np.nan, binned_sds)

        ehh_df = ehh_df[ehh_df['time_label'].isin(TIMES_TO_KEEP)].copy()

        bin_idx = np.clip(np.searchsorted(FREQ_EDGES, ehh_df['snp_freq'].to_numpy(),
                                          side='left') - 1, 0, len(binned_means) - 1)
        curr_mean = binned_means[bin_idx]
        curr_sd = binned_sds[bin_idx]
        n_nan_no_cutoff = int((~(raw_sds[bin_idx] > 0)).sum())  # rows the original would also have dropped
        # NaN if the sd is 0/NaN (empty or sparse frequency bin)
        with np.errstate(invalid='ignore', divide='ignore'):
            ehh_df['adj_iHH'] = np.where(curr_sd > 0, (ehh_df['iHH'] - curr_mean) / curr_sd, np.nan)

        pre_len = len(ehh_df)
        ehh_df = ehh_df.dropna(subset=['adj_iHH'])
        post_len = len(ehh_df)
        drop_records.append([curr_num_origins, curr_rep, pre_len, n_nan_no_cutoff, pre_len - post_len - n_nan_no_cutoff, int(sparse.sum())])
        if pre_len != post_len:
            print(f"Warning: Dropped {pre_len - post_len} of {pre_len} rows with NaN" +
                  "(indicating there were not enough loci in the day 0 frequency bin)" +
                  f" when calculating standardized iHH values for origins {curr_num_origins}, rep {curr_rep}.")
            print('----------------------------------------------------------------')

        for time_label in ehh_df['time_label'].unique():
            subset_df = ehh_df[ehh_df['time_label'] == time_label]

            binned_averages, bin_edges, binnumber = binned_statistic(
                subset_df['site'], subset_df['adj_iHH'],
                statistic='mean', bins=np.arange(0, 2500, BIN_NUMBER))
            bin_mids = bin_edges[:-1] + (bin_edges[1:] - bin_edges[:-1]) / 2
            curr_ax.plot(bin_mids, binned_averages, color=palette_dict[time_label],
                         linewidth=1, label=time_label)

            binned_averages_std, bin_edges, binnumber = binned_statistic(
                subset_df['site'], subset_df['adj_iHH'],
                statistic='std', bins=np.arange(0, 2500, BIN_NUMBER))
            binned_averages_count, bin_edges, binnumber = binned_statistic(
                subset_df['site'], subset_df['adj_iHH'],
                statistic='count', bins=np.arange(0, 2500, BIN_NUMBER))
            binned_averages_std = binned_averages_std / np.sqrt(binned_averages_count)

            lower_conf = binned_averages - 1.96 * binned_averages_std
            upper_conf = binned_averages + 1.96 * binned_averages_std

            curr_ax.fill_between(bin_mids, lower_conf, upper_conf, alpha=0.2,
                                 color=palette_dict[time_label], linewidth=0.5)

        if col == 0:
            origin_label = f'{curr_num_origins} background' if curr_num_origins == 1 else f'{curr_num_origins} backgrounds'
            curr_ax.set_ylabel(f'{origin_label}\nStandardized iHH')

        if row == 0:
            curr_ax.set_title(f'Replicate {curr_rep + 1}')

    last_ax = ax[3, len(REP_EXAMPLES) - 1]
    handles, labels = last_ax.get_legend_handles_labels()
    last_ax.legend(handles, labels, bbox_to_anchor=(1.05, 1), title='Timepoint', frameon=True, fontsize=font_size, title_fontsize=font_size)

fig.supxlabel('HXB2 nucleotide position', fontsize = font_size)
plt.tight_layout()

pd.DataFrame(drop_records, columns=['origins', 'rep', 'rows_total', 'rows_nan_without_cutoff', 'rows_dropped_by_cutoff', 'sparse_bins']).to_csv(OUT_DIR + 'dropped_rows_by_rep.csv', index=False)
out_path = OUT_DIR + 'individual_sim_ihh_reps.png'
fig.savefig(out_path, dpi=300)
plt.close()
print('Saved figure to', out_path)
