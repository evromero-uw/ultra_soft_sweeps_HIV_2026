import os
import sys
sys.path.append('../../../bin/')
sys.path.append('../../../metadata/10-1074/')

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib import rcParams
from scipy.stats import binned_statistic

from par_data_class import Pardata

# Size-matched null version of the in vivo iHH grid: one panel per participant
# plus a summary panel. Instead of timepoints, two disjoint random partitions
# were drawn from each participant's pooled sequences. Partition A matches the
# number of Day 0 sequences and is the reference (plays the role of Day 0).
# Partition B matches the number of sequences at the first post-nadir timepoint
# and is the comparison. One figure is made per replicate.

###############################################################################
# Plotting style
###############################################################################

params = {'figure.figsize': (7, 3), 'axes.labelsize': 6, 'axes.titlesize':6,
          'legend.fontsize': 6, 'xtick.labelsize': 6, 'ytick.labelsize': 6,
          'legend.title_fontsize': 6, 'font.family': 'sans-serif',
          'font.sans-serif': 'Arial'}
fontsize = 6
linewidth = 0.5

#Commented out slide size parameters for now, but keeping them in case we want to use them later
# params = {'figure.figsize': (14, 6), 'axes.labelsize': 14, 'axes.titlesize': 14,
#           'legend.fontsize': 14, 'xtick.labelsize': 14, 'ytick.labelsize': 14,
#           'legend.title_fontsize': 14, 'font.family': 'sans-serif',
#           'font.sans-serif': 'Arial'}
# linewidth = 1
# fontsize = 14
rcParams.update(params)
###############################################################################
# Paths
###############################################################################
null_inDir = '../../../results/revision_figures_11-05/11-08-2026_ehh_null_matched/'
sequence_path = '../../../data/clyde_westfall_2024_final/10-1074/'
out_dir = '../../../results/revision_figures_11-05/11-08-2026_plot_ehh_null_matched/'
os.makedirs(out_dir, exist_ok=True)

###############################################################################
# Analysis parameters
###############################################################################
PAR_LIST = ['1HB3', '1HC2', '1HC3', '1HD1', '1HD4K', '1HD5K', '1HD6K',
            '1HD7K', '1HD10K', '1HD11K']
ALLELE_FREQ_THRESH = 0
MULTI_SEG = True
FREQ_BIN = 0.2
BIN_NUMBER = 100

# Which replicates to plot (one figure each)
REPS_TO_PLOT = [0, 1, 2]

GENOME_MAX = 2500
YLIM = (-3, 20)

# Partition A is the reference (like Day 0), partition B is the comparison
PARTITION_LABELS = {'A': 'Day 0-sized (reference)', 'B': 'Post-nadir-sized'}
PARTITION_COLOR = {'A': 'black', 'B': 'lightseagreen'}


###############################################################################
# Helpers
###############################################################################
def standardize_ihh(iHH_df):
    """Standardize iHH against the partition-A distribution within SNP-frequency bins.

    For each frequency bin (FREQ_BIN-wide over [0, 1]) we compute the partition-A
    mean and std of iHH, then z-score every row by the bin it falls into.
    Expects data from a single replicate. Returns the df with an added
    'adj_iHH' column.
    """
    iHH_df = iHH_df.copy()
    iHH_df_ref = iHH_df[iHH_df['partition'] == 'A']
    bins = np.arange(0, 1.05, FREQ_BIN)

    binned_means, bin_edges, binnumber = binned_statistic(
        iHH_df_ref['snp_freq'], iHH_df_ref['iHH'],
        statistic='mean', bins=bins)

    binned_sds, bin_edges, binnumber = binned_statistic(
        iHH_df_ref['snp_freq'], iHH_df_ref['iHH'],
        statistic='std', bins=bins)

    # Index of the last bin edge strictly below each frequency
    bin_ind = np.searchsorted(bin_edges, iHH_df['snp_freq'].values, side='left') - 1
    bin_ind = np.clip(bin_ind, 0, len(binned_means) - 1)

    curr_mean = binned_means[bin_ind]
    curr_sd = binned_sds[bin_ind]
    adj = (iHH_df['iHH'].values - curr_mean) / np.where(curr_sd > 0, curr_sd, np.nan)
    iHH_df['adj_iHH'] = adj

    return iHH_df


def bin_by_position(df, value_col):
    """Bin value_col by HXB2 position (BIN_NUMBER-bp bins) and return the mean
    with a 95% CI band: (bin_mids, mean, lower_conf, upper_conf).
    """
    bins = np.arange(0, GENOME_MAX, BIN_NUMBER)

    binned_averages_std, bin_edges, binnumber = binned_statistic(
        df['hxb2_coord'], df[value_col], statistic='std', bins=bins)
    binned_averages_count, bin_edges, binnumber = binned_statistic(
        df['hxb2_coord'], df[value_col], statistic='count', bins=bins)
    binned_averages, bin_edges, binnumber = binned_statistic(
        df['hxb2_coord'], df[value_col], statistic='mean', bins=bins)

    bin_mids = bin_edges[:-1] + (bin_edges[1:] - bin_edges[:-1]) / 2
    sem = binned_averages_std / np.sqrt(binned_averages_count)

    lower_conf = binned_averages - 1.96 * sem
    upper_conf = binned_averages + 1.96 * sem

    return bin_mids, binned_averages, lower_conf, upper_conf


def plot_line_with_ci(ax, x, mean, lower, upper, color):
    """Draw a mean line plus a shaded 95% CI band."""
    sns.lineplot(x=x, y=mean, color=color, linewidth=1, ax=ax)
    ax.fill_between(x, lower, upper, alpha=0.2, color=color, linewidth=0.5)


###############################################################################
# Load the null results and sequence data once per participant
###############################################################################
par_null_dfs = {}
par_hxb2_maps = {}
for curr_par in PAR_LIST:
    par_null_dfs[curr_par] = pd.read_csv(null_inDir + curr_par + '_ihh_results.csv')

    inFile = sequence_path + curr_par + '/885_' + curr_par + '_NT_filtered.fasta'
    participant_dat = Pardata(inFile, 'clyde2024', curr_par)
    participant_dat.load_data_3BNC117(ALLELE_FREQ_THRESH, MULTI_SEG)
    par_hxb2_maps[curr_par] = participant_dat.hxb2_nuc_coords_ath


###############################################################################
# Plot one replicate
###############################################################################
def plot_rep(rep):
    fig, ax = plt.subplots(2, 6, sharex=True, sharey=True)
    ax = ax.flatten()

    summary_panel_df = []
    summary_iHH_mean_df = []

    for ax_ind, curr_par in enumerate(PAR_LIST):
        curr_ax = ax[ax_ind]

        iHH_df = par_null_dfs[curr_par]
        iHH_df = iHH_df[iHH_df['replicate'] == rep]

        # Standardize iHH against the partition-A frequency distribution
        iHH_df = standardize_ihh(iHH_df)

        # Filter on frequency and map sites to HXB2 coordinates
        iHH_df = iHH_df[iHH_df['snp_freq'] > ALLELE_FREQ_THRESH].copy()
        iHH_df['hxb2_coord'] = iHH_df['site'].map(par_hxb2_maps[curr_par])

        # Drop rows whose standardized value is NaN (empty partition-A frequency bin)
        pre_len = len(iHH_df)
        iHH_df = iHH_df.dropna(subset=['adj_iHH'])
        post_len = len(iHH_df)
        if pre_len != post_len:
            print(f"Warning: Dropped {pre_len - post_len} of {pre_len} rows with NaN" +
                  "(indicating there were not enough loci in the partition A frequency bin)" +
                  f" when calculating standardized iHH values for {curr_par}" +
                  f" replicate {rep}.")
            print('----------------------------------------------------------------')

        # Bin by genome position and plot a line + CI band per partition
        for curr_partition in ['A', 'B']:
            curr_iHH_df = iHH_df[iHH_df['partition'] == curr_partition]
            if len(curr_iHH_df) == 0:
                continue

            bin_mids, binned_averages, lower_conf, upper_conf = \
                bin_by_position(curr_iHH_df, 'adj_iHH')

            plot_line_with_ci(curr_ax, bin_mids, binned_averages, lower_conf,
                              upper_conf, PARTITION_COLOR[curr_partition])

            # Save the binned means for the summary panel
            temp_df = pd.DataFrame({'hxb2_coord': bin_mids,
                                    'mean_adj_iHH': binned_averages,
                                    'partition': curr_partition})
            temp_df['participant'] = curr_par
            summary_panel_df.append(temp_df)

        curr_ax.set_title(curr_par)
        curr_ax.set_ylim(*YLIM)
        curr_ax.set_xlim(0, GENOME_MAX)
        curr_ax.axhline(0, color='gray', linestyle='--', linewidth=0.5)

        # Make a summary csv showing the mean ihh in each partition
        iHH_mean_df = iHH_df.groupby(['partition'])['adj_iHH'].agg(
            mean='mean', std='std', count='count').reset_index()
        summary_iHH_mean_df.append(iHH_mean_df.assign(participant=curr_par))

    summary_iHH_mean_df = pd.concat(summary_iHH_mean_df)
    summary_iHH_mean_df.to_csv(out_dir + f'null_ihh_matched_summary_rep{rep}.csv', index=False)

    #Show x ticklabels on the rightmost axis of the top row since the axis
    #below it (ax[-1]) is invisible and sharex hides them by default
    ax[5].tick_params(axis='x', labelbottom=True)

    ###########################################################################
    # Summary panel: median across participants for each partition
    ###########################################################################
    summary_panel_df = pd.concat(summary_panel_df)

    curr_ax = ax[len(PAR_LIST)]

    # Group medians across participants at each HXB2 coordinate, with the IQR
    # (25th-75th percentile) drawn as a shaded band
    summary_stats = summary_panel_df.groupby(
        ['hxb2_coord', 'partition'])['mean_adj_iHH'].agg(
            median='median',
            iqr_lower=lambda x: x.quantile(0.25),
            iqr_upper=lambda x: x.quantile(0.75)).reset_index()

    for curr_partition in ['A', 'B']:
        curr_stats = summary_stats[summary_stats['partition'] == curr_partition].sort_values('hxb2_coord')
        curr_ax.plot(curr_stats['hxb2_coord'], curr_stats['median'],
                     color=PARTITION_COLOR[curr_partition], linewidth=1)
        curr_ax.fill_between(curr_stats['hxb2_coord'], curr_stats['iqr_lower'],
                             curr_stats['iqr_upper'], alpha=0.2,
                             color=PARTITION_COLOR[curr_partition], linewidth=0.5)

    curr_ax.set_title('Median')
    curr_ax.set_xlabel('')
    curr_ax.axhline(0, color='gray', linestyle='--', linewidth=0.5)

    # Turn off the unused trailing panel
    ax[len(PAR_LIST) + 1].axis('off')

    # Legend for the summary panel (partition A vs partition B)
    summary_handles = [plt.Line2D([0], [0], color=PARTITION_COLOR[x], linewidth=1)
                       for x in ['A', 'B']]
    curr_ax.legend(summary_handles, [PARTITION_LABELS[x] for x in ['A', 'B']],
                   title='', loc='upper left',
                   frameon=False, bbox_to_anchor=(1.05, 1.05))

    fig.supxlabel('HXB2 nucleotide position', y=0.04, fontsize=fontsize)
    fig.supylabel('Standardized iHH', x=0.05, fontsize=fontsize, ha='center', va='center')
    plt.subplots_adjust(hspace=0.3, top=0.90, bottom=0.15, left=0.1, right=0.83)
    plt.savefig(out_dir + f'null_ihh_matched_grid_rep{rep}.png', dpi=300)
    plt.close()


for curr_rep in REPS_TO_PLOT:
    plot_rep(curr_rep)
