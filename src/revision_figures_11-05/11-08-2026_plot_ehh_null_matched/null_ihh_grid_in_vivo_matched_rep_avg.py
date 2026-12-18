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
# and is the comparison. This script averages the binned standardized iHH lines
# across all replicates (band = +/- 1 SD across replicates) in a single figure.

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
inVivo_inDir = '../../../results/paper_draft_04-13/02-19-2026_EHH_10-1074/'
comp_time_file = '../../../results/upstream/closest_post_nadir/closest_post_nadir_timepoints.csv'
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
REPS_TO_PLOT = list(range(10))

GENOME_MAX = 2500
YLIM = (-3, 20)

# Partition A is the reference (like Day 0), partition B is the comparison
PARTITION_LABELS = {'A': 'Day 0-sized (reference)', 'B': 'Post-nadir-sized'}
PARTITION_COLOR = {'A': 'black', 'B': 'lightseagreen'}

# Real in vivo data overlay (Day 0 and closest post-nadir timepoint)
IN_VIVO_COLOR = {'Day 0': 'firebrick', 'Post-nadir': 'darkorange'}
LINE_ALPHA = 0.6  # transparency of the lines themselves (bands are separate)
IN_VIVO_LABELS = {'Day 0': 'In vivo Day 0', 'Post-nadir': 'In vivo post-nadir'}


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


def standardize_ihh_in_vivo(iHH_df):
    """Standardize in vivo iHH against the Day 0 distribution within SNP-frequency
    bins (same scheme as the null, but the reference is time_label == 'D0')."""
    iHH_df = iHH_df.copy()
    iHH_df_ref = iHH_df[iHH_df['time_label'] == 'D0']
    bins = np.arange(0, 1.05, FREQ_BIN)

    binned_means, bin_edges, _ = binned_statistic(
        iHH_df_ref['snp_freq'], iHH_df_ref['iHH'], statistic='mean', bins=bins)
    binned_sds, bin_edges, _ = binned_statistic(
        iHH_df_ref['snp_freq'], iHH_df_ref['iHH'], statistic='std', bins=bins)

    bin_ind = np.searchsorted(bin_edges, iHH_df['snp_freq'].values, side='left') - 1
    bin_ind = np.clip(bin_ind, 0, len(binned_means) - 1)
    curr_sd = binned_sds[bin_ind]
    iHH_df['adj_iHH'] = (iHH_df['iHH'].values - binned_means[bin_ind]) / \
        np.where(curr_sd > 0, curr_sd, np.nan)
    return iHH_df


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
# Per-replicate binned lines, then average across replicates
###############################################################################
rep_line_dfs = []
for curr_par in PAR_LIST:
    for rep in REPS_TO_PLOT:
        iHH_df = par_null_dfs[curr_par]
        iHH_df = iHH_df[iHH_df['replicate'] == rep]
        iHH_df = standardize_ihh(iHH_df)
        iHH_df = iHH_df[iHH_df['snp_freq'] > ALLELE_FREQ_THRESH].copy()
        iHH_df['hxb2_coord'] = iHH_df['site'].map(par_hxb2_maps[curr_par])
        iHH_df = iHH_df.dropna(subset=['adj_iHH'])

        for curr_partition in ['A', 'B']:
            curr_df = iHH_df[iHH_df['partition'] == curr_partition]
            if len(curr_df) == 0:
                continue
            bin_mids, means, _, _ = bin_by_position(curr_df, 'adj_iHH')
            rep_line_dfs.append(pd.DataFrame({
                'hxb2_coord': bin_mids, 'mean_adj_iHH': means,
                'partition': curr_partition, 'participant': curr_par,
                'replicate': rep}))

rep_line_df = pd.concat(rep_line_dfs)

# Mean and SD across replicates at each bin (NaN bins are skipped per replicate)
across_rep = rep_line_df.groupby(['participant', 'partition', 'hxb2_coord'])[
    'mean_adj_iHH'].agg(mean='mean', sd='std', n_reps='count').reset_index()
across_rep.to_csv(out_dir + 'null_ihh_matched_rep_averaged_lines.csv', index=False)

###############################################################################
# Real in vivo lines: Day 0 and each participant's closest post-nadir timepoint
###############################################################################
comp_time_df = pd.read_csv(comp_time_file)
nadir_week = {p: 'W' + str(int(w)) for p, w in
              zip(comp_time_df['participant'], comp_time_df['closest_post_nadir'])}

in_vivo_dfs = []
for curr_par in PAR_LIST:
    iHH_df = pd.read_csv(inVivo_inDir + curr_par + '_ihh_results.csv')
    iHH_df = standardize_ihh_in_vivo(iHH_df)
    iHH_df = iHH_df[iHH_df['time_label'].isin(['D0', nadir_week[curr_par]])]
    iHH_df = iHH_df[iHH_df['snp_freq'] > ALLELE_FREQ_THRESH].copy()
    iHH_df['hxb2_coord'] = iHH_df['site'].map(par_hxb2_maps[curr_par])
    iHH_df = iHH_df.dropna(subset=['adj_iHH', 'hxb2_coord'])

    for curr_time in iHH_df['time_label'].unique():
        curr_df = iHH_df[iHH_df['time_label'] == curr_time]
        bin_mids, means, _, _ = bin_by_position(curr_df, 'adj_iHH')
        in_vivo_dfs.append(pd.DataFrame({
            'hxb2_coord': bin_mids, 'mean_adj_iHH': means,
            'summary_time': 'Day 0' if curr_time == 'D0' else 'Post-nadir',
            'time_label': curr_time, 'participant': curr_par}))

in_vivo_df = pd.concat(in_vivo_dfs)
in_vivo_df.to_csv(out_dir + 'in_vivo_ihh_binned_lines.csv', index=False)


###############################################################################
# Plot (one figure without and one with the in vivo overlay)
###############################################################################
def make_figure(include_in_vivo, outfile):
    fig, ax = plt.subplots(2, 6, sharex=True, sharey=True)
    ax = ax.flatten()

    for ax_ind, curr_par in enumerate(PAR_LIST):
        curr_ax = ax[ax_ind]
        for curr_partition in ['A', 'B']:
            d = across_rep[(across_rep['participant'] == curr_par) &
                           (across_rep['partition'] == curr_partition)].sort_values('hxb2_coord')
            curr_ax.plot(d['hxb2_coord'], d['mean'], color=PARTITION_COLOR[curr_partition], linewidth=1, alpha=LINE_ALPHA)
            curr_ax.fill_between(d['hxb2_coord'], d['mean'] - d['sd'], d['mean'] + d['sd'],
                                 alpha=0.2, color=PARTITION_COLOR[curr_partition], linewidth=0.5)
        if include_in_vivo:
            for curr_time in ['Day 0', 'Post-nadir']:
                d = in_vivo_df[(in_vivo_df['participant'] == curr_par) &
                               (in_vivo_df['summary_time'] == curr_time)].sort_values('hxb2_coord')
                curr_ax.plot(d['hxb2_coord'], d['mean_adj_iHH'],
                             color=IN_VIVO_COLOR[curr_time], linewidth=1.25, alpha=LINE_ALPHA)
        curr_ax.set_title(curr_par)
        curr_ax.set_ylim(*YLIM)
        curr_ax.set_xlim(0, GENOME_MAX)
        curr_ax.axhline(0, color='gray', linestyle='--', linewidth=0.5)

    ax[5].tick_params(axis='x', labelbottom=True)

    # Summary panel: median across participants of the lines, IQR band
    curr_ax = ax[len(PAR_LIST)]
    summary_stats = across_rep.groupby(['hxb2_coord', 'partition'])['mean'].agg(
        median='median',
        iqr_lower=lambda x: x.quantile(0.25),
        iqr_upper=lambda x: x.quantile(0.75)).reset_index()
    for curr_partition in ['A', 'B']:
        s = summary_stats[summary_stats['partition'] == curr_partition].sort_values('hxb2_coord')
        curr_ax.plot(s['hxb2_coord'], s['median'], color=PARTITION_COLOR[curr_partition], linewidth=1, alpha=LINE_ALPHA)
        curr_ax.fill_between(s['hxb2_coord'], s['iqr_lower'], s['iqr_upper'], alpha=0.2,
                             color=PARTITION_COLOR[curr_partition], linewidth=0.5)
    handles = [plt.Line2D([0], [0], color=PARTITION_COLOR[x], linewidth=1, alpha=LINE_ALPHA) for x in ['A', 'B']]
    labels = [PARTITION_LABELS[x] + ' null' for x in ['A', 'B']]

    if include_in_vivo:
        in_vivo_stats = in_vivo_df.groupby(['hxb2_coord', 'summary_time'])['mean_adj_iHH'].agg(
            median='median',
            iqr_lower=lambda x: x.quantile(0.25),
            iqr_upper=lambda x: x.quantile(0.75)).reset_index()
        for curr_time in ['Day 0', 'Post-nadir']:
            s = in_vivo_stats[in_vivo_stats['summary_time'] == curr_time].sort_values('hxb2_coord')
            curr_ax.plot(s['hxb2_coord'], s['median'], color=IN_VIVO_COLOR[curr_time], linewidth=1.25, alpha=LINE_ALPHA)
            curr_ax.fill_between(s['hxb2_coord'], s['iqr_lower'], s['iqr_upper'], alpha=0.2,
                                 color=IN_VIVO_COLOR[curr_time], linewidth=0.5)
        handles += [plt.Line2D([0], [0], color=IN_VIVO_COLOR[x], linewidth=1.25, alpha=LINE_ALPHA)
                    for x in ['Day 0', 'Post-nadir']]
        labels += [IN_VIVO_LABELS[x] for x in ['Day 0', 'Post-nadir']]

    curr_ax.set_title('Median')
    curr_ax.axhline(0, color='gray', linestyle='--', linewidth=0.5)
    ax[len(PAR_LIST) + 1].axis('off')
    curr_ax.legend(handles, labels, title='', loc='upper left', frameon=False,
                   bbox_to_anchor=(1.05, 1.05))

    fig.supxlabel('HXB2 nucleotide position', y=0.04, fontsize=fontsize)
    fig.supylabel('Standardized iHH', x=0.05, fontsize=fontsize, ha='center', va='center')
    plt.subplots_adjust(hspace=0.3, top=0.90, bottom=0.15, left=0.1, right=0.80)
    plt.savefig(out_dir + outfile, dpi=300)
    plt.close()


make_figure(False, 'null_ihh_matched_grid_rep_averaged.png')
make_figure(True, 'null_ihh_matched_grid_rep_averaged_with_in_vivo.png')
