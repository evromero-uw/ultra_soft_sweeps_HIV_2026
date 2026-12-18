import os
import sys
sys.path.append('../../../../bin/')
sys.path.append('../../../../metadata/10-1074/')
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.gridspec import GridSpec
from scipy.stats import binned_statistic

import dataset_metadata
import data_util as du
import diversity_stats as div
from par_data_class import Pardata

# Makes the three panel sim matching supplement figure:
#   A: average pairwise hamming distance, simulations through time (left) and
#      the in vivo day 0 data (right)
#   B: site frequency spectrum at day 0 / the sampled simulation generation
#   C: linkage disequilibrium (D') vs distance between loci
# The simulation and linkage summaries are cached by process_matching.py,
# calc_d_prime.py and linkage_matching.py. The in vivo diversity and site
# frequency spectrum are recomputed here from the raw sequences.

params = {'axes.labelsize': 6, 'axes.titlesize': 6,
          'legend.fontsize': 6, 'xtick.labelsize': 6, 'ytick.labelsize': 6,
          'legend.title_fontsize': 6, 'font.family': 'sans-serif',
          'font.sans-serif': 'Arial'}
rcParams.update(params)
linewidth = 0.5
fontsize = 6
letter_size = 10

# Days per generation in the simulations, used to convert generations to years
GEN_TIME_DAYS = 2.5
# Generation of the simulations used for panels B and C
SAMPLE_TIME = 300
# Allele frequency filter, and whether to use all segregating alleles, for the
# in vivo diversity and site frequency spectrum
ALLELE_FREQ_THRESH = 0
MULTI_SEG = True
# Number of distance bins and bootstraps for the linkage summary
NUM_BINS = 5
NUM_BOOTSTRAPS = 1000

in_vivo_dir = '../../../../data/clyde_westfall_2024_final/10-1074/'
res_dir = '../../../../results/paper_draft_04-13/supp_figs/sim_matching/'
hxb2_res_pos = dataset_metadata.RESISTANCE_POS_NT_HXB2

PAR_LIST = ['1HB3', '1HC2', '1HC3', '1HD1', '1HD4K', '1HD5K', '1HD6K', '1HD7K',
            '1HD10K', '1HD11K']
par_palette = {'1HB3': '#A6CEE3', '1HC2': '#1F78B4', '1HC3': '#B2DF8A',
               '1HD1': '#33A02C', '1HD4K': '#FB9A99', '1HD5K': '#E31A1C',
               '1HD6K': '#FDBF6F', '1HD7K': '#FF7F00', '1HD9K': '#CAB2D6',
               '1HD10K': '#6A3D9A', '1HD11K': '#B15928'}

###############################################################################
# Load the cached simulation data
###############################################################################
sim_diversity_df = pd.read_csv(res_dir + 'sim_diversity.csv')
sim_diversity_df['year'] = sim_diversity_df['timepoint'] / (365 / GEN_TIME_DAYS)
sim_minor_allele_freqs = pd.read_csv(res_dir + 'sim_site_freqs.csv')
sim_linkage_df = pd.read_csv(res_dir + 'sim_matching_linkage.csv')
inv_linkage_df = pd.read_csv(res_dir + 'linkage_info_rare_alleles.csv')

###############################################################################
# In vivo diversity and site frequency spectrum (day 0)
###############################################################################
in_vivo_diversity_df = []
in_vivo_sfs_df = []
for curr_par in PAR_LIST:
    in_file = in_vivo_dir + curr_par + '/885_' + curr_par + '_NT_filtered.fasta'
    participant_dat = Pardata(in_file, 'clyde2024', curr_par)
    participant_dat.load_data_10_1074(hxb2_res_pos, ALLELE_FREQ_THRESH, MULTI_SEG)

    # Only the day 0 sequences
    seq_info_df = participant_dat.seq_info_df.copy()
    seq_arr = participant_dat.seq_arr.copy()
    seq_arr, seq_info_df = du.filter_timepoints(seq_arr, seq_info_df, set(['D0']))

    # Drop alignment columns that are mostly gaps
    gap_col_set = du.make_gap_col_set(seq_arr, gap_thresh=0.5)
    seq_arr = np.delete(seq_arr, list(gap_col_set), axis=1)

    # filter_timepoints keeps the HXB2 reference row, which must not be
    # included in the pairwise distances
    curr_pi = div.calc_ave_pairwise_hamming(
        seq_arr, seq_info_df[seq_info_df['time_label'] != 'HXB2'])
    in_vivo_diversity_df.append([curr_par, curr_pi])

    # The first sequence is HXB2
    seg_sites_dict = du.get_seg_sites(seq_arr[1:, ], set(), ALLELE_FREQ_THRESH, MULTI_SEG)
    site_spectrum_df = []
    for site, freqs in seg_sites_dict.items():
        # Remove the highest frequency allele
        freqs = sorted(freqs, key=lambda x: x[1], reverse=True)[1:]
        site_spectrum_df.extend([[site, allele, freq] for allele, freq in freqs])
    site_spectrum_df = pd.DataFrame(site_spectrum_df,
                                    columns=['site', 'allele', 'minor_allele_freq'])
    site_spectrum_df['participant'] = curr_par
    in_vivo_sfs_df.append(site_spectrum_df)
in_vivo_sfs_df = pd.concat(in_vivo_sfs_df, ignore_index=True)
in_vivo_diversity_df = pd.DataFrame(in_vivo_diversity_df,
                                    columns=['participant', 'avg_hamming_dist'])

in_vivo_mean = in_vivo_diversity_df['avg_hamming_dist'].mean()
sim_gen_avg = sim_diversity_df.groupby('timepoint')['avg_hamming_dist'].mean().reset_index()
best_gen = sim_gen_avg.loc[(sim_gen_avg['avg_hamming_dist'] - in_vivo_mean).abs().idxmin()]
print(f'Mean in vivo day 0 diversity: {in_vivo_mean:.4f}')
print(f'Simulation generation with mean diversity closest to in vivo: '
      f'{best_gen["timepoint"]} ({best_gen["timepoint"] / (365 / GEN_TIME_DAYS):.2f} years)')

###############################################################################
# Summarize the site frequency spectra
###############################################################################
sfs_bins = np.arange(0, 0.6, 0.1)

# Simulations: the proportion in each bin for each rep, then mean and 95% interval
rep_err_df = []
for name, rep_group in sim_minor_allele_freqs.groupby('rep'):
    bin_counts, bin_edges, _ = binned_statistic(
        rep_group['minor_allele_freq'], [], statistic='count', bins=sfs_bins)
    rep_group_df = pd.DataFrame({'rep': name, 'bin_center': bin_edges[:-1],
                                 'bin_count': bin_counts})
    rep_group_df['bin_prop'] = rep_group_df['bin_count'] / rep_group_df['bin_count'].sum()
    rep_err_df.append(rep_group_df)
rep_err_df = pd.concat(rep_err_df, ignore_index=True)

sim_bin_summary_df = []
for name, bin_group in rep_err_df.groupby('bin_center'):
    sim_bin_summary_df.append([name, bin_group['bin_prop'].mean(),
                               np.percentile(bin_group['bin_prop'], 2.5),
                               np.percentile(bin_group['bin_prop'], 97.5)])
sim_bin_summary_df = pd.DataFrame(sim_bin_summary_df,
                                  columns=['bin_center', 'mean_prop', 'lower_ci', 'upper_ci'])

# In vivo: the proportion in each bin for each participant
normalized_in_vivo_sfs_df = []
for name, par_group in in_vivo_sfs_df.groupby('participant'):
    bin_counts, bin_edges, _ = binned_statistic(
        par_group['minor_allele_freq'], [], statistic='count', bins=sfs_bins)
    par_group_df = pd.DataFrame({'participant': name, 'bin_center': bin_edges[:-1],
                                 'bin_prop': bin_counts})
    par_group_df['bin_prop'] = par_group_df['bin_prop'] / par_group_df['bin_prop'].sum()
    normalized_in_vivo_sfs_df.append(par_group_df)
normalized_in_vivo_sfs_df = pd.concat(normalized_in_vivo_sfs_df, ignore_index=True)

###############################################################################
# Make the figure
###############################################################################
fig = plt.figure(figsize=(7.1, 2))
outer = GridSpec(1, 3, figure=fig, width_ratios=[2.5, 2.43, 2.15],
                 left=0.075, right=0.99, bottom=0.2, top=0.86, wspace=0.3)
inner_a = outer[0].subgridspec(1, 2, wspace=0.35)
ax_sim = fig.add_subplot(inner_a[0])
ax_inv = fig.add_subplot(inner_a[1], sharey=ax_sim)
ax_sfs = fig.add_subplot(outer[1])
ax_ld = fig.add_subplot(outer[2])

# ---- Panel A: diversity ----
for rep, rep_data in sim_diversity_df.groupby('rep'):
    ax_sim.plot(rep_data['year'], rep_data['avg_hamming_dist'], color='black',
                alpha=0.1, linewidth=linewidth)
ax_sim.set_xlabel('Timepoint (years)', labelpad=0.6)
ax_sim.set_ylabel('Average pairwise hamming distance', labelpad=2)
ax_sim.set_title('SLiM Simulations', pad=4)
ax_sim.set_xlim(0, 3.5)
ax_sim.set_xticks([0, 1, 2, 3])

sns.boxplot(data=in_vivo_diversity_df, y='avg_hamming_dist', ax=ax_inv, fill=False,
            color='black', linewidth=linewidth)
sns.stripplot(data=in_vivo_diversity_df, y='avg_hamming_dist', ax=ax_inv,
              hue='participant', palette=par_palette, size=3, edgecolor='none',
              jitter=0.3, legend=False)
ax_inv.set_xlabel('In vivo (trial day 0)', labelpad=0.6)
ax_inv.set_ylabel('')
ax_inv.set_title('Caskey et al., 2017', pad=4)
ax_inv.tick_params(labelleft=False)

# ---- Panel B: site frequency spectrum ----
ax_sfs.bar(sim_bin_summary_df['bin_center'] - 0.005, sim_bin_summary_df['mean_prop'],
           width=0.005,
           yerr=[sim_bin_summary_df['mean_prop'] - sim_bin_summary_df['lower_ci'],
                 sim_bin_summary_df['upper_ci'] - sim_bin_summary_df['mean_prop']],
           label='SLiM simulations', color='black', capsize=2, alpha=0.5,
           error_kw={'elinewidth': 0.5})
for i, par in enumerate(normalized_in_vivo_sfs_df['participant'].unique()):
    par_data = normalized_in_vivo_sfs_df[normalized_in_vivo_sfs_df['participant'] == par]
    ax_sfs.bar(par_data['bin_center'] + 0.005 * i, par_data['bin_prop'],
               color=par_palette[par], alpha=1, width=0.005, label=par)
ax_sfs.legend(bbox_to_anchor=(1, 1), loc='upper right', ncol=2, columnspacing=0.5)
ax_sfs.set_xlabel('Allele frequency', labelpad=0.6)
ax_sfs.set_ylabel('Proportion of segregating sites', labelpad=2)

# ---- Panel C: linkage disequilibrium ----
def summarize_linkage(group, dist_col):
    """Bin D' by distance and bootstrap a 95% interval on each bin."""
    group = group.dropna(subset=['d_prime'])
    binned_rat, bin_edges, _ = binned_statistic(
        group[dist_col].to_numpy(), group['d_prime'].to_numpy(), bins=NUM_BINS)
    midpoints = [(bin_edges[i] + bin_edges[i + 1]) / 2 for i in range(len(bin_edges) - 1)]
    bootstrap_df = []
    for _ in range(NUM_BOOTSTRAPS):
        sample = group.sample(frac=1, replace=True)
        binned_stat = binned_statistic(sample[dist_col].to_numpy(),
                                       sample['d_prime'].to_numpy(), bins=NUM_BINS)
        bootstrap_df.append(pd.DataFrame({'dist': midpoints, 'd_prime': binned_stat[0]}))
    bootstrap_df = pd.concat(bootstrap_df, ignore_index=True)
    conf = bootstrap_df.groupby('dist').quantile([0.025, 0.975]).unstack()
    conf.columns = conf.columns.droplevel()
    return midpoints, binned_rat, conf[0.025], conf[0.975]

# Simulations at the sampled generation
sim_group = sim_linkage_df[sim_linkage_df['timepoint'] == SAMPLE_TIME]
mid, mean_dp, lower, upper = summarize_linkage(sim_group, 'distance')
ax_ld.plot(mid, mean_dp, color='gray', linewidth=1.5 * linewidth, linestyle='dashed',
           label='SLiM simulations')
ax_ld.fill_between(mid, lower, upper, alpha=0.2, color='gray')

# In vivo day 0, one curve per participant
inv_day0 = inv_linkage_df[inv_linkage_df['time_label_int'] == 0]
for curr_par, group in inv_day0.groupby('participant'):
    mid, mean_dp, lower, upper = summarize_linkage(group, 'Distance')
    ax_ld.plot(mid, mean_dp, label=curr_par, color=par_palette[curr_par],
               linewidth=linewidth)
    ax_ld.fill_between(mid, lower, upper, alpha=0.2, color=par_palette[curr_par])
ax_ld.set_xlabel('Distance between loci (nt)', labelpad=0.6)
ax_ld.set_ylabel("Linkage disequilibrium (D')", labelpad=2)

# ---- Panel letters ----
# Placed in figure coordinates, just left of and above each panel's axes
fig.canvas.draw()
for ax, letter in [(ax_sim, 'A'), (ax_sfs, 'B'), (ax_ld, 'C')]:
    pos = ax.get_position()
    fig.text(pos.x0 - 0.055, 0.985, letter, fontsize=letter_size,
             fontweight='bold', va='top', ha='left')

plt.savefig(res_dir + 'sim_matching_figure.png', dpi=300)
plt.close()
