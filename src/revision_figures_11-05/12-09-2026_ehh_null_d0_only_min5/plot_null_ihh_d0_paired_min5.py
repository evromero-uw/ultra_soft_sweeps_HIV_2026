import os
import sys
sys.path.append('../../../bin/')
sys.path.append('../../../metadata/10-1074/')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams
from scipy.stats import binned_statistic

from par_data_class import Pardata

# Day 0 split-half null. Each participant's Day 0 sequences were randomly split
# into halves A and B (10 replicates). Half A is the reference for the
# standardization. Each participant gets a pair of panels: LEFT is the mean
# binned standardized iHH over all replicates (band = +/- 1 SD across
# replicates), RIGHT is one randomly chosen single replicate.
# A third line (solid) shows iHH for the full, unsplit Day 0 dataset. It is
# standardized against its own SNP-frequency bins, so it does not depend on the
# replicate and is identical in both panels of a pair.

###############################################################################
# Plotting style
###############################################################################
params = {'figure.figsize': (7, 5), 'axes.labelsize': 6, 'axes.titlesize': 6,
          'legend.fontsize': 6, 'xtick.labelsize': 6, 'ytick.labelsize': 6,
          'legend.title_fontsize': 6, 'font.family': 'sans-serif',
          'font.sans-serif': 'Arial'}
fontsize = 8
rcParams.update(params)

###############################################################################
# Paths
###############################################################################
null_inDir = '../../../results/revision_figures_11-05/11-11-2026_ehh_null_d0_only/'
sequence_path = '../../../data/clyde_westfall_2024_final/10-1074/'
out_dir = '../../../results/revision_figures_11-05/12-09-2026_ehh_null_d0_only_min5/'
os.makedirs(out_dir, exist_ok=True)

###############################################################################
# Analysis parameters
###############################################################################
PAR_LIST = ['1HB3', '1HC2', '1HC3', '1HD1', '1HD4K', '1HD5K', '1HD6K',
            '1HD7K', '1HD9K', '1HD10K', '1HD11K']
ALLELE_FREQ_THRESH = 0
MULTI_SEG = True
FREQ_BIN = 0.2
MIN_REF_SNPS = 5  # min reference SNPs in a frequency bin to standardize with it
BIN_NUMBER = 100
N_REPS = 10
SEED = 1  # picks the single example replicate for each participant

GENOME_MAX = 2500
# YLIM = (-3, 10)


HALF_LABELS = {'A': 'Half A', 'B': 'Half B', 'F': 'Full day 0 dataset'}
HALF_COLOR = {'A': '#0072B2', 'B': '#d95f02', 'F': 'black'}
HALF_LINESTYLE = {'A': '--', 'B': '--', 'F': '-'}
HALF_LINEWIDTH = {'A': 1, 'B': 1, 'F': 1}
# Drawing / legend order: full dataset first so the dashed halves sit on top
LINE_ORDER = ['F', 'A', 'B']
LINE_ALPHA = 1
BAND_ALPHA = {'A': 0.35, 'B': 0.2}  # shading opacity for the +/- 1 SD bands

N_ROWS = 4
PAIRS_PER_ROW = 3
PAIR_GAP = 0.4  # width of the empty column between pairs (panel width = 1)


###############################################################################
# Helpers
###############################################################################
def standardize_ihh(iHH_df, ref_half='A'):
    """Z-score iHH against the ref_half distribution within SNP-frequency bins.
    Expects data from a single replicate (or the full dataset with ref_half='F')."""
    iHH_df = iHH_df.copy()
    iHH_df_ref = iHH_df[iHH_df['half'] == ref_half]
    bins = np.arange(0, 1.05, FREQ_BIN)

    binned_means, bin_edges, _ = binned_statistic(
        iHH_df_ref['snp_freq'], iHH_df_ref['iHH'], statistic='mean', bins=bins)
    binned_sds, bin_edges, _ = binned_statistic(
        iHH_df_ref['snp_freq'], iHH_df_ref['iHH'], statistic='std', bins=bins)
    binned_counts, bin_edges, _ = binned_statistic(
        iHH_df_ref['snp_freq'], iHH_df_ref['iHH'], statistic='count', bins=bins)

    # Only standardize with bins holding at least MIN_REF_SNPS reference SNPs
    sparse = binned_counts < MIN_REF_SNPS
    binned_means = np.where(sparse, np.nan, binned_means)
    binned_sds = np.where(sparse, np.nan, binned_sds)
    iHH_df.attrs['sparse_bins'] = int(sparse.sum())

    bin_ind = np.searchsorted(bin_edges, iHH_df['snp_freq'].values, side='left') - 1
    bin_ind = np.clip(bin_ind, 0, len(binned_means) - 1)
    curr_sd = binned_sds[bin_ind]
    iHH_df['adj_iHH'] = (iHH_df['iHH'].values - binned_means[bin_ind]) / \
        np.where(curr_sd > 0, curr_sd, np.nan)
    return iHH_df


def bin_by_position(df, value_col):
    """Mean of value_col in BIN_NUMBER-bp HXB2 bins: (bin_mids, means)."""
    bins = np.arange(0, GENOME_MAX, BIN_NUMBER)
    means, bin_edges, _ = binned_statistic(
        df['hxb2_coord'], df[value_col], statistic='mean', bins=bins)
    bin_mids = bin_edges[:-1] + (bin_edges[1:] - bin_edges[:-1]) / 2
    return bin_mids, means


def draw_band(ax, d, x_col, center_col, lo_col, hi_col, half):
    d = d.sort_values(x_col)
    ax.plot(d[x_col], d[center_col], color=HALF_COLOR[half], linewidth=1, alpha=LINE_ALPHA,
            linestyle=HALF_LINESTYLE[half])
    ax.fill_between(d[x_col], d[lo_col], d[hi_col], alpha=BAND_ALPHA[half],
                    color=HALF_COLOR[half], linewidth=0.5)


###############################################################################
# Per-replicate binned lines for every participant
###############################################################################
drop_records = []
rep_line_dfs = []
full_line_dfs = []
for curr_par in PAR_LIST:
    inFile = sequence_path + curr_par + '/885_' + curr_par + '_NT_filtered.fasta'
    participant_dat = Pardata(inFile, 'clyde2024', curr_par)
    participant_dat.load_data_3BNC117(ALLELE_FREQ_THRESH, MULTI_SEG)
    hxb2_map = participant_dat.hxb2_nuc_coords_ath

    null_df = pd.read_csv(null_inDir + curr_par + '_ihh_results.csv')
    for rep in range(N_REPS):
        iHH_df = standardize_ihh(null_df[null_df['replicate'] == rep])
        iHH_df = iHH_df[iHH_df['snp_freq'] > ALLELE_FREQ_THRESH].copy()
        iHH_df['hxb2_coord'] = iHH_df['site'].map(hxb2_map)
        n_sparse = iHH_df.attrs.get('sparse_bins', 0)
        n_before = len(iHH_df)
        iHH_df = iHH_df.dropna(subset=['adj_iHH', 'hxb2_coord'])
        drop_records.append([curr_par, rep, n_before - len(iHH_df), n_before, n_sparse])

        for curr_half in ['A', 'B']:
            curr_df = iHH_df[iHH_df['half'] == curr_half]
            if len(curr_df) == 0:
                continue
            bin_mids, means = bin_by_position(curr_df, 'adj_iHH')
            rep_line_dfs.append(pd.DataFrame({
                'hxb2_coord': bin_mids, 'mean_adj_iHH': means, 'half': curr_half,
                'participant': curr_par, 'replicate': rep}))

    # Full (unsplit) D0 dataset, standardized against its own frequency bins
    full_df = pd.read_csv(null_inDir + 'full/' + curr_par + '_full_ihh_results.csv')
    full_df = standardize_ihh(full_df, ref_half='F')
    full_df = full_df[full_df['snp_freq'] > ALLELE_FREQ_THRESH].copy()
    full_df['hxb2_coord'] = full_df['site'].map(hxb2_map)
    n_sparse = full_df.attrs.get('sparse_bins', 0)
    n_before = len(full_df)
    full_df = full_df.dropna(subset=['adj_iHH', 'hxb2_coord'])
    drop_records.append([curr_par, 'full', n_before - len(full_df), n_before, n_sparse])
    bin_mids, means = bin_by_position(full_df, 'adj_iHH')
    full_line_dfs.append(pd.DataFrame({
        'hxb2_coord': bin_mids, 'mean_adj_iHH': means, 'half': 'F',
        'participant': curr_par}))

pd.DataFrame(drop_records, columns=['participant', 'replicate', 'rows_dropped_total', 'rows_total', 'sparse_ref_bins']).to_csv(out_dir + 'dropped_rows.csv', index=False)
full_line_df = pd.concat(full_line_dfs)
full_line_df.to_csv(out_dir + 'null_ihh_d0_only_full_lines.csv', index=False)

rep_line_df = pd.concat(rep_line_dfs)
rep_line_df.to_csv(out_dir + 'null_ihh_d0_only_rep_lines.csv', index=False)

# Mean and SD across replicates at each bin
across_rep = rep_line_df.groupby(['participant', 'half', 'hxb2_coord'])[
    'mean_adj_iHH'].agg(mean='mean', sd='std', n_reps='count').reset_index()
across_rep['lo'] = across_rep['mean'] - across_rep['sd']
across_rep['hi'] = across_rep['mean'] + across_rep['sd']
across_rep.to_csv(out_dir + 'null_ihh_d0_only_rep_averaged_lines.csv', index=False)

# One random example replicate per participant (reproducible)
rng = np.random.default_rng(SEED)
chosen_rep = {p: int(rng.integers(N_REPS)) for p in PAR_LIST}
pd.DataFrame({'participant': list(chosen_rep), 'replicate': list(chosen_rep.values())}
             ).to_csv(out_dir + 'null_ihh_d0_only_chosen_reps.csv', index=False)

single_rep = pd.concat([
    rep_line_df[(rep_line_df['participant'] == p) & (rep_line_df['replicate'] == r)]
    for p, r in chosen_rep.items()])


###############################################################################
# Plot
###############################################################################
# Columns: [mean, single, gap, mean, single, gap, ...]; gap columns stay empty
width_ratios = []
for i in range(PAIRS_PER_ROW):
    width_ratios += [1, 1] + ([PAIR_GAP] if i < PAIRS_PER_ROW - 1 else [])
fig = plt.figure()
gs = fig.add_gridspec(N_ROWS, len(width_ratios), width_ratios=width_ratios)
ax = np.empty((N_ROWS, PAIRS_PER_ROW, 2), dtype=object)
first_ax = None
for r in range(N_ROWS):
    for c in range(PAIRS_PER_ROW):
        for k in range(2):
            a = fig.add_subplot(gs[r, 3 * c + k], sharex=first_ax, sharey=first_ax)
            first_ax = first_ax if first_ax is not None else a
            ax[r, c, k] = a

def pair_axes(slot):
    row, col = divmod(slot, PAIRS_PER_ROW)
    return ax[row, col, 0], ax[row, col, 1]

for slot, curr_par in enumerate(PAR_LIST):
    ax_mean, ax_single = pair_axes(slot)
    # Full dataset: one line, no band, same in both panels
    d = full_line_df[full_line_df['participant'] == curr_par].sort_values('hxb2_coord')
    for a in (ax_mean, ax_single):
        a.plot(d['hxb2_coord'], d['mean_adj_iHH'], color=HALF_COLOR['F'],
               linewidth=HALF_LINEWIDTH['F'], alpha=LINE_ALPHA,
               linestyle=HALF_LINESTYLE['F'])

    for curr_half in ['A', 'B']:
        d = across_rep[(across_rep['participant'] == curr_par) &
                       (across_rep['half'] == curr_half)]
        draw_band(ax_mean, d, 'hxb2_coord', 'mean', 'lo', 'hi', curr_half)

        d = single_rep[(single_rep['participant'] == curr_par) &
                       (single_rep['half'] == curr_half)].sort_values('hxb2_coord')
        ax_single.plot(d['hxb2_coord'], d['mean_adj_iHH'], color=HALF_COLOR[curr_half],
                       linewidth=1, alpha=LINE_ALPHA, linestyle=HALF_LINESTYLE[curr_half])
    ax_mean.set_title(curr_par + ' mean')
    ax_single.set_title(curr_par + ' example rep')

for a in ax.flatten().tolist():
    # a.set_ylim(*YLIM)
    a.set_xlim(0, GENOME_MAX)
    a.axhline(0, color='gray', linestyle='--', linewidth=0.5)
    a.tick_params(axis='x', labelbottom=True)
    # Keep tick labels sparse so paired panels stay readable
    a.set_xticks([0, 1000, 2000])

# Hide any unused pair slots (4 x 3 grid has 12 slots for 11 participants)
for slot in range(len(PAR_LIST), N_ROWS * PAIRS_PER_ROW):
    for a in pair_axes(slot):
        a.set_visible(False)

# Only the left panel of each pair carries y tick labels
for a in ax[:, :, 1].flatten().tolist():
    a.tick_params(axis='y', labelleft=False)

handles = [plt.Line2D([0], [0], color=HALF_COLOR[x], linewidth=HALF_LINEWIDTH[x],
                      alpha=LINE_ALPHA,
                      linestyle=HALF_LINESTYLE[x])
           for x in LINE_ORDER]
fig.legend(handles, [HALF_LABELS[x] for x in LINE_ORDER], loc='lower center',
           frameon=False, ncol=3, bbox_to_anchor=(0.5, 0.0), fontsize=fontsize)

fig.supxlabel('HXB2 nucleotide position', y=0.06, fontsize=fontsize)
fig.supylabel('Standardized iHH', x=0.01, fontsize=fontsize, ha='center', va='center')
plt.subplots_adjust(hspace=0.55, wspace=0.08, top=0.95, bottom=0.14, left=0.06, right=0.99)
plt.savefig(out_dir + 'null_ihh_d0_only_paired_grid.png', dpi=400)
plt.close()
