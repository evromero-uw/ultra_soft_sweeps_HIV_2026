import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib import rcParams

params = {'figure.figsize': (7, 2.2), 'axes.labelsize': 6, 'axes.titlesize': 6,
          'legend.fontsize': 6, 'xtick.labelsize': 6, 'ytick.labelsize': 6,
          'legend.title_fontsize': 6, 'font.family': 'sans-serif',
          'font.sans-serif': 'Arial'}
linewidth = 0.8
fontsize = 6
rcParams.update(params)

# In this file I am going to plot the Shannon entropy of the alleles at the
# escape locus over time in the simulations, comparing selection coefficients.

#file paths
out_dir = '../../../results/revision_figures_11-05/11-07-2026/'
data_dir = '../../../data/slim_simulations/11-06-2026_sims/'
os.makedirs(out_dir, exist_ok=True)
sim_loci_stub = ('origins_{origins}_min_{min_num}_rep_{rep}_sel_{sel}/'
                 'analysis/FilteredLoci')

#SIMULATION PARAMETERS
REP = range(0, 10)
ORIGIN_NUM_LIST = [1, 2, 10, 20, 50, 100]
MIN_ORIGIN_DICT = {1: 1, 2: 2, 10: 5, 20: 10, 50: 40, 100: 80}
SEL_COEFF_LIST = ['1.5', '3.33']
ESCAPE_POS = 1000
TIME_CONVERT_DICT = {299: 'Pre', 300: 'D0', 303: 'W1', 311: 'W4', 322: 'W8'}
#Days since the start of the trial (generation 300 = day 0)
TIME_DAYS_DICT = {'Pre': -1, 'D0': 0, 'W1': 3, 'W4': 11, 'W8': 22}
TIMES_TO_KEEP = ['D0', 'W1', 'W4', 'W8']
SEL_PALETTE = sns.color_palette('viridis', n_colors=3)
SEL_COLOR_DICT = {'1.5': SEL_PALETTE[0], '3.33': SEL_PALETTE[1]}


def locus_entropy(freqs):
    """Shannon entropy (bits) of a vector of allele frequencies."""
    freqs = np.asarray(freqs, dtype=float)
    freqs = freqs[freqs > 0]
    if len(freqs) == 0:
        return 0.0
    freqs = freqs / freqs.sum()
    return float(-np.sum(freqs * np.log2(freqs)))


# Load the data and calculate entropy at the escape locus for each sim
#############################################################################
records = []
for curr_sel in SEL_COEFF_LIST:
    for curr_origins in ORIGIN_NUM_LIST:
        for curr_rep in REP:
            loci_file = data_dir + sim_loci_stub.format(
                origins=curr_origins, min_num=MIN_ORIGIN_DICT[curr_origins],
                rep=curr_rep, sel=curr_sel)
            loci_df = pd.read_pickle(loci_file)
            loci_df['time_label'] = loci_df['timepoint'].map(TIME_CONVERT_DICT)
            locus_df = loci_df[loci_df['position'] == ESCAPE_POS]

            for time_label in TIMES_TO_KEEP:
                row = locus_df[locus_df['time_label'] == time_label]
                # FilteredLoci only keeps segregating sites, so a missing row means
                # the locus is monomorphic at this timepoint (entropy 0).
                if len(row) == 0:
                    freqs = [0.0] * 4
                    alleles = [''] * 4
                    missing = True
                else:
                    row = row.iloc[0]
                    freqs = [row[f'freq_{i}'] for i in range(1, 5)]
                    alleles = [row[f'allele_{i}'] for i in range(1, 5)]
                    missing = False
                records.append({'sel': curr_sel, 'origins': curr_origins,
                                'rep': curr_rep, 'time_label': time_label,
                                'day': TIME_DAYS_DICT[time_label],
                                'entropy': locus_entropy(freqs),
                                'locus_missing': missing,
                                **{f'allele_{i+1}': alleles[i] for i in range(4)},
                                **{f'freq_{i+1}': freqs[i] for i in range(4)}})

entropy_df = pd.DataFrame(records)
entropy_df.to_csv(out_dir + 'escape_locus_entropy.csv', index=False)

# Plot the mean entropy over time with the SD across replicates
#############################################################################
fig, ax = plt.subplots(1, len(ORIGIN_NUM_LIST), sharex=True, sharey=True)

for ind, curr_origins in enumerate(ORIGIN_NUM_LIST):
    curr_ax = ax[ind]
    for curr_sel in SEL_COEFF_LIST:
        subset = entropy_df[(entropy_df['origins'] == curr_origins) &
                            (entropy_df['sel'] == curr_sel)]
        summary = subset.groupby('day')['entropy'].agg(['mean', 'std']).reset_index()
        curr_ax.errorbar(summary['day'], summary['mean'], yerr=summary['std'],
                         color=SEL_COLOR_DICT[curr_sel], linewidth=linewidth,
                         marker='o', markersize=2, capsize=1.5, elinewidth=0.5,
                         label=f's = {curr_sel}')

    curr_ax.set_title(f'{curr_origins} origin' + ('' if curr_origins == 1 else 's'))
    #W1 is only 3 generations after D0, so leave its tick label off to avoid overlap
    curr_ax.set_xticks([TIME_DAYS_DICT[t] for t in ['D0', 'W4', 'W8']])
    curr_ax.set_xticklabels(['D0', 'W4', 'W8'])
    curr_ax.axhline(0, color='black', linestyle='dashed', linewidth=0.5, zorder=0)

    if ind == 0:
        curr_ax.set_ylabel('Escape locus entropy (bits)')
    #Legend goes in the first panel where the upper area is empty
    if ind == 0:
        curr_ax.legend(loc='upper left')

fig.supxlabel('Time', fontsize=fontsize)
plt.tight_layout()
plt.savefig(out_dir + 'escape_locus_entropy_grid.png', dpi=300)
plt.close()
