import os as _os


def _find_root():
    """Repository root: $HIV_LINKAGE_ROOT, else the nearest parent of the cwd containing bin/ and src/."""
    root = _os.environ.get('HIV_LINKAGE_ROOT')
    if root:
        return root.rstrip('/') + '/'
    curr = _os.path.abspath(_os.getcwd())
    while curr != _os.path.dirname(curr):
        if _os.path.isdir(_os.path.join(curr, 'bin')) and _os.path.isdir(_os.path.join(curr, 'src')):
            return curr + '/'
        curr = _os.path.dirname(curr)
    raise RuntimeError('Set HIV_LINKAGE_ROOT to the repository root')


ROOT = _find_root()
import sys
sys.path.append(ROOT + 'bin/')
import numpy as np
import pandas as pd
from scipy.stats import binned_statistic

import area_between_curves

# Area between the D0 and later-timepoint binned standardized-iHH curves for the
# depth-100 downsampled sims. Same method as paper_draft_04-13/figure_5/
# calc_summary_ihh.py (standardize within 0.2 SNP-frequency bins using each rep's
# Pre timepoint, 250-bp site bins, area / fragment length), vectorized.

in_files = list(snakemake.input)
out_file = snakemake.output[0]

BIN_NUMBER = 250
FREQ_EDGES = np.arange(0, 1.05, 0.2)
SITE_EDGES = np.arange(0, 2500, BIN_NUMBER)
FRAGMENT_LEN = 2571
TIMES_TO_KEEP = ['D0', 'W4', 'W8']
MIN_PRE_SNPS = 5  # min Pre SNPs in a frequency bin to standardize with it

rows = []
for in_file in in_files:
    sim_df = pd.read_csv(in_file)
    for (origins, rep), rep_df in sim_df.groupby(['num_origins', 'rep']):
        ref_df = rep_df[rep_df['time_label'] == 'Pre']
        means, _, _ = binned_statistic(ref_df['snp_freq'], ref_df['iHH'],
                                       statistic='mean', bins=FREQ_EDGES)
        sds, _, _ = binned_statistic(ref_df['snp_freq'], ref_df['iHH'],
                                     statistic='std', bins=FREQ_EDGES)
        # Bins with few Pre SNPs give unstable means/SDs (SD ~ 0 inflates the
        # z-scores), so leave those bins unstandardized (NaN)
        counts, _, _ = binned_statistic(ref_df['snp_freq'], ref_df['iHH'],
                                        statistic='count', bins=FREQ_EDGES)
        sparse = counts < MIN_PRE_SNPS
        means = np.where(sparse, np.nan, means)
        sds = np.where(sparse, np.nan, sds)
        # original: last bin edge strictly below the SNP frequency
        idx = np.clip(np.searchsorted(FREQ_EDGES, rep_df['snp_freq'].to_numpy(),
                                      side='left') - 1, 0, len(means) - 1)
        rep_df = rep_df.copy()
        with np.errstate(divide='ignore', invalid='ignore'):
            rep_df['adj_iHH'] = np.where(sds[idx] > 0,
                                         (rep_df['iHH'] - means[idx]) / sds[idx],
                                         np.nan)
        rep_df = rep_df[rep_df['time_label'].isin(TIMES_TO_KEEP)].dropna(subset=['adj_iHH'])

        d0 = rep_df[rep_df['time_label'] == 'D0']
        d0_avg, edges, _ = binned_statistic(d0['site'], d0['adj_iHH'],
                                            statistic='mean', bins=SITE_EDGES)
        bin_mids = edges[:-1] + (edges[1:] - edges[:-1]) / 2
        for time_label in ['W4', 'W8']:
            sub = rep_df[rep_df['time_label'] == time_label]
            if sub.empty or d0.empty:
                continue
            avg, _, _ = binned_statistic(sub['site'], sub['adj_iHH'],
                                         statistic='mean', bins=SITE_EDGES)
            area = area_between_curves.area_between_curves(bin_mids, d0_avg, avg)
            rows.append({'origins': int(origins), 'rep': int(rep),
                         'time_label': time_label, 'area': area / FRAGMENT_LEN})

pd.DataFrame(rows, columns=['origins', 'rep', 'time_label', 'area']).to_csv(out_file, index=False)
