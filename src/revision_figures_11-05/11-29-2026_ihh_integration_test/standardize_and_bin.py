import numpy as np
import pandas as pd
from scipy.stats import binned_statistic

# Standardize simulated iHH within SNP-frequency bins using each replicate's own
# Pre timepoint (same depth), then bin the standardized values along the genome.
# Standardization follows 11-14-2026_plot_sim_ihh_depth_matched; binning follows
# paper_draft_04-13/figure_3/ihh_grid_in_vivo.py (100-bp bins). Binned means are
# computed separately for each replicate (first N_REPS reps); the plot summarizes
# them across reps (mean, SD, min/max). The iHH column to standardize is set by
# the 'ihh_col' param (one run per integration strategy).

in_file = snakemake.input[0]
out_file = snakemake.output[0]
IHH_COL = snakemake.params.ihh_col  # 'iHH_current' or 'iHH_extended'
STRATEGY = snakemake.params.strategy

REF_TIME = 'Pre'
MIN_REF_COUNT = 10  # min Pre sites in a freq bin to standardize; fewer gives unstable sd
TIMES_TO_KEEP = ['D0', 'W4', 'W8']
N_REPS = 10  # use reps 0..N_REPS-1
FREQ_EDGES = np.arange(0, 1.05, 0.2)
SITE_EDGES = np.arange(0, 2500, 100)
BIN_MIDS = SITE_EDGES[:-1] + (SITE_EDGES[1:] - SITE_EDGES[:-1]) / 2

OUT_COLS = ['origins', 'depth', 'strategy', 'time_label', 'rep', 'bin_mid', 'mean', 'count']

sim_df = pd.read_csv(in_file)
if sim_df.empty:
    raise ValueError(f'{in_file} is empty')
sim_df = sim_df[sim_df['rep'] < N_REPS].copy()
sim_df['iHH'] = sim_df[IHH_COL]
origins = int(sim_df['num_origins'].iloc[0])
depth = int(sim_df['depth'].iloc[0])

adj_frames = []
n_before = 0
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
    with np.errstate(divide='ignore', invalid='ignore'):
        rep_df['adj_iHH'] = np.where((curr_sd > 0) & (curr_n >= MIN_REF_COUNT),
                                     (rep_df['iHH'] - curr_mean) / curr_sd,
                                     np.nan)
    rep_df = rep_df[rep_df['time_label'].isin(TIMES_TO_KEEP)]
    n_before += len(rep_df)
    rep_df = rep_df.dropna(subset=['adj_iHH'])
    adj_frames.append(rep_df[['time_label', 'rep', 'site', 'adj_iHH']])

if len(adj_frames) == 0:
    pd.DataFrame(columns=OUT_COLS).to_csv(out_file, index=False)
    raise SystemExit(0)

adj_df = pd.concat(adj_frames, ignore_index=True)
print(f'origins {origins} depth {depth} {STRATEGY}: kept {len(adj_df)} of {n_before} '
      f'D0/W4/W8 rows after dropping standardization bins with sd=0 or <{MIN_REF_COUNT} Pre sites '
      f'({n_before - len(adj_df)} dropped)')

rows = []
for (time_label, rep), group in adj_df.groupby(['time_label', 'rep']):
    means, _, _ = binned_statistic(group['site'], group['adj_iHH'],
                                   statistic='mean', bins=SITE_EDGES)
    counts, _, _ = binned_statistic(group['site'], group['adj_iHH'],
                                    statistic='count', bins=SITE_EDGES)
    for bin_mid, mean, count in zip(BIN_MIDS, means, counts):
        rows.append({'origins': origins, 'depth': depth, 'strategy': STRATEGY, 'time_label': time_label,
                     'rep': rep, 'bin_mid': bin_mid, 'mean': mean, 'count': count})

pd.DataFrame(rows, columns=OUT_COLS).to_csv(out_file, index=False)
