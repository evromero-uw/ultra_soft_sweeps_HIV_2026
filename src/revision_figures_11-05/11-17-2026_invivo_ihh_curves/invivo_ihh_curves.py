import sys
sys.path.append('../../../bin/')
sys.path.append('../../../metadata/3BNC117/')
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams
from scipy.stats import binned_statistic

import data_util as du
import area_between_curves
from par_data_class import Pardata

# Recompute the in vivo integrated iHH exactly as in paper_draft_04-13/figure_5
# (calc_summary_ihh.py, 10-1074 block) and plot the binned iHH curves for D0 and
# each participant's comparison timepoint, shading the signed area between them.
# Copied from 10-31-2026_revision_exploratory/11-17-2026_invivo_ihh_curves.py
# (exact version only; the interpolated version gave identical areas because
# there are no empty bins). All inputs are read-only.

###############################################################################
# Plot styling (all font sizes are set here, once)
###############################################################################
fontsize = 8
params = {'figure.figsize': (18 / 2.54, 22 / 2.54), 'font.size': fontsize,
          'axes.labelsize': fontsize, 'axes.titlesize': fontsize,
          'legend.fontsize': fontsize, 'xtick.labelsize': fontsize,
          'ytick.labelsize': fontsize, 'legend.title_fontsize': fontsize,
          'font.family': 'sans-serif', 'font.sans-serif': 'Arial'}
rcParams.update(params)
linewidth = 1

###############################################################################
# Paths (all inputs are read only)
###############################################################################
out_dir = '../../../results/revision_figures_11-05/11-17-2026_invivo_ihh_curves/'
sequence_path_1074 = '../../../data/clyde_westfall_2024_final/10-1074/'
# figure 5 points at results/paper_draft_04-13/02-19-2026_EHH_10-1074/, which does not exist
ehh_inv_dir_1074 = '../../../results/paper_draft_04-13/02-19-2026_EHH_10-1074/'
comp_time_file = '../../../results/paper_draft_04-13/figure_1/closest_post_nadir_timepoints.csv'
stored_area_file = '../../../results/paper_draft_04-13/figure_5/inv_area_df.csv'
os.makedirs(out_dir, exist_ok=True)

###############################################################################
# Parameters (same as figure 5)
###############################################################################
BIN_NUMBER = 250
FREQ_BIN = 0.2
ALLELE_FREQ_THRESH = 0
MULTI_SEG = True
TIME_FILTER_OUT = ['Rebound', 'screen', 'pre', 'Nadir', 'HXB2', 'W1']
PAR_LIST_1074 = ['1HB3', '1HC2', '1HC3', '1HD1', '1HD4K', '1HD5K', '1HD6K',
                 '1HD7K', '1HD9K', '1HD10K', '1HD11K']
NON_RESPONDER = '1HD9K'
DEFAULT_COMP_TIME = 'W4'
TIME_COLORS = {'D0': 'black', 'comp': '#E69F00'}
POS_COLOR = '#D55E00'  # comparison curve above D0 (positive area)
NEG_COLOR = '#0072B2'  # D0 above comparison curve (negative area)

bin_edges_pos = np.arange(0, 2500, BIN_NUMBER)
bin_mids = bin_edges_pos[:-1] + BIN_NUMBER / 2  # figure 5 leaks this from its sim loop

comp_time_df = pd.read_csv(comp_time_file)
comp_time_dict = {p: 'W' + str(int(t)) for p, t in
                  zip(comp_time_df['participant'], comp_time_df['closest_post_nadir'])}
stored_df = pd.read_csv(stored_area_file)
stored_df = stored_df[stored_df['dataset'] == '10-1074']

###############################################################################
# Calculate the curves and areas for each participant
###############################################################################
results = {}
area_rows = []
curve_rows = []

for curr_par in PAR_LIST_1074:
    comp_time = comp_time_dict.get(curr_par, DEFAULT_COMP_TIME)
    iHH_df = pd.read_csv(ehh_inv_dir_1074 + curr_par + '_ihh_results.csv')

    participant_dat = Pardata(sequence_path_1074 + curr_par + '/885_' + curr_par +
                              '_NT_filtered.fasta', 'clyde2024', curr_par)
    participant_dat.load_data_3BNC117(ALLELE_FREQ_THRESH, MULTI_SEG)
    hxb2_nuc_coords_ath = participant_dat.hxb2_nuc_coords_ath

    # Fragment length: columns that are not more than half gaps
    seqArr = participant_dat.seq_arr
    gap_cols = du.make_gap_col_set(seqArr, gap_thresh=0.5)
    par_frag_length = seqArr.shape[1] - len([i for i in range(seqArr.shape[1]) if i in gap_cols])

    # Standardize by D0 within snp frequency bins
    d0_all = iHH_df[iHH_df['time_label'] == 'D0']
    freq_bins = np.arange(0, 1.05, FREQ_BIN)
    binned_means, f_edges, _ = binned_statistic(d0_all['snp_freq'], d0_all['iHH'],
                                                statistic='mean', bins=freq_bins)
    binned_sds, f_edges, _ = binned_statistic(d0_all['snp_freq'], d0_all['iHH'],
                                              statistic='std', bins=freq_bins)
    # Same lookup as figure 5: the last bin edge strictly below the frequency
    f_idx = np.array([np.where(f_edges < f)[0][-1] for f in iHH_df['snp_freq']])
    sd = binned_sds[f_idx]
    iHH_df['adj_iHH'] = np.where(sd > 0, (iHH_df['iHH'].values - binned_means[f_idx]) /
                                 np.where(sd > 0, sd, 1), np.nan)

    iHH_df = iHH_df.dropna(subset=['adj_iHH'])
    iHH_df = iHH_df[~iHH_df['time_label'].isin(TIME_FILTER_OUT)]
    iHH_df = iHH_df[iHH_df['snp_freq'] > ALLELE_FREQ_THRESH].copy()
    iHH_df['hxb2_coord'] = iHH_df['site'].map(hxb2_nuc_coords_ath)

    # D0 curve is binned on site (array index) and the later curve on hxb2_coord, as in figure 5
    d0_df = iHH_df[iHH_df['time_label'] == 'D0']
    d0_curve, _, _ = binned_statistic(d0_df['site'], d0_df['adj_iHH'],
                                      statistic='mean', bins=bin_edges_pos)
    comp_df = iHH_df[iHH_df['time_label'] == comp_time]
    comp_curve, _, _ = binned_statistic(comp_df['hxb2_coord'], comp_df['adj_iHH'],
                                        statistic='mean', bins=bin_edges_pos)

    area = area_between_curves.area_between_curves(
        bin_mids, d0_curve, comp_curve) / par_frag_length
    results[curr_par] = {'comp_time': comp_time, 'd0': d0_curve, 'comp': comp_curve,
                         'area': area}

    stored = stored_df[(stored_df['participant'] == curr_par) &
                       (stored_df['time_label'] == comp_time)]['area']
    stored_val = stored.iloc[0] if len(stored) else np.nan
    area_rows.append({'participant': curr_par, 'timepoint': comp_time, 'area': area,
                      'stored_fig5_area': stored_val,
                      'n_empty_bins_d0': int(np.isnan(d0_curve).sum()),
                      'n_empty_bins_comp': int(np.isnan(comp_curve).sum())})
    for label, curve in [('D0', d0_curve), (comp_time, comp_curve)]:
        for m, v in zip(bin_mids, curve):
            curve_rows.append({'participant': curr_par, 'time_label': label,
                               'bin_mid': m, 'binned_iHH': v})
    print(f'{curr_par} ({comp_time}): area {area:.4f}, stored fig5 {stored_val:.4f}')

area_df = pd.DataFrame(area_rows)
area_df['matches_stored'] = np.isclose(area_df['area'], area_df['stored_fig5_area'])
area_df.to_csv(out_dir + 'invivo_ihh_areas.csv', index=False)
pd.DataFrame(curve_rows).to_csv(out_dir + 'invivo_ihh_binned_curves.csv', index=False)
print('Area matches stored figure 5 area:\n',
      area_df[['participant', 'matches_stored']].to_string(index=False))


###############################################################################
# Plot the curves with the signed area shaded
###############################################################################
def shade_contributions(ax, d0, comp):
    """Shade each trapezoid/triangle that contributes to the area between the curves.
    Segments touching a NaN bin contribute nothing (as in area_between_curves)."""
    z = d0 - comp
    for i in range(len(z) - 1):
        if np.isnan(z[i]) or np.isnan(z[i + 1]):
            continue
        x0, x1 = bin_mids[i], bin_mids[i + 1]
        if z[i] * z[i + 1] < 0:
            xc = x0 + (x1 - x0) * z[i] / (z[i] - z[i + 1])
            yc = d0[i] + (d0[i + 1] - d0[i]) * (xc - x0) / (x1 - x0)
            pieces = [([x0, xc, x0], [d0[i], yc, comp[i]], z[i]),
                      ([xc, x1, x1], [yc, d0[i + 1], comp[i + 1]], z[i + 1])]
        else:
            sign_z = z[i + 1] if z[i + 1] != 0 else z[i]
            pieces = [([x0, x1, x1, x0], [d0[i], d0[i + 1], comp[i + 1], comp[i]], sign_z)]
        for xs, ys, zz in pieces:
            # same convention as bin/area_between_curves.py: z < 0 (comparison above D0) is positive
            ax.fill(xs, ys, color=POS_COLOR if zz < 0 else NEG_COLOR, alpha=0.3,
                    linewidth=0, zorder=0)


N_ROWS, N_COLS = 4, 3
fig, axes = plt.subplots(N_ROWS, N_COLS, sharex=True, sharey=True)
for ind, curr_par in enumerate(PAR_LIST_1074):
    ax = axes[ind // N_COLS, ind % N_COLS]
    r = results[curr_par]
    ax.plot(bin_mids, r['d0'], color=TIME_COLORS['D0'], linewidth=linewidth,
            marker='o', markersize=2)
    ax.plot(bin_mids, r['comp'], color=TIME_COLORS['comp'], linewidth=linewidth,
            marker='o', markersize=2)
    shade_contributions(ax, r['d0'], r['comp'])
    ax.axhline(0, color='gray', linestyle=':', linewidth=0.5, zorder=0)
    # Two centered lines: participant (timepoint), then the integrated iHH
    first_line = f"{curr_par} ({r['comp_time']})"
    if curr_par == NON_RESPONDER:
        first_line += ' non-responder'
    title = f"{first_line}\niiHH = {r['area']:.2f}"
    ax.set_title(title)
    ax.set_xlim(0, 2500)
    ax.set_xticks([0, 1000, 2000])
    if ind % N_COLS == 0:
        ax.set_ylabel('Standardized iHH')
    # Tick labels on the bottom visible panel of each column
    if ind + N_COLS >= len(PAR_LIST_1074):
        ax.tick_params(axis='x', labelbottom=True)

# Legend goes in the unused last cell of the grid so it never overlaps a plot
legend_ax = axes[N_ROWS - 1, N_COLS - 1]
legend_ax.axis('off')
legend_ax.legend(handles=[
    plt.Line2D([0], [0], color=TIME_COLORS['D0'], marker='o', markersize=2,
               linewidth=linewidth, label='Day 0'),
    plt.Line2D([0], [0], color=TIME_COLORS['comp'], marker='o', markersize=2,
               linewidth=linewidth, label='Comparison timepoint\n(W4 or W8)'),
    plt.Rectangle((0, 0), 1, 1, color=POS_COLOR, alpha=0.3,
                  label='Positive area\n(comparison above D0)'),
    plt.Rectangle((0, 0), 1, 1, color=NEG_COLOR, alpha=0.3,
                  label='Negative area\n(D0 above comparison)')],
    loc='center', frameon=False)

fig.suptitle('Signed integration of standardized iHH between day 0 and the comparison timepoint')
fig.supxlabel('HXB2 nucleotide position')
plt.tight_layout()
plt.savefig(out_dir + 'invivo_ihh_curves_signed_integration.png', dpi=400)
plt.savefig(out_dir + 'invivo_ihh_curves_signed_integration.pdf')
plt.close()
