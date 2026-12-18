import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib import rcParams

# Plot the area between curves for the depth-matched simulations next to the
# in vivo value, one panel per participant. Each participant's simulations were
# downsampled to that participant's sequencing depth.

###############################################################################
# Plot styling
###############################################################################
# All font sizes are set here, once
fontsize = 8
params = {'figure.figsize': (18 / 2.54, 22 / 2.54), 'font.size': fontsize,
          'axes.labelsize': fontsize, 'axes.titlesize': fontsize,
          'legend.fontsize': fontsize, 'xtick.labelsize': fontsize,
          'ytick.labelsize': fontsize, 'legend.title_fontsize': fontsize,
          'font.family': 'sans-serif', 'font.sans-serif': 'Arial'}
linewidth = 1
in_vivo_offset = 0.5
rcParams.update(params)

###############################################################################
# Paths
###############################################################################
data_dir = '../../../results/revision_figures_11-05/11-14-2026_plot_sim_ihh_depth_matched/'
out_dir = data_dir
comp_time_file = '../../../results/paper_draft_04-13/figure_1/closest_post_nadir_timepoints.csv'

###############################################################################
# Parameters
###############################################################################
PAR_LIST_1074 = ['1HB3', '1HC2', '1HC3', '1HD1', '1HD4K', '1HD5K', '1HD6K',
                 '1HD7K', '1HD9K', '1HD10K', '1HD11K']
NON_RESPONDER = '1HD9K'
DEFAULT_COMP_TIME = 'W4'  # for participants missing from the comp-time file

PAR_PALETTE = {'1HB3': '#A6CEE3', '1HC2': '#1F78B4', '1HC3': '#B2DF8A',
               '1HD1': '#33A02C', '1HD4K': '#FB9A99', '1HD5K': '#E31A1C',
               '1HD6K': '#FDBF6F', '1HD7K': '#FF7F00', '1HD9K': '#CAB2D6',
               '1HD10K': '#6A3D9A', '1HD11K': '#B15928'}

ORIGIN_NUM_LIST = [0, 1, 2, 10, 20, 30, 50, 100]
IN_VIVO_X = len(ORIGIN_NUM_LIST) - 1 + in_vivo_offset + 1  # one slot past the last origin
N_ROWS, N_COLS = 4, 3
# Each panel has its own y-axis spanning all boxes and whiskers (individual outlier
# points may fall outside) and always including 0 and the in vivo value
Y_PAD_FRAC = 0.1

###############################################################################
# Load data
###############################################################################
inv_area_df = pd.read_csv(data_dir + 'inv_area_df.csv')

comp_time_df = pd.read_csv(comp_time_file)
comp_time_dict = {p: 'W' + str(int(t)) for p, t in
                  zip(comp_time_df['participant'], comp_time_df['closest_post_nadir'])}

###############################################################################
# Plot
###############################################################################
fig, axes = plt.subplots(N_ROWS, N_COLS)

for ind, curr_par in enumerate(PAR_LIST_1074):
    ax = axes[ind // N_COLS, ind % N_COLS]
    comp_time = comp_time_dict.get(curr_par, DEFAULT_COMP_TIME)

    sim_df = pd.read_csv(data_dir + f'sim_area_df_{curr_par}.csv')
    sim_df = sim_df[sim_df['time_label'] == comp_time].copy()
    sim_df['x_scale'] = sim_df['origins'].map(lambda x: ORIGIN_NUM_LIST.index(x))

    sns.stripplot(x='x_scale', y='area', data=sim_df, ax=ax, native_scale=True,
                  alpha=0.15, marker='.', size=2, color='black')

    # Boxplot slightly to the right of the points shows the distribution
    box_df = sim_df.copy()
    box_df['x_scale'] = box_df['x_scale'] + 0.3
    sns.boxplot(x='x_scale', y='area', data=box_df, ax=ax, fill=False,
                width=0.25, showfliers=False, native_scale=True,
                color='black', linewidth=0.5, zorder=4)

    # In vivo value for this participant at their comparison timepoint
    inv_df = inv_area_df[(inv_area_df['participant'] == curr_par) &
                         (inv_area_df['time_label'] == comp_time)]
    ax.scatter([IN_VIVO_X] * len(inv_df), inv_df['area'],
               color=PAR_PALETTE[curr_par], edgecolor='black', linewidth=0.5,
               s=25, zorder=5)

    ax.axhline(0, color='gray', linestyle='--', linewidth=linewidth)
    ax.set_title(f'{curr_par} ({comp_time})' +
                 (' non-responder' if curr_par == NON_RESPONDER else ''))
    ax.set_xticks(list(range(len(ORIGIN_NUM_LIST))) + [IN_VIVO_X])
    # Last tick is the in vivo value, labelled with the participant
    ax.set_xticklabels(ORIGIN_NUM_LIST + [curr_par], rotation=90, ha='center')
    ax.tick_params(axis='x', which='major', pad=0.5)
    ax.set_xlim(-0.5, IN_VIVO_X + 0.5)
    # Span the box and whisker extents of every group (matplotlib/seaborn default:
    # whiskers reach the furthest point within 1.5 IQR of the box) so none are clipped
    whisk_lo, whisk_hi = [], []
    for _, g in sim_df.groupby('origins')['area']:
        q1, q3 = np.percentile(g, [25, 75])
        whisk_lo.append(g[g >= q1 - 1.5 * (q3 - q1)].min())
        whisk_hi.append(g[g <= q3 + 1.5 * (q3 - q1)].max())
    y_vals = whisk_lo + whisk_hi + [0] + inv_df['area'].tolist()
    y_lo, y_hi = min(y_vals), max(y_vals)
    y_pad = Y_PAD_FRAC * (y_hi - y_lo)
    ax.set_ylim(y_lo - y_pad, y_hi + y_pad)

    ax.set_ylabel('Integrated iHH')
    # Axis label only on the bottom visible panel of each column (the last column ends a row early)
    is_bottom = ind + N_COLS >= len(PAR_LIST_1074)
    ax.set_xlabel('Number of backgrounds' if is_bottom else '')

# Hide any unused panels in the grid
for ind in range(len(PAR_LIST_1074), N_ROWS * N_COLS):
    axes[ind // N_COLS, ind % N_COLS].set_visible(False)

plt.tight_layout()
plt.savefig(out_dir + 'iihh_dists_par_depth_matched.png', dpi=400)
plt.savefig(out_dir + 'iihh_dists_par_depth_matched.pdf')
plt.close()
