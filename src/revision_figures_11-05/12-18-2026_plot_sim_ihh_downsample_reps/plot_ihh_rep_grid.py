import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib import rcParams

# Grid of binned standardized iHH along the genome: rows = number of backgrounds,
# columns = replicate, color = downsampling depth (all depths overlaid per panel).
# One figure per timepoint. Styled after 11-22-2026_plot_sim_ihh_downsample/plot_ihh_grid.py.

fontsize = 8
params = {'figure.figsize': (18 / 2.54, 22 / 2.54), 'axes.labelsize': fontsize,
          'axes.titlesize': fontsize, 'legend.fontsize': fontsize,
          'xtick.labelsize': fontsize, 'ytick.labelsize': fontsize,
          'legend.title_fontsize': fontsize, 'font.family': 'sans-serif',
          'font.sans-serif': 'Arial'}
linewidth = 0.5
LINE_WIDTH = 0.8
rcParams.update(params)

binned_files = snakemake.input
png_out = snakemake.output.png
pdf_out = snakemake.output.pdf
origins_list = list(snakemake.params.num_origins_list)
depth_list = list(snakemake.params.depth_list)
rep_list = list(snakemake.params.rep_list)
time_label = snakemake.params.time_label

GENOME_MAX = 2500
YLIM = (-3, 35)
# PRGn sampled to skip the near-white midpoint (invisible on a white background)
PRGN_POINTS = [0.05, 0.2, 0.32, 0.75, 0.9]
PALETTE = dict(zip(depth_list, [plt.cm.PRGn(x) for x in PRGN_POINTS]))

binned_df = pd.concat([pd.read_csv(f) for f in binned_files], ignore_index=True)
binned_df = binned_df[binned_df['time_label'] == time_label]

fig, axes = plt.subplots(len(origins_list), len(rep_list), sharex=True,
                         sharey=True, squeeze=False)

for row, curr_origins in enumerate(origins_list):
    for col, curr_rep in enumerate(rep_list):
        ax = axes[row, col]
        panel_df = binned_df[(binned_df['origins'] == curr_origins) &
                             (binned_df['rep'] == curr_rep)]
        for curr_depth in depth_list:
            depth_df = panel_df[panel_df['depth'] == curr_depth].sort_values('bin_mid')
            if depth_df.empty:
                continue
            ax.plot(depth_df['bin_mid'], depth_df['mean'], color=PALETTE[curr_depth],
                    linewidth=LINE_WIDTH, label=str(curr_depth))

        ax.axhline(0, color='black', linestyle='dashed', linewidth=linewidth, zorder=0)
        ax.set_xlim(0, GENOME_MAX)
        ax.set_ylim(*YLIM)
        ax.set_xticks([0, 1000, 2000])
        ax.set_yticks([0, 10, 20, 30])

        if row == 0:
            ax.set_title(f'Replicate {curr_rep + 1}')
        if col == 0:
            ax.set_ylabel(f'{curr_origins}\nbackground' if curr_origins == 1
                          else f'{curr_origins}\nbackgrounds')
        else:
            ax.tick_params(axis='y', left=False)

handles, labels = [], []
for ax in axes.flat:
    handles, labels = ax.get_legend_handles_labels()
    if len(handles) == len(depth_list):
        break
fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.995),
           frameon=False, ncol=len(depth_list), title='Sequences',
           handlelength=3)
for leg_line in fig.legends[0].get_lines():
    leg_line.set_linewidth(2.0)
fig.supxlabel('HXB2 nucleotide position', fontsize=fontsize)
fig.supylabel('Standardized iHH', fontsize=fontsize)
plt.subplots_adjust(top=0.92, bottom=0.07, left=0.13, right=0.98, wspace=0.08,
                    hspace=0.15)
plt.savefig(png_out, dpi=400)
plt.savefig(pdf_out)
plt.close()
