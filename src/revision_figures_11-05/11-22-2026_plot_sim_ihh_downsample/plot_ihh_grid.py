import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib import rcParams

# Grid of mean standardized iHH along the genome: rows = number of backgrounds,
# columns = downsampling depth. Styled after paper_draft_04-13/figure_3/
# ihh_grid_in_vivo.py (100-bp bins). Line = mean across the 10 reps of the per-rep
# binned means; dark band = +/- 1 SD across reps; light band = min to max across reps.

fontsize = 8
params = {'figure.figsize': (18 / 2.54, 22 / 2.54), 'axes.labelsize': fontsize,
          'axes.titlesize': fontsize, 'legend.fontsize': fontsize,
          'xtick.labelsize': fontsize, 'ytick.labelsize': fontsize,
          'legend.title_fontsize': fontsize, 'font.family': 'sans-serif',
          'font.sans-serif': 'Arial'}
linewidth = 0.5
MEAN_LINEWIDTH = 1.0
rcParams.update(params)

binned_files = snakemake.input
png_out = snakemake.output.png
pdf_out = snakemake.output.pdf
origins_list = list(snakemake.params.num_origins_list)
depth_list = list(snakemake.params.depth_list)

GENOME_MAX = 2500
YLIM = (-3, 30)
TIME_ORDER = ['D0', 'W4']  # Week 8 omitted from this figure
TIME_NAMES = {'D0': 'Day 0', 'W4': 'Week 4', 'W8': 'Week 8'}
# 3-color viridis as in the other simulated iHH figures (D0 purple, W4 teal)
PALETTE = dict(zip(['D0', 'W4', 'W8'], sns.color_palette('viridis', n_colors=3)))

binned_df = pd.concat([pd.read_csv(f) for f in binned_files], ignore_index=True)

fig, axes = plt.subplots(len(origins_list), len(depth_list), sharex=True,
                         sharey=True, squeeze=False)

for row, curr_origins in enumerate(origins_list):
    for col, curr_depth in enumerate(depth_list):
        ax = axes[row, col]
        panel_df = binned_df[(binned_df['origins'] == curr_origins) &
                             (binned_df['depth'] == curr_depth)]

        for time_label in TIME_ORDER:
            time_df = panel_df[panel_df['time_label'] == time_label]
            if time_df.empty:
                continue
            stats = time_df.groupby('bin_mid')['mean'].agg(['mean', 'std', 'min', 'max']).reset_index()
            color = PALETTE[time_label]
            ax.fill_between(stats['bin_mid'], stats['min'], stats['max'],
                            color=color, alpha=0.15, linewidth=0)
            ax.fill_between(stats['bin_mid'], stats['mean'] - stats['std'],
                            stats['mean'] + stats['std'],
                            color=color, alpha=0.35, linewidth=0)
            ax.plot(stats['bin_mid'], stats['mean'], color=color,
                    linewidth=MEAN_LINEWIDTH, label=TIME_NAMES[time_label])

        ax.axhline(0, color='black', linestyle='dashed', linewidth=linewidth, zorder=0)
        ax.set_xlim(0, GENOME_MAX)
        ax.set_ylim(*YLIM)
        ax.set_xticks([0, 1000, 2000])
        ax.set_yticks([0, 10, 20, 30])

        if row == 0:
            ax.set_title(f'{curr_depth} sequences')
        if col == 0:
            ax.set_ylabel(f'{curr_origins}\nbackground' if curr_origins == 1
                          else f'{curr_origins}\nbackgrounds')
        else:
            ax.tick_params(axis='y', left=False)

handles, labels = axes[0, 0].get_legend_handles_labels()
if not handles:
    for ax in axes.flat:
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            break
fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.995),
           frameon=False, ncol=len(TIME_ORDER))
fig.supxlabel('HXB2 nucleotide position', fontsize=fontsize)
fig.supylabel('Standardized iHH', fontsize=fontsize)
plt.subplots_adjust(top=0.94, bottom=0.07, left=0.13, right=0.98, wspace=0.08,
                    hspace=0.15)
plt.savefig(png_out, dpi=400)
plt.savefig(pdf_out)
plt.close()
