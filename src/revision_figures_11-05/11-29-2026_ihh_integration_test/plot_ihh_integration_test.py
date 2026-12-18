import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib import rcParams

# Grid of mean standardized iHH along the genome at one sampling depth:
# rows = number of backgrounds, columns = iHH integration strategy (current vs.
# extended to the fragment ends). Styled after paper_draft_04-13/figure_3/
# ihh_grid_in_vivo.py (100-bp bins). Line = mean across the 10 reps of the per-rep
# binned means; dark band = +/- 1 SD across reps; light band = min to max across reps.

params = {'figure.figsize': (4.5, 9), 'axes.labelsize': 6, 'axes.titlesize': 6,
          'legend.fontsize': 6, 'xtick.labelsize': 6, 'ytick.labelsize': 6,
          'legend.title_fontsize': 6, 'font.family': 'sans-serif',
          'font.sans-serif': 'Arial'}
fontsize = 6
linewidth = 0.5
MEAN_LINEWIDTH = 1.0
rcParams.update(params)

binned_files = snakemake.input
png_out = snakemake.output.png
pdf_out = snakemake.output.pdf
origins_list = list(snakemake.params.num_origins_list)
strategy_list = list(snakemake.params.strategy_list)
depth = int(snakemake.params.depth)
STRATEGY_NAMES = {'current': 'Current integration',
                  'extended': 'Integration extended to fragment ends'}

GENOME_MAX = 2500
YLIM = (-3, 30)
TIME_ORDER = ['D0', 'W4']  # Week 8 omitted from this figure
TIME_NAMES = {'D0': 'Day 0', 'W4': 'Week 4', 'W8': 'Week 8'}
# 3-color viridis as in the other simulated iHH figures (D0 purple, W4 teal)
PALETTE = dict(zip(['D0', 'W4', 'W8'], sns.color_palette('viridis', n_colors=3)))

binned_df = pd.concat([pd.read_csv(f) for f in binned_files], ignore_index=True)

fig, axes = plt.subplots(len(origins_list), len(strategy_list), sharex=True,
                         sharey=True, squeeze=False)

for row, curr_origins in enumerate(origins_list):
    for col, curr_strategy in enumerate(strategy_list):
        ax = axes[row, col]
        panel_df = binned_df[(binned_df['origins'] == curr_origins) &
                             (binned_df['depth'] == depth) &
                             (binned_df['strategy'] == curr_strategy)]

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

        if row == 0:
            ax.set_title(STRATEGY_NAMES[curr_strategy])
        if col == 0:
            ax.set_ylabel(f'{curr_origins} background' if curr_origins == 1
                          else f'{curr_origins} backgrounds')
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
fig.suptitle(f'{depth} sequences sampled', fontsize=fontsize, y=1.0)
plt.subplots_adjust(top=0.93, bottom=0.06, left=0.1, right=0.98, wspace=0.08,
                    hspace=0.15)
plt.savefig(png_out, dpi=300)
plt.savefig(pdf_out)
plt.close()
