import os
import sys
sys.path.append('../../../bin/')
sys.path.append('../../../metadata/10-1074/')

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib import rcParams

from par_data_class import Pardata

# Sequence depth (number of sequences) per participant and timepoint.
# Participant on the x axis, timepoint as color.

###############################################################################
# Plotting style
###############################################################################
fontsize = 8
params = {'figure.figsize': (7, 2.5), 'axes.labelsize': fontsize,
          'axes.titlesize': fontsize, 'legend.fontsize': fontsize,
          'xtick.labelsize': fontsize, 'ytick.labelsize': fontsize,
          'legend.title_fontsize': fontsize, 'font.family': 'sans-serif',
          'font.sans-serif': 'Arial'}
rcParams.update(params)

###############################################################################
# Paths and parameters
###############################################################################
sequence_path = '../../../data/clyde_westfall_2024_final/10-1074/'
out_dir = '../../../results/revision_figures_11-05/11-10-2026_seq_depth/'
os.makedirs(out_dir, exist_ok=True)

PAR_LIST = ['1HB3', '1HC2', '1HC3', '1HD1', '1HD4K', '1HD5K', '1HD6K',
            '1HD7K', '1HD9K', '1HD10K', '1HD11K']
TIMES_TO_KEEP = ['D0', 'W4', 'W8']
PALETTE = dict(zip(TIMES_TO_KEEP, sns.color_palette('rocket', n_colors=3)))

###############################################################################
# Count sequences per timepoint
###############################################################################
rows = []
for curr_par in PAR_LIST:
    inFile = sequence_path + curr_par + '/885_' + curr_par + '_NT_filtered.fasta'
    participant_dat = Pardata(inFile, 'clyde2024', curr_par)
    participant_dat.load_data_3BNC117(0, True)

    counts = participant_dat.seq_info_df['time_label'].value_counts()
    for curr_time in TIMES_TO_KEEP:
        if curr_time not in counts.index:
            print(f"Warning: {curr_par} has no sequences at {curr_time}")
            continue
        rows.append({'participant': curr_par, 'time_label': curr_time,
                     'n_seqs': int(counts[curr_time])})

depth_df = pd.DataFrame(rows)
depth_df.to_csv(out_dir + 'seq_depth_by_participant.csv', index=False)
print(depth_df.pivot(index='participant', columns='time_label', values='n_seqs')
      .reindex(PAR_LIST))

###############################################################################
# Plot
###############################################################################
fig, ax = plt.subplots()
sns.barplot(data=depth_df, x='participant', y='n_seqs', hue='time_label',
            order=PAR_LIST, hue_order=TIMES_TO_KEEP, palette=PALETTE, ax=ax)
ax.set_xlabel('Participant')
ax.set_ylabel('Number of sequences')
ax.legend(title='', frameon=False, loc='upper left', bbox_to_anchor=(1.0, 1.0))
sns.despine()
plt.tight_layout()
plt.savefig(out_dir + 'seq_depth_by_participant.png', dpi=400)
plt.close()
