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
import glob

all_paths = glob.glob(ROOT + 'bin/*')
sys.path.extend(all_paths)
sys.path.append(ROOT + 'bin/')

import numpy as np
import pandas as pd

import linkage_stats
import data_util as du
from sklearn.metrics import auc

# Calculate EHH/iHH on a simulation replicate after downsampling every sampled
# generation to a uniform depth (number of sequences). Based on
# 11-21-2026_sim_ihh_downsample/ihh_sim_downsample.py. Two iHH values are
# calculated from the same EHH curve:
#   iHH_current  : trapezoid AUC between the first and last segregating site
#   iHH_extended : the same, plus the area out to the fragment ends (position 0
#                  and frag_len - 1), holding EHH at its outermost value (EHH only
#                  changes at segregating sites, so it is flat beyond them)

inFile_genotypes = snakemake.input.genotypes
inFile_loci = snakemake.input.loci
hxb2_file = snakemake.params.hxb2_file
depth = int(snakemake.params.depth)
num_origins = int(snakemake.params.num_origins)
rep = int(snakemake.params.rep)
seed = int(snakemake.params.seed)
CORE_FREQ_THRESH = float(snakemake.params.core_freq_thresh)
out_file = snakemake.output[0]

ALLELE_FREQ_THRESH = 0
MULTI_SEG = True

# Simulated generation -> real timepoint label. The SLiM scripts sample at
# generations 299 (Pre), 300 (D0), 303 (W1), 311 (W4) and 322 (W8); W1 is not
# used here. All generations are downsampled to the same depth.
GEN_TO_LABEL = {299: 'Pre', 300: 'D0', 311: 'W4', 322: 'W8'}

OUT_COLS = ['time_label', 'core', 'iHH_current', 'iHH_extended', 'snp_freq', 'site',
            'num_origins', 'rep', 'depth', 'n_seqs']


def write_empty():
    pd.DataFrame(columns=OUT_COLS).to_csv(out_file, index=False)


with open(hxb2_file, 'r') as f:
    hxb2_seq = f.read().strip()

genotype_df = pd.read_pickle(inFile_genotypes)
loci_df = pd.read_pickle(inFile_loci)
FRAG_END = int(loci_df['frag_len'].iloc[0]) - 1  # last array position

############################ Downsample to match depth ########################
sampled = []
n_by_label = {}
for gen, label in GEN_TO_LABEL.items():
    gen_rows = genotype_df[genotype_df['timepoint'] == gen]
    n_avail = len(gen_rows)
    n_take = depth
    if depth > n_avail:
        print(f'WARNING: depth {depth} > {n_avail} seqs at generation {gen}; '
              f'using {n_avail}', file=sys.stderr)
        n_take = n_avail
    rng = np.random.default_rng([seed, num_origins, rep, gen, depth])
    keep = np.sort(rng.choice(n_avail, size=n_take, replace=False))
    chosen = gen_rows.iloc[keep].copy()
    chosen['timepoint'] = label
    n_by_label[label] = n_take
    sampled.append(chosen)

if len(sampled) == 0:
    print('No timepoints to analyze', file=sys.stderr)
    write_empty()
    sys.exit(0)

genotype_df = pd.concat(sampled, ignore_index=True)

############################ Build sequence array #############################
hxb2_arr = np.array(list(hxb2_seq))
seq_arr = np.vstack([hxb2_arr] * len(genotype_df))

for col in genotype_df.columns:
    if col in ['individual', 'timepoint']:
        continue
    genotype_alleles = genotype_df[col].to_numpy()
    genotype_alleles_nan = ~pd.isna(genotype_alleles)
    seq_arr[genotype_alleles_nan, int(col)] = genotype_alleles[genotype_alleles_nan]

seq_info_df = genotype_df[['individual', 'timepoint']].copy()
seq_info_df = seq_info_df.reset_index().rename(columns={'index': 'seq_index',
                                                        'individual': 'orig_name',
                                                        'timepoint': 'time_label'})

seg_freq_dict = du.get_seg_sites(seq_arr, {},
                                 allele_freq_thresh=ALLELE_FREQ_THRESH,
                                 return_multi=MULTI_SEG)
allele_freq_df, all_time_freqs, time_sample_sizes = \
    du.seg_freq_by_timepoint(seg_freq_dict, seq_arr, seq_info_df)

################## Scan through the genome and calculate EHH ##################
summary_ihh_results = []

for curr_site in loci_df['position'].unique():
    if curr_site not in seg_freq_dict:
        print('No segregating sampled alleles at site: ' + str(curr_site), file=sys.stderr)
        continue

    focal_sites = (curr_site, curr_site)
    core_hap_labels, label_conv_dict = linkage_stats.label_ehh_core_general(
        seq_arr, seq_info_df, focal_sites)

    labeled_seq_info = seq_info_df.copy()
    core_hap_labels_dict = dict(zip(range(0, len(core_hap_labels)), core_hap_labels))
    labeled_seq_info['core'] = labeled_seq_info['seq_index'].map(core_hap_labels_dict)

    all_ehh_results = []
    site_freqs = allele_freq_df[allele_freq_df['position'] == curr_site]

    for curr_time in seq_info_df['time_label'].unique():
        curr_labeled_info = labeled_seq_info[labeled_seq_info['time_label'] == curr_time]
        curr_core_labels = curr_labeled_info['core']
        core_counts = curr_core_labels.value_counts()
        core_ignores = core_counts[core_counts <= 1]

        core_freqs = core_counts / time_sample_sizes[curr_time]
        core_ignores = pd.concat([core_ignores, core_freqs[core_freqs < CORE_FREQ_THRESH]])

        curr_labeled_info = curr_labeled_info[~curr_labeled_info['core'].isin(core_ignores.index)]

        curr_seq_arr = seq_arr[curr_labeled_info['seq_index'], :]
        curr_core_labels = core_hap_labels[curr_labeled_info['seq_index']]

        curr_seg_sites = du.get_seg_sites(curr_seq_arr, set(), ALLELE_FREQ_THRESH,
                                          MULTI_SEG)
        if curr_seg_sites == {}:
            continue

        curr_ehh_results = linkage_stats.calculate_EHH(curr_seq_arr,
                                                       curr_core_labels,
                                                       curr_seg_sites,
                                                       focal_pos=focal_sites)
        curr_ehh_results['time_label'] = curr_time
        all_ehh_results.append(curr_ehh_results)

    if len(all_ehh_results) == 0:
        continue
    all_ehh_results = pd.concat(all_ehh_results, ignore_index=True)
    all_ehh_results['core'] = all_ehh_results['core'].map(label_conv_dict)

    all_ihh_results = []
    for name, group in all_ehh_results.groupby(['time_label', 'core']):
        curr_group = group.sort_values('seg_site')

        if len(curr_group) < 2:
            iHH_current = np.nan
            iHH_extended = np.nan
        else:
            x = curr_group['seg_site'].to_numpy()
            y = curr_group['ehh'].to_numpy()
            iHH_current = auc(x, y)
            # extend flat to the fragment ends (only if outermost site is inside)
            x_ext = np.concatenate([[min(0, x[0])], x, [max(FRAG_END, x[-1])]])
            y_ext = np.concatenate([[y[0]], y, [y[-1]]])
            iHH_extended = auc(x_ext, y_ext)

        allele_name = name[1][0]
        if allele_name == '-':
            continue

        allele_freq = site_freqs[site_freqs['time'] == name[0]]
        allele_freq = allele_freq[allele_freq['allele'] == allele_name].iloc[0]['freqs']

        all_ihh_results.append([name[0], name[1], iHH_current, iHH_extended,
                                allele_freq])

    all_ihh_results = pd.DataFrame(all_ihh_results, columns=['time_label',
                                                             'core', 'iHH_current',
                                                             'iHH_extended',
                                                             'snp_freq'])
    all_ihh_results['core'] = all_ihh_results['core'].map(lambda x: x[0])
    all_ihh_results['site'] = curr_site
    summary_ihh_results.append(all_ihh_results)

if len(summary_ihh_results) == 0:
    write_empty()
    sys.exit(0)

summary_ihh_results = pd.concat(summary_ihh_results, ignore_index=True)
summary_ihh_results['num_origins'] = num_origins
summary_ihh_results['rep'] = rep
summary_ihh_results['depth'] = depth
summary_ihh_results['n_seqs'] = summary_ihh_results['time_label'].map(n_by_label)
summary_ihh_results[OUT_COLS].to_csv(out_file, index=False)
