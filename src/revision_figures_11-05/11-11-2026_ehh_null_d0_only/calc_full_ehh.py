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
import os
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
from par_data_class import Pardata


#This script is a snakemake rule for calculating IHH on the FULL set of D0
#sequences for one participant (no random split). It mirrors calc_indiv_ehh.py
#so the output can be plotted alongside the split-half null (half label 'F').
time_filter_out = ['Rebound', 'screen', 'pre', 'Nadir', 'HXB2']

inFile = snakemake.input[0]
outDataDir = '/'.join(snakemake.output[0].split('/')[:-1]) + '/'
curr_par = snakemake.params.participant

ALLELE_FREQ_THRESH = 0
MULTI_SEG = True

CORE_FREQ_THRESH = 0.05
FULL_LABEL = 'F'


############################### Load the data #################################
participant_dat = Pardata(inFile, 'clyde2024', curr_par)
participant_dat.load_data_3BNC117(ALLELE_FREQ_THRESH, MULTI_SEG)

seq_info_df = participant_dat.seq_info_df
seq_info_df = seq_info_df[~seq_info_df['time_label'].isin(time_filter_out)]
# Use only the D0 sequences (the pool that the null splits into halves)
seq_info_df = seq_info_df[seq_info_df['time_label'] == 'D0']
print('D0 sequences for ' + curr_par + ': ' + str(len(seq_info_df)), file = sys.stderr)
seqArr = participant_dat.seq_arr

################## Scan through the genome and calculate EHH ##################
seg_freq_dict = participant_dat.seg_freq_dict
allele_freq_df, all_time_freqs, time_sample_sizes = \
                du.seg_freq_by_timepoint(seg_freq_dict, seqArr, seq_info_df)
summary_ihh_results = []

full_size = len(seq_info_df)

if not os.path.exists(outDataDir):
    os.makedirs(outDataDir)

for curr_site in seg_freq_dict:
    #Get the current allele frequency
    curr_freqs = allele_freq_df[allele_freq_df['position'] == curr_site]

    #Calculate the allele at higher frequency at day 0
    day_0_freqs = curr_freqs[curr_freqs['time'] == 'D0']
    day_0_freqs = day_0_freqs.sort_values('freqs', ascending=False)
    anc_allele = day_0_freqs.iloc[0]['allele']
    anc_freq = day_0_freqs.iloc[0]['freqs']

    # First I will label all of the core haplotypes
    focal_sites = (curr_site, curr_site)
    core_hap_labels, label_conv_dict = linkage_stats.label_ehh_core_general(
                                                        seqArr, seq_info_df,
                                                        focal_sites)

    # Label each dataframe line with the core haplotype
    labeled_seq_info = seq_info_df.copy()
    core_hap_labels_dict = dict(zip(range(0, len(core_hap_labels)), core_hap_labels))
    labeled_seq_info['core'] = labeled_seq_info['seq_index'].map(core_hap_labels_dict)

    core_counts = labeled_seq_info['core'].value_counts()

    # remove any cores that are singletons
    core_ignores = core_counts[core_counts <= 1]

    # remove any cores with frequency less than the core freq threshold
    core_freqs = core_counts / full_size
    core_ignores = pd.concat([core_ignores, core_freqs[core_freqs < CORE_FREQ_THRESH]])

    # Store the core frequencies within the full dataset for the snp_freq column
    full_core_freqs = {(FULL_LABEL, label_conv_dict[core_label]): core_freq
                       for core_label, core_freq in core_freqs.items()}

    labeled_seq_info = labeled_seq_info[~labeled_seq_info['core'].isin(core_ignores.index)]

    #Get the sequence array and core labels for the remaining sequences
    curr_seq_arr = seqArr[labeled_seq_info['seq_index'], :]
    curr_core_labels = core_hap_labels[labeled_seq_info['seq_index']]

    # Now I will calculate EHH for each core haplotype
    curr_seg_sites = du.get_seg_sites(curr_seq_arr, set(), ALLELE_FREQ_THRESH,
                                        MULTI_SEG)
    if curr_seg_sites == {}:
        print('No EHH results for site: ' + str(curr_site), file = sys.stderr)
        continue

    all_ehh_results = linkage_stats.calculate_EHH(curr_seq_arr,
                                                    curr_core_labels,
                                                    curr_seg_sites,
                                                    focal_pos = focal_sites)
    all_ehh_results['half'] = FULL_LABEL
    all_ehh_results['core'] = all_ehh_results['core'].map(label_conv_dict)

    #Next, I need to calculate the IHH
    all_ihh_results = []
    for name, group in all_ehh_results.groupby(['half', 'core']):
        curr_group = group.sort_values('seg_site')
        iHH = auc(curr_group['seg_site'], curr_group['ehh'])

        allele_name = name[1][0]
        if allele_name == '-':
            continue

        # The frequency of this core haplotype within the full dataset
        allele_freq = full_core_freqs[name]
        anc_bool = allele_name[0] == anc_allele

        all_ihh_results.append([name[0], name[1], iHH, allele_freq,
                                anc_bool, anc_freq])

    #Now I will store all the ihh results together
    all_ihh_results = pd.DataFrame(all_ihh_results, columns = ['half', 'core',
                                                                'iHH',
                                                                'snp_freq',
                                                                'anc_snp',
                                                                'anc_freq'])
    all_ihh_results['core'] = all_ihh_results['core'].map(lambda x: x[0])
    all_ihh_results['site'] = curr_site

    print('Finished site: ' + str(curr_site), file = sys.stderr)
    summary_ihh_results.append(all_ihh_results)

summary_ihh_results = pd.concat(summary_ihh_results, ignore_index=True)
summary_ihh_results.to_csv(snakemake.output[0], index=False)
