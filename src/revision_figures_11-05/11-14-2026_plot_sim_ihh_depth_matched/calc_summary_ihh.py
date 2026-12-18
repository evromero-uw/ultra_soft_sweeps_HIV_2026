import sys
sys.path.append('../../../bin/')
import numpy as np
import pandas as pd
from tqdm import tqdm
from scipy.stats import binned_statistic

import data_util as du
import area_between_curves
from par_data_class import Pardata

# Summarize depth-matched simulated iHH (11-11-2026_sim_ihh_depth_matched) as
# the area between the D0 and W4/W8 standardized-iHH curves. Simulated iHH is
# standardized against the Pre timepoint. (In vivo has no Pre samples, so the
# in vivo values below are still standardized against D0.) Each simulation
# replicate was downsampled to each participant's depth, so we produce one
# summary csv per participant (all origin numbers and reps stacked).

out_dir = '../../../results/revision_figures_11-05/11-14-2026_plot_sim_ihh_depth_matched/'

sequence_path_1074 = '../../../data/clyde_westfall_2024_final/10-1074/'
sim_ihh_dir = '../../../results/revision_figures_11-05/11-11-2026_sim_ihh_depth_matched/'
ehh_inv_dir_1074 = '../../../results/paper_draft_04-13/02-19-2026_EHH_10-1074/'

# Shared parameters for both the simulations and the participant data
BIN_NUMBER = 250
FREQ_BIN = 0.2
FREQ_EDGES = np.arange(0, 1.05, FREQ_BIN)
MIN_PRE_SNPS = 5  # min Pre SNPs in a frequency bin to standardize with it (sims)
SITE_EDGES = np.arange(0, 2500, BIN_NUMBER)
BIN_MIDS = SITE_EDGES[:-1] + (SITE_EDGES[1:] - SITE_EDGES[:-1]) / 2

# participant parameters
PAR_LIST_1074 = ['1HB3', '1HC2', '1HC3', '1HD1', '1HD4K', '1HD5K', '1HD6K',
                 '1HD7K', '1HD9K','1HD10K', '1HD11K']
TIME_FILTER_OUT = ['Rebound', 'screen', 'pre', 'Nadir', 'HXB2', 'W1']
ALLELE_FREQ_THRESH = 0
MULTI_SEG = True

# simulation parameters
ORIGIN_NUM_LIST = [0, 1, 2, 10, 20, 30, 50, 100]
FRAGMENT_LEN = 2571
TIMES_TO_COMPARE = ['W4', 'W8']

###############################################################################
# Simulated data: area between the D0 curve and each later curve, per
# (participant, origins, rep).
###############################################################################
sim_area_rows = []

for curr_num_origins in ORIGIN_NUM_LIST:
    sim_df = pd.read_csv(sim_ihh_dir + f'origins_{curr_num_origins}_ihh_results.csv')

    for (curr_par, curr_rep), rep_df in tqdm(sim_df.groupby(['participant', 'rep']),
                                             desc=f'{curr_num_origins} origins'):
        # Standardize iHH within frequency bins using this replicate's Pre
        # timepoint (downsampled to the participant's D0 depth). The sweep may
        # already have started by D0, so D0 is not a clean reference.
        pre_df = rep_df[rep_df['time_label'] == 'Pre']
        if pre_df.empty:
            continue
        binned_means, _, _ = binned_statistic(pre_df['snp_freq'], pre_df['iHH'],
                                              statistic='mean', bins=FREQ_EDGES)
        binned_sds, _, _ = binned_statistic(pre_df['snp_freq'], pre_df['iHH'],
                                            statistic='std', bins=FREQ_EDGES)

        # Bins with few Pre SNPs give unstable means/SDs (SD ~ 0 inflates the
        # z-scores into the thousands), so leave those bins unstandardized (NaN)
        binned_counts, _, _ = binned_statistic(pre_df['snp_freq'], pre_df['iHH'],
                                               statistic='count', bins=FREQ_EDGES)
        sparse = binned_counts < MIN_PRE_SNPS
        binned_means = np.where(sparse, np.nan, binned_means)
        binned_sds = np.where(sparse, np.nan, binned_sds)

        # Same bin lookup as before: last edge strictly below the frequency
        bin_idx = np.clip(np.searchsorted(FREQ_EDGES, rep_df['snp_freq'].to_numpy(),
                                          side='left') - 1, 0, len(binned_means) - 1)
        curr_mean = binned_means[bin_idx]
        curr_sd = binned_sds[bin_idx]
        rep_df = rep_df.copy()
        with np.errstate(divide='ignore', invalid='ignore'):
            rep_df['adj_iHH'] = np.where(curr_sd > 0,
                                         (rep_df['iHH'] - curr_mean) / curr_sd,
                                         np.nan)
        rep_df = rep_df.dropna(subset=['adj_iHH'])

        d0_df = rep_df[rep_df['time_label'] == 'D0']
        if d0_df.empty:
            continue
        d0_curve, _, _ = binned_statistic(d0_df['site'], d0_df['adj_iHH'],
                                          statistic='mean', bins=SITE_EDGES)

        for time_label in TIMES_TO_COMPARE:
            time_df = rep_df[rep_df['time_label'] == time_label]
            if time_df.empty:
                continue
            curve, _, _ = binned_statistic(time_df['site'], time_df['adj_iHH'],
                                           statistic='mean', bins=SITE_EDGES)
            area = area_between_curves.area_between_curves(BIN_MIDS, d0_curve, curve)
            sim_area_rows.append({'participant': curr_par, 'origins': curr_num_origins,
                                  'rep': curr_rep, 'time_label': time_label,
                                  'area': area / FRAGMENT_LEN,
                                  'n_seqs': time_df['n_seqs'].iloc[0]})

sim_area_df = pd.DataFrame(sim_area_rows)
for curr_par, par_df in sim_area_df.groupby('participant'):
    par_df.to_csv(out_dir + f'sim_area_df_{curr_par}.csv', index=False)
print(sim_area_df.groupby(['participant', 'time_label']).size().unstack())

###############################################################################
# Load the 10-1074 in vivo data
###############################################################################
inv_area_df = []

# Here I am going to load and calculate the area between the curves for the
# 10-1074 dataset. 
for ax_ind, curr_par in enumerate(PAR_LIST_1074):
        
    iHH_df = pd.read_csv(ehh_inv_dir_1074 + curr_par + '_ihh_results.csv')
    # First, I need to load the data
    inFile = sequence_path_1074 + curr_par + '/885_' + curr_par + \
                    '_NT_filtered.fasta'
    participant_dat = Pardata(inFile, 'clyde2024', curr_par)
    participant_dat.load_data_3BNC117(ALLELE_FREQ_THRESH, MULTI_SEG)

    #Get the length of the current fragment
    seqArr = participant_dat.seq_arr

    #Filter out the array columns which are more than half gaps
    gap_cols = du.make_gap_col_set(seqArr, gap_thresh = 0.5)
    seqArr = seqArr[:, [i for i in range(seqArr.shape[1]) if i not in gap_cols]]
    par_frag_length = seqArr.shape[1]


    # Now I will get some datastructures out of the participant data object
    hxb2_nuc_coords_hta = participant_dat.hxb2_nuc_coords_hta
    hxb2_nuc_coords_ath = participant_dat.hxb2_nuc_coords_ath

    #First I need to standardize the values based on the day 0 values
    iHH_df_day0 = iHH_df[iHH_df['time_label'] == 'D0']
    
    binned_means, bin_edges, binnumber = binned_statistic(iHH_df_day0['snp_freq'],
                                                        iHH_df_day0['iHH'], 
                                                        statistic='mean', 
                                                        bins=np.arange(0, 1.05, FREQ_BIN))
    

    binned_sds, bin_edges, binnumber = binned_statistic(iHH_df_day0['snp_freq'],
                                                        iHH_df_day0['iHH'], 
                                                        statistic='std', 
                                                        bins=np.arange(0, 1.05, FREQ_BIN))

    #Next I will go through and calculate the standardized iHS for each haplotype at each site
    for index, row in iHH_df.iterrows():
        curr_freq = row['snp_freq']
        curr_mean = binned_means[np.where(bin_edges < curr_freq)[0][-1]]
        curr_sd = binned_sds[np.where(bin_edges < curr_freq)[0][-1]]
        #Report naN if the standard deviation is 0 to avoid division by zero errors
        #This occurs when we don't have any sites in a particular frequency bin
        iHH_df.loc[index, 'adj_iHH'] = (row['iHH'] - curr_mean) / curr_sd if curr_sd > 0 else np.nan
    
    
    #Filter out any rows with NaN values in the adj_iHH column
    iHH_df = iHH_df.dropna(subset=['adj_iHH'])
    iHH_df = iHH_df[~iHH_df['time_label'].isin(TIME_FILTER_OUT)]

    iHH_df = iHH_df[iHH_df['snp_freq'] > ALLELE_FREQ_THRESH]
    iHH_df['hxb2_coord'] = iHH_df['site'].map(hxb2_nuc_coords_ath)

    #Get the binned averages for day 0 as a comparison point
    iHH_df_d0 = iHH_df[iHH_df['time_label'] == 'D0']
    binned_averages_d0, bin_edges, binnumber = binned_statistic(iHH_df_d0['site'],
                                                        iHH_df_d0['adj_iHH'], 
                                                        statistic='mean', 
                                                        bins=np.arange(0, 2500, BIN_NUMBER))
    binned_averages_d0_std, bin_edges, binnumber = binned_statistic(iHH_df_d0['site'],
                                                        iHH_df_d0['adj_iHH'], 
                                                        statistic='std', 
                                                        bins=np.arange(0, 2500, BIN_NUMBER))
    binned_averages_d0_count, bin_edges, binnumber = binned_statistic(iHH_df_d0['site'],
                                                        iHH_df_d0['adj_iHH'], 
                                                        statistic='count', 
                                                        bins=np.arange(0, 2500, BIN_NUMBER))
    
    binned_averages_d0_std = binned_averages_d0_std / np.sqrt(binned_averages_d0_count)

    #Loop through each stage and calculate the area between the curves for each timepoint compared to day 0
    for curr_stage in iHH_df['time_label'].unique():
        if curr_stage == 'D0':
            continue
        curr_iHH_df = iHH_df[iHH_df['time_label'] == curr_stage]
        
        #Check how many sequences are sampled at this timepoint
        time_sample_size = participant_dat.seq_info_df[participant_dat.seq_info_df['time_label'] == curr_stage].shape[0]


        binned_averages, bin_edges, binnumber = binned_statistic(curr_iHH_df['hxb2_coord'],
                                                            curr_iHH_df['adj_iHH'], 
                                                            statistic='mean', 
                                                            bins=np.arange(0, 2500, BIN_NUMBER))
        
        #If the current time isn't day 0, calculate the area between the curves and print it
        calculated_area = area_between_curves.area_between_curves(BIN_MIDS,
                                                                binned_averages_d0,
                                                                binned_averages)
        
        calculated_area = calculated_area / par_frag_length
        
        #Record the area between the curves for each timepoint
        inv_area_df.append({'participant': curr_par,
                             'time_label': curr_stage, 'area': calculated_area})

inv_area_df = pd.DataFrame(inv_area_df)

inv_area_df.to_csv(out_dir + 'inv_area_df.csv', index=False)
