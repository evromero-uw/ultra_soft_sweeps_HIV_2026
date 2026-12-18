import os
import sys
sys.path.append('../../../bin/')
sys.path.append('../../../metadata/10-1074/')
import numpy as np
import pandas as pd

from tqdm import tqdm
from scipy.stats import binned_statistic

#Today I am going to try standardizing and plotting the iHH data from the
#parameter sweep simulations

#file paths
out_dir = '../../../results/upstream/04-23-2026/'
os.makedirs(out_dir, exist_ok=True)
data_dir = '../../../data/slim_simulations/04-30-2026_sims/'
ihh_file_stub = 'origins_{origins}_min_{min}_rep_{rep}_ihh_results.csv'

#SIMULATION PARAMETERS
REP = range(0, 5)
ORIGIN_NUM_LIST = [1, 2, 10, 20, 50, 100]
MIN_ORIGIN_DICT= {1: 1, 2: 2, 10: 5, 20: 10, 50: 40, 100: 80}

FREQ_BIN = 0.2
BIN_NUMBER_IHH = 50
TIMES_TO_KEEP = set(['D0', 'W4', 'W8'])

# Load the simulated data and plot the individual replicates.
#############################################################################

# Changing parameters
# mutation rate 
# recombination rate
# selection coefficient
# number of origins

# How to structure the code
# maybe create adjusted ihh dataframe 
# and then loop through every replicate and just save the average change

# Make a list of all dataframes 
dataframes_list = []

for iter_ind, curr_sim_dir in tqdm(enumerate(os.listdir(data_dir)), desc="Processing simulation directories"):
    if curr_sim_dir.startswith('.'):
        continue

    #read the parameters for this simulation from the directory name
    curr_sim_params = curr_sim_dir.split('_')

    #loop through every other of the parameters
    param_dict = {}
    while len(curr_sim_params) > 0:
        curr_param_name = curr_sim_params.pop(0)
        curr_param_value = curr_sim_params.pop(0)

        param_dict[curr_param_name] = curr_param_value

    #skip mu = 0.0001 since I cut those out for runtime reasons
    #also skip mu = 1e-08/5e-08 since the iHH analysis step never finished for those runs
    if param_dict['mu'] in ('0.0001', '1e-08', '5e-08') or param_dict['sel'] == '0.01':
        continue

    #now I will load the data and calculate the standardized iHH values for
    #this simulation
    sim_data_file = data_dir + curr_sim_dir + '/' + ihh_file_stub.format(
                                                        origins=param_dict['origins'],
                                                        min=param_dict['min'],
                                                        rep=param_dict['rep'])
    ihh_df = pd.read_csv(sim_data_file)

    #next, I will standardize the iHH values based on the first time point
    sample_times = ihh_df['time_label'].unique()
    sample_pre = min(sample_times)
    sample_post = max(sample_times)
    sample_time_dict = {sample_pre: 'Pre', sample_post: 'Post'}
    ihh_df['time_label'] = ihh_df['time_label'].map(sample_time_dict)


    sample_pre_df = ihh_df[ihh_df['time_label'] == 'Pre']


    #standardize the iHH values based on the first time point
    if len(sample_pre_df) == 0:
        print(f"Warning: No data found for the first time point in origins {param_dict['origins']}, rep {param_dict['rep']}. Skipping this simulation.")
        print('----------------------------------------------------------------')
        continue
    binned_means, bin_edges, binnumber = binned_statistic(sample_pre_df['snp_freq'],
                                            sample_pre_df['iHH'], 
                                            statistic='mean', 
                                            bins=np.arange(0, 1.05, FREQ_BIN))

    binned_sds, bin_edges, binnumber = binned_statistic(sample_pre_df['snp_freq'],
                                                        sample_pre_df['iHH'], 
                                                        statistic='std', 
                                                        bins=np.arange(0, 1.05, FREQ_BIN))
    
    for index, row in ihh_df.iterrows():
        curr_freq = row['snp_freq']
        curr_mean = binned_means[np.where(bin_edges < curr_freq)[0][-1]]
        curr_sd = binned_sds[np.where(bin_edges < curr_freq)[0][-1]]

        #Report naN if the standard deviation is 0 to avoid division by zero errors
        #This occurs when we don't have any sites in a particular frequency bin
        ihh_df.loc[index, 'adj_iHH'] = (row['iHH'] - curr_mean) / curr_sd if curr_sd > 0 else np.nan

    #Filter out any rows with NaN values in the adj_iHH column
    pre_len = len(ihh_df)    

    ihh_df = ihh_df.dropna(subset=['adj_iHH'])
    post_len = len(ihh_df)
    if pre_len != post_len:
        print(f"Warning: Dropped {pre_len - post_len} of {pre_len} rows with NaN" +
                "(indicating there were not enough loci in the day 0 frequency bin)" +
                f" when calculating standardized iHH values for origins {param_dict['origins']}, rep {param_dict['rep']}.")
        print('----------------------------------------------------------------')
    ihh_df['origins'] = param_dict['origins']
    ihh_df['rep'] = param_dict['rep']


    
    #summarize the data over a windowed curve
    for time_label, group in ihh_df.groupby('time_label'):
        binned_averages, bin_edges, binnumber = binned_statistic(group['site'],
                                                        group['adj_iHH'], 
                                                        statistic='mean', 
                                                        bins=np.arange(0, 2500, BIN_NUMBER_IHH))
        
        binned_averages_count, bin_edges, binnumber = binned_statistic(group['site'],
                                                        group['adj_iHH'], 
                                                        statistic='count', 
                                                        bins=np.arange(0, 2500, BIN_NUMBER_IHH))
        
        binned_averages_std, bin_edges, binnumber = binned_statistic(group['site'],
                                                        group['adj_iHH'], 
                                                        statistic='std', 
                                                        bins=np.arange(0, 2500, BIN_NUMBER_IHH))

        #make a dataframe out of the data
        binned_averages_df = pd.DataFrame({'bin_start': bin_edges[:-1],
                                            'bin_end': bin_edges[1:],
                                            'adj_iHH_std': binned_averages_std,
                                            'adj_iHH_count': binned_averages_count,
                                            'binned_average': binned_averages})
        binned_averages_df['bin_mid'] = (binned_averages_df['bin_start'] + binned_averages_df['bin_end']) / 2
        binned_averages_df[['time_label']] = time_label

        for curr_param, curr_value in param_dict.items():
            binned_averages_df[curr_param] = curr_value
    
        dataframes_list.append(binned_averages_df)

#Concatenate all the dataframes together
final_ihh_df = pd.concat(dataframes_list, ignore_index=True)
final_ihh_df.to_csv(out_dir + 'standardized_ihh_binned.csv', index=False)
