import pandas as pd
from matplotlib import rcParams

# Shared settings for the KDE plotting scripts
params = {'axes.labelsize': 6, 'axes.titlesize': 6, 'legend.fontsize': 6,
          'xtick.labelsize': 6, 'ytick.labelsize': 6, 'legend.title_fontsize': 6,
          'font.family': 'sans-serif', 'font.sans-serif': 'Arial'}
rcParams.update(params)

data_dir = '../../../results/revision_figures_11-05/11-14-2026_plot_sim_ihh_depth_matched/'
out_dir = '../../../results/revision_figures_11-05/11-17-2026_sim_kde_likelihood/'
comp_time_file = '../../../results/paper_draft_04-13/figure_1/closest_post_nadir_timepoints.csv'

PAR_LIST_1074 = ['1HB3', '1HC2', '1HC3', '1HD1', '1HD4K', '1HD5K', '1HD6K',
                 '1HD7K', '1HD9K', '1HD10K', '1HD11K']
NON_RESPONDER = '1HD9K'
DEFAULT_COMP_TIME = 'W4'
PAR_PALETTE = {'1HB3': '#A6CEE3', '1HC2': '#1F78B4', '1HC3': '#B2DF8A',
               '1HD1': '#33A02C', '1HD4K': '#FB9A99', '1HD5K': '#E31A1C',
               '1HD6K': '#FDBF6F', '1HD7K': '#FF7F00', '1HD9K': '#CAB2D6',
               '1HD10K': '#6A3D9A', '1HD11K': '#B15928'}
ORIGIN_NUM_LIST = [0, 1, 2, 10, 20, 30, 50, 100]
DENSITY_FLOOR = 1e-10

def get_comp_time_dict():
    df = pd.read_csv(comp_time_file)
    return {p: 'W' + str(int(t)) for p, t in
            zip(df['participant'], df['closest_post_nadir'])}
