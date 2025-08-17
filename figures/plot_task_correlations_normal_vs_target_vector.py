import sys
from pathlib import Path
from multiprocessing import Pool

import polars as pl
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from cmcrameri import cm

from libs.transform_location_strings import beautify_str

# Local
PATH_DATA = Path('../data')
KINEMATICS = ['rx', 'ry', 'rz', 'vx', 'vy', 'vz', 'ax', 'ay', 'az', 'r', 'v', 'a']
SPEED = 10
MAP_USED_HAND = {
        'sub-01': 'R',
        'sub-02': 'R',
        'sub-03': 'R',
        'sub-04': 'R',
        'sub-05': 'R',
        'sub-06': 'R',
        'sub-07': 'R',
        'sub-08': 'R',
        'sub-09': 'R',
        'sub-10': 'R',
        'sub-11': 'R',
        'sub-12': 'R',
        'sub-13': 'R',
        'sub-14': 'R',
        'sub-15': 'L',
        'sub-16': 'L',
        'sub-17': 'R',
        'sub-18': 'R',
    }

np.random.seed(2024)

def load(main_path: Path):

    contacts = {}

    for path in main_path.glob('sub-*'):

        ppt_id = path.name

        try:
            contact_set = load_contacts(ppt_id)
        except OSError as error:
            print(error)
            continue

        task_correlations = np.load(path/'0'/'task_correlations.npy')
        task_correlations = {'channels': task_correlations[0,  :],
                             'corrs':    task_correlations[1:, :].astype(np.float64)}

        contact_set.task_correlations = task_correlations
        contacts[ppt_id] = contact_set

    return contacts

def load_chance_level(root_path, percentile=.95):
    # Loads chance levels per participant and returns the 95% percentile of all these percentiles
    # per kinematic

    chance_level_files = root_path.rglob('chance_levels_task_correlation_1000.npy')
    permutations = np.vstack([np.load(filepath).reshape(-1, len(KINEMATICS)) for filepath in chance_level_files])
    
    idx_percentile = int(permutations.shape[0] * percentile)
        
    chance_levels = np.sort(np.abs(permutations), axis=0)[idx_percentile, :]
    chance_levels[:] = chance_levels.max()  # Corrects for multiple testing

    return chance_levels

def load_contacts(ppt_id):

    path = PATH_DATA/ppt_id/'electrode_locations.csv'

    if not path.exists():
        return pl.DataFrame()

    contacts = pl.read_csv(path)

    contacts = contacts.select(['electrode_name_1',
                                'location'])\
                       .rename({'electrode_name_1': 'electrode',
                                'location': 'anatomical_location'})
    
    contacts = contacts.with_columns(ppt = pl.lit(ppt_id))

    return contacts

def load_correlations(ppt_path, kinematic):

    correlations = np.load(ppt_path/'task_correlations.npy')
    
    return pl.DataFrame([correlations[0,  :],
                           correlations[kinematic+1, :].astype(np.float64)],
                           schema={
                               'electrode': str,
                               'correlations': float
                           },
                           strict=False)

def task_correlations_per_channel(df, chance_level, outpath,
                                  only_significant_channels=False):
    cmap = cm.batlowW
    ppt_ids = sorted(df.get_column('ppt').unique().to_list())
    colors = {ppt: cmap(i) for ppt, i in zip(ppt_ids, np.linspace(0, 0.9, len(ppt_ids)))}

    df = df.with_columns(pl.col('correlations').abs())

    if only_significant_channels:
        df = df.filter(pl.col('correlations') > chance_level)

    # Sort by average correlation
    unique_locations = df.group_by('anatomical_location') \
                         .mean() \
                         .sort(by='correlations')
    unique_locations = unique_locations.get_column('anatomical_location').to_list()

    # Plot it
    fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(12, 20))

    for ppt in ppt_ids:
        ppt_df = df.filter(pl.col('ppt')==ppt)

        if ppt_df.is_empty():
            continue

        y_idc = [unique_locations.index(loc) for loc in ppt_df.get_column('anatomical_location')]

        ax.scatter(ppt_df.get_column('correlations'), 
                   y_idc, 
                   s=100,
                   color=colors[ppt],
                   label=ppt)
        
    ax.axvline(chance_level, color='black')

    ax.set_xlim(0, .55)
    ax.tick_params(axis='x', labelsize='x-large')
    ax.set_yticks(np.arange(len(unique_locations)))
    ax.set_yticklabels([beautify_str(loc) for loc in unique_locations], 
                       fontsize='xx-large')

    ax.axvline(0, color='grey', alpha=.5)

    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(visible=True, axis='y', alpha=0.5)

    fig.legend(bbox_to_anchor=[1, 0.1],
               fontsize='xx-large', 
               loc='lower right')
    fig.tight_layout()

    outpath = outpath/'only_significant_channels' if only_significant_channels else outpath
    outpath.mkdir(exist_ok=True, parents=True)

    fig.savefig(outpath/'task_correlations_per_location_new.png')
    fig.savefig(outpath/'task_correlations_per_location_new.svg')

def plot_per_hemisphere(df, chance_level, outpath, only_significant=True):
    ''' plots the task correlations and separates per ipsilateral and contralateral movements'''

    blue = cm.berlin(0.2)
    red = cm.berlin(0.8)

    df = df.with_columns(pl.col('correlations').abs())

    if only_significant:
        df = df.filter(pl.col('correlations') > chance_level)

    df = df.with_columns(pl.col('electrode').str.head(1).alias('side'))
    df = df.with_columns(pl.col('ppt').replace_strict(MAP_USED_HAND).alias('used_hand'))
    df = df.with_columns(pl.when(pl.col('side').str.head(1) == pl.col('used_hand').str.head(1))
                           .then(pl.lit('ipsilateral'))
                           .otherwise(pl.lit('contralateral'))
                           .alias('laterality'))
    df = df.sort(by='laterality')

    if df['laterality'].unique().shape[0] < 2:
        print('no significant correlations in both ipsi and contralateral hemisphere, skipping...')
        return

    contralateral, ipsilateral = df.partition_by('laterality')
    assert contralateral['laterality'].first() == 'contralateral', 'split order is wrong!'
    assert ipsilateral['laterality'].first() == 'ipsilateral', 'split order is wrong!'

    fig, ax = plt.subplots(figsize=(8, 8), ncols=1)
    ax.set_title('Ipsi- vs contralateral correlations', fontsize='xx-large')
    ax.hist(ipsilateral['correlations'], color=blue, alpha=0.9, bins=10, label='Ipsilateral')
    ax.hist(contralateral['correlations'], color=red, alpha=0.9, bins=10, label='Contralateral')
    ax.axvline(ipsilateral['correlations'].median(), color=blue, label='median')
    ax.axvline(contralateral['correlations'].median(), color=red, label='median')
    ax.set_ylabel('Count', fontsize='xx-large')
    ax.set_xlabel('Correlation', fontsize='xx-large')
    ax.legend()
    fig.savefig(outpath/'task_correlation_per_hemisphere_distribution.png')
    fig.savefig(outpath/'task_correlation_per_hemisphere_distribution.svg')


def plot_pair(condition_a, condition_b):

    kinematic_name = 'r'
    kinematic_idx = KINEMATICS.index(kinematic_name)
    ppts = MAP_USED_HAND.keys()
    
    chance_levels_a = load_chance_level(condition_a, 0.95)[kinematic_idx]
    chance_levels_b = load_chance_level(condition_b, 0.95)[kinematic_idx]

    significantly_different_pairwise_means = []
    significantly_different_pairwise_abs = []
    n_significant_channels = []
    absolute_median_correlations = []
    for path_ppt in condition_a.glob('sub-*'):
        correlations_a = load_correlations(condition_a/path_ppt.name, kinematic_idx)
        correlations_b = load_correlations(condition_b/path_ppt.name, kinematic_idx)

        correlations = correlations_a.join(correlations_b, how='inner', on='electrode', suffix='_tv')
        assert correlations.shape[0] == correlations_b.shape[0], 'no one-to-one mapping of electrodes! This should never happen'
        
        absolute_median_correlations.append([path_ppt.name,
                                             correlations['correlations'].abs().median(),
                                             correlations['correlations_tv'].abs().median()])

        # Compare means
        is_different = stats.ttest_rel(correlations['correlations'], correlations['correlations_tv'])
        significantly_different_pairwise_means.append((path_ppt.name, is_different.pvalue))

        # Compare absolute values
        is_different_abs = stats.wilcoxon(correlations['correlations'].abs() - correlations['correlations_tv'].abs())
        significantly_different_pairwise_abs.append((path_ppt.name, is_different_abs.pvalue))

        # Compare number of significant channels
        n_significant_a = len(np.where(correlations_a['correlations'] > chance_levels_a)[0])
        n_significant_b = len(np.where(correlations_b['correlations'] > chance_levels_b)[0])
        n_significant_channels.append([path_ppt.name, n_significant_a, n_significant_b])

    significantly_different_pairwise_means = np.array(significantly_different_pairwise_means)  # p values
    significantly_different_pairwise_abs = np.array(significantly_different_pairwise_abs) # p values
    absolute_median_correlations = np.array(absolute_median_correlations)
    n_significant_channels = np.array(n_significant_channels)
    
    significantly_different_number_of_significant_channels = stats.wilcoxon(np.diff(n_significant_channels[:, [1, 2]].astype(int), axis=1))
    significantly_different_median_diff = stats.wilcoxon(np.diff(absolute_median_correlations[:, [1, 2]].astype(float), axis=1))


    cmap = cm.batlowW
    ppts_sorted = list(map(str, sorted(ppts)))
    ppt_color_map = {ppt: cmap(i) for ppt, i in zip(ppts_sorted, np.linspace(0, 0.9, len(ppts_sorted)))}

    
    condition_name = condition_a.name.split('_')[0]
    dotsize = 200
    ppts = absolute_median_correlations[:, 0]
    n_ppts = ppts.size
    medians = absolute_median_correlations[:, [1, 2]].astype(float)
    x = np.vstack([np.zeros(n_ppts), np.ones(n_ppts)])
    colors = [ppt_color_map[ppt] for ppt in ppts]

    fig, ax = plt.subplots(nrows=1, ncols=2, figsize=(8, 7))
    fig.suptitle(condition_name, fontsize='xx-large')
    ax[0].set_title('Correlation', fontsize=28)
    ax[0].plot(x, medians.T, color='dimgrey', linewidth=2)
    ax[0].scatter(np.zeros(n_ppts), medians[:, 0], s=dotsize, label=ppts, color=colors, zorder=10)
    ax[0].scatter(np.ones(n_ppts), medians[:, 1], s=dotsize, color=colors, zorder=10)
    ax[0].set_xlim(-0.5, 1.5)
    ax[0].set_xticks([0, 1])
    # ax[0].set_xticklabels(['Sensor-centric', 'Allocentric'], fontsize=20, rotation=0)
    # ax[0].set_xlabel('Condition', fontsize='xx-large')
    ax[0].set_ylabel('Median absolute\nchannel correlation', fontsize=28)

    n_channels = n_significant_channels[:, [1, 2]].astype(int)
    ppts = n_significant_channels[:, 0]
    colors = [ppt_color_map[ppt] for ppt in ppts]
    ax[1].set_title('Significant\nchannels', fontsize=28)
    ax[1].plot(x, n_channels.T, color='dimgrey', linewidth=2)
    ax[1].scatter(np.zeros(n_ppts), n_channels[:, 0], s=dotsize, label=ppts, color=colors, zorder=10)
    scat = ax[1].scatter(np.ones(n_ppts), n_channels[:, 1], s=dotsize, color=colors, zorder=10)
    ax[1].set_xlim(-0.5, 1.5)
    ax[1].set_xticks([0, 1])
    ax[1].set_ylabel('Number of\nsignificant channels', fontsize=28)


    for ax_i in ax:
        ax_i.spines[['top', 'right']].set_visible(False)
        ax_i.tick_params(axis='both', which='major', labelsize='xx-large')
        ax_i.set_xticklabels(['Sensor', 'Goal'], fontsize=28)

    fig.tight_layout()
    savepath = Path('figure_output/sensor_vs_targetvector')
    savepath.mkdir(parents=True, exist_ok=True)
    plt.show()

    fig.savefig(savepath/f'{condition_name}.svg')
    fig.savefig(savepath/f'{condition_name}.png')

    fig, ax = plt.subplots()
    for ppt in sorted(ppts):
        ppt = str(ppt)
        ax.scatter(0, 0, s=dotsize, label=ppt.capitalize(), color=ppt_color_map[ppt])
        ax.axis('off')
    fig.legend(frameon=False)
    plt.show()
    return

    
def main():

    run_parallel = 0

    main_path = Path(f'finished_runs/')

    pairs = [
        [main_path/'delta_cer', main_path/'delta_cer_tv'],
        [main_path/'alphabeta_cer', main_path/'alphabeta_cer_tv'],
        [main_path/'bbhg_cer', main_path/'bbhg_cer_tv'],
    ]

    if run_parallel:
        pool = Pool(processes=8)
        for condition_a, condition_b in pairs:
            pool.apply_async(plot_pair, args=(condition_a, condition_b))
        pool.close()
        pool.join()

    else:
        for condition_a, condition_b in pairs:
            plot_pair(condition_a, condition_b)

if __name__=='__main__':
    main()
