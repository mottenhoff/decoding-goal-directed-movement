from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu

from figures import get_results as gr

PATH_OUT = Path('figure_output')
N_CONDITIONS = 9
N_PPTS = 18
N_PPTS_WITH_BILATERAL = 6
N_KINEMATICS = 12
KINEMATICS = ['rx', 'ry', 'rz', 'vx', 'vy', 'vz', 'ax', 'ay', 'az', 'r', 'v', 'a']

def plot_distributions(name, data):

    for kin_idx in np.arange(N_KINEMATICS):
        kin_name = KINEMATICS[kin_idx]
        print(kin_name)

        if kin_name not in ['r', 'v', 'a']:
            continue

        ipsi = []
        contra = []

        for ppt, result in data.items():

            tc = result['task_correlations']
            sig_levels = result['chance_levels_task_correlation']
            is_sig = sig_levels[:, kin_idx]<0.05
            is_ipsi = np.where(tc[0, :].astype("U1") == 'R', True, False)

            tc = tc[1:, :].astype(np.float64)  # First row were labels.
            i = tc[:, is_sig & is_ipsi]
            c = tc[:, is_sig & ~is_ipsi]

            if i.size > 0 and c.size > 0:
                result = mannwhitneyu(i[kin_idx, :], c[kin_idx, :])
                print(ppt, result.pvalue*3*N_CONDITIONS, i.shape[1], c.shape[1])

            ipsi.append(i)
            contra.append(c)
        
        ipsi = np.concatenate(ipsi, axis=1)
        contra = np.concatenate(contra, axis=1)

        ipsi_means = np.median(ipsi, axis=1)
        contra_means = np.median(contra, axis=1)
        result = mannwhitneyu(ipsi[kin_idx, :], contra[kin_idx, :])

        pvalue = result.pvalue * 9 #* N_CONDITIONS * N_KINEMATICS

        if pvalue < 0.001:
            print(ipsi.shape, contra.shape)
            print(name, 'medians: i', ipsi_means[kin_idx], 'c ', contra_means[kin_idx])

        n_bins = 30
        fig, ax = plt.subplots()
        # ax.set_title(f'{name}-{kin_name}\np value group difference [bon]: {pvalue:.5f}')
        ax.hist(ipsi[kin_idx, :], bins=n_bins, color='blue', alpha=0.7)
        ax.hist(contra[kin_idx, :], bins=n_bins, color='red', alpha=0.7)
        ax.axvline(ipsi_means[kin_idx], color='darkblue', linewidth=3)
        ax.axvline(contra_means[kin_idx], color='darkred', linewidth=3)
        ax.set_xlabel('Channel correlation', fontsize='xx-large')
        ax.set_ylabel('Count', fontsize='xx-large')
        ax.spines[['top', 'right']].set_visible(False)
        fig.legend(['Ipsilateral', 'Contralateral'])
        # plt.show()

        path_save = PATH_OUT/'ipsi_vs_contra'
        path_save.mkdir(exist_ok=True, parents=True)

        fig.savefig(path_save/f'{name}_{kin_name}.png')
        fig.savefig(path_save/f'{name}_{kin_name}.svg')


    return

if __name__=='__main__':

    path_data = Path(r'../data/')
    Path('figure_output').mkdir(exist_ok=True)

    # Path to your results
    all_paths = [
        Path(r'finished_runs_right_hand/delta_cer_right'),
        Path(r'finished_runs_right_hand/delta_lap_right'),
        Path(r'finished_runs_right_hand/delta_cer_tv_right'),
        Path(r'finished_runs_right_hand/alphabeta_cer_right'),
        Path(r'finished_runs_right_hand/alphabeta_lap_right'),
        Path(r'finished_runs_right_hand/alphabeta_cer_tv_right'),
        Path(r'finished_runs_right_hand/bbhg_cer_right'),
        Path(r'finished_runs_right_hand/bbhg_lap_right'),
        Path(r'finished_runs_right_hand/bbhg_cer_tv_right'),
       ]

    results = {path.stem: gr.get_results(path, path_data) for path in all_paths}

    for condition, result in results.items():
        print('\n', condition)
        plot_distributions(condition, result)

    plt.show()

    print('done')

