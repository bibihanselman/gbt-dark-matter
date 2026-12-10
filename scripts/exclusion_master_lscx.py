import numpy as np
import os
import warnings
warnings.filterwarnings("ignore")
import math
import matplotlib.pyplot as plt
from collections import Counter
import matplotlib.ticker as tck

blanking_ranges = [
    [
        (750, 1320),
        (1520, 1660),
        (1880, 2260)
    ],
    [
        (1650, 1950),
        (2170, 2260),
        (2310, 2520),
        (2720, 3160)
    ],
    [
        (3560, 3950), #4200
        (7970, 8440)
    ],
    [
        (7500, 8160),
        (10430, 10600),
        (11500, 12380)
    ]
]

def get_slice_endpoints(arr):
    mask = arr == 1.0
    padded_mask = np.concatenate(([False], mask, [False]))
    diffs = np.diff(padded_mask.astype(int))
    starts = np.flatnonzero(diffs == 1)
    ends = np.flatnonzero(diffs == -1)
    if len(ends):
        if ends[-1] == len(mask):
            ends[-1] -= 1
    return list(zip(starts, ends))

def get_limits(name, case, bank):
    analysis_dir = os.path.join('/home/dataadmin/GBTData/SharedDataDirectory/lscx_081526/analyses', name)
    case_dir = os.path.join(analysis_dir, 'exclusion', case)
    limits = np.load(os.path.join(case_dir, str(bank), 'limits.npy'))

    start_banks = [0, 1, 2, 6]
    band_idx = max([i for i, start_bank in enumerate(start_banks) if start_bank <= bank])
    condition = np.any(
        [
            (limits[0] > blank[0]) & (limits[0] < blank[1])
            for blank in blanking_ranges[band_idx]
        ],
        axis=0
    )
    limits[1, condition] = 1.0
    return limits

def exclusion_plot_axis(col, nrows, fig, name, case):
    ax = fig.add_subplot(nrows, 1, col+1)

    limits = np.concatenate(
        [get_limits(name, case, bank) for bank in range(10)],
        axis=1
    )

    # For duplicate frequencies, select the stronger limit
    unique_freqs = np.unique(limits[0])
    step = 10
    freqs = np.arange(unique_freqs[0], unique_freqs[-1]+step, step)
    min_lims = np.zeros_like(freqs)
    for i, freq in enumerate(freqs):
        mask = limits[0] == freq
        if np.any(mask):
            min_lims[i] = np.min(limits[1, mask])
        else:
            min_lims[i] = 1.0

    # Plot!
    plot_freqs = np.arange(unique_freqs[0]-step/2, unique_freqs[-1]+step, step)

    ax.stairs(2 * min_lims, plot_freqs, color='b', label='1-photon states')
    ax.stairs(min_lims, plot_freqs, color='k', label='2-photon states')

    endpoints = get_slice_endpoints(min_lims)
    for start, end in endpoints:
        ax.axvspan(freqs[start], freqs[end], color='red', alpha=0.3, linewidth=0)

    label = r'$\lambda$ [s$^{-1}$]' if case == 'decay' else r'$\langle \sigma v \rangle$ [cm$^3$s$^{-1}$]'
    ax.set_ylabel(label, fontsize=22)
    ax.set_yscale('log')

    min_lims_filt = min_lims[min_lims != 1.0]
    log_min, log_max = np.log10(np.min(min_lims_filt)), np.log10(np.max(min_lims_filt))
    plot_min, plot_max = 10 ** math.floor(log_min), 10 ** math.ceil(log_max)
    ax.set_ylim(plot_min, plot_max)

    ax.set_xlim(freqs[0], freqs[-1])

    ax.grid()
    ax.xaxis.set_minor_locator(tck.MultipleLocator(100))
        
    return ax #fig

def exclusion_plot(name, cases):
    if not isinstance(cases, list):
        cases = [cases]
    nrows = len(cases)
    fig = plt.figure(figsize=(20,4*nrows))
   
    for i, case in enumerate(cases):
        ax = exclusion_plot_axis(i, nrows, fig, name, case)
    
        if i == nrows - 1:
            ax.set_xlabel(r'$\nu$ [MHz]', fontsize=22)
            ax.legend(fontsize=16, loc='lower right')
        else:
            ax.tick_params(labelbottom=False)
    
    fig.subplots_adjust(hspace=0.15)

    return fig

if __name__ == '__main__':
    np.set_printoptions(threshold=np.inf)

    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', help='name of the analysis to plot')
    args = parser.parse_args()
    name = args.name

    plt.rcParams.update({'font.size': 16, 'axes.labelsize': 16})

    cases = ['decay', 'ann']
    fig = exclusion_plot(name, cases)
    fig.savefig(f'/home/bhanselman/bhanselman/images/{name}_exclusion_master.png', bbox_inches='tight', dpi=500)